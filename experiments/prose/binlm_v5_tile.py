"""Matched-seed A/B: Uniform 2-bit vs Tile-Level Mixed [3,2,2,1] vs Positional Power-of-2 (1-bit + << shift).

All three variants are 100% strictly binary/integer in exact_int=True forward pass:
  - uniform_2b : every 128-ch tile uses 2 bit-planes {-3,-1,+1,+3} (2.00 bits/weight, 4x BMMA)
  - tile_3221  : 128-ch tiles use [3, 2, 2, 1] bit-planes (exact same 2.00 bits/weight avg)
                 3b -> {-7,-5,-3,-1,+1,+3,+5,+7} (7 int32 thresholds)
                 2b -> {-3,-1,+1,+3}             (3 int32 thresholds)
                 1b -> {-1,+1}                   (1 int32 threshold)
  - pos_pow2   : every channel is 1-bit {-1,+1}, but tile/channel position determines a fixed
                 power-of-2 shift (<< 2, << 1, << 0) so each tile runs 1x BMMA + bit-shift!
                 (1.00 bit/weight — half the bytes and 4x fewer BMMA ops!)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


def quant_w_nbits_ste(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Scale-invariant symmetric odd-integer bit-plane quantizer for bits in {1, 2, 3}."""
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    if bits == 1:
        q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
        wc = wn.clamp(-1.5, 1.5)
        return q + (wc - wc.detach())
    elif bits == 2:
        q = torch.where(
            wn >= 0,
            torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
            torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
        )
        wc = wn.clamp(-2.0, 2.0) * 1.5
        return q + (wc - wc.detach())
    elif bits == 3:
        # 8 odd levels: {-7, -5, -3, -1, +1, +3, +5, +7} at thresholds {-2.0, -1.333, -0.667, 0, +0.667, +1.333, +2.0}
        step = 2.0 / 3.0
        idx = torch.clamp(torch.floor(wn / step + 4.0), 0.0, 7.0)
        q = -7.0 + 2.0 * idx
        wc = wn.clamp(-2.667, 2.667) * (7.0 / 2.667)
        return q + (wc - wc.detach())
    raise ValueError(bits)


def quant_a_nbits_ste(z: torch.Tensor, bits: int, tau: float = 1.0) -> torch.Tensor:
    if bits == 1:
        q = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        s = torch.tanh(z / tau)
        return q + (s - s.detach())
    elif bits == 2:
        q = -3.0 + 2.0 * ((z >= -1.0).to(z.dtype) + (z >= 0.0).to(z.dtype) + (z >= 1.0).to(z.dtype))
        s = torch.tanh((z + 1.0) / tau) + torch.tanh(z / tau) + torch.tanh((z - 1.0) / tau)
        return q + (s - s.detach())
    elif bits == 3:
        lvs = (-2.0, -4.0 / 3.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, 4.0 / 3.0, 2.0)
        q = torch.full_like(z, -7.0)
        s = torch.zeros_like(z)
        for lv in lvs:
            q = q + 2.0 * (z >= lv).to(z.dtype)
            s = s + torch.tanh((z - lv) / tau)
        return q + (s - s.detach())
    raise ValueError(bits)


def quant_u_nbits_ste(z: torch.Tensor, bits: int, tau: float = 1.0) -> torch.Tensor:
    if bits == 1:
        q = (z >= 0.0).to(z.dtype)
        s = torch.sigmoid(z / tau)
        return q + (s - s.detach())
    elif bits == 2:
        q = (z >= 0.0).to(z.dtype) + (z >= 1.0).to(z.dtype) + (z >= 2.0).to(z.dtype)
        s = torch.sigmoid(z / tau) + torch.sigmoid((z - 1.0) / tau) + torch.sigmoid((z - 2.0) / tau)
        return q + (s - s.detach())
    elif bits == 3:
        lvs = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        q = torch.zeros_like(z)
        s = torch.zeros_like(z)
        for lv in lvs:
            q = q + (z >= lv).to(z.dtype)
            s = s + torch.sigmoid((z - lv) / tau)
        return q + (s - s.detach())
    raise ValueError(bits)


def tile_schedule(c: int, variant: str) -> list[int]:
    """Return bit-width per 128-channel tile (always sums to avg 2.0b for uniform/tile_3221, 1.0b for pos_pow2)."""
    assert c % 128 == 0
    nt = c // 128
    if variant == "uniform_2b":
        return [2] * nt
    elif variant in ("pos_pow2", "mag32"):
        return [1] * nt
    elif variant == "tile_3221":
        # 25% 3-bit, 50% 2-bit, 25% 1-bit -> exact 2.00 bits/ch average!
        n3 = nt // 4
        n1 = nt // 4
        n2 = nt - n3 - n1
        return [3] * n3 + [2] * n2 + [1] * n1
    raise ValueError(variant)


MAGNITUDES_32 = [
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 4, 4, 4, 4, 4, 8,
]


def pos_shifts_for_channels(c: int, variant: str, device: torch.device) -> torch.Tensor | None:
    """Fixed power-of-2 multiplier per channel based on tile/channel index."""
    if variant == "pos_pow2":
        idx = torch.arange(c, device=device)
        sh = 2 - ((idx // 128) % 3)
        return (1 << sh).to(torch.float32)
    if variant == "mag32":
        m = torch.tensor(MAGNITUDES_32, dtype=torch.float32, device=device)
        return m[torch.arange(c, device=device) % 32]
    return None


class BNQuantTile(nn.Module):
    """BatchNorm1d that folds 100% into per-tile int32 thresholds at inference."""

    def __init__(self, c: int, variant: str, mode: str = "bipolar"):
        super().__init__()
        self.c = c
        self.variant = variant
        self.mode = mode  # "bipolar", "unsigned", "bit01"
        self.tiles = tile_schedule(c, variant) if mode != "bit01" else [1] * (c // 128)
        self.bn = nn.BatchNorm1d(c, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((c,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(c))

    def _levels(self, bits: int) -> tuple[float, ...]:
        if self.mode == "bit01" or (self.mode == "unsigned" and bits == 1):
            return (0.0,)
        if self.mode == "bipolar":
            if bits == 1:
                return (0.0,)
            if bits == 2:
                return (-1.0, 0.0, 1.0)
            return (-2.0, -4.0 / 3.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, 4.0 / 3.0, 2.0)
        else:
            if bits == 2:
                return (0.0, 1.0, 2.0)
            return (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)

    def forward(self, x: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        if exact_int:
            mu = self.bn.running_mean.float()
            sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
            gamma = F.softplus(self.raw_gamma.float()) + 1e-3
            beta = self.beta.float()
            outs = []
            for ti, bits in enumerate(self.tiles):
                sl = slice(ti * 128, (ti + 1) * 128)
                xt = x[..., sl]
                lvs = self._levels(bits)
                if self.mode == "bipolar":
                    base = -float((1 << bits) - 1)
                    q = torch.full_like(xt, base)
                    for lv in lvs:
                        th = torch.ceil(mu[sl] + (lv - beta[sl]) * sigma[sl] / gamma[sl]).to(torch.int32).to(xt.dtype)
                        q = q + 2.0 * (xt >= th).to(xt.dtype)
                else:
                    q = torch.zeros_like(xt)
                    for lv in lvs:
                        th = torch.ceil(mu[sl] + (lv - beta[sl]) * sigma[sl] / gamma[sl]).to(torch.int32).to(xt.dtype)
                        q = q + (xt >= th).to(xt.dtype)
                outs.append(q)
            return torch.cat(outs, dim=-1)

        B, T, C = x.shape
        normed = self.bn(x.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        z = (normed * gamma + self.beta.float().view(1, 1, C)).to(x.dtype)
        if len(set(self.tiles)) == 1:
            b0 = self.tiles[0]
            if self.mode == "bipolar":
                return quant_a_nbits_ste(z, b0, tau=tau)
            return quant_u_nbits_ste(z, b0, tau=tau)
        outs = []
        for ti, bits in enumerate(self.tiles):
            zt = z[..., ti * 128 : (ti + 1) * 128]
            if self.mode == "bipolar":
                outs.append(quant_a_nbits_ste(zt, bits, tau=tau))
            else:
                outs.append(quant_u_nbits_ste(zt, bits, tau=tau))
        return torch.cat(outs, dim=-1)


class TileBitPlaneLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, variant: str, shift_bits: int = 0):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.variant = variant
        self.tiles = tile_schedule(in_f, variant)
        self.shift_bits = shift_bits
        self.scale = 1.0 / float(1 << shift_bits) if shift_bits > 0 else 1.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))

    def quant_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if len(set(self.tiles)) == 1:
            w_q = quant_w_nbits_ste(self.weight, self.tiles[0]).to(dtype)
        else:
            ws = [quant_w_nbits_ste(self.weight[:, ti * 128 : (ti + 1) * 128], b).to(dtype) for ti, b in enumerate(self.tiles)]
            w_q = torch.cat(ws, dim=-1)
        if self.variant in ("pos_pow2", "mag32"):
            ps = pos_shifts_for_channels(self.in_f, self.variant, w_q.device).to(dtype)
            w_q = w_q * ps.unsqueeze(0)
        return w_q

    def forward(self, x_q: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_q = self.quant_weight(x_q.dtype)
        acc = F.linear(x_q, w_q)
        if self.shift_bits > 0:
            if exact_int:
                return torch.div(acc.to(torch.int32), 1 << self.shift_bits, rounding_mode="floor").to(acc.dtype)
            return acc * self.scale
        return acc


class TileAttention(nn.Module):
    def __init__(self, d: int, heads: int, max_t: int, variant: str):
        super().__init__()
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.variant = variant
        self.gap_div = 16 if variant not in ("pos_pow2", "mag32") else 8
        self.max_shift = 6
        self.max_gap = self.max_shift * self.gap_div

        self.pre = BNQuantTile(d, variant, mode="bipolar")
        self.qkv_lin = TileBitPlaneLinear(d, 3 * d, variant, shift_bits=0)
        self.qkv_q = BNQuantTile(3 * d, "uniform_2b" if variant == "tile_3221" else variant, mode="bipolar")
        self.ctx_q = BNQuantTile(d, variant, mode="bipolar")
        self.o = TileBitPlaneLinear(d, d, variant, shift_bits=6 if variant not in ("pos_pow2", "mag32") else 5)

        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.5, 8.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        B, T, D = r.shape
        H, DH = self.heads, self.dh
        x_q = self.pre(r, tau=tau, exact_int=exact_int)
        qkv = self.qkv_q(self.qkv_lin(x_q, exact_int=exact_int), tau=tau, exact_int=exact_int).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        pb_int = pb.round() if exact_int else (pb.round() + pb - pb.detach())
        scores = (scores + pb_int.to(scores.dtype).unsqueeze(0)).masked_fill(self.causal_mask[:, :, :T, :T], -1e4)

        m_i = scores.max(dim=-1, keepdim=True).values
        d_gap = (m_i - scores).round().clamp(min=0)
        shift = (self.max_shift - torch.div(d_gap.to(torch.int32), self.gap_div, rounding_mode="floor")).clamp(0, self.max_shift)
        w_pow2 = torch.where(d_gap <= self.max_gap, (1 << shift).to(x_q.dtype), torch.zeros_like(scores, dtype=x_q.dtype))
        ctx_int = torch.matmul(w_pow2, v)
        if exact_int:
            ctx_raw = ctx_int
        else:
            att_scale = (23.0 if self.variant not in ("pos_pow2", "mag32") else 11.5) * max(tau, 0.35)
            p_soft = F.softmax(scores.float() / att_scale, dim=-1).to(x_q.dtype)
            w_sum = w_pow2.sum(dim=-1, keepdim=True).clamp(min=1.0)
            ctx_soft = torch.matmul(p_soft * w_sum, v)
            ctx_raw = ctx_int + (ctx_soft - ctx_soft.detach())

        ctx_q = self.ctx_q(ctx_raw.permute(0, 2, 1, 3).contiguous().view(B, T, D), tau=tau, exact_int=exact_int)
        return r + self.o(ctx_q, exact_int=exact_int)


class TileMLP(nn.Module):
    def __init__(self, d: int, m: int, variant: str):
        super().__init__()
        self.m = m
        self.pre = BNQuantTile(d, variant, mode="bipolar")
        self.up12_lin = TileBitPlaneLinear(d, 2 * m, variant, shift_bits=0)
        self.u_q = BNQuantTile(m, variant, mode="unsigned")
        self.g_q = BNQuantTile(m, variant, mode="bit01")
        self.down = TileBitPlaneLinear(m, d, variant, shift_bits=6 if variant not in ("pos_pow2", "mag32") else 5)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        x_q = self.pre(r, tau=tau, exact_int=exact_int)
        u1, u2 = self.up12_lin(x_q, exact_int=exact_int).split(self.m, dim=-1)
        h_q = self.u_q(u1, tau=tau, exact_int=exact_int) * self.g_q(u2, tau=tau, exact_int=exact_int)
        return r + self.down(h_q, exact_int=exact_int)


class TileBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, variant: str):
        super().__init__()
        self.attn = TileAttention(d, heads, max_t, variant)
        self.mlp = TileMLP(d, mlp_dim, variant)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        return self.mlp(self.attn(r, tau=tau, exact_int=exact_int), tau=tau, exact_int=exact_int)


class BinLMV5Tile(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, variant: str):
        super().__init__()
        self.variant = variant
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, variant=variant)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([TileBlock(d, heads, mlp_dim, max_t, variant) for _ in range(layers)])
        self.final_q = BNQuantTile(d, variant, mode="bipolar")
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / (5.0 * math.sqrt(d)))))

    def packed_weight_bits(self) -> int:
        # Exact packed bits across all tile-allocated weights
        b_avg = 1 if self.variant in ("pos_pow2", "mag32") else 2
        n = self.emb.numel() + self.head_w.numel()
        for blk in self.blocks:
            n += blk.attn.qkv_lin.weight.numel() + blk.attn.o.weight.numel()
            n += blk.mlp.up12_lin.weight.numel() + blk.mlp.down.weight.numel()
        return n * b_avg

    def clamp_latent_(self):
        with torch.no_grad():
            self.emb.clamp_(-1.0, 1.0)
            self.head_w.clamp_(-1.0, 1.0)
            for blk in self.blocks:
                blk.attn.qkv_lin.weight.clamp_(-1.0, 1.0)
                blk.attn.o.weight.clamp_(-1.0, 1.0)
                blk.mlp.up12_lin.weight.clamp_(-1.0, 1.0)
                blk.mlp.down.weight.clamp_(-1.0, 1.0)

    def forward(self, ids: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        ebits = 1 if self.variant in ("pos_pow2", "mag32") else 2
        e_q = quant_w_nbits_ste(self.emb, ebits)
        r = F.embedding(ids, e_q) * 16.0
        for blk in self.blocks:
            r = blk(r, tau=tau, exact_int=exact_int)
        xf = self.final_q(r, tau=tau, exact_int=exact_int)
        hw_q = quant_w_nbits_ste(self.head_w, ebits).to(xf.dtype)
        logits_int = F.linear(xf, hw_q)
        scale = self.log_scale.exp().to(torch.float32)
        if exact_int:
            b_int = (self.head_b.float() / scale).round()
            return (logits_int.to(torch.int32).float() + b_int) * scale
        return logits_int.float() * scale + self.head_b.float()


@torch.no_grad()
def eval_split(model: BinLMV5Tile, tok: Tokenizer, manifest: Path, device: torch.device):
    model.eval()
    rows = json.loads(manifest.read_text())
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    max_t = model.cfg["max_t"]
    for row in rows:
        p_ids = tok.encode(row["prompt"]).ids
        t_ids = tok.encode(row["target"]).ids
        full = (p_ids + t_ids)[-max_t - 1 :]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x, exact_int=True)
        n_t = len(t_ids)
        nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += len(row["target"].encode())
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=s, wiki=w, mean=0.5 * (s + w))


def run_variant(variant: str, args, tok, stories, wiki, teacher, device):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    d = int(args.d * 1.5) if variant in ("pos_pow2_wide", "mag32_wide") else args.d
    actual_variant = variant.replace("_wide", "")
    heads = d // 64
    mlp_dim = d * 3

    model = BinLMV5Tile(tok.get_vocab_size(), d, args.layers, heads, mlp_dim, 256, actual_variant).to(device)
    mb = model.packed_weight_bits() / 8 / 1e6
    print(f"\n=== {variant} | L={args.layers} D={d} H={heads} M={mlp_dim} | weights={mb:.2f} MB ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    B, T = args.batch_size, args.seq_len
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    t0 = time.time()
    best_dev = 999.0

    for step in range(1, args.steps + 1):
        lr = args.lr * step / 60 if step <= 60 else args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * (step - 60) / max(1, args.steps - 60)))
        tau = 1.0 - 0.5 * (step / args.steps)
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        n_wiki = int(round(B * 0.65))
        s_idx = rng.integers(0, len(stories) - T - 1, size=B - n_wiki)
        w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
        bnp = np.concatenate([stories[s_idx[:, None] + offs], wiki[w_idx[:, None] + offs]], axis=0).astype(np.int64)
        bt = torch.from_numpy(bnp).to(device, non_blocking=True)
        inp, tgt = bt[:, :-1], bt[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inp, tau=tau, exact_int=False)
            ce = F.cross_entropy(logits.reshape(-1, tok.get_vocab_size()), tgt.reshape(-1))
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(inp)
                kd = F.kl_div(F.log_softmax(logits.float(), dim=-1), F.softmax(t_logits.float(), dim=-1), reduction="batchmean") / T
                loss = 0.45 * ce + 0.55 * kd
            else:
                loss = ce
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        model.clamp_latent_()

        if step % 200 == 0 or step == args.steps:
            dt = time.time() - t0
            dev = eval_split(model, tok, bench / "dev.json", device)
            best_dev = min(best_dev, dev["mean"])
            print(f"  step {step:4d}/{args.steps} | {dt:5.1f}s | dev stories={dev['stories']:.4f} wiki={dev['wiki']:.4f} mean={dev['mean']:.4f} bpb", flush=True)

    test = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> FINAL TEST [{variant}] ({mb:.2f} MB): stories={test['stories']:.4f} | wiki={test['wiki']:.4f} | mean={test['mean']:.4f} bpb", flush=True)
    return dict(variant=variant, mb=mb, best_dev=best_dev, test=test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", default="uniform_2b,tile_3221,pos_pow2,pos_pow2_wide")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    from teacher_lm import FloatTeacher
    tckpt = torch.load("/home/ubuntu/prose-data/runs/teacher_63m_s3/best.pt", map_location=device, weights_only=True)
    teacher = FloatTeacher(**tckpt["cfg"]).to(device).eval()
    teacher.load_state_dict(tckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)

    results = []
    for v in args.variants.split(","):
        results.append(run_variant(v.strip(), args, tok, stories, wiki, teacher, device))

    print("\n================ MATCHED-SEED A/B SUMMARY ================", flush=True)
    for r in results:
        t = r["test"]
        print(f"{r['variant']:15s} | {r['mb']:5.2f} MB | dev={r['best_dev']:.4f} | test={t['mean']:.4f} (S={t['stories']:.4f}, W={t['wiki']:.4f})", flush=True)


if __name__ == "__main__":
    main()
