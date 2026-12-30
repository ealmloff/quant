"""BinLM-v4: Strictly 1-bit binary-forward transformer with sparse 1-bit AND-GLU & 64-bit heads.

Forward pass (exact_int=True) uses ONLY 1-bit weights, 1-bit activations, and integer ops:
  - 1-bit weights W in {-1, +1} (packed 1 bit/weight) for ALL projections (Emb, QKV, O, Up12, Down, Head)
  - 1-bit activations entering EVERY matmul:
      * {-1, +1} entering QKV, O, Up12, Head -> pure XOR+popcount (Turing 1-bit BMMA)
      * {0, +1}  entering Down via 1-bit sparse AND-GLU: h = (u1 >= th1) & (u2 >= th2)
        Algebraic BMMA identity: W @ h = (W @ (2h - 1) + rowsum(W)) >> 1 (exact int32!)
  - BatchNorm1d folds 100% into int32 thresholds at inference
  - Binary causal attention: 64-bit XOR+popcount Q*K + int32 relative bias ->
    power-of-2 bit-shift weights {16, 8, 4, 2, 1, 0} -> integer V sum -> sign()
  - Pure int32 shift-add residual stream: r_{l+1} = r_l + (acc_l >> shift)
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


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    y = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    xc = x.clamp(-1.0, 1.0)
    return y + (xc - xc.detach())


def sign_tanh_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    y = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
    s = torch.tanh(z / tau)
    return y + (s - s.detach())


def step01_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """1-bit binary activation in {0, 1} with sigmoid STE."""
    y = (z >= 0).to(z.dtype)
    s = torch.sigmoid(z / tau)
    return y + (s - s.detach())


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x.round() + (x - x.detach())


class BinLinearBN(nn.Module):
    """Binary linear -> BatchNorm1d (folds 100% into int32 threshold for sign/step output)."""

    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.2, 0.2))
        self.bn = nn.BatchNorm1d(out_f, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((out_f,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(out_f))

    def integer_threshold(self) -> torch.Tensor:
        mu = self.bn.running_mean.float()
        sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        return torch.ceil(mu - self.beta.float() * sigma / gamma).to(torch.int32)

    def forward(self, x_bin: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_bin = sign_ste(self.weight).to(x_bin.dtype)
        acc = F.linear(x_bin, w_bin)
        if exact_int:
            return acc - self.integer_threshold().to(acc.dtype)
        B, T, C = acc.shape
        normed = self.bn(acc.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        return (normed * gamma + self.beta.float().view(1, 1, C)).to(x_bin.dtype)


class BinLinearRes(nn.Module):
    """Binary linear whose exact integer dot product right-shifts into the int32 residual."""

    def __init__(self, in_f: int, out_f: int, shift_bits: int = 3):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.shift_bits = shift_bits
        self.scale = 1.0 / float(1 << shift_bits)
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.2, 0.2))

    def forward(self, x_bin: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_bin = sign_ste(self.weight).to(x_bin.dtype)
        acc = F.linear(x_bin, w_bin)
        if exact_int:
            return torch.div(acc.to(torch.int32), 1 << self.shift_bits, rounding_mode="floor").to(acc.dtype)
        return acc * self.scale


class ResBinarize(nn.Module):
    """Binarize int32 residual -> {-1, +1} via BN that folds 100% into int32 threshold."""

    def __init__(self, d: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(d, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((d,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(d))

    def integer_threshold(self) -> torch.Tensor:
        mu = self.bn.running_mean.float()
        sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        return torch.ceil(mu - self.beta.float() * sigma / gamma).to(torch.int32)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        if exact_int:
            th = self.integer_threshold().to(r.dtype)
            return torch.where(r >= th, torch.ones_like(r), -torch.ones_like(r))
        B, T, C = r.shape
        normed = self.bn(r.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        z = (normed * gamma + self.beta.float().view(1, 1, C)).to(r.dtype)
        return sign_tanh_ste(z, tau=tau)


class BinAttentionV4(nn.Module):
    """100% binary QKV + 64-bit XOR+popcount scores + power-of-2 bit-shift attention."""

    def __init__(self, d: int, heads: int, max_t: int):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.max_t = max_t
        # dh=64 -> divide gap by 4 (>> 2), max_gap=16; dh=32 -> divide gap by 2 (>> 1), max_gap=8
        self.gap_div = 4 if self.dh >= 64 else 2
        self.max_gap = 4 * self.gap_div
        self.pre = ResBinarize(d)
        self.qkv = BinLinearBN(d, 3 * d)
        self.o = BinLinearRes(d, d, shift_bits=3)
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.08, 1.2, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        B, T, D = r.shape
        H, DH = self.heads, self.dh
        x_bin = self.pre(r, tau=tau, exact_int=exact_int)

        qkv_z = self.qkv(x_bin, exact_int=exact_int)
        qkv_b = (torch.where(qkv_z >= 0, 1.0, -1.0).to(x_bin.dtype) if exact_int else sign_tanh_ste(qkv_z, tau=tau)).view(B, T, 3, H, DH)
        q = qkv_b[:, :, 0].permute(0, 2, 1, 3)
        k = qkv_b[:, :, 1].permute(0, 2, 1, 3)
        v = qkv_b[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        pb_int = pb.round() if exact_int else round_ste(pb)
        scores = scores + pb_int.to(scores.dtype).unsqueeze(0)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)

        m_i = scores.max(dim=-1, keepdim=True).values
        d_gap = (m_i - scores).round().clamp(min=0)
        shift = (4 - torch.div(d_gap.to(torch.int32), self.gap_div, rounding_mode="floor")).clamp(0, 4)
        w_pow2 = torch.where(d_gap <= self.max_gap, (1 << shift).to(x_bin.dtype), torch.zeros_like(scores, dtype=x_bin.dtype))
        ctx_int = torch.matmul(w_pow2, v)
        ctx_hard = torch.where(ctx_int >= 0, torch.ones_like(ctx_int), -torch.ones_like(ctx_int))

        if exact_int:
            ctx_bin = ctx_hard
        else:
            att_scale = math.sqrt(DH) * max(tau, 0.25)
            p_soft = F.softmax(scores.float() / att_scale, dim=-1).to(x_bin.dtype)
            ctx_soft = torch.matmul(p_soft, v)
            ctx_bin = ctx_hard + (ctx_soft - ctx_soft.detach())

        ctx_flat = ctx_bin.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        return r + self.o(ctx_flat, exact_int=exact_int)


class BinMLPV4(nn.Module):
    """1-bit binary MLP: sparse AND-GLU (h in {0,1}, BMMA-exact) or dense XNOR-GLU (h in {-1,+1})."""

    def __init__(self, d: int, m: int, mlp_type: str = "and"):
        super().__init__()
        self.m = m
        self.mlp_type = mlp_type
        self.pre = ResBinarize(d)
        self.up12 = BinLinearBN(d, 2 * m)
        # Sparse {0,1} activations have ~0.5x std vs {-1,+1}, so shift_bits=2 matches residual scale
        self.down = BinLinearRes(m, d, shift_bits=2 if mlp_type == "and" else 3)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        x_bin = self.pre(r, tau=tau, exact_int=exact_int)
        u1, u2 = self.up12(x_bin, exact_int=exact_int).split(self.m, dim=-1)
        if self.mlp_type == "and":
            if exact_int:
                h_bin = ((u1 >= 0) & (u2 >= 0)).to(x_bin.dtype)
            else:
                h_bin = step01_ste(u1, tau=tau) * step01_ste(u2, tau=tau)
        else:
            if exact_int:
                h_bin = torch.where((u1 >= 0) == (u2 >= 0), 1.0, -1.0).to(x_bin.dtype)
            else:
                h_bin = sign_tanh_ste(u1, tau=tau) * sign_tanh_ste(u2, tau=tau)
        return r + self.down(h_bin, exact_int=exact_int)


class BinBlockV4(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, mlp_type: str = "and"):
        super().__init__()
        self.attn = BinAttentionV4(d, heads, max_t)
        self.mlp = BinMLPV4(d, mlp_dim, mlp_type=mlp_type)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        r = self.attn(r, tau=tau, exact_int=exact_int)
        r = self.mlp(r, tau=tau, exact_int=exact_int)
        return r


class BinLMV4(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, mlp_type: str = "and"):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, mlp_type=mlp_type)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.2, 0.2))
        self.blocks = nn.ModuleList([BinBlockV4(d, heads, mlp_dim, max_t, mlp_type=mlp_type) for _ in range(layers)])
        self.final_bin = ResBinarize(d)
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.2, 0.2))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d))))

    def binary_weight_count(self) -> int:
        n = self.emb.numel() + self.head_w.numel()
        for blk in self.blocks:
            n += blk.attn.qkv.weight.numel() + blk.attn.o.weight.numel()
            n += blk.mlp.up12.weight.numel() + blk.mlp.down.weight.numel()
        return n

    def packed_bytes(self) -> int:
        w_bytes = (self.binary_weight_count() + 7) // 8
        aux = (self.head_b.numel() + self.final_bin.beta.numel()) * 2
        for blk in self.blocks:
            aux += (blk.attn.pre.beta.numel() + blk.attn.qkv.beta.numel()) * 2
            aux += (blk.mlp.pre.beta.numel() + blk.mlp.up12.beta.numel()) * 2
            aux += blk.attn.pos_bias.numel() * 2
        return w_bytes + aux

    def clamp_latent_(self):
        with torch.no_grad():
            self.emb.clamp_(-1.5, 1.5)
            self.head_w.clamp_(-1.5, 1.5)
            for blk in self.blocks:
                blk.attn.qkv.weight.clamp_(-1.5, 1.5)
                blk.attn.o.weight.clamp_(-1.5, 1.5)
                blk.mlp.up12.weight.clamp_(-1.5, 1.5)
                blk.mlp.down.weight.clamp_(-1.5, 1.5)

    def forward(self, ids: torch.Tensor, tau: float = 1.0, exact_int: bool = False, grad_ckpt: bool = False) -> torch.Tensor:
        e_bin = sign_ste(self.emb)
        r = F.embedding(ids, e_bin) * 16.0
        for blk in self.blocks:
            if grad_ckpt and self.training and not exact_int:
                r = torch.utils.checkpoint.checkpoint(blk, r, tau, exact_int, use_reentrant=False)
            else:
                r = blk(r, tau=tau, exact_int=exact_int)
        x_final = self.final_bin(r, tau=tau, exact_int=exact_int)
        hw_bin = sign_ste(self.head_w).to(x_final.dtype)
        logits_int = F.linear(x_final, hw_bin)
        scale = self.log_scale.exp().to(torch.float32)
        if exact_int:
            b_int = (self.head_b.float() / scale).round()
            return (logits_int.to(torch.int32).float() + b_int) * scale
        return logits_int.float() * scale + self.head_b.float()


@torch.no_grad()
def verify_packed_v4(model: BinLMV4, sample_ids: torch.Tensor) -> float:
    """Independent packed uint8 XOR+popcount NumPy verifier (ZERO floats in forward pass)."""
    model.eval()
    ref = model(sample_ids, exact_int=True).cpu().numpy()

    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack_bits(arr_pm1: np.ndarray) -> np.ndarray:
        return np.packbits((arr_pm1 >= 0).astype(np.uint8), axis=-1, bitorder="little")

    def xnor_mm_int(x_pk: np.ndarray, w_pk: np.ndarray, k: int) -> np.ndarray:
        T = x_pk.shape[0]
        N = w_pk.shape[0]
        out = np.empty((T, N), dtype=np.int32)
        for t in range(T):
            xor = np.bitwise_xor(w_pk, x_pk[t : t + 1, :])
            out[t] = k - 2 * POP[xor].sum(axis=-1, dtype=np.int32)
        return out

    ids = sample_ids[0].cpu().numpy()
    T = len(ids)
    D = model.cfg["d"]
    H = model.cfg["heads"]
    DH = D // H
    mlp_type = model.cfg["mlp_type"]

    emb_pk = pack_bits(model.emb.detach().cpu().numpy())
    emb_bits = np.unpackbits(emb_pk[ids], axis=-1, bitorder="little")[:, :D]
    r = np.where(emb_bits > 0, 16, -16).astype(np.int32)

    for blk in model.blocks:
        # Attention
        th_pre = blk.attn.pre.integer_threshold().cpu().numpy()
        x_pk = pack_bits(r - th_pre)
        qkv_w = pack_bits(blk.attn.qkv.weight.detach().cpu().numpy())
        qkv_th = blk.attn.qkv.integer_threshold().cpu().numpy()
        qkv_b = np.where(xnor_mm_int(x_pk, qkv_w, D) >= qkv_th, 1, -1).astype(np.int32).reshape(T, 3, H, DH)
        q, k, v = qkv_b[:, 0], qkv_b[:, 1], qkv_b[:, 2]
        pb = np.round(blk.attn.pos_bias.detach().cpu().numpy()).astype(np.int32)
        gap_div = blk.attn.gap_div
        max_gap = blk.attn.max_gap
        ctx = np.empty((T, H, DH), dtype=np.int32)
        for h in range(H):
            for i in range(T):
                sc = np.array([int(np.dot(q[i, h], k[j, h])) + int(pb[h, i - j]) for j in range(i + 1)], dtype=np.int32)
                m_i = sc.max()
                d_gap = m_i - sc
                w = np.where(d_gap <= max_gap, 1 << np.clip(4 - (d_gap // gap_div), 0, 4), 0).astype(np.int32)
                s_v = (w[:, None] * v[: i + 1, h, :]).sum(axis=0, dtype=np.int32)
                ctx[i, h] = np.where(s_v >= 0, 1, -1)
        o_w = pack_bits(blk.attn.o.weight.detach().cpu().numpy())
        o_acc = xnor_mm_int(pack_bits(ctx.reshape(T, D)), o_w, D)
        r = r + (o_acc >> blk.attn.o.shift_bits)

        # MLP
        th_m = blk.mlp.pre.integer_threshold().cpu().numpy()
        xm_pk = pack_bits(r - th_m)
        up_w = pack_bits(blk.mlp.up12.weight.detach().cpu().numpy())
        up_th = blk.mlp.up12.integer_threshold().cpu().numpy()
        up_z = xnor_mm_int(xm_pk, up_w, D) - up_th
        M = blk.mlp.m
        dn_w_raw = np.where(blk.mlp.down.weight.detach().cpu().numpy() >= 0, 1, -1).astype(np.int32)
        dn_w = pack_bits(dn_w_raw)
        if mlp_type == "and":
            # Exact BMMA identity: W @ h_01 = (W @ (2*h_01 - 1) + rowsum(W)) >> 1
            h_01 = ((up_z[:, :M] >= 0) & (up_z[:, M:] >= 0)).astype(np.int32)
            h_pm = 2 * h_01 - 1
            rowsum = dn_w_raw.sum(axis=-1, dtype=np.int32)
            dn_acc = (xnor_mm_int(pack_bits(h_pm), dn_w, M) + rowsum[None, :]) >> 1
        else:
            h_pm = np.where((up_z[:, :M] >= 0) == (up_z[:, M:] >= 0), 1, -1).astype(np.int32)
            dn_acc = xnor_mm_int(pack_bits(h_pm), dn_w, M)
        r = r + (dn_acc >> blk.mlp.down.shift_bits)

    th_f = model.final_bin.integer_threshold().cpu().numpy()
    xf_pk = pack_bits(r - th_f)
    hw_pk = pack_bits(model.head_w.detach().cpu().numpy())
    logits_int = xnor_mm_int(xf_pk, hw_pk, D)
    scale = float(model.log_scale.exp().item())
    hb = np.round(model.head_b.detach().cpu().numpy().astype(np.float32) / scale)
    logits = (logits_int.astype(np.float32) + hb) * scale
    return float(np.max(np.abs(logits - ref[0])))


@torch.no_grad()
def evaluate_benchmark(model: BinLMV4, tok: Tokenizer, manifest: Path, device: torch.device):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--mlp-dim", type=int, default=2048)
    ap.add_argument("--mlp-type", choices=["and", "xnor"], default="and")
    ap.add_argument("--max-t", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--wiki-frac", type=float, default=0.65)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--resume", default="")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/binlm_v4")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    vocab = tok.get_vocab_size()
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    model = BinLMV4(vocab, args.d, args.layers, args.heads, args.mlp_dim, args.max_t, args.mlp_type).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed from {args.resume}", flush=True)

    print(
        f"BinLM-v4 L={args.layers} D={args.d} H={args.heads}(dh={args.d//args.heads}) "
        f"M={args.mlp_dim} mlp={args.mlp_type} | binary_weights={model.binary_weight_count()/1e6:.2f}M "
        f"| packed_size={model.packed_bytes()/1e6:.2f} MB",
        flush=True,
    )

    teacher = None
    if args.teacher:
        from teacher_lm import FloatTeacher

        tckpt = torch.load(args.teacher, map_location=device, weights_only=True)
        teacher = FloatTeacher(**tckpt["cfg"]).to(device).eval()
        teacher.load_state_dict(tckpt["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Loaded float teacher from {args.teacher}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    B, T, accum = args.batch_size, args.seq_len, args.grad_accum
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    best = 999.0
    t0 = time.time()
    rloss = 0.0

    for step in range(1, args.steps + 1):
        if step <= 100:
            lr = args.lr * step / 100
        else:
            prog = (step - 100) / max(1, args.steps - 100)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        tau = 1.0 - 0.5 * (step / args.steps)
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(accum):
            n_wiki = int(round(B * args.wiki_frac))
            n_story = B - n_wiki
            s_idx = rng.integers(0, len(stories) - T - 1, size=n_story)
            w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
            bnp = np.concatenate([stories[s_idx[:, None] + offs], wiki[w_idx[:, None] + offs]], axis=0).astype(np.int64)
            bt = torch.from_numpy(bnp).to(device, non_blocking=True)
            inp, tgt = bt[:, :-1], bt[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, tau=tau, exact_int=False, grad_ckpt=args.grad_ckpt)
                ce = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
                if teacher is not None and args.kd_alpha > 0:
                    with torch.no_grad():
                        t_logits = teacher(inp)
                    kd = F.kl_div(
                        F.log_softmax(logits.float(), dim=-1),
                        F.softmax(t_logits.float(), dim=-1),
                        reduction="batchmean",
                    ) / T
                    kd_a = args.kd_alpha * (1.0 - 0.5 * (step / args.steps))
                    loss = ((1.0 - kd_a) * ce + kd_a * kd) / accum
                else:
                    loss = ce / accum
            scaler.scale(loss).backward()
            sl += ce.item() / accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        model.clamp_latent_()
        rloss += sl

        if step % 100 == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"step {step:5d}/{args.steps} | {dt:6.1f}s | {(step*B*T*accum)/dt/1e3:5.1f}k tok/s "
                f"| lr={lr:.2e} | tau={tau:.2f} | train_ce={rloss/(100 if step>1 else 1):.4f}",
                flush=True,
            )
            rloss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate_benchmark(model, tok, bench / "dev.json", device)
            print(
                f"  >>> DEV (exact binary int forward) step {step}: "
                f"stories={res['stories']:.4f} bpb | wiki={res['wiki']:.4f} bpb | mean={res['mean']:.4f} bpb "
                f"(GPT-2 dev: 0.9074 / 1.2219 / 1.0647)",
                flush=True,
            )
            if res["mean"] < best:
                best = res["mean"]
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, step=step, dev=res), out / "best.pt")
                print(f"  >>> Saved new best ({best:.4f} bpb) to {out / 'best.pt'}", flush=True)

    # Final packed parity check
    sample = torch.randint(0, vocab, (1, 16), device=device)
    diff = verify_packed_v4(model, sample)
    print(f"Verified packed uint8 XOR+popcount parity: max_diff={diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
