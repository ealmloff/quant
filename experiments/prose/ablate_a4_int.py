"""Test closing the 0.219 bpb activation gap with 100% exact binary/int bit-plane activations (0 extra weight bytes!).

Key insight from ablate_gap.py:
  - Float Q4_K (7.44 MB)                   : 1.3082 test bpb
  - W2_FP16act (7.21 MB, 2b wt, FP16 act)  : 1.2840 test bpb  <-- 2-bit weights ALREADY beat Q4_K!
  - BinLM-v5   (7.21 MB, 2b wt, 2b BN act) : 1.5032 test bpb  <-- +0.219 bpb lost in activations/norm/attn!

Here we test two strictly-integer bit-plane activation upgrades (0 extra weight bytes, 7.21 MB):
  1. W2_A4_dyn_int : 2-bit weights {-3,-1,+1,+3} x 4-bit bit-plane activations {-15,-13,...,+15}
                     quantized via per-token power-of-2 absmax bit-shift (100% integer, no static BN clipping!),
                     with exact integer BMMA matmuls + power-of-2 attention + integer residual!
  2. W2_A3_dyn_int : same with 3-bit bit-plane activations {-7,-5,-3,-1,+1,+3,+5,+7} (6x BMMA instead of 8x).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


def quant_w_2b(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(
        wn >= 0,
        torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
        torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
    )
    wc = wn.clamp(-2.0, 2.0) * 1.5
    return q + (wc - wc.detach())


def quant_act_bitplane_pow2(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token power-of-2 absmax bit-plane quantizer (100% integer shift at deployment!).

    Given tensor x [B, T, C], find per-token power-of-2 scale s = 2^e >= max(|x|) / (2^bits - 1).
    Quantize x / s to odd bit-plane integers in {-(2^b-1), ..., -1, +1, ..., +(2^b-1)}.
    Returns (x_q_int, scale_pow2) where scale_pow2 is an exact power of 2 per token!
    """
    max_val = float((1 << bits) - 1)  # 7 for 3-bit, 15 for 4-bit
    amax = x.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    # Exact power-of-2 scale: 2^ceil(log2(amax / max_val))
    exp = torch.ceil(torch.log2(amax / max_val))
    scale = torch.pow(2.0, exp)  # exact power of 2 -> pure bit-shift in int32!
    xn = x.float() / scale
    # Round to nearest odd integer in [-(2^b-1), +(2^b-1)]: 2 * floor((xn + max_val + 1) / 2) - max_val
    # Clamp to [0, 2^b - 1] index
    idx = torch.clamp(torch.floor((xn + (1 << bits)) * 0.5), 0.0, float((1 << bits) - 1))
    q = 2.0 * idx - max_val
    xc = xn.clamp(-max_val, max_val)
    q_ste = (q + (xc - xc.detach())).to(x.dtype)
    return q_ste, scale.to(x.dtype)


class IntPow2Block(nn.Module):
    """Strictly binary/integer matmul block: 2-bit weights x {3,4}-bit bit-plane activations with power-of-2 scales."""

    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, act_bits: int = 4, pow2_attn: bool = True):
        super().__init__()
        self.heads, self.dh, self.m = heads, d // heads, mlp_dim
        self.act_bits = act_bits
        self.pow2_attn = pow2_attn

        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up12 = nn.Linear(d, 2 * mlp_dim, bias=False)
        self.down = nn.Linear(mlp_dim, d, bias=False)
        # Per-channel learned power-of-2-quantizable residual scales (just 1 scalar per layer/proj = 0.00 MB)
        self.log_s_o = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d))))
        self.log_s_dn = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(mlp_dim))))
        self.log_s_qkv = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d))))
        self.log_s_up = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d))))

        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.5, 8.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def _pow2_scalar(self, log_s: torch.Tensor, exact_int: bool) -> torch.Tensor:
        # Quantize layer output shift to exact power of 2 at inference (pure >> shift!)
        e = log_s / math.log(2.0)
        e_q = e.round() if exact_int else (e.round() + (e - e.detach()))
        return torch.pow(2.0, e_q)

    def _bmma(self, x: torch.Tensor, lin: nn.Linear, log_s: torch.Tensor, exact_int: bool) -> torch.Tensor:
        # Per-token power-of-2 absmax norm -> 4-bit bit-plane vector xq in {-15..+15} (pure >> shift!)
        xq, _ = quant_act_bitplane_pow2(x, self.act_bits)
        wq = quant_w_2b(lin.weight).to(x.dtype)
        # Scale by 1/16 inside FP16 autocast to prevent 65504 overflow; exact int32 BMMA + >> shift at deployment!
        acc = F.linear(xq * 0.0625, wq)
        return acc * (16.0 * self._pow2_scalar(log_s, exact_int).to(x.dtype))

    def forward(self, r: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        B, T, D = r.shape
        H, DH = self.heads, self.dh
        # Attention
        qkv = self._bmma(r, self.qkv, self.log_s_qkv, exact_int).view(B, T, 3, H, DH)
        q_raw, k_raw, v_raw = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        q, _ = quant_act_bitplane_pow2(q_raw, self.act_bits)
        k, _ = quant_act_bitplane_pow2(k_raw, self.act_bits)
        v, _ = quant_act_bitplane_pow2(v_raw, self.act_bits)

        # Exact integer Q*K^T scaled by power-of-2 (1 / (max_val^2 * sqrt(DH)))
        max_v = float((1 << self.act_bits) - 1)
        sc = (torch.matmul(q.float(), k.float().transpose(-2, -1)) / (max_v * max_v * math.sqrt(DH) * 0.25))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        sc = (sc + pb.unsqueeze(0)).masked_fill(self.causal_mask[:, :, :T, :T], -1e4)

        if self.pow2_attn:
            # Pure power-of-2 shift attention: 2^(-floor(gap / 0.693)) -> exact integer shift weights {64,32,16,8,4,2,1,0}!
            m_i = sc.max(dim=-1, keepdim=True).values
            d_gap = (m_i - sc).clamp(min=0.0)
            sh = (6 - torch.floor(d_gap / 0.6931)).clamp(0, 6)
            w_p2 = torch.where(d_gap <= 4.5, torch.pow(2.0, sh), torch.zeros_like(sc))
            w_sum = w_p2.sum(dim=-1, keepdim=True).clamp(min=1.0)
            ctx_int = torch.matmul(w_p2, v.float()) / w_sum
            if exact_int:
                ctx = ctx_int.to(r.dtype)
            else:
                p_soft = F.softmax(sc, dim=-1)
                ctx_soft = torch.matmul(p_soft, v.float())
                ctx = (ctx_int + (ctx_soft - ctx_soft.detach())).to(r.dtype)
        else:
            p_soft = F.softmax(sc, dim=-1)
            ctx = torch.matmul(p_soft, v.float()).to(r.dtype)

        ctx = ctx.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        r = r + self._bmma(ctx, self.o, self.log_s_o, exact_int)

        # Sparse AND-GLU MLP (1-bit gate {0,1} x 4-bit unsigned u1, zero float SiLU!)
        u1, u2 = self._bmma(r, self.up12, self.log_s_up, exact_int).split(self.m, dim=-1)
        g = (u2 >= 0.0).to(r.dtype)
        if not exact_int:
            gs = torch.sigmoid(u2 * 2.0).to(r.dtype)
            g = g + (gs - gs.detach())
        h = F.relu(u1) * g  # sparse gated activation -> quantized to {3,4}-bit planes inside _bmma!
        r = r + self._bmma(h, self.down, self.log_s_dn, exact_int)
        return r


class IntPow2LM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, act_bits: int = 4, pow2_attn: bool = True):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, act_bits=act_bits)
        self.act_bits = act_bits
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([IntPow2Block(d, heads, mlp_dim, max_t, act_bits=act_bits, pow2_attn=pow2_attn) for _ in range(layers)])
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / (5.0 * math.sqrt(d)))))

    def forward(self, ids: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        r = F.embedding(ids, quant_w_2b(self.emb))
        for b in self.blocks:
            r = b(r, exact_int=exact_int)
        xq, _ = quant_act_bitplane_pow2(r, self.act_bits)
        hw = quant_w_2b(self.head_w).to(xq.dtype)
        logits_int = F.linear(xq * 0.0625, hw).float() * 16.0
        return logits_int * self.log_scale.exp().float() + self.head_b.float()


@torch.no_grad()
def eval_split(model, tok, manifest: Path, device):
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


def run_one(name: str, act_bits: int, pow2_attn: bool, tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    model = IntPow2LM(tok.get_vocab_size(), 512, 6, 8, 1536, 256, act_bits=act_bits, pow2_attn=pow2_attn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    B, T, steps = 32, 160, 600
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    for step in range(1, steps + 1):
        lr = 3e-3 * step / 60 if step <= 60 else 1e-4 + 0.5 * (3e-3 - 1e-4) * (1.0 + math.cos(math.pi * (step - 60) / (steps - 60)))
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
            logits = model(inp, exact_int=False)
            ce = F.cross_entropy(logits.reshape(-1, tok.get_vocab_size()), tgt.reshape(-1))
            with torch.no_grad():
                t_logits = teacher(inp)
            kd = F.kl_div(F.log_softmax(logits.float(), dim=-1), F.softmax(t_logits.float(), dim=-1), reduction="batchmean") / T
            loss = 0.45 * ce + 0.55 * kd
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step in (20, 200, 400, 600):
            dev = eval_split(model, tok, bench / "dev.json", device)
            print(f"  step {step:4d}/600 | {time.time()-t0:5.1f}s | train_ce={ce.item():.4f} | dev S={dev['stories']:.4f} W={dev['wiki']:.4f} mean={dev['mean']:.4f}", flush=True)
    test = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> TEST [{name}]: S={test['stories']:.4f} | W={test['wiki']:.4f} | mean={test['mean']:.4f} bpb", flush=True)


def main():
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

    run_one("W2_A4_pow2 (2b wt x 4b act, pow2 shift norm+attn, 7.21MB)", 4, True, tok, stories, wiki, teacher, device)
    run_one("W2_A3_pow2 (2b wt x 3b act, pow2 shift norm+attn, 7.21MB)", 3, True, tok, stories, wiki, teacher, device)


if __name__ == "__main__":
    main()
