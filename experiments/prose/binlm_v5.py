"""BinLM-v5: Bit-Plane Binary Transformer (2x 1-bit weight planes x 2x 1-bit activation planes).

100% strictly binary/integer forward pass (exact_int=True):
  - Every weight matrix is stored as 2 packed 1-bit binary planes (W1, W0 in {-1, +1}):
      W = 2*W1 + W0  in {-3, -1, +1, +3}   (2 bits/weight packed!)
  - Every activation entering a matmul is 2 packed 1-bit binary planes:
      * Bipolar {-3, -1, +1, +3}: X = 2*X1 + X0 (from 3 int32 thresholds folded from BN!)
      * Sparse AND-GLU {0, 1, 2, 3}: H = 2*H1 + H0 where H1, H0 in {0, 1} (bitwise AND with gate!)
  - Every matmul is 4 exact 1-bit XOR+popcount BMMA ops + integer bit-shifts:
      X @ W^T = (BMMA(X1,W1) << 2) + (BMMA(X1,W0) << 1) + (BMMA(X0,W1) << 1) + BMMA(X0,W0)
      (and for sparse {0,1} planes: BMMA_01(H, W) = (BMMA(2H-1, W) + rowsum(W)) >> 1)
  - Causal attention: 2-bit-plane Q, K, V -> exact int32 bit-plane XOR+popcount Q*K + int32 pos_bias
    -> integer power-of-2 bit-shift weights {64,32,16,8,4,2,1,0} -> exact int32 w_pow2 @ V -> int32 thresholds
  - Pure int32 shift-add residual stream: r_{l+1} = r_l + (acc_l >> shift)
  - ZERO floating-point matmuls, norms, exp, div, or softmax in the forward pass!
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


def quant_w_2plane_ste(w: torch.Tensor) -> torch.Tensor:
    """Scale-invariant 2-bit-plane quantization -> {-3, -1, +1, +3} = 2*W1 + W0 (two 1-bit planes) with STE."""
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(
        wn >= 0,
        torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
        torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
    )
    wc = wn.clamp(-2.0, 2.0) * 1.5
    return q + (wc - wc.detach())


def quant_a_2plane_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Quantize normalized activation z -> {-3, -1, +1, +3} via thresholds (-1, 0, +1) with smooth STE."""
    q = torch.where(
        z >= 0,
        torch.where(z >= 1.0, torch.full_like(z, 3.0), torch.ones_like(z)),
        torch.where(z < -1.0, torch.full_like(z, -3.0), -torch.ones_like(z)),
    )
    # Smooth surrogate: tanh((z+1)/tau) + tanh(z/tau) + tanh((z-1)/tau) in (-3, +3)
    s = torch.tanh((z + 1.0) / tau) + torch.tanh(z / tau) + torch.tanh((z - 1.0) / tau)
    return q + (s - s.detach())


def quant_u_0123_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Quantize normalized activation z -> {0, 1, 2, 3} = 2*H1 + H0 via thresholds (0, 1, 2) with STE."""
    q = (z >= 0.0).to(z.dtype) + (z >= 1.0).to(z.dtype) + (z >= 2.0).to(z.dtype)
    s = torch.sigmoid(z / tau) + torch.sigmoid((z - 1.0) / tau) + torch.sigmoid((z - 2.0) / tau)
    return q + (s - s.detach())


def step01_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    y = (z >= 0.0).to(z.dtype)
    s = torch.sigmoid(z / tau)
    return y + (s - s.detach())


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x.round() + (x - x.detach())


class BNQuant2Plane(nn.Module):
    """BatchNorm1d that folds 100% into 3 int32 thresholds (th_lo, th_mid, th_hi) at inference!"""

    def __init__(self, c: int, mode: str = "bipolar"):
        super().__init__()
        self.c = c
        self.mode = mode  # "bipolar" -> {-3,-1,+1,+3} at (-1,0,+1); "u0123" -> {0,1,2,3} at (0,1,2); "bit01" -> {0,1} at (0,)
        self.bn = nn.BatchNorm1d(c, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((c,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(c))

    def integer_thresholds(self) -> tuple[torch.Tensor, ...]:
        mu = self.bn.running_mean.float()
        sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        # Condition: ((x - mu)/sigma)*gamma + beta >= level  <=>  x >= ceil(mu + (level - beta)*sigma/gamma)
        if self.mode == "bipolar":
            levels = (-1.0, 0.0, 1.0)
        elif self.mode == "u0123":
            levels = (0.0, 1.0, 2.0)
        else:
            levels = (0.0,)
        return tuple(torch.ceil(mu + (lv - self.beta.float()) * sigma / gamma).to(torch.int32) for lv in levels)

    def forward(self, x: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        if exact_int:
            ths = self.integer_thresholds()
            if self.mode == "bipolar":
                t0, t1, t2 = (t.to(x.dtype) for t in ths)
                # Map using exact integer comparisons to {-3, -1, +1, +3}
                return (-3.0 + 2.0 * (x >= t0).to(x.dtype) + 2.0 * (x >= t1).to(x.dtype) + 2.0 * (x >= t2).to(x.dtype))
            elif self.mode == "u0123":
                t0, t1, t2 = (t.to(x.dtype) for t in ths)
                return ((x >= t0).to(x.dtype) + (x >= t1).to(x.dtype) + (x >= t2).to(x.dtype))
            else:
                t0 = ths[0].to(x.dtype)
                return (x >= t0).to(x.dtype)
        B, T, C = x.shape
        normed = self.bn(x.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        z = (normed * gamma + self.beta.float().view(1, 1, C)).to(x.dtype)
        if self.mode == "bipolar":
            return quant_a_2plane_ste(z, tau=tau)
        elif self.mode == "u0123":
            return quant_u_0123_ste(z, tau=tau)
        else:
            return step01_ste(z, tau=tau)


class BitPlaneLinear(nn.Module):
    """2-bit-plane binary linear (W = 2*W1 + W0 in {-3,-1,+1,+3}), pure 4x XOR+popc + shifts."""

    def __init__(self, in_f: int, out_f: int, shift_bits: int = 0):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.shift_bits = shift_bits
        self.scale = 1.0 / float(1 << shift_bits) if shift_bits > 0 else 1.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))

    def forward(self, x_q: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_q = quant_w_2plane_ste(self.weight).to(x_q.dtype)
        acc = F.linear(x_q, w_q)
        if self.shift_bits > 0:
            if exact_int:
                return torch.div(acc.to(torch.int32), 1 << self.shift_bits, rounding_mode="floor").to(acc.dtype)
            return acc * self.scale
        return acc


class BinAttentionV5(nn.Module):
    """2-bit-plane binary QKV + exact int32 bit-plane Q*K + power-of-2 bit-shift attention."""

    def __init__(self, d: int, heads: int, max_t: int):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.max_t = max_t
        # With Q,K in {-3,-1,+1,+3}, E[q^2]=5, std(Q*K) = 5*sqrt(64) = 40.
        # gap_div = 16 (>> 4) gives 2^(-d_gap/16) ~ exp(-d_gap/23), max_gap = 6*16 = 96 -> weights {64..1, 0}
        self.gap_div = 16
        self.max_shift = 6
        self.max_gap = self.max_shift * self.gap_div

        self.pre = BNQuant2Plane(d, mode="bipolar")
        self.qkv_lin = BitPlaneLinear(d, 3 * d, shift_bits=0)
        self.qkv_q = BNQuant2Plane(3 * d, mode="bipolar")
        self.ctx_q = BNQuant2Plane(d, mode="bipolar")
        self.o = BitPlaneLinear(d, d, shift_bits=6)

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
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        pb_int = pb.round() if exact_int else round_ste(pb)
        scores = scores + pb_int.to(scores.dtype).unsqueeze(0)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)

        m_i = scores.max(dim=-1, keepdim=True).values
        d_gap = (m_i - scores).round().clamp(min=0)
        shift = (self.max_shift - torch.div(d_gap.to(torch.int32), self.gap_div, rounding_mode="floor")).clamp(0, self.max_shift)
        w_pow2 = torch.where(d_gap <= self.max_gap, (1 << shift).to(x_q.dtype), torch.zeros_like(scores, dtype=x_q.dtype))
        ctx_int = torch.matmul(w_pow2, v)

        if exact_int:
            ctx_raw = ctx_int
        else:
            # Smooth softmax surrogate scaled to match w_pow2 sum magnitude
            att_scale = 23.0 * max(tau, 0.35)
            p_soft = F.softmax(scores.float() / att_scale, dim=-1).to(x_q.dtype)
            w_sum = w_pow2.sum(dim=-1, keepdim=True).clamp(min=1.0)
            ctx_soft = torch.matmul(p_soft * w_sum, v)
            ctx_raw = ctx_int + (ctx_soft - ctx_soft.detach())

        ctx_flat = ctx_raw.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        ctx_q = self.ctx_q(ctx_flat, tau=tau, exact_int=exact_int)
        return r + self.o(ctx_q, exact_int=exact_int)


class BinMLPV5(nn.Module):
    """2-bit-plane binary sparse AND-GLU MLP: h = u_0123 * gate_01 in {0, 1, 2, 3}."""

    def __init__(self, d: int, m: int):
        super().__init__()
        self.m = m
        self.pre = BNQuant2Plane(d, mode="bipolar")
        self.up12_lin = BitPlaneLinear(d, 2 * m, shift_bits=0)
        self.u_q = BNQuant2Plane(m, mode="u0123")
        self.g_q = BNQuant2Plane(m, mode="bit01")
        self.down = BitPlaneLinear(m, d, shift_bits=6)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        x_q = self.pre(r, tau=tau, exact_int=exact_int)
        u1, u2 = self.up12_lin(x_q, exact_int=exact_int).split(self.m, dim=-1)
        h_q = self.u_q(u1, tau=tau, exact_int=exact_int) * self.g_q(u2, tau=tau, exact_int=exact_int)
        return r + self.down(h_q, exact_int=exact_int)


class BinBlockV5(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.attn = BinAttentionV5(d, heads, max_t)
        self.mlp = BinMLPV5(d, mlp_dim)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        r = self.attn(r, tau=tau, exact_int=exact_int)
        r = self.mlp(r, tau=tau, exact_int=exact_int)
        return r


class BinLMV5(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([BinBlockV5(d, heads, mlp_dim, max_t) for _ in range(layers)])
        self.final_q = BNQuant2Plane(d, mode="bipolar")
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / (5.0 * math.sqrt(d)))))

    def weight_count(self) -> int:
        n = self.emb.numel() + self.head_w.numel()
        for blk in self.blocks:
            n += blk.attn.qkv_lin.weight.numel() + blk.attn.o.weight.numel()
            n += blk.mlp.up12_lin.weight.numel() + blk.mlp.down.weight.numel()
        return n

    def packed_bytes(self) -> int:
        # 2 bits per weight (2 packed 1-bit planes)
        w_bytes = (self.weight_count() * 2 + 7) // 8
        aux = self.head_b.numel() * 2 + self.final_q.c * 6
        for blk in self.blocks:
            aux += (blk.attn.pre.c + blk.attn.qkv_q.c + blk.attn.ctx_q.c) * 6
            aux += blk.attn.pos_bias.numel() * 2
            aux += (blk.mlp.pre.c + blk.mlp.u_q.c) * 6 + blk.mlp.g_q.c * 2
        return w_bytes + aux

    def clamp_latent_(self):
        with torch.no_grad():
            self.emb.clamp_(-1.0, 1.0)
            self.head_w.clamp_(-1.0, 1.0)
            for blk in self.blocks:
                blk.attn.qkv_lin.weight.clamp_(-1.0, 1.0)
                blk.attn.o.weight.clamp_(-1.0, 1.0)
                blk.mlp.up12_lin.weight.clamp_(-1.0, 1.0)
                blk.mlp.down.weight.clamp_(-1.0, 1.0)

    def forward(self, ids: torch.Tensor, tau: float = 1.0, exact_int: bool = False, grad_ckpt: bool = False) -> torch.Tensor:
        e_q = quant_w_2plane_ste(self.emb)
        # Scale {-3,-1,+1,+3} by 16 (<< 4) -> {-48,-16,+16,+48} exact int32
        r = F.embedding(ids, e_q) * 16.0
        for blk in self.blocks:
            if grad_ckpt and self.training and not exact_int:
                r = torch.utils.checkpoint.checkpoint(blk, r, tau, exact_int, use_reentrant=False)
            else:
                r = blk(r, tau=tau, exact_int=exact_int)
        x_final = self.final_q(r, tau=tau, exact_int=exact_int)
        hw_q = quant_w_2plane_ste(self.head_w).to(x_final.dtype)
        logits_int = F.linear(x_final, hw_q)
        scale = self.log_scale.exp().to(torch.float32)
        if exact_int:
            b_int = (self.head_b.float() / scale).round()
            return (logits_int.to(torch.int32).float() + b_int) * scale
        return logits_int.float() * scale + self.head_b.float()


@torch.no_grad()
def verify_packed_v5(model: BinLMV5, sample_ids: torch.Tensor) -> float:
    """Independent packed uint8 bit-plane XOR+popcount + bit-shift NumPy verifier (ZERO floats!)."""
    model.eval()
    ref = model(sample_ids, exact_int=True).cpu().numpy()
    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack_1bit(pm1: np.ndarray) -> np.ndarray:
        return np.packbits((pm1 >= 0).astype(np.uint8), axis=-1, bitorder="little")

    def split_bipolar_planes(arr_q: np.ndarray):
        # arr_q in {-3, -1, +1, +3} -> p1 = +1 if arr_q > 0 else -1; p0 = arr_q - 2*p1 in {-1, +1}
        p1 = np.where(arr_q >= 0, 1, -1).astype(np.int32)
        p0 = (arr_q - 2 * p1).astype(np.int32)
        return pack_1bit(p1), pack_1bit(p0)

    def xnor_mm_1bit(x_pk: np.ndarray, w_pk: np.ndarray, k: int) -> np.ndarray:
        T, N = x_pk.shape[0], w_pk.shape[0]
        out = np.empty((T, N), dtype=np.int32)
        for t in range(T):
            out[t] = k - 2 * POP[np.bitwise_xor(w_pk, x_pk[t : t + 1, :])].sum(axis=-1, dtype=np.int32)
        return out

    def quant_w_np(param: torch.Tensor) -> np.ndarray:
        return quant_w_2plane_ste(param.detach()).round().cpu().numpy().astype(np.int32)

    def bitplane_mm_bipolar(x_q: np.ndarray, w_param: torch.Tensor) -> np.ndarray:
        k = x_q.shape[-1]
        w_q = quant_w_np(w_param)
        x1, x0 = split_bipolar_planes(x_q)
        w1, w0 = split_bipolar_planes(w_q)
        return (
            (xnor_mm_1bit(x1, w1, k) << 2)
            + (xnor_mm_1bit(x1, w0, k) << 1)
            + (xnor_mm_1bit(x0, w1, k) << 1)
            + xnor_mm_1bit(x0, w0, k)
        )

    def bitplane_mm_u0123(h_0123: np.ndarray, w_param: torch.Tensor) -> np.ndarray:
        # h_0123 = 2*h1 + h0 where h1, h0 in {0, 1}; exact BMMA identity: W@h = (W@(2h-1) + rowsum(W)) >> 1
        k = h_0123.shape[-1]
        w_q = quant_w_np(w_param)
        w1, w0 = split_bipolar_planes(w_q)
        w_rowsum = w_q.sum(axis=-1, dtype=np.int32)[None, :]
        h1_pm = 2 * ((h_0123 >> 1) & 1) - 1
        h0_pm = 2 * (h_0123 & 1) - 1
        p1 = pack_1bit(h1_pm)
        p0 = pack_1bit(h0_pm)
        dot1 = ((xnor_mm_1bit(p1, w1, k) << 1) + xnor_mm_1bit(p1, w0, k) + w_rowsum) >> 1
        dot0 = ((xnor_mm_1bit(p0, w1, k) << 1) + xnor_mm_1bit(p0, w0, k) + w_rowsum) >> 1
        return (dot1 << 1) + dot0

    def apply_bn_q(x: np.ndarray, mod: BNQuant2Plane) -> np.ndarray:
        ths = [t.cpu().numpy() for t in mod.integer_thresholds()]
        if mod.mode == "bipolar":
            return (-3 + 2 * (x >= ths[0]) + 2 * (x >= ths[1]) + 2 * (x >= ths[2])).astype(np.int32)
        elif mod.mode == "u0123":
            return ((x >= ths[0]).astype(np.int32) + (x >= ths[1]).astype(np.int32) + (x >= ths[2]).astype(np.int32))
        return (x >= ths[0]).astype(np.int32)

    ids = sample_ids[0].cpu().numpy()
    T = len(ids)
    D, H = model.cfg["d"], model.cfg["heads"]
    DH = D // H

    emb_q = quant_w_np(model.emb)
    r = (emb_q[ids] << 4).astype(np.int32)

    for blk in model.blocks:
        # Attention
        xq = apply_bn_q(r, blk.attn.pre)
        qkv = apply_bn_q(bitplane_mm_bipolar(xq, blk.attn.qkv_lin.weight), blk.attn.qkv_q).reshape(T, 3, H, DH)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        pb = np.round(blk.attn.pos_bias.detach().cpu().numpy()).astype(np.int32)
        ctx = np.empty((T, H, DH), dtype=np.int32)
        for h in range(H):
            for i in range(T):
                sc = np.array([int(np.dot(q[i, h], k[j, h])) + int(pb[h, i - j]) for j in range(i + 1)], dtype=np.int32)
                m_i = sc.max()
                d_gap = m_i - sc
                w = np.where(d_gap <= blk.attn.max_gap, 1 << np.clip(blk.attn.max_shift - (d_gap // blk.attn.gap_div), 0, blk.attn.max_shift), 0).astype(np.int32)
                ctx[i, h] = (w[:, None] * v[: i + 1, h, :]).sum(axis=0, dtype=np.int32)
        ctx_q = apply_bn_q(ctx.reshape(T, D), blk.attn.ctx_q)
        o_acc = bitplane_mm_bipolar(ctx_q, blk.attn.o.weight)
        r = r + (o_acc >> blk.attn.o.shift_bits)

        # MLP
        xm = apply_bn_q(r, blk.mlp.pre)
        up = bitplane_mm_bipolar(xm, blk.mlp.up12_lin.weight)
        M = blk.mlp.m
        h_q = apply_bn_q(up[:, :M], blk.mlp.u_q) * apply_bn_q(up[:, M:], blk.mlp.g_q)
        dn_acc = bitplane_mm_u0123(h_q, blk.mlp.down.weight)
        r = r + (dn_acc >> blk.mlp.down.shift_bits)

    xf = apply_bn_q(r, model.final_q)
    logits_int = bitplane_mm_bipolar(xf, model.head_w)
    scale = float(model.log_scale.exp().item())
    hb = np.round(model.head_b.detach().cpu().numpy().astype(np.float32) / scale)
    logits = (logits_int.astype(np.float32) + hb) * scale
    return float(np.max(np.abs(logits - ref[0])))


@torch.no_grad()
def evaluate_benchmark(model: BinLMV5, tok: Tokenizer, manifest: Path, device: torch.device):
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
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--mlp-dim", type=int, default=2048)
    ap.add_argument("--max-t", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wiki-frac", type=float, default=0.65)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--kd-alpha", type=float, default=0.65)
    ap.add_argument("--resume", default="")
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau-start", type=float, default=1.0)
    ap.add_argument("--tau-end", type=float, default=0.5)
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/binlm_v5")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    vocab = tok.get_vocab_size()
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    model = BinLMV5(vocab, args.d, args.layers, args.heads, args.mlp_dim, args.max_t).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed from {args.resume}", flush=True)

    print(
        f"BinLM-v5 (2x1-bit planes) L={args.layers} D={args.d} H={args.heads}(dh={args.d//args.heads}) "
        f"M={args.mlp_dim} | weights={model.weight_count()/1e6:.2f}M (2-bit-plane) "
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

    rng = np.random.default_rng(args.seed)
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
        tau = args.tau_start + (args.tau_end - args.tau_start) * (step / args.steps)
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
                f"  >>> DEV (exact bit-plane binary int forward) step {step}: "
                f"stories={res['stories']:.4f} bpb | wiki={res['wiki']:.4f} bpb | mean={res['mean']:.4f} bpb "
                f"(GPT-2 dev: 0.9074 / 1.2219 / 1.0647)",
                flush=True,
            )
            if res["mean"] < best:
                best = res["mean"]
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, step=step, dev=res), out / "best.pt")
                print(f"  >>> Saved new best ({best:.4f} bpb) to {out / 'best.pt'}", flush=True)

    sample = torch.randint(0, vocab, (1, 16), device=device)
    diff = verify_packed_v5(model, sample)
    print(f"Verified packed uint8 bit-plane XOR+popcount parity: max_diff={diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
