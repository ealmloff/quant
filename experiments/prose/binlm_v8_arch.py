"""BinLM-v8-Monarch-Engram (A8 winner architecture) for Rung 1 training:
- Strictly binary-forward W2A4 Monarch backbone (untied 2-bit emb/head, GQA 4:1, QK-RMSNorm)
- 0-RTT Unified 1-Page Engram (1x 4KB page keyed by c_{t-1}, 4x2g + 4x3g in-page probes)
- Intra-document causal masking across <|endoftext|> boundaries
- Smol Playbook WSD (Warmup - Stable - 1-sqrt Decay) LR schedule
"""

import math
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste
from binlm_v7_monarch import MonarchW2A4Linear


def build_canonical_vocab_map(tok: Tokenizer) -> tuple[torch.Tensor, int]:
    vocab_size = tok.get_vocab_size()
    canon_to_id: dict[str, int] = {}
    mapping = np.zeros(vocab_size, dtype=np.int64)
    for tid in range(vocab_size):
        raw = tok.decode([tid])
        norm = unicodedata.normalize("NFKC", raw).lower().strip()
        if not norm:
            norm = f"__tok_{tid}"
        if norm not in canon_to_id:
            canon_to_id[norm] = len(canon_to_id)
        mapping[tid] = canon_to_id[norm]
    return torch.from_numpy(mapping), len(canon_to_id)


class Unified1PageEngramBank(nn.Module):
    """0-RTT Network-Lazy Engram: ONE 4KB 2-bit page per token keyed ONLY by c_{t-1},
    with 4x 2-gram + 4x 3-gram hash probes inside that SAME page!
    """

    P2 = (1000003, 1000033, 1000037, 1000039)
    P3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(self, canon_map: torch.Tensor, n_pages: int = 32768, slots_per_page: int = 256, head_dim: int = 64):
        super().__init__()
        self.n_pages = n_pages
        self.slots_per_page = slots_per_page
        self.head_dim = head_dim
        self.e_dim = 8 * head_dim  # 512d
        self.register_buffer("canon_map", canon_map.long(), persistent=True)
        self.tab = nn.Parameter(torch.empty(n_pages * slots_per_page, head_dim).normal_(0.0, 0.02))

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_map[ids]
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        c2 = F.pad(c[:, :-2], (2, 0), value=0)
        page = (c1 * 1000081) & (self.n_pages - 1) if (self.n_pages & (self.n_pages - 1)) == 0 else (c1 % self.n_pages)
        base = page * self.slots_per_page
        m = self.slots_per_page - 1
        sw = self.tab.detach().abs().mean().clamp(min=1e-4) / 1.5
        outs = [quant_w_2plane_ste(self.tab[base + (((c * self.P2[k]) ^ (c >> (k + 1))) & m)]) * sw for k in range(4)]
        outs += [quant_w_2plane_ste(self.tab[base + (((c2 * self.P3[k]) ^ (c * (self.P3[k] * 13 + 7))) & m)]) * sw for k in range(4)]
        return torch.cat(outs, dim=-1)

    def packed_bytes(self) -> int:
        return (self.tab.numel() * 2) // 8


class EngramGate(nn.Module):
    def __init__(self, e_dim: int, d: int):
        super().__init__()
        self.wk = W2A4Linear(e_dim, d)
        self.wv = W2A4Linear(e_dim, d)
        self.n_q = RMSNorm(d)
        self.n_k = RMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 0.25

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        e = e.to(h.dtype)
        alpha = torch.sigmoid((self.n_q(h) * self.n_k(self.wk(e))).sum(dim=-1, keepdim=True) / math.sqrt(h.shape[-1]))
        v = alpha * self.wv(e)
        return h + F.silu(self.conv(F.pad(v.transpose(1, 2), (3, 0)))).transpose(1, 2)


class MonarchBlockV8(nn.Module):
    """W2A4 Monarch block with GQA 4:1, QK-RMSNorm, and intra-document causal masking."""

    def __init__(self, d: int, heads: int, kv_heads: int, mlp_dim: int, max_t: int, groups: int = 4):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        self.n1 = RMSNorm(d)
        qkv_out = d + 2 * kv_heads * self.hd
        self.qkv = MonarchW2A4Linear(d, qkv_out, groups=groups)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.o = MonarchW2A4Linear(d, d, groups=groups)
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        self.n2 = RMSNorm(d)
        self.up12 = MonarchW2A4Linear(d, 2 * mlp_dim, groups=groups)
        self.down = MonarchW2A4Linear(mlp_dim, d, groups=groups)

    def forward(self, x: torch.Tensor, doc_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x))
        kv_dim = self.kv_heads * self.hd
        q = self.q_norm(qkv[..., :D].view(B, T, self.heads, self.hd).transpose(1, 2))
        k = self.k_norm(qkv[..., D : D + kv_dim].view(B, T, self.kv_heads, self.hd).transpose(1, 2))
        v = qkv[..., D + kv_dim :].view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        pos = torch.arange(T, device=x.device)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        bias = self.pos_bias[:, dist].to(q.dtype).unsqueeze(0)  # [1, H, T, T]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=q.dtype), diagonal=1)
        attn_mask = bias + causal
        if doc_mask is not None:
            attn_mask = attn_mask + doc_mask.to(q.dtype)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        u1, u2 = self.up12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(u1) * u2)
        return x


class BinLMV8Rung1(nn.Module):
    """Rung 1 A8 Architecture: ~50 MB W2A4 Monarch Core + 128 MB 0-RTT 1-Page Engram."""

    def __init__(
        self,
        canon_map: torch.Tensor,
        vocab: int = 16384,
        d: int = 1536,
        layers: int = 18,
        heads: int = 24,
        kv_heads: int = 6,      # GQA 4:1 (4x smaller KV cache!)
        mlp_dim: int = 4608,
        max_t: int = 512,
        groups: int = 4,
        engram_pages: int = 32768,   # 32,768 x 4KB = 134.2 MB off-VRAM 2-bit table
        engram_layers: tuple[int, ...] = (2, 8),
        eot_id: int = 0,
    ):
        super().__init__()
        self.cfg = dict(
            vocab=vocab, d=d, layers=layers, heads=heads, kv_heads=kv_heads,
            mlp_dim=mlp_dim, max_t=max_t, groups=groups,
            engram_pages=engram_pages, engram_layers=list(engram_layers), eot_id=eot_id,
        )
        self.eot_id = eot_id
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([
            MonarchBlockV8(d, heads, kv_heads, mlp_dim, max_t, groups=groups) for _ in range(layers)
        ])
        self.engram_bank = Unified1PageEngramBank(canon_map, n_pages=engram_pages, slots_per_page=256, head_dim=64) if engram_pages > 0 else None
        self.engram_gates = nn.ModuleDict({
            str(li): EngramGate(self.engram_bank.e_dim, d) for li in engram_layers
        }) if self.engram_bank is not None else nn.ModuleDict()
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def size_breakdown_mb(self) -> dict[str, float]:
        n_core = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n_core += m.w1.numel() + m.w2.numel()
        for g in self.engram_gates.values():
            n_core += g.wk.weight.numel() + g.wv.weight.numel()
        core_mb = (n_core // 4) / 1e6
        eg_mb = (self.engram_bank.packed_bytes() / 1e6) if self.engram_bank is not None else 0.0
        return {"core_mb": round(core_mb, 2), "engram_mb": round(eg_mb, 2), "core_params_m": round(n_core / 1e6, 2)}

    def _build_doc_mask(self, ids: torch.Tensor) -> torch.Tensor | None:
        # Intra-document masking: tokens after <|endoftext|> belong to a new doc_id
        is_eot = (ids == self.eot_id)
        if not is_eot.any():
            return None
        doc_id = F.pad(is_eot[:, :-1].long(), (1, 0), value=0).cumsum(dim=1)  # [B, T]
        same_doc = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1))              # [B, T, T]
        return torch.where(same_doc, 0.0, float("-inf")).unsqueeze(1)        # [B, 1, T, T]

    def forward(self, ids: torch.Tensor, grad_ckpt: bool = False) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        x = F.embedding(ids, quant_w_2plane_ste(self.emb) * s_e)
        e_loc = self.engram_bank.lookup(ids) if self.engram_bank is not None else None
        doc_mask = self._build_doc_mask(ids)
        for li, blk in enumerate(self.blocks):
            if str(li) in self.engram_gates:
                x = self.engram_gates[str(li)](x, e_loc)
            if grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, doc_mask, use_reentrant=False)
            else:
                x = blk(x, doc_mask)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


def wsd_lr_scale(step: int, total_steps: int, warmup_frac: float = 0.05, decay_frac: float = 0.15, min_scale: float = 0.05) -> float:
    """Smol Playbook WSD (Warmup - Stable - 1-sqrt Decay) schedule (-0.055 bpb vs cosine on 2-bit QAT!)."""
    w_end = max(1, int(warmup_frac * total_steps))
    d_start = int((1.0 - decay_frac) * total_steps)
    if step <= w_end:
        return step / w_end
    if step <= d_start:
        return 1.0
    frac = min(1.0, (step - d_start) / max(1, total_steps - d_start))
    return min_scale + (1.0 - min_scale) * (1.0 - math.sqrt(frac))
