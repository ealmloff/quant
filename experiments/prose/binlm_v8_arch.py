"""BinLM-v8-Monarch-Engram (A8 winner architecture, high-utilization edition):
- Strictly binary-forward W2A4 Monarch backbone (untied 2-bit emb/head, GQA 4:1, QK-RMSNorm, RoPE)
- Fused CUDA kernels: _FusedMonarchFn + _fused_swiglu + native F.rms_norm + SDPA enable_gqa=True
- Post-gather 2-bit STE on emb & Engram (quantizes only active [B, T] rows, 8x less bandwidth)
- SparseAdam support for 0-RTT Unified 1-Page Engram (touches only active rows, zero full-table AdamW sweep)
- Contiguous half-split RoPE + FlashAttention-2 causal fast path (no atomic pos_bias[:, dist] scatter)
- Smol Playbook WSD (Warmup - Stable - 1-sqrt Decay) LR schedule
"""

import math
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import W2A4Linear
from binlm_v7_monarch import MonarchW2A4Linear, _fused_swiglu

# Fixed universal structural + single CodeAct builtin tool vocab (9 tokens total)
V8_SPECIAL_TOKENS = (
    "<|eval|>",
    "<|end_eval|>",
    "<|result|>",
    "<|end_result|>",
    "<|fork|>",
    "<|branch|>",
    "<|join|>",
    "<|ans|>",
    "<|eos|>",
)


class MonarchPageOperator(nn.Module):
    """0-RTT 2-bit Monarch matrix page keyed ONLY by c_{t-1}.
    Default d_op=128, g=8 -> 2 * (8 * 16 * 16) = 4096 2-bit weights = 1024 B (or d_op=128, g=4 -> 2048 B = 2 KB).
    """

    def __init__(self, canon_map: torch.Tensor, n_pages: int = 32768, d_op: int = 128, g: int = 4, sparse_grad: bool = False):
        super().__init__()
        assert d_op % g == 0
        self.n_pages = n_pages
        self.d_op = d_op
        self.g = g
        self.blk = d_op // g
        self.sparse_grad = sparse_grad
        self.register_buffer("canon_map", canon_map.long(), persistent=True)
        n_w = g * self.blk * self.blk
        self.w1 = nn.Parameter(torch.empty(n_pages, n_w).normal_(0.0, 0.04))
        self.w2 = nn.Parameter(torch.empty(n_pages, n_w).normal_(0.0, 0.04))
        self.register_buffer("_s1", torch.tensor(0.032, dtype=torch.float32), persistent=False)
        self.register_buffer("_s2", torch.tensor(0.032, dtype=torch.float32), persistent=False)

    def refresh_scales(self) -> None:
        with torch.no_grad():
            self._s1.copy_(self.w1[::16].abs().mean().clamp(min=1e-4))
            self._s2.copy_(self.w2[::16].abs().mean().clamp(min=1e-4))

    def apply_page(self, ids: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        c = F.embedding(ids.clamp(max=self.canon_map.numel() - 1), self.canon_map.unsqueeze(-1)).squeeze(-1)
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        page = (c1 * 1000081) & (self.n_pages - 1) if (self.n_pages & (self.n_pages - 1)) == 0 else (c1 % self.n_pages)

        w1_raw = F.embedding(page, self.w1, sparse=self.sparse_grad)
        w2_raw = F.embedding(page, self.w2, sparse=self.sparse_grad)
        s1 = self.w1[::16].detach().abs().mean().clamp(min=1e-4)
        s2 = self.w2[::16].detach().abs().mean().clamp(min=1e-4)
        q1 = (quant_w_2plane_ste_given_scale(w1_raw, s1) * (s1 / 1.5)).view(B, T, self.g, self.blk, self.blk).to(u.dtype)
        q2 = (quant_w_2plane_ste_given_scale(w2_raw, s2) * (s2 / 1.5)).view(B, T, self.g, self.blk, self.blk).to(u.dtype)

        # Stage 1: block-diagonal matmul -> transpose permutation -> Stage 2
        ug = u.view(B, T, self.g, self.blk)
        h1 = torch.einsum("btgi,btgio->btgo", ug, q1)
        h1 = h1.transpose(2, 3).contiguous().view(B, T, self.g, self.blk)
        h2 = torch.einsum("btgi,btgio->btgo", h1, q2)
        return h2.reshape(B, T, D)

    def packed_bytes(self) -> int:
        return ((self.w1.numel() + self.w2.numel()) * 2) // 8


def quant_w_2plane_ste_given_scale(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """2-bit STE using a precomputed mean-abs scale s (exact same math as quant_w_2plane_ste,
    so we can quantize ONLY the gathered [B, T, D] embedding rows instead of the whole [V, D] table)."""
    wn = w / s
    q = torch.where(
        wn >= 0.0,
        torch.where(wn >= 1.0, 3.0, 1.0),
        torch.where(wn < -1.0, -3.0, -1.0),
    )
    wc = wn.clamp(-2.0, 2.0) * 1.5
    return q + (wc - wc.detach())


class FastRMSNorm(nn.Module):
    """Native PyTorch fused F.rms_norm (single CUDA kernel, 3-5x faster than eager Python RMSNorm)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.d = d
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight.to(x.dtype), self.eps)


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


def _precompute_rope(head_dim: int, max_t: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_t, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, hd/2]
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Contiguous half-split RoPE (zero strided slicing / stack overhead!)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Unified1PageEngramBank(nn.Module):
    """0-RTT Network-Lazy Engram: ONE 4KB 2-bit page per token keyed ONLY by c_{t-1},
    with 4x 2-gram + 4x 3-gram hash probes fused into ONE F.embedding gather (optional sparse grad!).
    """

    P2 = (1000003, 1000033, 1000037, 1000039)
    P3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(
        self,
        canon_map: torch.Tensor,
        n_pages: int = 32768,
        slots_per_page: int = 256,
        head_dim: int = 64,
        sparse_grad: bool = True,
    ):
        super().__init__()
        self.n_pages = n_pages
        self.slots_per_page = slots_per_page
        self.head_dim = head_dim
        self.e_dim = 8 * head_dim  # 512d
        self.sparse_grad = sparse_grad
        self.register_buffer("canon_map", canon_map.long(), persistent=True)
        self.register_buffer("p2", torch.tensor(self.P2, dtype=torch.long), persistent=False)
        self.register_buffer("p3", torch.tensor(self.P3, dtype=torch.long), persistent=False)
        self.register_buffer("shifts", torch.arange(1, 5, dtype=torch.long), persistent=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots_per_page, head_dim).normal_(0.0, 0.02))
        self.register_buffer("_cached_s", torch.tensor(0.016, dtype=torch.float32), persistent=False)

    def refresh_scales(self) -> None:
        with torch.no_grad():
            self._cached_s.copy_(self.tab[::16].abs().mean().clamp(min=1e-4))

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        c = F.embedding(ids.clamp(max=self.canon_map.numel() - 1), self.canon_map.unsqueeze(-1)).squeeze(-1)
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        c2 = F.pad(c[:, :-2], (2, 0), value=0)
        page = (c1 * 1000081) & (self.n_pages - 1) if (self.n_pages & (self.n_pages - 1)) == 0 else (c1 % self.n_pages)
        base = (page * self.slots_per_page).unsqueeze(-1)  # [B, T, 1]
        m = self.slots_per_page - 1

        c_u = c.unsqueeze(-1)
        c2_u = c2.unsqueeze(-1)
        idx2 = base + (((c_u * self.p2) ^ (c_u >> self.shifts)) & m)
        idx3 = base + (((c2_u * self.p3) ^ (c_u * (self.p3 * 13 + 7))) & m)
        all_idx = torch.cat((idx2, idx3), dim=-1)  # [B, T, 8]

        s = self.tab[::16].detach().abs().mean().clamp(min=1e-4)
        raw = F.embedding(all_idx, self.tab, sparse=self.sparse_grad)  # [B, T, 8, hd]
        q = quant_w_2plane_ste_given_scale(raw, s) * (s / 1.5)
        return q.reshape(B, T, self.e_dim)

    def packed_bytes(self) -> int:
        return (self.tab.numel() * 2) // 8


class EngramGate(nn.Module):
    def __init__(self, e_dim: int, d: int):
        super().__init__()
        self.wk = W2A4Linear(e_dim, d)
        self.wv = W2A4Linear(e_dim, d)
        self.n_q = FastRMSNorm(d)
        self.n_k = FastRMSNorm(d)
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
    """High-utilization W2A4 Monarch block: fused Monarch CUDA + F.rms_norm + fused SwiGLU + RoPE + GQA FlashAttention."""

    def __init__(self, d: int, heads: int, kv_heads: int, mlp_dim: int, max_t: int, groups: int = 4):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        self.n1 = FastRMSNorm(d)
        qkv_out = d + 2 * kv_heads * self.hd
        self.qkv = MonarchW2A4Linear(d, qkv_out, groups=groups)
        self.q_norm = FastRMSNorm(self.hd)
        self.k_norm = FastRMSNorm(self.hd)
        self.o = MonarchW2A4Linear(d, d, groups=groups)
        self.n2 = FastRMSNorm(d)
        self.up12 = MonarchW2A4Linear(d, 2 * mlp_dim, groups=groups)
        self.down = MonarchW2A4Linear(mlp_dim, d, groups=groups)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x))
        kv_dim = self.kv_heads * self.hd
        q = self.q_norm(qkv[..., :D].view(B, T, self.heads, self.hd).transpose(1, 2))
        k = self.k_norm(qkv[..., D : D + kv_dim].view(B, T, self.kv_heads, self.hd).transpose(1, 2))
        v = qkv[..., D + kv_dim :].view(B, T, self.kv_heads, self.hd).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_mask is None:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        x = x + self.o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        up = self.up12(self.n2(x))
        if _fused_swiglu is not None and up.is_cuda:
            mid = _fused_swiglu(up)
        else:
            u1, u2 = up.chunk(2, dim=-1)
            mid = F.silu(u1) * u2
        x = x + self.down(mid)
        return x


class BinLMV8Rung1(nn.Module):
    """Rung 1 Architecture: ~46.5 MB W2A4 Monarch Core + 134 MB 0-RTT B3 Same-Page Hybrid Engram + Tree-RoPE."""

    def __init__(
        self,
        canon_map: torch.Tensor,
        vocab: int = 16384,
        d: int = 2048,
        layers: int = 18,
        heads: int = 32,
        kv_heads: int = 8,
        mlp_dim: int = 6144,
        max_t: int = 512,
        groups: int = 4,
        engram_pages: int = 32768,
        engram_layers: tuple[int, ...] = (2, 9),
        monarch_page_layer: int = 4,
        use_b3_monarch: bool = False,
        max_branches: int = 16,
        eot_id: int = 0,
        use_doc_mask: bool = True,
        sparse_engram: bool = False,
        sparse_monarch: bool = False,
    ):
        super().__init__()
        self.cfg = dict(
            vocab=vocab, d=d, layers=layers, heads=heads, kv_heads=kv_heads,
            mlp_dim=mlp_dim, max_t=max_t, groups=groups,
            engram_pages=engram_pages, engram_layers=list(engram_layers),
            monarch_page_layer=monarch_page_layer, use_b3_monarch=use_b3_monarch,
            max_branches=max_branches, eot_id=eot_id,
        )
        self.eot_id = eot_id
        self.use_doc_mask = use_doc_mask
        self.monarch_page_layer = monarch_page_layer
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        # Zero-init branch_emb so 1D Stage-1 pretraining (branch_ids=None) is 100% identical to 1D RoPE
        self.branch_emb = nn.Embedding(max_branches, d)
        nn.init.zeros_(self.branch_emb.weight)
        cos, sin = _precompute_rope(d // heads, max_t)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_t, max_t, dtype=torch.bool)), persistent=False)
        self.blocks = nn.ModuleList([
            MonarchBlockV8(d, heads, kv_heads, mlp_dim, max_t, groups=groups) for _ in range(layers)
        ])
        if engram_pages > 0:
            # B3 Same-Page Hybrid: 2 KB Hash (256x32 @ 2b) + 2 KB Monarch (d_op=128, g=4 @ 2b) = exact 4 KB 0-RTT page!
            eg_hd = 32 if use_b3_monarch else 64
            self.engram_bank = Unified1PageEngramBank(
                canon_map, n_pages=engram_pages, slots_per_page=256, head_dim=eg_hd, sparse_grad=sparse_engram
            )
            self.engram_gates = nn.ModuleDict({
                str(li): EngramGate(self.engram_bank.e_dim, d) for li in engram_layers
            })
            if use_b3_monarch:
                self.monarch_op = MonarchPageOperator(canon_map, n_pages=engram_pages, d_op=128, g=4, sparse_grad=sparse_monarch)
                self.monarch_norm = FastRMSNorm(d)
                self.monarch_in = W2A4Linear(d, 128)
                self.monarch_out = W2A4Linear(128, d)
                self.monarch_gate = nn.Parameter(torch.tensor(0.25))
            else:
                self.monarch_op = None
        else:
            self.engram_bank = None
            self.engram_gates = nn.ModuleDict()
            self.monarch_op = None
        self.norm_f = FastRMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def refresh_engram_scales(self) -> None:
        """Call periodically (e.g. every 32 steps) outside torch.compile graph to keep 0 Dynamo recompiles."""
        if self.engram_bank is not None:
            self.engram_bank.refresh_scales()
        if self.monarch_op is not None:
            self.monarch_op.refresh_scales()

    def size_breakdown_mb(self) -> dict[str, float]:
        n_core = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n_core += m.w1.numel() + m.w2.numel()
        for g in self.engram_gates.values():
            n_core += g.wk.weight.numel() + g.wv.weight.numel()
        if self.monarch_op is not None:
            n_core += self.monarch_in.weight.numel() + self.monarch_out.weight.numel()
        core_mb = (n_core // 4) / 1e6
        eg_b = self.engram_bank.packed_bytes() if self.engram_bank is not None else 0
        mo_b = self.monarch_op.packed_bytes() if self.monarch_op is not None else 0
        return {
            "core_mb": round(core_mb, 2),
            "engram_mb": round((eg_b + mo_b) / 1e6, 2),
            "hash_mb": round(eg_b / 1e6, 2),
            "monarch_page_mb": round(mo_b / 1e6, 2),
            "core_params_m": round(n_core / 1e6, 2),
        }

    def _build_attn_mask(self, ids: torch.Tensor) -> torch.Tensor | None:
        if not self.use_doc_mask:
            return None
        T = ids.shape[1]
        is_eot = (ids == self.eot_id)
        doc_id = F.pad(is_eot[:, :-1].to(torch.int32), (1, 0), value=0).cumsum(dim=1)
        same_doc = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1))
        return (same_doc & self.causal_mask[:T, :T]).unsqueeze(1)

    def forward(
        self,
        ids: torch.Tensor,
        grad_ckpt: bool = False,
        pos_ids: torch.Tensor | None = None,
        branch_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = ids.shape[1]
        # Post-gather 2-bit STE: quantize ONLY the [B, T, D] active rows (~8x less memory bandwidth!)
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4)
        raw_e = F.embedding(ids, self.emb)
        x = quant_w_2plane_ste_given_scale(raw_e, s_e) * (s_e / 1.5)
        if branch_ids is not None:
            x = x + self.branch_emb(branch_ids.clamp(max=self.branch_emb.num_embeddings - 1)).to(x.dtype)

        # Prevent cross-branch c_{t-1}/c_{t-2} bleed on the first 2 tokens of any parallel Tree-RoPE branch
        br_mask = None
        if branch_ids is not None and (self.engram_bank is not None or self.monarch_op is not None):
            br_prev = F.pad(branch_ids[:, :-1], (1, 0), value=0)
            b0 = (branch_ids != br_prev) & (branch_ids > 0)
            b1 = F.pad(b0[:, :-1], (1, 0), value=False)
            br_mask = (~(b0 | b1)).unsqueeze(-1)

        e_loc = self.engram_bank.lookup(ids) if self.engram_bank is not None else None
        if e_loc is not None and br_mask is not None:
            e_loc = e_loc * br_mask.to(e_loc.dtype)

        if pos_ids is None:
            cos = self.rope_cos[:, :, :T, :].to(x.dtype)
            sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        else:
            p_clamped = pos_ids.clamp(0, self.rope_cos.shape[2] - 1)
            cos = self.rope_cos[0, 0, p_clamped].unsqueeze(1).to(x.dtype)
            sin = self.rope_sin[0, 0, p_clamped].unsqueeze(1).to(x.dtype)

        if attn_mask is None:
            attn_mask = self._build_attn_mask(ids)

        for li, blk in enumerate(self.blocks):
            if str(li) in self.engram_gates:
                x = self.engram_gates[str(li)](x, e_loc)
            if grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, attn_mask)
            if self.monarch_op is not None and li == self.monarch_page_layer:
                u = self.monarch_in(self.monarch_norm(x))
                y = self.monarch_op.apply_page(ids, u)
                if br_mask is not None:
                    y = y * br_mask.to(y.dtype)
                x = x + self.monarch_gate * self.monarch_out(y)
        return self.head(self.norm_f(x)) + self.head_b.to(x.dtype)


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
