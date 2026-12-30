"""Matched-byte (8.39 MB, 1x 4KB 0-RTT page/tok) T4 A/B:
Testing Monarch matrices on bigrams vs flat 1-Page Hash Engram!

Variants (all exact 2048 x 4KB = 8.39 MB off-VRAM 2-bit pages, keyed ONLY by c_{t-1}):
  B0: Current 0-RTT Unified 1-Page Hash Engram (4x2g + 4x3g slots in 4KB page)
  B1: Monarch-Bigram Operator on emb(c_t): e_t = B2(c_{t-1}) @ P @ B1(c_{t-1}) @ proj(emb(c_t))
      (2-factor 2-bit Monarch matrix per c_{t-1} page -> generalizes to UNSEEN bigrams!)
  B2: c_{t-1}-Keyed 0-RTT Monarch Adapter on hidden state h_t:
      dh_t = W_out(B2(c_{t-1}) @ P @ B1(c_{t-1}) @ W_in(h_t)) (deterministic 4KB Monarch-MoE!)
  B3: Same-Page Hybrid (2KB Hash Engram + 2KB Monarch Adapter on h_t = exact 1x 4KB 0-RTT fetch!)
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

from binlm_v6 import RMSNorm, W2A4Linear, quant_a_4plane_rms, quant_w_2plane_ste
from binlm_v8_arch import BinLMV8Rung1, FastRMSNorm, build_canonical_vocab_map, quant_w_2plane_ste_given_scale, wsd_lr_scale
from binlm_v8_engram import evaluate_benchmark

DATA_DIR = Path("/home/ubuntu/prose-data")


class MonarchPageOperator(nn.Module):
    """Per-c_{t-1} 2-bit Monarch matrix B2(p) @ P @ B1(p) packed into a 2KB or 4KB page!
    For dim=256, G=4 (block_size=64):
      B1: [4, 64, 64] = 16,384 weights -> Wait: 2 factors x 16,384 = 32,768 weights = 8 KB.
    For dim=192, G=6 (block_size=32) or dim=128, G=4 (block_size=32):
      B1: [4, 32, 32] = 4,096 weights, B2: [4, 32, 32] = 4,096 weights -> 8,192 2-bit weights = EXACT 2,048 bytes (2 KB)!
    For dim=256, G=8 (block_size=32):
      B1: [8, 32, 32] = 8,192 weights, B2: [8, 32, 32] = 8,192 weights -> 16,384 2-bit weights = EXACT 4,096 bytes (4 KB)!
    """

    def __init__(self, canon_map: torch.Tensor, n_pages: int = 2048, m_dim: int = 256, groups: int = 8):
        super().__init__()
        self.n_pages = n_pages
        self.m_dim = m_dim
        self.g = groups
        self.blk = m_dim // groups  # 32
        assert self.blk * groups == m_dim
        self.register_buffer("canon_map", canon_map.long(), persistent=True)
        # B1: [n_pages, g, blk, blk], B2: [n_pages, g, blk, blk] -> exact 2*g*blk*blk*2/8 bytes/page!
        self.b1 = nn.Parameter(torch.empty(n_pages, groups, self.blk, self.blk).normal_(0.0, 0.04))
        self.b2 = nn.Parameter(torch.empty(n_pages, groups, self.blk, self.blk).normal_(0.0, 0.04))

    def page_bytes(self) -> int:
        return (self.b1[0].numel() + self.b2[0].numel()) * 2 // 8

    def packed_bytes(self) -> int:
        return (self.b1.numel() + self.b2.numel()) * 2 // 8

    def apply_page(self, ids: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Apply c_{t-1}-keyed 2-bit Monarch transform B2(p) @ P @ B1(p) to u: [B, T, m_dim]."""
        B, T, M = u.shape
        c = F.embedding(ids, self.canon_map.unsqueeze(-1)).squeeze(-1)
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        page = (c1 * 1000081) & (self.n_pages - 1)  # [B, T]

        # Quantize u (4-bit planes) and gathered B1, B2 (2-bit planes) -> strictly binary W2A4!
        uq1, step1 = quant_a_4plane_rms(u)  # [B, T, M]
        s1 = self.b1.detach().abs().mean().clamp(min=1e-4)
        w1 = quant_w_2plane_ste_given_scale(self.b1[page], s1).to(u.dtype)  # [B, T, g, blk, blk]
        # Factor 1: [B, T, g, blk] @ [B, T, g, blk, blk] -> [B, T, g, blk]
        x1 = (uq1 * 0.0625).view(B, T, self.g, self.blk)
        y1 = torch.einsum("btgi,btgoi->btgo", x1, w1) * (16.0 * step1.unsqueeze(-1) * (s1 / 1.5).to(u.dtype))

        # Monarch permutation P: transpose (g, blk) -> reshape to (g, blk) mixing across ALL groups!
        y1_p = y1.transpose(-2, -1).contiguous().view(B, T, M)

        # Factor 2:
        uq2, step2 = quant_a_4plane_rms(y1_p)
        s2 = self.b2.detach().abs().mean().clamp(min=1e-4)
        w2 = quant_w_2plane_ste_given_scale(self.b2[page], s2).to(u.dtype)
        x2 = (uq2 * 0.0625).view(B, T, self.g, self.blk)
        y2 = torch.einsum("btgi,btgoi->btgo", x2, w2) * (16.0 * step2.unsqueeze(-1) * (s2 / 1.5).to(u.dtype))
        return y2.reshape(B, T, M)


class MonarchBigramLM(nn.Module):
    """Wraps our A8 BinLMV8Rung1 backbone with pluggable 4KB 0-RTT bigram memory variants."""

    def __init__(self, canon_map: torch.Tensor, mode: str, vocab: int = 8192, d: int = 640, layers: int = 8,
                 heads: int = 10, kv_heads: int = 5, mlp_dim: int = 1920, max_t: int = 256):
        super().__init__()
        self.mode = mode
        # B0 uses 2048 x 4KB hash pages (8.39 MB); B3 uses 2048 x 2KB hash pages (4.19 MB) + 2KB Monarch (4.19 MB)
        eg_pages = 2048 if mode in ("B0_hash", "B3_hybrid") else 0
        self.base = BinLMV8Rung1(
            canon_map=canon_map, vocab=vocab, d=d, layers=layers, heads=heads, kv_heads=kv_heads,
            mlp_dim=mlp_dim, max_t=max_t, groups=4, engram_pages=eg_pages, engram_layers=(1, 4),
            eot_id=0, use_doc_mask=False, sparse_engram=False,
        )
        if mode == "B3_hybrid":
            # Shrink hash page from 4KB (256 slots) to 2KB (128 slots) so 2KB hash + 2KB Monarch = exact 4KB!
            self.base.engram_bank.slots_per_page = 128
            self.base.engram_bank.tab = nn.Parameter(torch.empty(2048 * 128, 64).normal_(0.0, 0.02))

        self.cfg = self.base.cfg
        self.monarch_op = None
        if mode == "B1_monarch_emb":
            # 4KB Monarch page (m_dim=256, G=8 -> 16384 2b weights = 4096 B) operating on emb(c_t)
            self.monarch_op = MonarchPageOperator(canon_map, n_pages=2048, m_dim=256, groups=8)
            self.in_proj = W2A4Linear(d, 256)
            self.out_gates = nn.ModuleDict({str(li): W2A4Linear(256, d) for li in (1, 4)})
            self.q_norms = nn.ModuleDict({str(li): FastRMSNorm(d) for li in (1, 4)})
            self.k_norms = nn.ModuleDict({str(li): FastRMSNorm(d) for li in (1, 4)})
            self.k_projs = nn.ModuleDict({str(li): W2A4Linear(256, d) for li in (1, 4)})
        elif mode in ("B2_monarch_h", "B3_hybrid"):
            # B2: 4KB Monarch page (m_dim=256, G=8) acting on h_t; B3: 2KB Monarch page (m_dim=128, G=4) acting on h_t!
            m_dim, grps = (256, 8) if mode == "B2_monarch_h" else (128, 4)
            self.monarch_op = MonarchPageOperator(canon_map, n_pages=2048, m_dim=m_dim, groups=grps)
            self.h_in = nn.ModuleDict({str(li): W2A4Linear(d, m_dim) for li in (1, 4)})
            self.h_out = nn.ModuleDict({str(li): W2A4Linear(m_dim, d) for li in (1, 4)})
            self.h_norm = nn.ModuleDict({str(li): FastRMSNorm(d) for li in (1, 4)})
            self.h_gate = nn.ParameterDict({str(li): nn.Parameter(torch.tensor(0.25)) for li in (1, 4)})

    def off_vram_mb(self) -> float:
        b = self.base.engram_bank.packed_bytes() if self.base.engram_bank is not None else 0
        if self.monarch_op is not None:
            b += self.monarch_op.packed_bytes()
        return round(b / 1e6, 2)

    def forward(self, ids: torch.Tensor, **kwargs) -> torch.Tensor:
        T = ids.shape[1]
        s_e = self.base.emb.detach().abs().mean().clamp(min=1e-4)
        x = quant_w_2plane_ste_given_scale(F.embedding(ids, self.base.emb), s_e) * (s_e / 1.5)
        e_loc = self.base.engram_bank.lookup(ids) if self.base.engram_bank is not None else None
        e_mon = self.monarch_op.apply_page(ids, self.in_proj(x)) if self.mode == "B1_monarch_emb" else None
        cos = self.base.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.base.rope_sin[:, :, :T, :].to(x.dtype)
        for li, blk in enumerate(self.base.blocks):
            k = str(li)
            if k in self.base.engram_gates:
                x = self.base.engram_gates[k](x, e_loc)
            if self.mode == "B1_monarch_emb" and k in self.out_gates:
                alpha = torch.sigmoid((self.q_norms[k](x) * self.k_norms[k](self.k_projs[k](e_mon))).sum(-1, keepdim=True) / math.sqrt(x.shape[-1]))
                x = x + alpha * self.out_gates[k](e_mon)
            if self.mode in ("B2_monarch_h", "B3_hybrid") and k in self.h_in:
                u = self.h_in[k](self.h_norm[k](x))
                y = self.monarch_op.apply_page(ids, u)
                x = x + self.h_gate[k].to(x.dtype) * self.h_out[k](F.silu(y))
            x = blk(x, cos, sin, None)
        return self.base.head(self.base.norm_f(x)) + self.base.head_b.to(x.dtype)


def run_variant(mode: str, tok: Tokenizer, canon_map: torch.Tensor, stories: np.ndarray, wiki: np.ndarray, steps: int = 600):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    model = MonarchBigramLM(canon_map, mode=mode).to(device)

    core_p, emb_p, mem_p = [], [], []
    for pn, p in model.named_parameters():
        if "engram_bank." in pn or "monarch_op." in pn:
            mem_p.append(p)
        elif pn == "base.emb":
            emb_p.append(p)
        else:
            core_p.append(p)

    opt = torch.optim.AdamW([
        {"params": core_p, "lr": 1.5e-3, "weight_decay": 0.01},
        {"params": emb_p,  "lr": 1.5e-3, "weight_decay": 0.0},
        {"params": mem_p,  "lr": 6.0e-3, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), fused=True)

    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(42)
    B, T = 32, 160
    half = B // 2
    offs = np.arange(T + 1)[None, :]
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.20, min_scale=0.05)
        opt.param_groups[0]["lr"] = 1.8e-3 * sc
        opt.param_groups[1]["lr"] = 1.8e-3 * sc
        opt.param_groups[2]["lr"] = 9.0e-3 * sc

        s1 = rng.integers(0, len(stories) - T - 1, size=half)
        s2 = rng.integers(0, len(wiki) - T - 1, size=half)
        arr = np.concatenate([stories[s1[:, None] + offs], wiki[s2[:, None] + offs]], axis=0)
        bt = torch.from_numpy(arr.astype(np.int64)).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(bt[:, :-1]).reshape(-1, 8192).float(), bt[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    dt = time.time() - t0
    tps = (steps * B * T) / dt / 1e3
    res = evaluate_benchmark(model, tok, Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json"), device)
    print(f"[{mode:16s}] off_vram={model.off_vram_mb():.2f}MB | {tps:5.1f}k tok/s | Stories={res['stories']:.4f} Wiki={res['wiki']:.4f} MEAN={res['mean']:.4f}", flush=True)
    return {"mode": mode, "off_vram_mb": model.off_vram_mb(), "tps_k": round(tps, 1), "test": res}


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    stories = np.memmap(DATA_DIR / "bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")
    out = []
    for mode in ("B0_hash", "B1_monarch_emb", "B2_monarch_h", "B3_hybrid"):
        out.append(run_variant(mode, tok, canon_map, stories, wiki, steps=600))
    Path("/tmp/monarch_bigram_ab.json").write_text(json.dumps(out, indent=2))
    print("\nDONE -> /tmp/monarch_bigram_ab.json")
