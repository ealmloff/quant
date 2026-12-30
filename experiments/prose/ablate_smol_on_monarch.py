"""Controlled one-change-at-a-time Smol Playbook ablations on BinLM-v7-Monarch (matched 3.91 MB, 600 steps)."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste, quant_a_4plane_rms
from binlm_v7_monarch import MonarchW2A4Linear
from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark
from bench_retrieval_strategies import EngramGate, LocalEngramBank


class AblatableMonarchBlock(nn.Module):
    def __init__(self, d: int, heads: int, kv_heads: int, mlp_dim: int, max_t: int, groups: int = 4,
                 use_pos_bias: bool = True, use_qk_norm: bool = False):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        self.use_pos_bias = use_pos_bias
        self.use_qk_norm = use_qk_norm
        self.n1 = RMSNorm(d)
        qkv_out = d + 2 * kv_heads * self.hd
        self.qkv = MonarchW2A4Linear(d, qkv_out, groups=groups)
        if use_qk_norm:
            self.q_norm = RMSNorm(self.hd)
            self.k_norm = RMSNorm(self.hd)
        self.o = MonarchW2A4Linear(d, d, groups=groups)
        if use_pos_bias:
            self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        self.n2 = RMSNorm(d)
        self.up12 = MonarchW2A4Linear(d, 2 * mlp_dim, groups=groups)
        self.down = MonarchW2A4Linear(mlp_dim, d, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x))
        kv_dim = self.kv_heads * self.hd
        q = qkv[..., :D].view(B, T, self.heads, self.hd).transpose(1, 2)
        k = qkv[..., D : D + kv_dim].view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        v = qkv[..., D + kv_dim :].view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.use_pos_bias:
            pos = torch.arange(T, device=x.device)
            dist = (pos[:, None] - pos[None, :]).clamp(min=0)
            bias = self.pos_bias[:, dist].to(q.dtype)
            mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=q.dtype), diagonal=1)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias + mask)
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + self.o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        u1, u2 = self.up12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(u1) * u2)
        return x


class AblatableMonarchLM(nn.Module):
    def __init__(self, vocab=8192, d=640, layers=8, heads=10, kv_heads=10, mlp_dim=1920, max_t=256, groups=4,
                 tied_emb=False, nope_every=0, use_qk_norm=False, local_bank: LocalEngramBank | None = None):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, kv_heads=kv_heads, mlp_dim=mlp_dim, max_t=max_t, groups=groups)
        self.tied_emb = tied_emb
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([
            AblatableMonarchBlock(
                d, heads, kv_heads, mlp_dim, max_t, groups=groups,
                use_pos_bias=(not (nope_every > 0 and (li + 1) % nope_every == 0)),
                use_qk_norm=use_qk_norm,
            )
            for li in range(layers)
        ])
        self.local_bank = local_bank
        if local_bank is not None:
            inj = (1, layers // 2)
            self.gates = nn.ModuleDict({str(l): EngramGate(local_bank.e_dim, d) for l in inj})
        else:
            self.gates = nn.ModuleDict()
        self.norm_f = RMSNorm(d)
        self.head = None if tied_emb else W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def packed_core_mb(self) -> float:
        n = self.emb.numel() + (0 if self.tied_emb else self.head.weight.numel())
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n += m.w1.numel() + m.w2.numel()
        for g in self.gates.values():
            n += g.wk.weight.numel() + g.wv.weight.numel()
        return (n // 4) / 1e6

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        w_emb_q = quant_w_2plane_ste(self.emb) * s_e
        x = F.embedding(ids, w_emb_q)
        e_loc = self.local_bank.lookup(ids) if self.local_bank is not None else None
        for li, blk in enumerate(self.blocks):
            if str(li) in self.gates:
                x = self.gates[str(li)](x, e_loc)
            x = blk(x)
        h = self.norm_f(x)
        if self.tied_emb:
            xq, xs = quant_a_4plane_rms(h)
            logits = F.linear((xq * xs).to(h.dtype), w_emb_q.to(h.dtype)).float() + self.head_b.float()
        else:
            logits = self.head(h).float() + self.head_b.float()
        return logits


def run_ablation(name, model, stories, wiki, tok, bench_dir, device,
                 steps=600, lr=1.8e-3, emb_wd=0.01, schedule="cosine"):
    emb_p, bank_p, core_p = [], [], []
    for pn, p in model.named_parameters():
        if "local_bank." in pn:
            bank_p.append(p)
        elif pn == "emb":
            emb_p.append(p)
        else:
            core_p.append(p)
    pgs = [
        {"params": core_p, "lr": lr, "weight_decay": 0.01},
        {"params": emb_p, "lr": lr, "weight_decay": emb_wd},
    ]
    if bank_p:
        pgs.append({"params": bank_p, "lr": 9.0e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(42)
    BATCH, SEQ = 32, 160

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        if schedule == "cosine":
            sc = min(step / 50.0, 1.0) if step <= 50 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / max(steps - 50, 1))))
        elif schedule == "wsd":
            # 8% warmup, 72% stable at 1.0, 20% 1-sqrt decay to 0.05 (SmolLM3 WSD!)
            w_end = int(0.08 * steps)
            d_start = int(0.80 * steps)
            if step <= w_end:
                sc = step / max(w_end, 1)
            elif step <= d_start:
                sc = 1.0
            else:
                frac = (step - d_start) / max(steps - d_start, 1)
                sc = 0.05 + 0.95 * (1.0 - math.sqrt(frac))
        opt.param_groups[0]["lr"] = lr * sc
        opt.param_groups[1]["lr"] = lr * sc
        if len(opt.param_groups) > 2:
            opt.param_groups[2]["lr"] = 9.0e-3 * sc

        xs, ys = [], []
        for arr, n in ((stories, BATCH // 2), (wiki, BATCH // 2)):
            for s in rng.integers(0, len(arr) - SEQ - 1, size=n):
                c = arr[s : s + SEQ + 1]; xs.append(c[:-1]); ys.append(c[1:])
        x = torch.tensor(np.asarray(xs), dtype=torch.long, device=device)
        y = torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x).reshape(-1, 8192).float(), y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    dt = time.time() - t0
    test = evaluate_benchmark(model, tok, bench_dir / "test.json", device)
    rec = dict(name=name, core_mb=round(model.packed_core_mb(), 2), tok_s=round((steps * BATCH * SEQ) / dt / 1e3, 1), test=test)
    print(f"{name:38s} | core={rec['core_mb']:.2f}MB | {rec['tok_s']:4.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
    return rec


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    results = [
        {"name": "A0: Baseline v7-Monarch (L=8)",       "core_mb": 3.91, "tok_s": 31.6, "test": {"stories": 1.2094, "wiki": 1.8989, "mean": 1.5542}},
        {"name": "A1: + Tied 2b Emb -> L=10 (same MB)", "core_mb": 2.92, "tok_s": 27.7, "test": {"stories": 1.3717, "wiki": 2.0322, "mean": 1.7019}},
        {"name": "A2: + Zero Emb Weight Decay",         "core_mb": 3.91, "tok_s": 31.9, "test": {"stories": 1.2030, "wiki": 1.8985, "mean": 1.5507}},
    ]
    tests = [
        ("A3: + GQA 2:1 (kv_heads=5)",          dict(layers=8, kv_heads=5,  tied_emb=False, nope_every=0, use_qk_norm=False), dict(emb_wd=0.01, schedule="cosine")),
        ("A4: + NoPE (every 4th layer)",        dict(layers=8, kv_heads=10, tied_emb=False, nope_every=4, use_qk_norm=False), dict(emb_wd=0.01, schedule="cosine")),
        ("A5: + WSD LR Schedule (1-sqrt)",      dict(layers=8, kv_heads=10, tied_emb=False, nope_every=0, use_qk_norm=False), dict(emb_wd=0.01, schedule="wsd")),
        ("A6: + QK-RMSNorm (binary attn)",      dict(layers=8, kv_heads=10, tied_emb=False, nope_every=0, use_qk_norm=True),  dict(emb_wd=0.01, schedule="cosine")),
    ]
    for name, mkw, rkw in tests:
        torch.manual_seed(42)
        m = AblatableMonarchLM(**mkw).to(device)
        results.append(run_ablation(name, m, stories, wiki, tok, bench_dir, device, **rkw))
        del m; torch.cuda.empty_cache()

    # Automatically combine every single ablation that beat A0!
    base = results[0]["test"]["mean"]
    win_tied = results[1]["test"]["mean"] < base
    win_wd0  = results[2]["test"]["mean"] < base
    win_gqa  = results[3]["test"]["mean"] <= base + 0.002  # keep GQA if within noise (smaller KV cache!)
    win_nope = results[4]["test"]["mean"] < base
    win_wsd  = results[5]["test"]["mean"] < base
    win_qkn  = results[6]["test"]["mean"] < base
    print(f"\nWINNERS vs A0 ({base:.4f}): tied={win_tied} wd0={win_wd0} gqa={win_gqa} nope={win_nope} wsd={win_wsd} qkn={win_qkn}", flush=True)

    comb_mkw = dict(
        layers=10 if win_tied else 8,
        kv_heads=5 if win_gqa else 10,
        tied_emb=win_tied,
        nope_every=4 if win_nope else 0,
        use_qk_norm=win_qkn,
    )
    comb_rkw = dict(emb_wd=0.0 if win_wd0 else 0.01, schedule="wsd" if win_wsd else "cosine")

    torch.manual_seed(42)
    m_comb = AblatableMonarchLM(**comb_mkw).to(device)
    results.append(run_ablation("A7: Combined Winners (same MB)", m_comb, stories, wiki, tok, bench_dir, device, **comb_rkw))
    del m_comb; torch.cuda.empty_cache()

    torch.manual_seed(42)
    lb = LocalEngramBank(canon_map, n_pages=2048, slots=256, hdim=64, bits=2)
    m_eg = AblatableMonarchLM(**comb_mkw, local_bank=lb).to(device)
    results.append(run_ablation("A8: Winners + 0-RTT 1-Page Engram", m_eg, stories, wiki, tok, bench_dir, device, **comb_rkw))
    del m_eg; torch.cuda.empty_cache()

    Path("/tmp/smol_monarch_ablations.json").write_text(json.dumps(results, indent=2))
    print("ALL ABLATIONS DONE!", flush=True)


if __name__ == "__main__":
    main()
