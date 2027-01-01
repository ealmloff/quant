"""Matched-token (600 steps / 3.07M tok) scaling sweep on T4:
B0 (4KB Hash-Only Engram) vs B3 (Same-Page 2KB Hash + 2KB c_{t-1} Monarch on h_t)
across 512, 2048, 4096, 8192 pages (2.10 MB -> 8.39 MB -> 16.78 MB -> 33.55 MB).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from ablate_monarch_bigrams import MonarchBigramLM, MonarchPageOperator
from binlm_v8_arch import build_canonical_vocab_map, wsd_lr_scale
from binlm_v8_engram import evaluate_benchmark

DATA_DIR = Path("/home/ubuntu/prose-data")
BENCH_TEST = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json")


def make_model(canon_map: torch.Tensor, mode: str, n_pages: int) -> MonarchBigramLM:
    m = MonarchBigramLM(canon_map, mode=mode)
    if mode == "B0_hash":
        m.base.engram_bank.n_pages = n_pages
        m.base.engram_bank.slots_per_page = 256
        m.base.engram_bank.tab = nn.Parameter(torch.empty(n_pages * 256, 64).normal_(0.0, 0.02))
    elif mode == "B2_monarch_h":
        m.monarch_op = MonarchPageOperator(canon_map, n_pages=n_pages, m_dim=256, groups=8)
    elif mode == "B3_hybrid":
        m.base.engram_bank.n_pages = n_pages
        m.base.engram_bank.slots_per_page = 128
        m.base.engram_bank.tab = nn.Parameter(torch.empty(n_pages * 128, 64).normal_(0.0, 0.02))
        m.monarch_op = MonarchPageOperator(canon_map, n_pages=n_pages, m_dim=128, groups=4)
    return m


def run_point(mode: str, n_pages: int, tok: Tokenizer, canon_map: torch.Tensor, stories: np.ndarray, wiki: np.ndarray, steps: int = 600):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    model = make_model(canon_map, mode, n_pages).to(device)

    core_p, emb_p, mem_p = [], [], []
    for pn, p in model.named_parameters():
        if "engram_bank." in pn or "monarch_op." in pn:
            mem_p.append(p)
        elif pn == "base.emb":
            emb_p.append(p)
        else:
            core_p.append(p)

    opt = torch.optim.AdamW([
        {"params": core_p, "lr": 1.8e-3, "weight_decay": 0.01},
        {"params": emb_p,  "lr": 1.8e-3, "weight_decay": 0.0},
        {"params": mem_p,  "lr": 9.0e-3, "weight_decay": 0.0},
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
    res = evaluate_benchmark(model, tok, BENCH_TEST, device)
    row = {"mode": mode, "n_pages": n_pages, "off_vram_mb": model.off_vram_mb(), "tps_k": round(tps, 1), "test": res}
    print(f"[{mode:10s} P={n_pages:4d} ({row['off_vram_mb']:5.2f}MB)] {tps:5.1f}k tok/s | Stories={res['stories']:.4f} Wiki={res['wiki']:.4f} MEAN={res['mean']:.4f}", flush=True)
    return row


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    stories = np.memmap(DATA_DIR / "bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    # Seed with already-verified P=2048 (8.39 MB) points from identical seed/setup
    out = [
        {"mode": "B0_hash",   "n_pages": 2048, "off_vram_mb": 8.39, "tps_k": 24.2, "test": {"stories": 0.9938, "wiki": 1.7589, "mean": 1.3763}},
        {"mode": "B3_hybrid", "n_pages": 2048, "off_vram_mb": 8.39, "tps_k": 18.2, "test": {"stories": 0.9876, "wiki": 1.7513, "mean": 1.3695}},
    ]
    for n_pages in (512, 4096, 8192):
        for mode in ("B0_hash", "B3_hybrid"):
            out.append(run_point(mode, n_pages, tok, canon_map, stories, wiki, steps=600))
            Path("/tmp/monarch_bigram_scaling.json").write_text(json.dumps(out, indent=2))
    print("\nALL DONE -> /tmp/monarch_bigram_scaling.json")
