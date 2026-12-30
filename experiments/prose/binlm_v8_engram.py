"""BinLM-v8-Monarch-Engram: 2-bit Monarch core + DeepSeek-style 2-bit/1-bit hashed N-gram Engram conditional memory."""

import argparse
import json
import math
import mmap
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste
from binlm_v7_monarch import MonarchBlockV7, MonarchW2A4Linear


def build_canonical_vocab_map(tok: Tokenizer) -> tuple[torch.Tensor, int]:
    """DeepSeek Engram P: V -> V' canonicalization (NFKC + lowercase + whitespace strip)."""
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


def quant_w1_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1-bit binary weight quantization: W in {-1, +1} * mean(|W|)."""
    s = w.detach().abs().mean().clamp(min=1e-4)
    q = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
    wc = (w / s).clamp(-1.5, 1.5)
    return q + (wc - wc.detach()), s


class HashedEngramTable(nn.Module):
    """O(1) deterministic multi-head hashed 2-gram + 3-gram conditional memory with W2 or W1 packed tables."""

    PRIMES_2 = (1000003, 1000033, 1000037, 1000039)
    PRIMES_3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(
        self,
        d: int,
        canon_map: torch.Tensor,
        num_slots: int = 32768,
        head_dim: int = 64,
        k_heads: int = 4,
        table_bits: int = 2,
    ):
        super().__init__()
        assert table_bits in (1, 2)
        self.d = d
        self.num_slots = num_slots
        self.head_dim = head_dim
        self.k_heads = k_heads
        self.table_bits = table_bits
        self.e_dim = 2 * k_heads * head_dim  # 2-gram + 3-gram concatenated

        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        # Separate tables for 2-gram and 3-gram (K heads each)
        self.tab2 = nn.Parameter(torch.empty(k_heads, num_slots, head_dim).normal_(0.0, 0.02))
        self.tab3 = nn.Parameter(torch.empty(k_heads, num_slots, head_dim).normal_(0.0, 0.02))

        # Context-aware gating projections (W2A4 binary-forward!)
        self.wk = W2A4Linear(self.e_dim, d)
        self.wv = W2A4Linear(self.e_dim, d)
        self.n_q = RMSNorm(d)
        self.n_k = RMSNorm(d)
        # Causal depthwise conv (kernel_size=4)
        self.conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 0.25  # gentle identity-like init

    def compute_hashes(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic O(1) hash indices [K, B, T] from token IDs alone (prefetchable before layer 0)."""
        c = self.canon_map[ids]  # [B, T]
        c_m1 = F.pad(c[:, :-1], (1, 0), value=0)
        c_m2 = F.pad(c[:, :-2], (2, 0), value=0)
        h2 = []
        h3 = []
        mask = self.num_slots - 1
        for k in range(self.k_heads):
            p2 = self.PRIMES_2[k]
            p3 = self.PRIMES_3[k]
            # Multiplicative XOR hash (fast in both CUDA, Rust/WASM, and CPU)
            v2 = ((c_m1 * p2) ^ (c * (p2 * 31 + 17))) & mask
            v3 = ((c_m2 * p3) ^ (c_m1 * (p3 * 13 + 7)) ^ (c * (p3 * 53 + 29))) & mask
            h2.append(v2)
            h3.append(v3)
        return torch.stack(h2, dim=0), torch.stack(h3, dim=0)

    def _quant_gather(self, tab: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # tab: [K, S, hd], idx: [K, B, T] -> [B, T, K*hd]
        K, B, T = idx.shape
        flat_idx = idx.reshape(K, B * T)
        gathered = torch.stack([tab[k, flat_idx[k]] for k in range(K)], dim=0)  # [K, BT, hd]
        if self.table_bits == 2:
            sw = tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            q = quant_w_2plane_ste(gathered) * sw
        else:
            q, sw = quant_w1_ste(gathered)
            q = q * sw
        return q.permute(1, 0, 2).contiguous().view(B, T, K * self.head_dim)

    def forward(self, h: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor) -> torch.Tensor:
        e2 = self._quant_gather(self.tab2, h2)
        e3 = self._quant_gather(self.tab3, h3)
        e = torch.cat([e2, e3], dim=-1).to(h.dtype)

        # DeepSeek Engram context-aware sigmoid gate
        q = self.n_q(h)
        k = self.n_k(self.wk(e))
        alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d))
        v = alpha * self.wv(e)

        # Causal depthwise conv1d + SiLU
        vt = F.pad(v.transpose(1, 2), (3, 0))
        out = F.silu(self.conv(vt)).transpose(1, 2)
        return h + out

    def table_packed_bytes(self) -> int:
        n = self.tab2.numel() + self.tab3.numel()
        return (n * self.table_bits) // 8


class BinLMV8MonarchEngram(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        layers: int,
        heads: int,
        mlp_dim: int,
        max_t: int,
        groups: int = 4,
        canon_map: torch.Tensor | None = None,
        engram_layers: tuple[int, ...] = (1, 4),
        engram_slots: int = 32768,
        engram_head_dim: int = 64,
        engram_k: int = 4,
        engram_bits: int = 2,
    ):
        super().__init__()
        self.cfg = dict(
            vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t,
            groups=groups, engram_layers=list(engram_layers), engram_slots=engram_slots,
            engram_head_dim=engram_head_dim, engram_k=engram_k, engram_bits=engram_bits,
        )
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlockV7(d, heads, mlp_dim, max_t, groups=groups) for _ in range(layers)])
        self.engram_layers = set(engram_layers)
        if engram_layers and canon_map is not None:
            self.engrams = nn.ModuleDict({
                str(li): HashedEngramTable(d, canon_map, engram_slots, engram_head_dim, engram_k, engram_bits)
                for li in engram_layers
            })
        else:
            self.engrams = nn.ModuleDict()
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def core_packed_bytes(self) -> int:
        n = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n += m.w1.numel() + m.w2.numel()
        for eg in self.engrams.values():
            n += eg.wk.weight.numel() + eg.wv.weight.numel()
        return n // 4

    def engram_packed_bytes(self) -> int:
        return sum(eg.table_packed_bytes() for eg in self.engrams.values())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        x = F.embedding(ids, quant_w_2plane_ste(self.emb) * s_e)

        # Deterministic prefetch: hash once from token IDs before Layer 0
        h2 = h3 = None
        if self.engrams:
            first_eg = next(iter(self.engrams.values()))
            h2, h3 = first_eg.compute_hashes(ids)

        for li, blk in enumerate(self.blocks):
            if str(li) in self.engrams:
                x = self.engrams[str(li)](x, h2, h3)
            x = blk(x)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


@torch.no_grad()
def evaluate_benchmark(model, tok: Tokenizer, manifest: Path, device: torch.device):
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
            logits = model(x)
        n_t = len(t_ids)
        nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += len(row["target"].encode())
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=round(s, 4), wiki=round(w, 4), mean=round(0.5 * (s + w), 4))


def bench_disk_and_zipf(canon_map: torch.Tensor, tok: Tokenizer, stories, wiki, test_manifest: Path, num_slots: int = 32768):
    """Measure Zipf hot-cache hit rate (built from train stream, tested on held-out test.json) & mmap random-read latency."""
    eg = HashedEngramTable(640, canon_map, num_slots=num_slots, head_dim=64, k_heads=4, table_bits=2)
    # Count frequencies on 500k train tokens
    train_ids = torch.cat([
        torch.from_numpy(np.asarray(stories[:250000], dtype=np.int64)),
        torch.from_numpy(np.asarray(wiki[:250000], dtype=np.int64)),
    ]).unsqueeze(0)
    h2_tr, h3_tr = eg.compute_hashes(train_ids)
    counts2 = np.bincount(h2_tr[0, 0].numpy(), minlength=num_slots)
    counts3 = np.bincount(h3_tr[0, 0].numpy(), minlength=num_slots)
    order2 = np.argsort(-counts2)
    order3 = np.argsort(-counts3)

    # Evaluate hit rates on held-out test.json
    rows = json.loads(test_manifest.read_text())
    test_h2, test_h3 = [], []
    for r in rows:
        ids = torch.tensor([tok.encode(r["prompt"] + r["target"]).ids], dtype=torch.long)
        a, b = eg.compute_hashes(ids)
        test_h2.append(a[0, 0].numpy())
        test_h3.append(b[0, 0].numpy())
    test_h2 = np.concatenate(test_h2)
    test_h3 = np.concatenate(test_h3)

    zipf = {}
    for pct in (1, 5, 10):
        k = max(1, (num_slots * pct) // 100)
        hot2 = set(order2[:k].tolist())
        hot3 = set(order3[:k].tolist())
        hit2 = float(np.mean([x in hot2 for x in test_h2]))
        hit3 = float(np.mean([x in hot3 for x in test_h3]))
        zipf[f"top_{pct}pct"] = {"2gram_hit": round(hit2, 3), "3gram_hit": round(hit3, 3)}

    # Benchmark real disk mmap lookup latency (8 heads x 16B = 128B/tok on an 8MB file)
    f_path = Path("/tmp/test_engram_8mb.bin")
    f_path.write_bytes(np.random.randint(0, 255, size=8 * 1024 * 1024, dtype=np.uint8).tobytes())
    rng = np.random.default_rng(0)
    slots = rng.integers(0, num_slots, size=(10000, 8))
    with f_path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        t0 = time.perf_counter()
        acc = 0
        for row in slots:
            for h_i, s in enumerate(row):
                off = (h_i * num_slots + int(s)) * 16
                acc ^= mm[off]
        dt_us = (time.perf_counter() - t0) * 1e6 / len(slots)
        mm.close()
    f_path.unlink(missing_ok=True)
    return {"zipf_cache": zipf, "mmap_us_per_tok_8heads_128B": round(dt_us, 2)}


def run_ab():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=160)
    ap.add_argument("--slots", type=int, default=32768)
    args = ap.parse_args()

    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")

    canon_map, n_canon = build_canonical_vocab_map(tok)
    print(f"Canonical vocab projection: {tok.get_vocab_size()} -> {n_canon} ({100*(1 - n_canon/tok.get_vocab_size()):.1f}% reduction)", flush=True)

    disk_stats = bench_disk_and_zipf(canon_map, tok, stories, wiki, bench_dir / "test.json", num_slots=args.slots)
    print("Disk/Zipf stats:", json.dumps(disk_stats), flush=True)

    configs = [
        ("v7-Monarch (baseline)", (), 2),
        ("v8-Monarch + Engram-W2 (2-bit)", (1, 4), 2),
        ("v8-Monarch + Engram-W1 (1-bit)", (1, 4), 1),
    ]
    results = []
    for name, eg_layers, eg_bits in configs:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = BinLMV8MonarchEngram(
            vocab=8192, d=640, layers=8, heads=10, mlp_dim=1920, max_t=256, groups=4,
            canon_map=canon_map, engram_layers=eg_layers, engram_slots=args.slots,
            engram_head_dim=64, engram_k=4, engram_bits=eg_bits,
        ).to(device)

        # Higher LR for sparse Engram tables (exact DeepSeek Engram recipe: 5x LR on embedding tables, 0 WD)
        eg_params, core_params = [], []
        for pn, p in model.named_parameters():
            if ".tab2" in pn or ".tab3" in pn:
                eg_params.append(p)
            else:
                core_params.append(p)
        opt = torch.optim.AdamW([
            {"params": core_params, "lr": 1.8e-3, "weight_decay": 0.01},
            {"params": eg_params, "lr": 9.0e-3, "weight_decay": 0.0},
        ], betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda")

        t0 = time.time()
        for step in range(1, args.steps + 1):
            model.train()
            scale_lr = min(step / 50.0, 1.0) if step <= 50 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / max(args.steps - 50, 1))))
            opt.param_groups[0]["lr"] = 1.8e-3 * scale_lr
            opt.param_groups[1]["lr"] = 9.0e-3 * scale_lr

            n_w = args.batch // 2
            n_s = args.batch - n_w
            xs, ys = [], []
            for arr, n in ((stories, n_s), (wiki, n_w)):
                for s in rng.integers(0, len(arr) - args.seq - 1, size=n):
                    c = arr[s : s + args.seq + 1]
                    xs.append(c[:-1]); ys.append(c[1:])
            x = torch.tensor(np.asarray(xs), dtype=torch.long, device=device)
            y = torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, 8192).float(), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        dt = time.time() - t0
        tps = (args.steps * args.batch * args.seq) / dt
        test = evaluate_benchmark(model, tok, bench_dir / "test.json", device)
        rec = dict(
            name=name,
            core_mb=round(model.core_packed_bytes() / 1e6, 2),
            engram_mb=round(model.engram_packed_bytes() / 1e6, 2),
            tok_s=round(tps / 1e3, 1),
            sec=round(dt, 1),
            test=test,
        )
        results.append(rec)
        print(f"{name:32s} | core={rec['core_mb']:.2f}MB + engram={rec['engram_mb']:.2f}MB | {rec['tok_s']:.1f}k tok/s ({rec['sec']:.1f}s) | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    Path("/tmp/engram_ab.json").write_text(json.dumps({"disk_zipf": disk_stats, "runs": results}, indent=2))


if __name__ == "__main__":
    run_ab()
