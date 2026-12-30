"""Round 3 network hill-climb: Hybrid 2-gram + 3-gram probes INSIDE ONE SINGLE c_{t-1} 0-RTT page!"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import quant_w_2plane_ste
from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark, quant_w1_ste
from bench_engram_net import BinLMV8Net


class UnifiedSinglePageEngramBank(nn.Module):
    """ONE single page per token keyed ONLY by c_{t-1} (94.8% hit in 1MB cache, 100% 0-RTT prefetchable!),
    with BOTH 2-gram hash(c_t) AND 3-gram hash(c_{t-2}, c_t) probes inside that SAME page!
    """

    P2 = (1000003, 1000033, 1000037, 1000039)
    P3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(
        self,
        canon_map: torch.Tensor,
        table_bits: int = 1,
        n_pages: int = 6662,          # exact canonical vocab size (1 page per canonical token!)
        slots_per_page: int = 256,
        head_dim: int = 64,
        k2: int = 2,                  # 2-gram probes inside page[c_{t-1}]
        k3: int = 2,                  # 3-gram probes inside page[c_{t-1}]
        use_1g_skip: bool = False,    # optional 0-cost current-token offset
    ):
        super().__init__()
        self.table_bits = table_bits
        self.n_pages = n_pages
        self.slots_per_page = slots_per_page
        self.head_dim = head_dim
        self.k2 = k2
        self.k3 = k3
        self.e_dim = (k2 + k3) * head_dim
        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots_per_page, head_dim).normal_(0.0, 0.02))

    def _quant(self, gathered: torch.Tensor) -> torch.Tensor:
        if self.table_bits == 2:
            sw = self.tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            return quant_w_2plane_ste(gathered) * sw
        q, sw = quant_w1_ste(gathered)
        return q * sw

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_map[ids]
        c_m1 = F.pad(c[:, :-1], (1, 0), value=0)
        c_m2 = F.pad(c[:, :-2], (2, 0), value=0)

        # ONE single page ID = c_{t-1} (or hashed if n_pages < vocab)
        page = c_m1 if self.n_pages >= int(self.canon_map.max().item()) + 1 else ((c_m1 * 1000081) % self.n_pages)
        base = page * self.slots_per_page
        m = self.slots_per_page - 1

        outs = []
        # 2-gram probes: (c_{t-1}, c_t) -> inside page[c_{t-1}]
        for k in range(self.k2):
            pk = self.P2[k]
            off = ((c * pk) ^ (c >> (k + 1))) & m
            outs.append(self._quant(self.tab[base + off]))
        # 3-gram probes: (c_{t-2}, c_{t-1}, c_t) -> ALSO inside the EXACT SAME page[c_{t-1}]!
        for k in range(self.k3):
            pk = self.P3[k]
            off = ((c_m2 * pk) ^ (c * (pk * 13 + 7))) & m
            outs.append(self._quant(self.tab[base + off]))
        return torch.cat(outs, dim=-1)

    def packed_bytes(self) -> int:
        return (self.tab.numel() * self.table_bits) // 8

    def net_stats(self) -> str:
        kb = (self.slots_per_page * self.head_dim * self.table_bits) / 8 / 1024
        return f"1×{kb:.1f}KB 0-RTT ({self.k2}×2g+{self.k3}×3g)"


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, n_canon = build_canonical_vocab_map(tok)

    STEPS, BATCH, SEQ = 600, 32, 160
    variants = [
        # 1. Exact 1-page-per-token W1 (2.0 KB/page, 13.6 MB total, 2×2g + 2×3g in same page!)
        ("Unified 1-Page W1 (2KB, 2×2g+2×3g)", (1, 4), dict(table_bits=1, n_pages=n_canon, slots_per_page=256, head_dim=64, k2=2, k3=2)),
        # 2. Exact 1-page-per-token W1 K=8 (2.0 KB/page, 512 slots × 32d, 4×2g + 4×3g in same page!)
        ("Unified 1-Page W1 K=8 (2KB, 4+4)", (1, 4), dict(table_bits=1, n_pages=n_canon, slots_per_page=512, head_dim=32, k2=4, k3=4)),
        # 3. Exact 1-page-per-token W2 K=8 (4.0 KB/page, 512 slots × 32d, 4×2g + 4×3g in same page!)
        ("Unified 1-Page W2 K=8 (4KB, 4+4)", (1, 4), dict(table_bits=2, n_pages=n_canon, slots_per_page=512, head_dim=32, k2=4, k3=4)),
        # 4. Exact 1-page-per-token W1 K=8 + 4-layer inject (1,2,4,6) — STILL 1×2KB fetch!
        ("Unified 1-Page W1 K=8 + 4L (1,2,4,6)", (1, 2, 4, 6), dict(table_bits=1, n_pages=n_canon, slots_per_page=512, head_dim=32, k2=4, k3=4)),
    ]

    results = []
    for name, inject_layers, bkw in variants:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        bank = UnifiedSinglePageEngramBank(canon_map, **bkw)
        model = BinLMV8Net(8192, 640, 8, 10, 1920, 256, 4, bank, inject_layers).to(device)

        eg_p, core_p = [], []
        for pn, p in model.named_parameters():
            (eg_p if "bank." in pn else core_p).append(p)
        opt = torch.optim.AdamW([
            {"params": core_p, "lr": 1.8e-3, "weight_decay": 0.01},
            {"params": eg_p, "lr": 9.0e-3, "weight_decay": 0.0},
        ], betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda")

        t0 = time.time()
        for step in range(1, STEPS + 1):
            model.train()
            sc = min(step / 50.0, 1.0) if step <= 50 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / max(STEPS - 50, 1))))
            opt.param_groups[0]["lr"] = 1.8e-3 * sc
            opt.param_groups[1]["lr"] = 9.0e-3 * sc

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
        rec = dict(
            name=name,
            core_mb=round(model.core_packed_bytes() / 1e6, 2),
            bank_mb=round(bank.packed_bytes() / 1e6, 2),
            net=bank.net_stats(),
            tok_s=round((STEPS * BATCH * SEQ) / dt / 1e3, 1),
            test=test,
        )
        results.append(rec)
        print(f"{name:38s} | core={rec['core_mb']:.2f}MB bank={rec['bank_mb']:.2f}MB | {rec['net']:28s} | {rec['tok_s']:.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    Path("/tmp/engram_net_r3.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
