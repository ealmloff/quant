"""Round 4 final showdown: Unified 1-Page W2 with e_dim=512 (4×2g+4×3g inside ONE 4KB 0-RTT page)."""

import json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark
from bench_engram_net import BinLMV8Net
from bench_engram_net_r3 import UnifiedSinglePageEngramBank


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
        ("Unified 1-Page W2 512d (8.39MB, 2048p)", (1, 4), dict(table_bits=2, n_pages=2048, slots_per_page=256, head_dim=64, k2=4, k3=4)),
        ("Unified 1-Page W2 512d (27.3MB, 6662p)", (1, 4), dict(table_bits=2, n_pages=n_canon, slots_per_page=256, head_dim=64, k2=4, k3=4)),
    ]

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
        print(f"{name:40s} | core={model.core_packed_bytes()/1e6:.2f}MB bank={bank.packed_bytes()/1e6:.2f}MB | {bank.net_stats():28s} | {(STEPS*BATCH*SEQ)/dt/1e3:.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
