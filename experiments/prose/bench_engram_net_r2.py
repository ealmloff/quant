"""Round 2 network hill-climb: In-Page Multi-Head (K=2/K=4 inside 1 prefetched 0-RTT page) + Zipf page cache sim."""

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark, quant_w1_ste
from binlm_v6 import quant_w_2plane_ste
from bench_engram_net import BinLMV8Net


class InPageMultiHeadEngramBank(nn.Module):
    """0-RTT Prefix-Paged Engram where K hash heads all probe INSIDE the SAME prefetched page (0 extra net bytes!)."""

    P_OFF = (1000003, 1000033, 1000037, 1000039)

    def __init__(
        self,
        canon_map: torch.Tensor,
        table_bits: int = 1,
        use_trigram: bool = True,
        n_pages_2: int = 2048,
        slots_per_page_2: int = 256,
        n_pages_3: int = 2048,
        slots_per_page_3: int = 128,
        head_dim: int = 64,
        k_in_page: int = 2,
    ):
        super().__init__()
        self.table_bits = table_bits
        self.use_trigram = use_trigram
        self.n_pages_2 = n_pages_2
        self.slots_per_page_2 = slots_per_page_2
        self.n_pages_3 = n_pages_3
        self.slots_per_page_3 = slots_per_page_3
        self.head_dim = head_dim
        self.k_in_page = k_in_page
        self.e_dim = k_in_page * head_dim * (2 if use_trigram else 1)
        self.register_buffer("canon_map", canon_map.long(), persistent=False)

        self.tab2 = nn.Parameter(torch.empty(n_pages_2 * slots_per_page_2, head_dim).normal_(0.0, 0.02))
        if use_trigram:
            self.tab3 = nn.Parameter(torch.empty(n_pages_3 * slots_per_page_3, head_dim).normal_(0.0, 0.02))
        else:
            self.tab3 = None

    def _quant(self, tab: torch.Tensor, gathered: torch.Tensor) -> torch.Tensor:
        if self.table_bits == 2:
            sw = tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            return quant_w_2plane_ste(gathered) * sw
        q, sw = quant_w1_ste(gathered)
        return q * sw

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_map[ids]
        c_m1 = F.pad(c[:, :-1], (1, 0), value=0)
        page2 = (c_m1 * 1000081) & (self.n_pages_2 - 1) if self.n_pages_2 < 8192 else (c_m1 & (self.n_pages_2 - 1))
        base2 = page2 * self.slots_per_page_2
        m2 = self.slots_per_page_2 - 1

        outs = []
        for k in range(self.k_in_page):
            pk = self.P_OFF[k]
            off2 = ((c * pk) ^ (c >> (k + 1))) & m2
            outs.append(self._quant(self.tab2, self.tab2[base2 + off2]))

        if self.use_trigram:
            c_m2 = F.pad(c[:, :-2], (2, 0), value=0)
            page3 = ((c_m2 * 1000033) ^ (c_m1 * 1000037)) & (self.n_pages_3 - 1)
            base3 = page3 * self.slots_per_page_3
            m3 = self.slots_per_page_3 - 1
            for k in range(self.k_in_page):
                pk = self.P_OFF[k]
                off3 = ((c * (pk + 17)) ^ (c >> (k + 2))) & m3
                outs.append(self._quant(self.tab3, self.tab3[base3 + off3]))

        return torch.cat(outs, dim=-1)

    def packed_bytes(self) -> int:
        n = self.tab2.numel() + (self.tab3.numel() if self.tab3 is not None else 0)
        return (n * self.table_bits) // 8

    def net_stats(self) -> str:
        p2_kb = (self.slots_per_page_2 * self.head_dim * self.table_bits) / 8 / 1024
        if not self.use_trigram:
            return f"1×{p2_kb:.1f}KB 0-RTT (K={self.k_in_page} in-page)"
        p3_kb = (self.slots_per_page_3 * self.head_dim * self.table_bits) / 8 / 1024
        return f"{p2_kb:.1f}+{p3_kb:.1f}KB 0-RTT (K={self.k_in_page})"


def sim_page_cache(tok: Tokenizer, canon_map: torch.Tensor, stories, wiki, bench_path: Path):
    """Measure exact held-out page cache hit rates for 0-RTT Prefix-Paged Engram."""
    cm = canon_map.numpy()
    # Build Zipf page frequencies on 2M training tokens
    tr = np.concatenate([cm[stories[:1_000_000]], cm[wiki[:1_000_000]]])
    c_m1 = tr[:-1]
    c_m2 = tr[:-2]
    p2_freq = Counter(c_m1.tolist())  # exact token-keyed 2-gram pages (6,662 max!)
    p2_h2048 = Counter(((c_m1 * 1000081) & 2047).tolist())
    p3_h2048 = Counter((((c_m2 * 1000033) ^ (c_m1[1:] * 1000037)) & 2047).tolist())

    # Evaluate on held-out test.json
    data = json.loads(bench_path.read_text())
    te_ids = []
    for item in data:
        txt = item if isinstance(item, str) else next(v for v in item.values() if isinstance(v, str) and len(v) > 20)
        te_ids.extend(tok.encode(txt).ids)
    te = cm[np.array(te_ids, dtype=np.int64)]
    te_p2 = te[:-1]
    te_p2_h = (te[:-1] * 1000081) & 2047
    te_p3_h = ((te[:-2] * 1000033) ^ (te[1:-1] * 1000037)) & 2047

    out = {}
    for kb, n_pages in [(512, 256), (1024, 512), (2048, 1024)]:
        top_exact = {k for k, _ in p2_freq.most_common(n_pages)}
        top_h2 = {k for k, _ in p2_h2048.most_common(n_pages)}
        top_h3 = {k for k, _ in p3_h2048.most_common(n_pages)}
        out[f"{kb}KB ({n_pages}×2KB pages)"] = {
            "exact_c_m1_hit": round(sum(1 for x in te_p2 if x in top_exact) / len(te_p2), 4),
            "hashed2048_2g_hit": round(sum(1 for x in te_p2_h if x in top_h2) / len(te_p2_h), 4),
            "hashed2048_3g_hit": round(sum(1 for x in te_p3_h if x in top_h3) / len(te_p3_h), 4),
        }
    return out


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    cache_sim = sim_page_cache(tok, canon_map, stories, wiki, bench_dir / "test.json")
    print("ZIPF PAGE CACHE SIM:", json.dumps(cache_sim, indent=2), flush=True)

    STEPS, BATCH, SEQ = 600, 32, 160
    variants = [
        # Matched ~8.4 MB bank, 2048 pages, W1 vs W2, K=2 vs K=4 in-page!
        ("0-RTT W1 In-Page K=2 (2g+3g, 2+1KB)", (1, 4), dict(table_bits=1, use_trigram=True, n_pages_2=2048, slots_per_page_2=256, n_pages_3=2048, slots_per_page_3=128, head_dim=64, k_in_page=2)),
        ("0-RTT W1 In-Page K=4 (2g+3g, 2+1KB)", (1, 4), dict(table_bits=1, use_trigram=True, n_pages_2=2048, slots_per_page_2=256, n_pages_3=2048, slots_per_page_3=128, head_dim=64, k_in_page=4)),
        ("0-RTT W2 In-Page K=4 (2g+3g, 2+1KB)", (1, 4), dict(table_bits=2, use_trigram=True, n_pages_2=2048, slots_per_page_2=128, n_pages_3=2048, slots_per_page_3=64, head_dim=64, k_in_page=4)),
        ("0-RTT 1-Page W1 K=4 (2g only, 2KB)", (1, 4), dict(table_bits=1, use_trigram=False, n_pages_2=8192, slots_per_page_2=256, head_dim=64, k_in_page=4)),
    ]

    results = []
    for name, inject_layers, bkw in variants:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        bank = InPageMultiHeadEngramBank(canon_map, **bkw)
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

    Path("/tmp/engram_net_r2.json").write_text(json.dumps({"cache_sim": cache_sim, "results": results}, indent=2))


if __name__ == "__main__":
    main()
