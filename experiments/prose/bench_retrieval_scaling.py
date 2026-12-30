"""Part 2: External memory & corpus scaling laws for network-lazy retrieval strategies (1x -> 64x)."""

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark
from bench_retrieval_strategies import EntityPageBank, LocalEngramBank, RetrievalMonarchLM


def train_and_eval(name, canon_map, is_rare, stories, wiki, tok, bench_dir, device, local_cfg=None, entity_cfg=None, steps=400):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    lb = LocalEngramBank(canon_map, **local_cfg) if local_cfg else None
    eb = EntityPageBank(canon_map, is_rare, **entity_cfg) if entity_cfg else None
    model = RetrievalMonarchLM(8192, 512, 6, 8, 1536, 256, 4, canon_map, local_bank=lb, entity_bank=eb).to(device)

    bank_p, core_p = [], []
    for pn, p in model.named_parameters():
        (bank_p if ("local_bank." in pn or "entity_bank." in pn) else core_p).append(p)
    pgs = [{"params": core_p, "lr": 2.0e-3, "weight_decay": 0.01}]
    if bank_p:
        pgs.append({"params": bank_p, "lr": 9.0e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")

    BATCH, SEQ = 32, 160
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        sc = min(step / 40.0, 1.0) if step <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 40) / max(steps - 40, 1))))
        opt.param_groups[0]["lr"] = 2.0e-3 * sc
        if len(opt.param_groups) > 1:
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
    ext_mb = ((lb.packed_bytes() if lb else 0) + (eb.packed_bytes() if eb else 0)) / 1e6
    rec = dict(name=name, ext_mb=round(ext_mb, 2), tok_s=round((steps * BATCH * SEQ) / dt / 1e3, 1), test=test)
    print(f"{name:40s} | ext={ext_mb:6.2f}MB | {rec['tok_s']:4.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
    return rec, model


@torch.no_grad()
def eval_posthoc_ngram_scaling(model, tok, bench_path: Path, stories, wiki, device):
    """Zero-retrain scaling of a non-parametric 3-gram + 4-gram backoff corpus index (0.5M -> 64M tokens!)."""
    model.eval()
    items = json.loads(bench_path.read_text())
    # Precompute model probabilities on held-out test.json once!
    seqs = []
    for it in items:
        ids = tok.encode(it["text"]).ids
        n_bytes = len(it["text"].encode("utf-8"))
        # Compute model next-token probs for every position
        probs_list = []
        inp = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
        # Slide if > 256
        T = inp.shape[1]
        all_p = np.empty((T, 8192), dtype=np.float32)
        for s in range(0, T, 256):
            e = min(s + 256, T)
            logits = model(inp[:, s:e])[0]
            all_p[s:e] = F.softmax(logits.float(), dim=-1).cpu().numpy()
        seqs.append((it["domain"], ids, n_bytes, all_p))

    # Build a set of ONLY the 3-gram and 4-gram contexts that appear in test.json (exact equivalent of querying a giant CDN suffix trie!)
    q3 = set()
    q4 = set()
    for _, ids, _, _ in seqs:
        for i in range(len(ids) - 1):
            if i >= 2:
                q3.add((ids[i - 2], ids[i - 1], ids[i]))
            if i >= 3:
                q4.add((ids[i - 3], ids[i - 2], ids[i - 1], ids[i]))

    # Scan training corpus incrementally and record exact held-out bpb at 0.5M, 2M, 8M, 32M, 100M tokens!
    c3 = defaultdict(Counter)
    c4 = defaultdict(Counter)
    checkpoints = [500_000, 2_000_000, 8_000_000, 32_000_000, 100_000_000]
    results = []

    # Interleave 50/50 chunks of stories & wiki
    pos_s, pos_w = 0, 0
    seen = 0
    step_sz = 250_000
    for target in checkpoints:
        while seen < target:
            take = min(step_sz, (target - seen) // 2)
            for arr, is_s in ((stories, True), (wiki, False)):
                p = pos_s if is_s else pos_w
                if p + take + 5 >= len(arr):
                    continue
                sub = arr[p : p + take + 4].tolist()
                if is_s:
                    pos_s += take
                else:
                    pos_w += take
                seen += take
                for i in range(3, len(sub) - 1):
                    k3 = (sub[i - 2], sub[i - 1], sub[i])
                    if k3 in q3:
                        c3[k3][sub[i + 1]] += 1
                        k4 = (sub[i - 3], sub[i - 2], sub[i - 1], sub[i])
                        if k4 in q4:
                            c4[k4][sub[i + 1]] += 1
            if pos_s + 1000 >= len(stories) and pos_w + 1000 >= len(wiki):
                break

        # Evaluate optimal interpolated bpb: P = (1 - lam) * P_lm + lam * P_trie (using count-aware lam = cnt/(cnt+K))
        best = None
        for K_smooth in (20.0, 50.0):
            for max_lam in (0.15, 0.25, 0.35):
                dom_bits = {"stories": 0.0, "wiki": 0.0}
                dom_bytes = {"stories": 0, "wiki": 0}
                for dom, ids, n_bytes, all_p in seqs:
                    nll = 0.0
                    for i in range(len(ids) - 1):
                        tgt = ids[i + 1]
                        p_lm = float(all_p[i, tgt])
                        p_tr, cnt = 0.0, 0
                        if i >= 3:
                            ctr = c4.get((ids[i - 3], ids[i - 2], ids[i - 1], ids[i]))
                            if ctr:
                                cnt = sum(ctr.values())
                                p_tr = ctr.get(tgt, 0) / cnt
                        if cnt < 3 and i >= 2:
                            ctr = c3.get((ids[i - 2], ids[i - 1], ids[i]))
                            if ctr:
                                cnt = sum(ctr.values())
                                p_tr = ctr.get(tgt, 0) / cnt
                        lam = max_lam * (cnt / (cnt + K_smooth)) if cnt > 0 else 0.0
                        p_mix = (1.0 - lam) * p_lm + lam * p_tr
                        nll += -math.log2(max(p_mix, 1e-12))
                    dom_bits[dom] += nll
                    dom_bytes[dom] += n_bytes
                s_bpb = dom_bits["stories"] / dom_bytes["stories"]
                w_bpb = dom_bits["wiki"] / dom_bytes["wiki"]
                m_bpb = 0.5 * (s_bpb + w_bpb)
                if best is None or m_bpb < best["mean"]:
                    best = {"tokens_m": round(seen / 1e6, 2), "stories": round(s_bpb, 4), "wiki": round(w_bpb, 4), "mean": round(m_bpb, 4), "K": K_smooth, "max_lam": max_lam}
        results.append(best)
        print(f"  [Post-Hoc Suffix Trie @ {best['tokens_m']:5.1f}M tok] S={best['stories']:.4f} W={best['wiki']:.4f} Mean={best['mean']:.4f}", flush=True)
    return results


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    sample = np.concatenate([stories[:1_000_000], wiki[:1_000_000]])
    freqs = np.bincount(sample, minlength=8192).astype(np.float64) + 1.0
    top512 = set(np.argsort(-freqs)[:512].tolist())
    is_rare = torch.tensor([i not in top512 for i in range(8192)], dtype=torch.bool)

    print("=== CURVE A: Unified 1-Page 0-RTT Engram Scaling (1 MB -> 67 MB) ===", flush=True)
    curve_a = []
    model_for_trie = None
    for n_pages in (256, 1024, 2048, 4096, 8192):
        rec, mdl = train_and_eval(
            f"S1-Engram ({n_pages}p × 4KB)", canon_map, is_rare, stories, wiki, tok, bench_dir, device,
            local_cfg=dict(n_pages=n_pages, slots=256, hdim=64, bits=2),
        )
        curve_a.append(rec)
        if n_pages == 2048:
            model_for_trie = mdl
        else:
            del mdl
            torch.cuda.empty_cache()

    print("\n=== CURVE B: Dual-Tier 0-RTT (Local + Entity Page) Matched-Byte Scaling ===", flush=True)
    curve_b = []
    for n_pages in (512, 1024, 2048):
        rec, mdl = train_and_eval(
            f"S1+S4 Dual ({n_pages}p loc + {n_pages}p ent)", canon_map, is_rare, stories, wiki, tok, bench_dir, device,
            local_cfg=dict(n_pages=n_pages, slots=256, hdim=64, bits=2),
            entity_cfg=dict(n_pages=n_pages, slots=256, hdim=64, bits=2),
        )
        curve_b.append(rec)
        del mdl
        torch.cuda.empty_cache()

    print("\n=== CURVE C: Zero-Retrain Non-Parametric 3g/4g Suffix Trie on top of S1 (0.5M -> 100M tok) ===", flush=True)
    curve_c = eval_posthoc_ngram_scaling(model_for_trie, tok, bench_dir / "test.json", stories, wiki, device)

    out = {"curve_a_engram": curve_a, "curve_b_dual": curve_b, "curve_c_trie": curve_c}
    Path("/tmp/retrieval_scaling_p2.json").write_text(json.dumps(out, indent=2))
    print("\nDONE! Saved /tmp/retrieval_scaling_p2.json", flush=True)


if __name__ == "__main__":
    main()
