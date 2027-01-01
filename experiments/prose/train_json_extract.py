"""Train & Benchmark 21 MB W2A4 Monarch Structured JSON Extraction (+ JS <|eval|>) Model.

Warm-starts from `binlm_v7_21m.b7m`, trains on open-vocabulary structured JSON extraction
across 7 real-world domains (contacts, tickets, shipping, invoices with live JS <|eval|>,
calendar invites, bookings, and arbitrary-schema freeform prose) with aligned prose replay,
selects the best checkpoint on an independent validation split, evaluates on a strict
7-metric held-out test suite (`N=140`) + 100% unseen-schema stress test (`N=70`), and
exports `web/fusor-monarch/binlm_v7_json.b7m` (21.35 MB) for live WebGPU inference.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v8_arch import wsd_lr_scale
from eval_json_extract import encode_json_episode, evaluate_json_benchmark, make_json_episode
from export_b7m import export_model
from train_js_eval_demo import (
    BASE_B7M,
    BENCH_JSON,
    TOK_PATH,
    VOCAB,
    build_aligned_prose_pool,
    eval_prose,
    load_b7m_into_v7,
)
from train_js_eval_rl_bpb import make_quickjs_runner

OUT_JSON_B7M = Path("/home/ubuntu/repos/quant/web/fusor-monarch/binlm_v7_json.b7m")
OUT_BENCH_JSON = Path("/home/ubuntu/repos/quant/experiments/prose/json_extract_bench.json")


def _pad_batch(items: list[tuple[list[int], list[int]]], device):
    max_l = max(len(x) for x, _ in items)
    bs = len(items)
    x = torch.zeros((bs, max_l - 1), dtype=torch.long, device=device)
    y = torch.zeros((bs, max_l - 1), dtype=torch.long, device=device)
    m = torch.zeros((bs, max_l - 1), dtype=torch.float32, device=device)
    for i, (ids, msk) in enumerate(items):
        L = len(ids) - 1
        x[i, :L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
        y[i, :L] = torch.tensor(ids[1:], dtype=torch.long, device=device)
        m[i, :L] = torch.tensor(msk[1:], dtype=torch.float32, device=device)
    return x, y, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2041)
    ap.add_argument("--init-b7m", type=str, default=str(BASE_B7M))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    run_js = make_quickjs_runner()

    prose_pool = build_aligned_prose_pool(tok, n_chunks=4000)
    bench = json.loads(BENCH_JSON.read_text())
    docs_st = [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10]
    docs_wk = [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10]

    # Strictly disjoint validation (checkpoint selection), held-out test, and 100% unseen-schema stress test
    val_eps = [make_json_episode(random.Random(7100 + i), split="eval") for i in range(56)]
    test_eps = [make_json_episode(random.Random(9100 + i), split="eval") for i in range(140)]
    unseen_eps = [make_json_episode(random.Random(13100 + i), split="eval", force_unseen_schema=True) for i in range(70)]

    model = load_b7m_into_v7(Path(args.init_b7m), new_vocab=VOCAB).to(device)
    b_st = eval_prose(model, tok, docs_st, device)
    b_wk = eval_prose(model, tok, docs_wk, device)
    b_j = evaluate_json_benchmark(model, tok, val_eps, run_js, device)
    print(f"[Init] Prose Mean={0.5*(b_st+b_wk):.4f} (St={b_st:.4f}, Wk={b_wk:.4f})", flush=True)
    print(
        f"[Init] JSON Val: Valid={b_j['json_valid_pct']}% Schema={b_j['schema_exact_pct']}% "
        f"F1={b_j['field_f1']:.3f} Null={b_j['null_acc_pct']}% Exact={b_j['exact_record_pct']}%",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()

    best_score = b_j["exact_record_pct"] + 10.0 * b_j["field_f1"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, args.steps + 1):
        sc = wsd_lr_scale(step, args.steps, warmup_frac=0.06, decay_frac=0.24, min_scale=0.08)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sc

        model.train()
        opt.zero_grad(set_to_none=True)

        j_items = [encode_json_episode(tok, make_json_episode(rng, split="train")) for _ in range(args.batch_size)]
        xj, yj, mj = _pad_batch(j_items, device)

        pb = np.stack([prose_pool[rng.randrange(len(prose_pool))] for _ in range(4)])
        xp = torch.from_numpy(pb[:, :-1]).to(device)
        yp = torch.from_numpy(pb[:, 1:]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            lgj = model(xj)
            per_j = F.cross_entropy(lgj.reshape(-1, VOCAB), yj.reshape(-1), reduction="none").reshape_as(mj)
            j_loss = (per_j * mj).sum() / mj.sum().clamp(min=1.0)
            prose_loss = F.cross_entropy(model(xp).reshape(-1, VOCAB), yp.reshape(-1))
            loss = 0.80 * j_loss + 0.20 * prose_loss

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 300 == 0 or step == args.steps:
            el = time.time() - t0
            v = evaluate_json_benchmark(model, tok, val_eps, run_js, device)
            print(
                f"Step {step:4d}/{args.steps} | json={j_loss.item():.3f} prose={prose_loss.item():.3f} | "
                f"Val Valid={v['json_valid_pct']}% Schema={v['schema_exact_pct']}% Type={v['type_acc_pct']}% "
                f"F1={v['field_f1']:.3f} Null={v['null_acc_pct']}% Eval={v['eval_acc_pct']}% "
                f"Exact={v['exact_record_pct']}% Unseen={v['unseen_schema_exact_pct']}% | {el:.1f}s",
                flush=True,
            )
            cur_score = v["exact_record_pct"] + 10.0 * v["field_f1"]
            if cur_score >= best_score:
                best_score = cur_score
                best_state = {k: v_t.detach().cpu().clone() for k, v_t in model.state_dict().items()}

    # Restore best validation checkpoint and run independent held-out benchmark!
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    f_st = eval_prose(model, tok, docs_st, device)
    f_wk = eval_prose(model, tok, docs_wk, device)
    f_test = evaluate_json_benchmark(model, tok, test_eps, run_js, device)
    f_unseen = evaluate_json_benchmark(model, tok, unseen_eps, run_js, device)
    g_test = evaluate_json_benchmark(model, tok, test_eps, run_js, device, schema_guided=True)
    g_unseen = evaluate_json_benchmark(model, tok, unseen_eps, run_js, device, schema_guided=True)

    print(f"\n[Final JSON Model] Prose Mean={0.5*(f_st+f_wk):.4f} (St={f_st:.4f}, Wk={f_wk:.4f})", flush=True)
    print(
        f"[Final Held-Out Test (N={f_test['n']})] JSONValid={f_test['json_valid_pct']}% "
        f"SchemaExact={f_test['schema_exact_pct']}% TypeAcc={f_test['type_acc_pct']}% "
        f"FieldF1={f_test['field_f1']:.4f} NullAcc={f_test['null_acc_pct']}% "
        f"EvalAcc={f_test['eval_acc_pct']}% ExactRecord={f_test['exact_record_pct']}% "
        f"UnseenSchemaExact={f_test['unseen_schema_exact_pct']}%",
        flush=True,
    )
    print(
        f"[Schema-Guided Held-Out Test (N={g_test['n']})] JSONValid={g_test['json_valid_pct']}% "
        f"SchemaExact={g_test['schema_exact_pct']}% TypeAcc={g_test['type_acc_pct']}% "
        f"FieldF1={g_test['field_f1']:.4f} NullAcc={g_test['null_acc_pct']}% "
        f"EvalAcc={g_test['eval_acc_pct']}% ExactRecord={g_test['exact_record_pct']}% "
        f"UnseenSchemaExact={g_test['unseen_schema_exact_pct']}%",
        flush=True,
    )
    print(f"  By domain (unconstrained): {f_test['by_domain']}", flush=True)
    print(f"  By domain (schema-guided): {g_test['by_domain']}", flush=True)
    print(
        f"[100% Unseen-Schema Stress Test (N={f_unseen['n']})] Unconstrained: F1={f_unseen['field_f1']:.4f} "
        f"Exact={f_unseen['exact_record_pct']}% | Guided: F1={g_unseen['field_f1']:.4f} "
        f"Exact={g_unseen['exact_record_pct']}%",
        flush=True,
    )
    for smp in g_test["samples"][:6]:
        print(f"  [{smp['domain']}|unseen={smp['unseen_schema']}|exact={smp['exact']}] {smp['prompt']}", flush=True)
        if smp["eval"]:
            print(f"    ⚡ eval: {smp['eval']}", flush=True)
        print(f"    GOLD: {smp['gold']}", flush=True)
        print(f"    PRED: {smp['pred']}", flush=True)

    export_model(model, OUT_JSON_B7M)
    OUT_BENCH_JSON.write_text(json.dumps({
        "model": str(OUT_JSON_B7M.name),
        "size_mb": round(OUT_JSON_B7M.stat().st_size / (1024 * 1024), 2),
        "prose_bpb": {"stories": round(f_st, 4), "wiki": round(f_wk, 4), "mean": round(0.5 * (f_st + f_wk), 4)},
        "held_out_test_140": {k: v for k, v in f_test.items() if k != "samples"},
        "unseen_schema_stress_70": {k: v for k, v in f_unseen.items() if k != "samples"},
        "samples": f_test["samples"],
        "schema_guided_test_140": {k: v for k, v in g_test.items() if k != "samples"},
        "schema_guided_unseen_70": {k: v for k, v in g_unseen.items() if k != "samples"},
        "schema_guided_samples": g_test["samples"],
    }, indent=2))
    print(f"Saved benchmark report to {OUT_BENCH_JSON}", flush=True)


if __name__ == "__main__":
    main()
