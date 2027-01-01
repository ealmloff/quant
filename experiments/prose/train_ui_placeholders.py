"""Train & Benchmark 21 MB W2A4 Monarch UI-Generation-with-Placeholders + JS <|eval|> Model.

Warm-starts from `binlm_v7_21m.b7m` (exact packed-scale STE reconstruction), trains on
compact semantic HTML + {{PLACEHOLDER}} specs with live JS <|eval|> computations and
aligned prose replay, selects the best checkpoint on an independent validation set,
evaluates on a strict 7-metric held-out test suite + 100% unseen-slot stress test,
and exports `web/fusor-monarch/binlm_v7_ui.b7m` (21.35 MB) for live WebGPU rendering.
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
from eval_ui_placeholders import encode_ui_episode, evaluate_ui_benchmark, make_ui_episode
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

OUT_UI_B7M = Path("/home/ubuntu/repos/quant/web/fusor-monarch/binlm_v7_ui.b7m")
OUT_BENCH_JSON = Path("/home/ubuntu/repos/quant/experiments/prose/ui_placeholders_bench.json")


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
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--init-b7m", type=str, default=str(BASE_B7M))
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    run_js = make_quickjs_runner()

    prose_pool = build_aligned_prose_pool(tok, n_chunks=4000)
    bench = json.loads(BENCH_JSON.read_text())
    docs_st = [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10]
    docs_wk = [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10]

    # Strictly disjoint validation (checkpoint selection), held-out test, and 100% unseen-slot stress test
    val_eps = [make_ui_episode(random.Random(7000 + i), split="eval") for i in range(48)]
    test_eps = [make_ui_episode(random.Random(9000 + i), split="eval") for i in range(120)]
    unseen_eps = [make_ui_episode(random.Random(13000 + i), split="eval", force_unseen_slots=True) for i in range(60)]

    model = load_b7m_into_v7(Path(args.init_b7m), new_vocab=VOCAB).to(device)
    b_st = eval_prose(model, tok, docs_st, device)
    b_wk = eval_prose(model, tok, docs_wk, device)
    b_ui = evaluate_ui_benchmark(model, tok, val_eps, run_js, device)
    print(f"[Init] Prose Mean={0.5*(b_st+b_wk):.4f} (St={b_st:.4f}, Wk={b_wk:.4f})", flush=True)
    print(
        f"[Init] UI Val: HTML={b_ui['html_valid_pct']}% SlotEx={b_ui['slot_exact_pct']}% "
        f"Title={b_ui['title_acc_pct']}% Lay={b_ui['layout_acc_pct']}% Eval={b_ui['eval_acc_pct']}% "
        f"Full={b_ui['full_spec_pass_pct']}%",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(args.seed)
    t0 = time.time()

    best_val_pass = b_ui["full_spec_pass_pct"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, args.steps + 1):
        sc = wsd_lr_scale(step, args.steps, warmup_frac=0.06, decay_frac=0.22, min_scale=0.08)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sc

        model.train()
        opt.zero_grad(set_to_none=True)

        ui_items = [encode_ui_episode(tok, make_ui_episode(rng, split="train")) for _ in range(8)]
        xu, yu, mu = _pad_batch(ui_items, device)

        pb = np.stack([prose_pool[rng.randrange(len(prose_pool))] for _ in range(4)])
        xp = torch.from_numpy(pb[:, :-1]).to(device)
        yp = torch.from_numpy(pb[:, 1:]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            lgu = model(xu)
            per_u = F.cross_entropy(lgu.reshape(-1, VOCAB), yu.reshape(-1), reduction="none").reshape_as(mu)
            ui_loss = (per_u * mu).sum() / mu.sum().clamp(min=1.0)
            prose_loss = F.cross_entropy(model(xp).reshape(-1, VOCAB), yp.reshape(-1))
            loss = 0.78 * ui_loss + 0.22 * prose_loss

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 300 == 0 or step == args.steps:
            el = time.time() - t0
            v = evaluate_ui_benchmark(model, tok, val_eps, run_js, device)
            print(
                f"Step {step:4d}/{args.steps} | ui={ui_loss.item():.3f} prose={prose_loss.item():.3f} | "
                f"Val HTML={v['html_valid_pct']}% SlotEx={v['slot_exact_pct']}% F1={v['slot_f1']:.3f} "
                f"Title={v['title_acc_pct']}% Lay={v['layout_acc_pct']}% Eval={v['eval_acc_pct']}% "
                f"Full={v['full_spec_pass_pct']}% Unseen={v['unseen_slot_pass_pct']}% | {el:.1f}s",
                flush=True,
            )
            if v["full_spec_pass_pct"] >= best_val_pass:
                best_val_pass = v["full_spec_pass_pct"]
                best_state = {k: v_t.detach().cpu().clone() for k, v_t in model.state_dict().items()}

    # Restore best validation checkpoint and run full independent held-out benchmark!
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    f_st = eval_prose(model, tok, docs_st, device)
    f_wk = eval_prose(model, tok, docs_wk, device)
    f_test = evaluate_ui_benchmark(model, tok, test_eps, run_js, device)
    f_unseen = evaluate_ui_benchmark(model, tok, unseen_eps, run_js, device)

    print(f"\n[Final UI Model] Prose Mean={0.5*(f_st+f_wk):.4f} (St={f_st:.4f}, Wk={f_wk:.4f})", flush=True)
    print(
        f"[Final Held-Out Test (N=120)] HTMLValid={f_test['html_valid_pct']}% "
        f"SlotExact={f_test['slot_exact_pct']}% SlotF1={f_test['slot_f1']:.4f} "
        f"TitleAcc={f_test['title_acc_pct']}% LayoutAcc={f_test['layout_acc_pct']}% "
        f"EvalValid={f_test['eval_valid_pct']}% EvalAcc={f_test['eval_acc_pct']}% "
        f"FullSpecPass={f_test['full_spec_pass_pct']}% UnseenSlotPass={f_test['unseen_slot_pass_pct']}%",
        flush=True,
    )
    print(f"  By category: {f_test['by_cat']}", flush=True)
    print(
        f"[100% Unseen-Slot Stress Test (N=60)] HTMLValid={f_unseen['html_valid_pct']}% "
        f"SlotExact={f_unseen['slot_exact_pct']}% SlotF1={f_unseen['slot_f1']:.4f} "
        f"FullSpecPass={f_unseen['full_spec_pass_pct']}%",
        flush=True,
    )
    for smp in f_test["samples"][:6]:
        print(f"  [{smp['cat']}|unseen={smp['unseen']}|pass={smp['pass']}] {smp['prompt']}", flush=True)
        if smp["eval"]:
            print(f"    ⚡ eval: {smp['eval']}", flush=True)
        print(f"    HTML: {smp['html']}", flush=True)

    export_model(model, OUT_UI_B7M)
    OUT_BENCH_JSON.write_text(json.dumps({
        "model": str(OUT_UI_B7M.name),
        "size_mb": round(OUT_UI_B7M.stat().st_size / (1024 * 1024), 2),
        "prose_bpb": {"stories": round(f_st, 4), "wiki": round(f_wk, 4), "mean": round(0.5 * (f_st + f_wk), 4)},
        "held_out_test_120": {k: v for k, v in f_test.items() if k != "samples"},
        "unseen_slot_stress_60": {k: v for k, v in f_unseen.items() if k != "samples"},
        "samples": f_test["samples"],
    }, indent=2))
    print(f"Saved benchmark report to {OUT_BENCH_JSON}", flush=True)


if __name__ == "__main__":
    main()
