"""Bitter-Lesson Self-Discovery RL (Batched ReST-EM + GRPO) for JS <|eval|> on Real Math Contexts (GSM8K):

Zero hardcoded gold eval expressions — the model freely proposes JS <|eval|> calls
in natural math contexts and is rewarded strictly by next-token prediction gain (Δ bits)
on the real continuation minus a small token + tool-time penalty:

    R = (bits_no_tool - bits_with_tool) - lambda_tok * n_eval_toks - lambda_ms * tool_ms

Key upgrades for fast T4 convergence:
  1. Batched [G, T] rollout sampling (G=16 candidates per context in one GPU pass) + batched
     continuation scoring -> ~10x faster exploration than serial B=1 rollouts.
  2. Online replay buffer of model-discovered positive-reward (R > 0) rollouts (ReST-EM / STaR
     style, only keeping rollouts that naturally closed <|end_eval|>) combined with GRPO
     negative updates on unhelpful/invalid calls and aligned prose replay.
  3. Held-out verification on GSM8K `test` (24-tok continuation bpb), `test.json` prose bpb,
     and unseen standalone JS <|eval|> tasks.
"""

import argparse
import json
import math
import random
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
import quickjs
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from binlm_v8_arch import wsd_lr_scale
from export_b7m import export_model
from train_js_eval_demo import (
    BENCH_JSON,
    OUT_B7M,
    SP,
    TOK_PATH,
    VOCAB,
    build_aligned_prose_pool,
    encode_js_episode,
    eval_js_exact,
    eval_prose,
    load_b7m_into_v7,
    make_js_episode,
)

# Strip GSM8K <<...>> annotations so text is pure natural math prose
_CALC_TAG_RE = re.compile(r"<<[^>]*>>")
_EQ_NUM_RE = re.compile(r"=\s*\$?(-?\d[\d,]*(?:\.\d+)?)")


def make_quickjs_runner():
    """Fast sandboxed ES2020 JS evaluator with btoa/atob and strict CPU/memory limits."""
    ctx = quickjs.Context()
    ctx.set_time_limit(0.05)
    ctx.set_memory_limit(8 * 1024 * 1024)
    ctx.eval("""
    const _B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    globalThis.btoa = (s) => {
      s = String(s); let out = '', i = 0;
      while (i < s.length) {
        const a = s.charCodeAt(i++), b = i < s.length ? s.charCodeAt(i++) : NaN, c = i < s.length ? s.charCodeAt(i++) : NaN;
        out += _B64[a >> 2] + _B64[((a & 3) << 4) | (b >> 4)] + (isNaN(b) ? '=' : _B64[((b & 15) << 2) | (c >> 6)]) + (isNaN(c) ? '=' : _B64[c & 63]);
      }
      return out;
    };
    globalThis.atob = (s) => {
      s = String(s).replace(/=+$/, ''); let out = '', i = 0;
      while (i < s.length) {
        const a = _B64.indexOf(s[i++]), b = _B64.indexOf(s[i++]), c = i < s.length ? _B64.indexOf(s[i++]) : -1, d = i < s.length ? _B64.indexOf(s[i++]) : -1;
        out += String.fromCharCode((a << 2) | (b >> 4));
        if (c >= 0) out += String.fromCharCode(((b & 15) << 4) | (c >> 2));
        if (d >= 0) out += String.fromCharCode(((c & 3) << 6) | d);
      }
      return out;
    };
    """)

    def run_js(expr: str) -> tuple[bool, str, float]:
        s = expr.strip()
        if not s or len(s) > 160:
            return False, "ERR", 0.0
        t0 = time.perf_counter()
        try:
            out = str(ctx.eval(
                f"(() => {{ 'use strict'; const v = ({s}); return Array.isArray(v) ? v.join(',') : String(v); }})()"
            ))
            ms = (time.perf_counter() - t0) * 1000.0
            return True, out[:80], ms
        except Exception:
            return False, "ERR", (time.perf_counter() - t0) * 1000.0

    return run_js


def load_gsm8k_math_contexts(split: str, max_items: int = 4000) -> list[tuple[str, str]]:
    """Extract natural (prefix, continuation) pairs from GSM8K math contexts (zero gold evals!)."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    pairs: list[tuple[str, str]] = []
    for ex in ds:
        q = ex["question"].strip()
        a = _CALC_TAG_RE.sub("", ex["answer"]).strip()
        text = f"Question: {q}\nAnswer: {a}"
        splits = []
        for m in _EQ_NUM_RE.finditer(text):
            eq_pos = m.start() + 1
            prefix = text[:eq_pos]
            cont = text[eq_pos : eq_pos + 64]
            if len(prefix) >= 24 and len(cont.strip()) >= 1:
                splits.append((prefix, cont))
        if "####" in text:
            idx = text.index("####") + 4
            prefix = text[:idx]
            cont = text[idx : idx + 32]
            if len(prefix) >= 24 and len(cont.strip()) >= 1:
                splits.append((prefix, cont))
        for p, c in splits:
            pairs.append((p, c))
            if len(pairs) >= max_items:
                return pairs
    return pairs


@torch.no_grad()
def continuation_bits_single(model, prefix_ids: list[int], cont_ids: list[int], device) -> float:
    """Exact total NLL in bits of `cont_ids` conditioned on `prefix_ids`."""
    full = (prefix_ids + cont_ids)[-256:]
    n_c = min(len(cont_ids), len(full) - 1)
    if n_c <= 0:
        return 0.0
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[-n_c:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg = model(x)[0].float()[-n_c:]
        nats = F.cross_entropy(lg, y[0], reduction="sum").item()
    return nats / math.log(2.0)


@torch.no_grad()
def continuation_bits_batch(model, seqs: list[tuple[list[int], list[int]]], device) -> list[float]:
    """Batched exact NLL in bits for a list of (prefix_ids, cont_ids) pairs."""
    if not seqs:
        return []
    fulls = [(p + c)[-256:] for p, c in seqs]
    n_cs = [min(len(c), len(f) - 1) for (_, c), f in zip(seqs, fulls)]
    max_len = max(len(f) - 1 for f in fulls)
    bx = torch.zeros((len(fulls), max_len), dtype=torch.long, device=device)
    for i, f in enumerate(fulls):
        L = len(f) - 1
        bx[i, :L] = torch.tensor(f[:-1], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg = model(bx).float()  # [B, max_len, V]
    out_bits = []
    for i, (f, n_c) in enumerate(zip(fulls, n_cs)):
        if n_c <= 0:
            out_bits.append(0.0)
            continue
        L = len(f) - 1
        y = torch.tensor(f[-n_c:], dtype=torch.long, device=device)
        nats = F.cross_entropy(lg[i, L - n_c : L], y, reduction="sum").item()
        out_bits.append(nats / math.log(2.0))
    return out_bits


@torch.no_grad()
def sample_batched_eval_rollouts(
    model,
    prefix_ids: list[int],
    device,
    n_free: int = 4,
    n_explore: int = 12,
    max_expr_toks: int = 24,
) -> list[tuple[list[int], bool, bool]]:
    """Sample G = n_free + n_explore rollouts in ONE batched GPU decoding loop!

    Returns list of (gen_tokens, forced_open, forced_close).
    """
    model.eval()
    p_trim = prefix_ids[-180:]
    G = n_free + n_explore
    # Build per-row temperatures for rich exploration diversity
    temps = [0.6] * n_free + [0.35, 0.5, 0.65, 0.8, 0.95, 1.1] * ((n_explore + 5) // 6)
    temps = temps[:G]
    temp_t = torch.tensor(temps, dtype=torch.float32, device=device).unsqueeze(-1)

    # Step 0: check free-policy rows for whether they emit <|eval|>
    p_t = torch.tensor([p_trim], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg0 = model(p_t)[0, -1].float()  # [V]

    free_emitted = []
    for i in range(n_free):
        probs = F.softmax(lg0 / temps[i], dim=-1)
        tok0 = int(torch.multinomial(probs, 1).item())
        free_emitted.append(tok0 == SP["<|eval|>"])

    active_rows = [i for i in range(n_free) if free_emitted[i]] + list(range(n_free, G))
    results: list[tuple[list[int], bool, bool]] = [([], False, False)] * G
    if not active_rows:
        return results

    K = len(active_rows)
    cur = torch.tensor([p_trim + [SP["<|eval|>"]]] * K, dtype=torch.long, device=device)
    k_temps = temp_t[active_rows]
    # Task-agnostic exploration prior: on half of explore rows, add a small logit bonus (+2.0)
    # to tokens present in the recent context p_trim[-24:] so exploration naturally tries
    # expressions built from the actual context operands (zero hardcoded formulas!).
    recent_toks = list({t for t in p_trim[-24:] if t < 8192})
    recent_t = torch.tensor(recent_toks, dtype=torch.long, device=device) if recent_toks else None
    copy_rows = [j for j, r_idx in enumerate(active_rows) if r_idx >= n_free + (n_explore // 2)]
    copy_rows_t = torch.tensor(copy_rows, dtype=torch.long, device=device) if copy_rows else None
    done = [False] * K
    gens: list[list[int]] = [[SP["<|eval|>"]] for _ in range(K)]

    for _ in range(max_expr_toks):
        if all(done):
            break
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(cur[:, -220:])[:, -1, :].float()  # [K, V]
        if recent_t is not None and copy_rows_t is not None:
            lg[copy_rows_t.unsqueeze(1), recent_t.unsqueeze(0)] += 2.0
        lg[:, SP["<|eval|>"]] = -1e9
        lg[:, SP["<|result|>"]] = -1e9
        lg[:, SP["<|end_result|>"]] = -1e9
        lg[:, SP["<|ans|>"]] = -1e9
        lg[:, SP["<|eos|>"]] = -1e9
        probs = F.softmax(lg / k_temps, dim=-1)
        nxts = torch.multinomial(probs, 1)  # [K, 1]
        cur = torch.cat([cur, nxts], dim=1)
        nxt_list = nxts.squeeze(-1).tolist()
        for j, tok_id in enumerate(nxt_list):
            if not done[j]:
                gens[j].append(tok_id)
                if tok_id == SP["<|end_eval|>"]:
                    done[j] = True

    for j, row_idx in enumerate(active_rows):
        f_open = row_idx >= n_free
        f_close = not done[j]
        if f_close:
            gens[j].append(SP["<|end_eval|>"])
        results[row_idx] = (gens[j], f_open, f_close)
    return results


@torch.no_grad()
def sample_greedy_eval(model, prefix_ids: list[int], device, max_expr_toks: int = 28) -> list[int]:
    """Autonomous greedy rollout: model decides whether to emit <|eval|> and what JS to run."""
    model.eval()
    cur = list(prefix_ids[-180:])
    x0 = torch.tensor([cur], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        first = int(model(x0)[0, -1].float().argmax().item())
    if first != SP["<|eval|>"]:
        return []
    gen = [SP["<|eval|>"]]
    cur.append(SP["<|eval|>"])
    for _ in range(max_expr_toks):
        xp = torch.tensor([cur[-220:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(xp)[0, -1].float()
        lg[SP["<|eval|>"]] = -1e9
        lg[SP["<|result|>"]] = -1e9
        lg[SP["<|end_result|>"]] = -1e9
        nxt = int(lg.argmax().item())
        gen.append(nxt)
        cur.append(nxt)
        if nxt == SP["<|end_eval|>"]:
            return gen
    gen.append(SP["<|end_eval|>"])
    return gen


@torch.no_grad()
def eval_gsm8k_bpb(model, tok: Tokenizer, pairs: list[tuple[str, str]], run_js, device, lambda_tok: float, lambda_ms: float) -> dict:
    """Held-out evaluation on GSM8K test math contexts: no-tool bpb vs autonomous <|eval|> bpb."""
    model.eval()
    tot_base_bits, tot_tool_bits, tot_bytes = 0.0, 0.0, 0
    invokes, valid_js, helped = 0, 0, 0
    tot_eval_toks, tot_tool_ms, tot_reward = 0, 0.0, 0.0
    samples = []

    for prefix, cont in pairs:
        p_ids = tok.encode(prefix).ids[-170:]
        c_ids = tok.encode(cont).ids[:24]
        if len(c_ids) < 2:
            continue
        n_bytes = max(1, len(tok.decode(c_ids).encode("utf-8")))
        tot_bytes += n_bytes

        b_base = continuation_bits_single(model, p_ids, c_ids, device)
        tot_base_bits += b_base

        gen = sample_greedy_eval(model, p_ids, device, max_expr_toks=28)
        if gen:
            invokes += 1
            expr = tok.decode([t for t in gen[1:-1] if t < 8192]).strip()
            ok, out, ms = run_js(expr)
            if ok:
                valid_js += 1
            tot_eval_toks += len(gen)
            tot_tool_ms += ms
            r_ids = [SP["<|result|>"]] + tok.encode(out).ids[:16] + [SP["<|end_result|>"]]
            b_tool = continuation_bits_single(model, p_ids + gen + r_ids, c_ids, device)
            rew = (b_base - b_tool) - lambda_tok * len(gen) - lambda_ms * ms
            if b_tool < b_base:
                helped += 1
            if len(samples) < 8:
                samples.append((prefix[-60:].replace("\n", " "), expr, out, cont[:24].replace("\n", " "), round(b_base - b_tool, 2)))
        else:
            b_tool = b_base
            rew = 0.0

        tot_tool_bits += b_tool
        tot_reward += rew

    n = max(1, len(pairs))
    return {
        "base_math_bpb": round(tot_base_bits / max(tot_bytes, 1), 4),
        "eval_math_bpb": round(tot_tool_bits / max(tot_bytes, 1), 4),
        "delta_bpb": round((tot_tool_bits - tot_base_bits) / max(tot_bytes, 1), 4),
        "invoke_pct": round(100.0 * invokes / n, 1),
        "valid_js_pct": round(100.0 * valid_js / max(invokes, 1), 1),
        "helped_pct": round(100.0 * helped / max(invokes, 1), 1),
        "mean_eval_toks": round(tot_eval_toks / max(invokes, 1), 1),
        "mean_tool_ms": round(tot_tool_ms / max(invokes, 1), 3),
        "mean_reward": round(tot_reward / n, 3),
        "samples": samples,
    }


def make_synthetic_inline_episode(rng: random.Random, run_js) -> tuple[str, str, str, str]:
    """Synthetic inline math-prose cold-start (zero GSM8K leakage!) teaching exact copy-before-'=' syntax."""
    lead_ins = [
        "Question: Find the step total.\nAnswer: She sells ",
        "Question: Compute the amount.\nAnswer: So he runs ",
        "Question: How much does it cost?\nAnswer: The total is ",
        "Question: How many are left?\nAnswer: That leaves ",
        "Question: Find the final value.\nAnswer: They need ",
        "Question: Calculate the profit.\nAnswer: So she makes ",
        "Answer: First, ",
        "So in total he pays ",
        "Therefore the new value is ",
    ]
    tails = [
        " items in total.",
        " dollars per day.",
        " meters altogether.",
        " cups of feed.",
        " remaining.",
        " each.",
        ".",
    ]
    kind = rng.randrange(6)
    spaced = rng.random() < 0.5
    sp = " " if spaced else ""
    use_dollar = rng.random() < 0.3

    if kind == 0:  # 2-op +, -, *
        op = rng.choice(["+", "-", "*"])
        a = rng.randint(2, 95)
        b = rng.randint(2, 95)
        if op == "-" and b > a:
            a, b = b, a
        disp = f"{a}{sp}{op}{sp}{b}"
        js_expr = f"{a}{op}{b}"
    elif kind == 1:  # exact division
        b = rng.randint(2, 25)
        q = rng.randint(2, 40)
        a = b * q
        disp = f"{a}{sp}/{sp}{b}"
        js_expr = f"{a}/{b}"
    elif kind == 2:  # 3-term chained +/-
        op1, op2 = rng.choice([("-", "-"), ("+", "+"), ("+", "-")])
        a = rng.randint(20, 120)
        b = rng.randint(2, max(3, a // 3))
        c = rng.randint(2, max(3, a // 3))
        disp = f"{a}{sp}{op1}{sp}{b}{sp}{op2}{sp}{c}"
        js_expr = f"{a}{op1}{b}{op2}{c}"
    elif kind == 3:  # 3-term a*b +/- c
        op2 = rng.choice(["+", "-"])
        a = rng.randint(2, 30)
        b = rng.randint(2, 25)
        c = rng.randint(1, max(2, a * b // 2))
        disp = f"{a}{sp}*{sp}{b}{sp}{op2}{sp}{c}"
        js_expr = f"{a}*{b}{op2}{c}"
    elif kind == 4:  # comma-formatted thousands
        op = rng.choice(["+", "-"])
        a = rng.randint(10, 350) * 1000
        b = rng.randint(5, 200) * 1000
        if op == "-" and b > a:
            a, b = b, a
        disp = f"{a:,}{sp}{op}{sp}{b:,}"
        js_expr = f"{a}{op}{b}"
    else:  # percent / decimal multiplier
        if rng.random() < 0.5:
            p = rng.choice([10, 20, 25, 40, 50, 60, 75, 80])
            base = rng.randint(1, 30) * 20
            disp = f"{p}/100{sp}*{sp}{base}"
            js_expr = f"{p}/100*{base}"
        else:
            a = rng.randint(10, 200) * 1000
            f = rng.choice(["0.5", "1.5", "2.5"])
            disp = f"{a:,}{sp}*{sp}{f}"
            js_expr = f"{a}*{f}"

    ok, res, _ = run_js(js_expr)
    if not ok:
        return make_synthetic_inline_episode(rng, run_js)

    # Format continuation naturally (with optional $ and comma formatting for >=1000)
    fmt_res = res
    if fmt_res.isascii() and fmt_res.isdigit() and int(fmt_res) >= 1000 and "," in disp:
        fmt_res = f"{int(fmt_res):,}"
    prefix = f"{rng.choice(lead_ins)}{disp}{sp}="
    cont = f"{' $' if use_dollar else ' '}{fmt_res}{rng.choice(tails)}"
    return prefix, js_expr, res, cont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--rl-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    run_js = make_quickjs_runner()

    print("Loading GSM8K math contexts (train / val / held-out test)...", flush=True)
    all_tr = load_gsm8k_math_contexts("train", max_items=4120)
    val_qs = {p.split("\nAnswer:", 1)[0] for p, _ in all_tr[-120:]}
    tr_pairs = [(p, c) for p, c in all_tr if p.split("\nAnswer:", 1)[0] not in val_qs]
    val_pairs = [(p, c) for p, c in all_tr if p.split("\nAnswer:", 1)[0] in val_qs][:120]
    te_pairs = load_gsm8k_math_contexts("test", max_items=120)
    print(f"Loaded {len(tr_pairs)} train, {len(val_pairs)} val, and {len(te_pairs)} held-out test GSM8K math contexts.", flush=True)

    prose_pool = build_aligned_prose_pool(tok, n_chunks=4000)
    bench = json.loads(BENCH_JSON.read_text())
    docs_st = [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10]
    docs_wk = [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10]

    model = load_b7m_into_v7(OUT_B7M, new_vocab=VOCAB).to(device)

    # Small cost penalty per eval token & tool ms (pure Bitter Lesson!)
    lambda_tok = 0.04   # bits penalty per generated eval token
    lambda_ms = 0.50    # bits penalty per ms of JS execution time

    b_st = eval_prose(model, tok, docs_st, device)
    b_wk = eval_prose(model, tok, docs_wk, device)
    b_val = eval_gsm8k_bpb(model, tok, val_pairs, run_js, device, lambda_tok, lambda_ms)
    b_math = eval_gsm8k_bpb(model, tok, te_pairs, run_js, device, lambda_tok, lambda_ms)
    print(f"[Before RL] Prose Mean={0.5*(b_st+b_wk):.4f} (St={b_st:.4f}, Wk={b_wk:.4f})", flush=True)
    print(f"[Before RL] GSM8K Math bpb: base={b_math['base_math_bpb']} -> eval={b_math['eval_math_bpb']} (Δ={b_math['delta_bpb']:+.4f}) | invoke={b_math['invoke_pct']}% valid={b_math['valid_js_pct']}% helped={b_math['helped_pct']}%", flush=True)

    # Track best validation checkpoint across input model, Stage 2A warm-up, and Stage 2B RL
    best_eval_bpb = b_val["eval_math_bpb"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Stage 2A: Synthetic inline-math syntax warm-up (zero GSM8K data!)
    # Teaches copying arbitrary expressions before '=' into <|eval|> and continuing seamlessly after <|end_result|>.
    rng = random.Random(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    warmup_steps = args.warmup_steps
    if warmup_steps > 0:
        opt_w = torch.optim.AdamW(model.parameters(), lr=1.6e-4, betas=(0.9, 0.95), weight_decay=0.01)
        scaler_w = torch.amp.GradScaler("cuda")
        t_w0 = time.time()
    for w_step in range(1, warmup_steps + 1):
        sc_w = wsd_lr_scale(w_step, warmup_steps, warmup_frac=0.08, decay_frac=0.25, min_scale=0.15)
        for pg in opt_w.param_groups:
            pg["lr"] = 1.6e-4 * sc_w
        model.train()
        opt_w.zero_grad(set_to_none=True)

        # 6 synthetic inline-math episodes (masked prefix & <|result|>)
        in_losses = []
        for _ in range(6):
            pf_s, ex_s, rs_s, ct_s = make_synthetic_inline_episode(rng, run_js)
            p_i = tok.encode(pf_s).ids
            g_i = [SP["<|eval|>"]] + tok.encode(ex_s).ids + [SP["<|end_eval|>"]]
            r_i = [SP["<|result|>"]] + tok.encode(rs_s).ids + [SP["<|end_result|>"]]
            c_i = tok.encode(ct_s).ids
            seq = (p_i + g_i + r_i + c_i)[-256:]
            msk = ([0] * len(p_i) + [1] * len(g_i) + [0] * len(r_i) + [1] * len(c_i))[-256:]
            if sum(msk[1:]) >= 2:
                xi = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
                yi = torch.tensor([seq[1:]], dtype=torch.long, device=device)
                mi = torch.tensor([msk[1:]], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lgi = model(xi)
                    peri = F.cross_entropy(lgi.reshape(-1, VOCAB), yi.reshape(-1), reduction="none").reshape_as(mi)
                    in_losses.append((peri * mi).sum() / mi.sum().clamp(min=1.0))
        in_loss = torch.stack(in_losses).mean()

        # 2 standalone JS episodes + 4 prose chunks
        js_w = []
        for _ in range(2):
            ep = make_js_episode(rng, "train")
            j_ids, j_msk = encode_js_episode(tok, ep)
            if len(j_ids) >= 4 and sum(j_msk[1:]) >= 2:
                xj = torch.tensor([j_ids[:-1]], dtype=torch.long, device=device)
                yj = torch.tensor([j_ids[1:]], dtype=torch.long, device=device)
                mj = torch.tensor([j_msk[1:]], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lgj = model(xj)
                    perj = F.cross_entropy(lgj.reshape(-1, VOCAB), yj.reshape(-1), reduction="none").reshape_as(mj)
                    js_w.append((perj * mj).sum() / mj.sum().clamp(min=1.0))
        js_w_loss = torch.stack(js_w).mean() if js_w else torch.tensor(0.0, device=device)

        pb = np.stack([prose_pool[rng.randrange(len(prose_pool))] for _ in range(4)])
        xpw = torch.from_numpy(pb[:, :-1]).to(device)
        ypw = torch.from_numpy(pb[:, 1:]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pw_loss = F.cross_entropy(model(xpw).reshape(-1, VOCAB), ypw.reshape(-1))
            w_tot = 0.50 * in_loss + 0.25 * js_w_loss + 0.25 * pw_loss
        scaler_w.scale(w_tot).backward()
        scaler_w.unscale_(opt_w)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler_w.step(opt_w)
        scaler_w.update()
        if w_step % 200 == 0 or w_step == warmup_steps:
            w_val = eval_gsm8k_bpb(model, tok, val_pairs, run_js, device, lambda_tok, lambda_ms)
            print(
                f"Warmup {w_step:3d}/{warmup_steps} | loss={w_tot.item():.3f} | "
                f"GSM8K-val base={w_val['base_math_bpb']} eval={w_val['eval_math_bpb']} "
                f"(Δ={w_val['delta_bpb']:+.4f}) inv={w_val['invoke_pct']}% val={w_val['valid_js_pct']}% "
                f"help={w_val['helped_pct']}% | {time.time() - t_w0:.1f}s",
                flush=True,
            )
            for pf, ex_s, out_s, ct, d_bits in w_val["samples"][:3]:
                print(f"    ...{pf!r} => <|eval|>{ex_s}<|end_eval|>->{out_s!r} | cont={ct!r} | Δ={d_bits:+.2f}", flush=True)
            if w_val["eval_math_bpb"] < best_eval_bpb:
                best_eval_bpb = w_val["eval_math_bpb"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Stage 2B: Pure Bitter-Lesson Counterfactual Δ-bpb - λ·cost RL on real GSM8K (zero gold evals!)
    steps = args.rl_steps
    lr_max = args.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()

    # Online replay buffer of model-discovered positive-reward (R > 0) trajectories (ReST-EM!)
    pos_buf: deque[tuple[list[int], list[int], list[int], list[int], float]] = deque(maxlen=400)
    pos_steps = 0

    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step, steps, warmup_frac=0.06, decay_frac=0.25, min_scale=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_max * sc

        prefix, cont = tr_pairs[rng.randrange(len(tr_pairs))]
        p_ids = tok.encode(prefix).ids[-170:]
        # Score reward on the immediate computed-number span (first 4 tokens) while training
        # BOTH no-tool and tool paths equally on full 24-token GSM8K continuations so <|eval|>
        # cannot reward-hack as a "GSM8K domain-switch" flag!
        c_ids_rew = tok.encode(cont).ids[:4]
        c_ids_full = tok.encode(cont).ids[:24]
        if len(c_ids_rew) < 1 or len(c_ids_full) < 2:
            continue

        # 1. Batched G=16 rollout sampling (4 free + 12 explore)
        raw_rollouts = sample_batched_eval_rollouts(model, p_ids, device, n_free=4, n_explore=12, max_expr_toks=24)

        # 2. Execute all candidate expressions in QuickJS and batch-score:
        #    - b_base: no-tool continuation bits
        #    - b_tool: continuation bits with ACTUAL JS result `out`
        #    - b_null: counterfactual continuation bits with DUMMY result ("0" or "1")
        # Counterfactual reward R = min(b_base - b_tool, b_null - b_tool) - cost
        # mathematically blocks domain-switch reward hacking: wrong results give b_null ~= b_tool -> R <= 0!
        eval_meta = []  # (idx, gen, r_ids, ok, ms, f_open, f_close)
        score_seqs = [(p_ids, c_ids_rew)]  # index 0 = no-tool baseline
        for idx, (gen, f_open, f_close) in enumerate(raw_rollouts):
            if not gen:
                continue
            expr = tok.decode([t for t in gen[1:-1] if t < 8192]).strip()
            ok, out, ms = run_js(expr)
            out_toks = tok.encode(out).ids[:16]
            r_ids = [SP["<|result|>"]] + out_toks + [SP["<|end_result|>"]]
            # Same-token-length counterfactual dummy (shift ASCII digits +3 mod 10, then match
            # exact BPE token count to out_toks so continuation positions never shift!).
            dummy_out = "".join(
                str((int(ch) + 3) % 10) if ("0" <= ch <= "9") else ch for ch in out
            )
            if dummy_out == out:
                dummy_out = out[::-1] if out[::-1] != out else "ERR"
            null_toks = tok.encode(dummy_out).ids[: len(out_toks)]
            if len(null_toks) < len(out_toks):
                pad_tok = tok.encode("7").ids[0]
                null_toks = null_toks + [pad_tok] * (len(out_toks) - len(null_toks))
            if out_toks and null_toks == out_toks:
                null_toks = null_toks[:-1] + [(out_toks[-1] + 1) % 8192]
            r_null = [SP["<|result|>"]] + null_toks + [SP["<|end_result|>"]]
            eval_meta.append((idx, gen, r_ids, ok, ms, f_open, f_close))
            score_seqs.append((p_ids + gen + r_ids, c_ids_rew))
            score_seqs.append((p_ids + gen + r_null, c_ids_rew))

        bits_list = continuation_bits_batch(model, score_seqs, device)
        b_base = bits_list[0]

        rewards = [0.0] * (len(raw_rollouts) + 1)  # +1 for implicit no-tool baseline
        scored = []
        for k_i, (idx, gen, r_ids, ok, ms, f_open, f_close) in enumerate(eval_meta):
            b_tool = bits_list[1 + 2 * k_i]
            b_null = bits_list[2 + 2 * k_i]
            causal_gain = min(b_base - b_tool, b_null - b_tool)
            rew = causal_gain - lambda_tok * len(gen) - lambda_ms * ms
            if not ok:
                rew = min(rew, -1.0)
            rewards[idx] = rew
            scored.append((gen, r_ids, rew, ok, f_open, f_close))

        r_arr = np.array(rewards, dtype=np.float32)
        r_mean, r_std = float(r_arr.mean()), float(r_arr.std()) + 1e-4

        # Store genuinely strong positive-reward (R > 1.0 bits counterfactual gain) discoveries
        best_pos = None
        for gen, r_ids, rew, ok, f_open, f_close in scored:
            if ok and (not f_close) and rew > 1.0 and (best_pos is None or rew > best_pos[2]):
                best_pos = (gen, r_ids, rew)

        if best_pos is not None:
            pos_steps += 1
            pos_buf.append((p_ids, best_pos[0], best_pos[1], c_ids_full, best_pos[2]))

        # 3. Anti-reward-hack update: GRPO + ReST-EM on R>0 + EQUAL no-tool GSM8K baseline CE + prose
        model.train()
        opt.zero_grad(set_to_none=True)

        rl_loss = torch.tensor(0.0, device=device)
        n_rl = 0
        scored_sorted = sorted(scored, key=lambda x: x[2], reverse=True)
        picked = scored_sorted[:3] + scored_sorted[-3:] if len(scored_sorted) > 6 else scored_sorted
        for gen, r_ids, rew, ok, f_open, f_close in picked:
            adv = max(-3.0, min(3.0, (rew - r_mean) / r_std))
            start_off = 1 if f_open else 0
            end_trim = 1 if f_close else 0
            n_pol = len(gen) - start_off - end_trim
            if abs(adv) >= 0.08 and n_pol > 0:
                seq = (p_ids + gen[: len(gen) - end_trim])[-256:]
                n_s = min(n_pol, len(seq) - 1)
                x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([seq[-n_s:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(x)[0][-n_s:]
                    nll = F.cross_entropy(lg, y[0], reduction="mean")
                    rl_loss = rl_loss + (adv * nll)
                n_rl += 1
        if n_rl > 0:
            rl_loss = rl_loss / n_rl

        # ReST-EM self-discovered R > 0 replay (masking prefix & <|result|>)
        rest_loss = torch.tensor(0.0, device=device)
        if len(pos_buf) >= 2:
            n_rep = min(3, len(pos_buf))
            rep_losses = []
            for _ in range(n_rep):
                rp, rgen, rr, rc, _ = pos_buf[rng.randrange(len(pos_buf))]
                seq = (rp + rgen + rr + rc)[-256:]
                msk = ([0] * len(rp) + [1] * len(rgen) + [0] * len(rr) + [1] * len(rc))[-256:]
                if sum(msk[1:]) < 2:
                    continue
                xr = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
                yr = torch.tensor([seq[1:]], dtype=torch.long, device=device)
                mr = torch.tensor([msk[1:]], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lgr = model(xr)
                    per = F.cross_entropy(lgr.reshape(-1, VOCAB), yr.reshape(-1), reduction="none").reshape_as(mr)
                    rep_losses.append((per * mr).sum() / mr.sum().clamp(min=1.0))
            if rep_losses:
                rest_loss = torch.stack(rep_losses).mean()

        # EQUAL no-tool GSM8K baseline CE (prevents <|eval|> from acting as a domain-switch flag!)
        seq_b = (p_ids + c_ids_full)[-256:]
        n_b = min(len(c_ids_full), len(seq_b) - 1)
        xb = torch.tensor([seq_b[:-1]], dtype=torch.long, device=device)
        yb = torch.tensor([seq_b[-n_b:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg_b = model(xb)[0][-n_b:]
            base_cont_loss = F.cross_entropy(lg_b, yb[0], reduction="mean")

        # Standalone JS <|eval|> replay anchor (keeps general JS syntax/reasoning sharp during RL!)
        js_losses = []
        for _ in range(2):
            ep = make_js_episode(rng, "train")
            j_ids, j_msk = encode_js_episode(tok, ep)
            if len(j_ids) >= 4 and sum(j_msk[1:]) >= 2:
                xj = torch.tensor([j_ids[:-1]], dtype=torch.long, device=device)
                yj = torch.tensor([j_ids[1:]], dtype=torch.long, device=device)
                mj = torch.tensor([j_msk[1:]], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lgj = model(xj)
                    per_j = F.cross_entropy(lgj.reshape(-1, VOCAB), yj.reshape(-1), reduction="none").reshape_as(mj)
                    js_losses.append((per_j * mj).sum() / mj.sum().clamp(min=1.0))
        js_loss = torch.stack(js_losses).mean() if js_losses else torch.tensor(0.0, device=device)

        # Aligned prose replay anchor
        p_batch = np.stack([prose_pool[rng.randrange(len(prose_pool))] for _ in range(4)])
        xp = torch.from_numpy(p_batch[:, :-1]).to(device)
        yp = torch.from_numpy(p_batch[:, 1:]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg_p = model(xp)
            prose_loss = F.cross_entropy(lg_p.reshape(-1, VOCAB), yp.reshape(-1))
            total_loss = (
                0.25 * rl_loss
                + 0.25 * rest_loss
                + 0.20 * base_cont_loss
                + 0.25 * js_loss
                + 0.15 * prose_loss
            )

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == steps:
            el = time.time() - t0
            m_ev = eval_gsm8k_bpb(model, tok, val_pairs, run_js, device, lambda_tok, lambda_ms)
            print(
                f"RL step {step:4d}/{steps} | pos_steps={pos_steps}/{step} (buf={len(pos_buf)}) | "
                f"GSM8K-val base={m_ev['base_math_bpb']} eval={m_ev['eval_math_bpb']} (Δ={m_ev['delta_bpb']:+.4f}) "
                f"inv={m_ev['invoke_pct']}% val={m_ev['valid_js_pct']}% help={m_ev['helped_pct']}% | {el:.1f}s",
                flush=True,
            )
            if m_ev["eval_math_bpb"] < best_eval_bpb:
                best_eval_bpb = m_ev["eval_math_bpb"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best validation GSM8K checkpoint before final independent test eval
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    f_st = eval_prose(model, tok, docs_st, device)
    f_wk = eval_prose(model, tok, docs_wk, device)
    f_math = eval_gsm8k_bpb(model, tok, te_pairs, run_js, device, lambda_tok, lambda_ms)

    rng_ev = random.Random(999)
    eval_eps = [make_js_episode(rng_ev, "eval") for _ in range(50)]
    f_js = eval_js_exact(model, tok, eval_eps, device, run_js=run_js)

    print(f"\n[Final Best RL] Prose Mean={0.5*(f_st+f_wk):.4f} (St={f_st:.4f}, Wk={f_wk:.4f})", flush=True)
    print(f"[Final Best RL] Standalone Unseen JS: Invoke={f_js['invoke_pct']}% ExprEM={f_js['expr_em_pct']}% AnsEM={f_js['ans_em_pct']}%", flush=True)
    print(f"[Final Best RL] GSM8K Math bpb: base={f_math['base_math_bpb']} -> eval={f_math['eval_math_bpb']} (Δ={f_math['delta_bpb']:+.4f}) | invoke={f_math['invoke_pct']}% valid={f_math['valid_js_pct']}% helped={f_math['helped_pct']}%", flush=True)
    for pf, ex_s, out_s, ct, d_bits in f_math["samples"]:
        print(f"  ...{pf!r} => <|eval|>{ex_s}<|end_eval|>->{out_s!r} | cont={ct!r} | Δbits={d_bits:+.2f}", flush=True)

    export_model(model, OUT_B7M)
    Path("/tmp/train_js_eval_rl_bpb.json").write_text(json.dumps({
        "before": {"prose": round(0.5 * (b_st + b_wk), 4), "gsm8k": b_math},
        "after": {"prose": round(0.5 * (f_st + f_wk), 4), "gsm8k": f_math, "standalone_js": {k: v for k, v in f_js.items() if k != "samples"}},
    }, indent=2))


if __name__ == "__main__":
    main()
