"""Bitter-Lesson RL (GRPO) for JS <|eval|> on Real Math Contexts (GSM8K):
NO hardcoded gold eval expressions — the model freely proposes JS <|eval|> calls
and is rewarded strictly by next-token prediction gain (Δ bits) on the real
math continuation minus a small token + tool-time penalty:

    R = (bits_no_tool - bits_with_tool) - lambda_tok * n_eval_toks - lambda_ms * tool_ms

Warm-starts from `web/fusor-monarch/binlm_v7_eval_js.b7m` (for <|eval|> syntax),
executes every model-proposed JS expression live in QuickJS (with btoa/atob),
trains via GRPO + result-conditioned next-token CE + aligned prose replay,
and exports the updated `web/fusor-monarch/binlm_v7_eval_js.b7m`.
"""

import base64
import json
import math
import random
import re
import time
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
    eval_prose,
    load_b7m_into_v7,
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
            val = ctx.eval(f"(() => {{ 'use strict'; return ({s}); }})()")
            ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(val, quickjs.Object):
                out = str(ctx.eval(f"(() => {{ const v = ({s}); return Array.isArray(v) ? v.join(',') : String(v); }})()"))
            elif isinstance(val, bool):
                out = "true" if val else "false"
            elif val is None:
                out = "null"
            elif isinstance(val, float) and val.is_integer():
                out = str(int(val))
            else:
                out = str(val)
            return True, out[:80], ms
        except Exception:
            return False, "ERR", (time.perf_counter() - t0) * 1000.0

    return run_js


def load_gsm8k_math_contexts(split: str, max_items: int = 2000) -> list[tuple[str, str]]:
    """Extract natural (prefix, continuation) pairs from GSM8K math contexts (zero gold evals!).

    Splits right after '=' or before the final answer '####' so the continuation begins with
    a real computed number in natural math prose, letting the model discover when and what JS
    expression reduces next-token entropy.
    """
    ds = load_dataset("openai/gsm8k", "main", split=split)
    pairs: list[tuple[str, str]] = []
    for ex in ds:
        q = ex["question"].strip()
        a = _CALC_TAG_RE.sub("", ex["answer"]).strip()
        text = f"Question: {q}\nAnswer: {a}"
        # Candidate split points: right after '=' in intermediate steps, and right before final number after '####'
        splits = []
        for m in _EQ_NUM_RE.finditer(text):
            # prefix ends at '=' (inclusive), continuation starts with the computed number + rest of sentence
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
def continuation_bits(model, prefix_ids: list[int], cont_ids: list[int], device) -> float:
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
def sample_eval_rollout(model, tok: Tokenizer, prefix_ids: list[int], device, temp: float = 0.8, max_expr_toks: int = 36) -> list[int]:
    """Sample a candidate <|eval|> ... <|end_eval|> rollout (or empty [] if model skips eval)."""
    model.eval()
    cur = list(prefix_ids[-180:])
    # Force-allow either <|eval|> or natural continuation on token 0
    x0 = torch.tensor([cur], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg0 = model(x0)[0, -1].float()
    if temp <= 0.0:
        first = int(lg0.argmax().item())
    else:
        probs = F.softmax(lg0 / temp, dim=-1)
        first = int(torch.multinomial(probs, 1).item())
    if first != SP["<|eval|>"]:
        return []

    gen = [SP["<|eval|>"]]
    cur.append(SP["<|eval|>"])
    for _ in range(max_expr_toks):
        xp = torch.tensor([cur[-220:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(xp)[0, -1].float()
        # Prevent nested <|eval|> / <|result|> inside an expression
        lg[SP["<|eval|>"]] = -1e9
        lg[SP["<|result|>"]] = -1e9
        lg[SP["<|end_result|>"]] = -1e9
        if temp <= 0.0:
            nxt = int(lg.argmax().item())
        else:
            probs = F.softmax(lg / temp, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        gen.append(nxt)
        cur.append(nxt)
        if nxt == SP["<|end_eval|>"]:
            break
    if gen[-1] != SP["<|end_eval|>"]:
        gen.append(SP["<|end_eval|>"])
    return gen


@torch.no_grad()
def sample_forced_eval_rollout(model, prefix_ids: list[int], device, temp: float = 0.85, max_expr_toks: int = 32) -> list[int]:
    """Explore a candidate JS expression starting from <|eval|> (for GRPO exploration)."""
    model.eval()
    cur = list(prefix_ids[-180:]) + [SP["<|eval|>"]]
    gen = [SP["<|eval|>"]]
    for _ in range(max_expr_toks):
        xp = torch.tensor([cur[-220:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(xp)[0, -1].float()
        lg[SP["<|eval|>"]] = -1e9
        lg[SP["<|result|>"]] = -1e9
        lg[SP["<|end_result|>"]] = -1e9
        probs = F.softmax(lg / max(temp, 0.1), dim=-1)
        nxt = int(torch.multinomial(probs, 1).item())
        gen.append(nxt)
        cur.append(nxt)
        if nxt == SP["<|end_eval|>"]:
            break
    if gen[-1] != SP["<|end_eval|>"]:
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

        b_base = continuation_bits(model, p_ids, c_ids, device)
        tot_base_bits += b_base

        # Autonomous greedy rollout: model decides whether to emit <|eval|> or not
        gen = sample_eval_rollout(model, tok, p_ids, device, temp=0.0, max_expr_toks=32)
        if gen:
            invokes += 1
            expr = tok.decode([t for t in gen[1:-1] if t < 8192]).strip()
            ok, out, ms = run_js(expr)
            if ok:
                valid_js += 1
            tot_eval_toks += len(gen)
            tot_tool_ms += ms
            r_ids = [SP["<|result|>"]] + tok.encode(out).ids[:16] + [SP["<|end_result|>"]]
            b_tool = continuation_bits(model, p_ids + gen + r_ids, c_ids, device)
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


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    run_js = make_quickjs_runner()

    print("Loading GSM8K math contexts (train + held-out test)...", flush=True)
    tr_pairs = load_gsm8k_math_contexts("train", max_items=3000)
    te_pairs = load_gsm8k_math_contexts("test", max_items=120)
    print(f"Loaded {len(tr_pairs)} train and {len(te_pairs)} held-out test GSM8K math contexts.", flush=True)

    prose_pool = build_aligned_prose_pool(tok, n_chunks=4000)
    bench = json.loads(BENCH_JSON.read_text())
    docs_st = [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10]
    docs_wk = [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10]

    # Warm-start from SFT .b7m (exact packed-scale parity!)
    sft_backup = Path("/tmp/binlm_v7_eval_js_sft.b7m")
    src_b7m = sft_backup if sft_backup.exists() else OUT_B7M
    model = load_b7m_into_v7(src_b7m, new_vocab=VOCAB).to(device)

    # Small cost penalty per eval token & tool ms (pure Bitter Lesson!)
    lambda_tok = 0.04   # bits penalty per generated eval token (~0.4 bits for a 10-tok expr)
    lambda_ms = 0.50    # bits penalty per ms of JS execution time

    b_st = eval_prose(model, tok, docs_st, device)
    b_wk = eval_prose(model, tok, docs_wk, device)
    b_math = eval_gsm8k_bpb(model, tok, te_pairs, run_js, device, lambda_tok, lambda_ms)
    print(f"[Before RL] Prose Mean={0.5*(b_st+b_wk):.4f} (St={b_st:.4f}, Wk={b_wk:.4f})", flush=True)
    print(f"[Before RL] GSM8K Math bpb: base={b_math['base_math_bpb']} -> eval={b_math['eval_math_bpb']} (Δ={b_math['delta_bpb']:+.4f}) | invoke={b_math['invoke_pct']}% valid={b_math['valid_js_pct']}% helped={b_math['helped_pct']}%", flush=True)

    steps = 250
    group_size = 5
    lr_max = 1.0e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(2026)
    t0 = time.time()

    pos_updates, tot_rollouts = 0, 0
    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.25, min_scale=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_max * sc

        prefix, cont = tr_pairs[rng.randrange(len(tr_pairs))]
        p_ids = tok.encode(prefix).ids[-170:]
        c_ids = tok.encode(cont).ids[:24]
        if len(c_ids) < 2:
            continue

        # 1. Compute no-tool baseline NLL (bits) on the real math continuation
        b_base = continuation_bits(model, p_ids, c_ids, device)

        # 2. Sample G candidate JS <|eval|> rollouts + 1 implicit no-tool baseline (R=0)
        rollouts = []
        rewards = [0.0]  # baseline no-tool reward
        for g_i in range(group_size):
            # Mix free policy rollouts with exploration rollouts so model learns BOTH when & what to eval
            if g_i < 2:
                gen = sample_eval_rollout(model, tok, p_ids, device, temp=0.85, max_expr_toks=28)
            else:
                gen = sample_forced_eval_rollout(model, p_ids, device, temp=0.90, max_expr_toks=28)
            tot_rollouts += 1
            if not gen:
                rollouts.append(([], [], 0.0, False))
                rewards.append(0.0)
                continue
            expr = tok.decode([t for t in gen[1:-1] if t < 8192]).strip()
            ok, out, ms = run_js(expr)
            r_ids = [SP["<|result|>"]] + tok.encode(out).ids[:16] + [SP["<|end_result|>"]]
            b_tool = continuation_bits(model, p_ids + gen + r_ids, c_ids, device)
            rew = (b_base - b_tool) - lambda_tok * len(gen) - lambda_ms * ms
            rollouts.append((gen, r_ids, rew, ok))
            rewards.append(rew)

        r_arr = np.array(rewards, dtype=np.float32)
        r_mean, r_std = float(r_arr.mean()), float(r_arr.std()) + 1e-4

        # 3. GRPO policy update on <|eval|> tokens + result-conditioned math continuation CE + prose replay
        model.train()
        opt.zero_grad(set_to_none=True)
        rl_loss = torch.tensor(0.0, device=device)
        n_rl = 0
        best_valid = None

        for gen, r_ids, rew, ok in rollouts:
            if not gen:
                continue
            adv = max(-3.0, min(3.0, (rew - r_mean) / r_std))
            if abs(adv) >= 0.05:
                seq = (p_ids + gen)[-256:]
                n_g = min(len(gen), len(seq) - 1)
                x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([seq[-n_g:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(x)[0][-n_g:]
                    nll = F.cross_entropy(lg, y[0], reduction="mean")
                    rl_loss = rl_loss + (adv * nll)
                n_rl += 1
            if ok and (best_valid is None or rew > best_valid[2]):
                best_valid = (gen, r_ids, rew)

        if n_rl > 0:
            rl_loss = rl_loss / n_rl

        # Train continuation reader on the highest-reward valid rollout in the group (breaks the
        # <|end_result|> -> <|ans|> cold-start bottleneck so inline math continuations can be read!)
        cont_loss = torch.tensor(0.0, device=device)
        if best_valid is not None:
            if best_valid[2] > 0.0:
                pos_updates += 1
            gen_b, r_ids_b, _ = best_valid
            seq_c = (p_ids + gen_b + r_ids_b + c_ids)[-256:]
            n_c = min(len(c_ids), len(seq_c) - 1)
            xc = torch.tensor([seq_c[:-1]], dtype=torch.long, device=device)
            yc = torch.tensor([seq_c[-n_c:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg_c = model(xc)[0][-n_c:]
                cont_loss = F.cross_entropy(lg_c, yc[0], reduction="mean")

        # Aligned prose anchor (keeps base prose bpb intact!)
        p_batch = np.stack([prose_pool[rng.randrange(len(prose_pool))] for _ in range(4)])
        xp = torch.from_numpy(p_batch[:, :-1]).to(device)
        yp = torch.from_numpy(p_batch[:, 1:]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg_p = model(xp)
            prose_loss = F.cross_entropy(lg_p.view(-1, VOCAB), yp.view(-1))
            total_loss = 0.45 * rl_loss + 0.35 * cont_loss + 0.20 * prose_loss

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0 or step == steps:
            el = time.time() - t0
            print(f"RL step {step:4d}/{steps} | pos_hits={pos_updates}/{step} | r_max={float(r_arr.max()):+.2f} | prose={prose_loss.item():.3f} | {el:.1f}s", flush=True)

    f_st = eval_prose(model, tok, docs_st, device)
    f_wk = eval_prose(model, tok, docs_wk, device)
    f_math = eval_gsm8k_bpb(model, tok, te_pairs, run_js, device, lambda_tok, lambda_ms)
    print(f"\n[After RL] Prose Mean={0.5*(f_st+f_wk):.4f} (St={f_st:.4f}, Wk={f_wk:.4f})", flush=True)
    print(f"[After RL] GSM8K Math bpb: base={f_math['base_math_bpb']} -> eval={f_math['eval_math_bpb']} (Δ={f_math['delta_bpb']:+.4f}) | invoke={f_math['invoke_pct']}% valid={f_math['valid_js_pct']}% helped={f_math['helped_pct']}%", flush=True)
    for pf, ex_s, out_s, ct, d_bits in f_math["samples"]:
        print(f"  ...{pf!r} => <|eval|>{ex_s}<|end_eval|>->{out_s!r} | cont={ct!r} | Δbits={d_bits:+.2f}", flush=True)

    export_model(model, OUT_B7M)
    Path("/tmp/train_js_eval_rl_bpb.json").write_text(json.dumps({
        "before": {"prose": round(0.5 * (b_st + b_wk), 4), "gsm8k": b_math},
        "after": {"prose": round(0.5 * (f_st + f_wk), 4), "gsm8k": f_math},
    }, indent=2))


if __name__ == "__main__":
    main()
