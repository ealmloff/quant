"""Unified <|eval|> (CodeAct) Default Tool Benchmark on 4MB W2A4 Monarch + B3:

Tests Evan's question: "can we just do eval? is that enough?"
ONE universal builtin tool token (<|eval|>) executing sandboxed Python with:
  - arithmetic (subsumes calc)
  - list/string/aggregation Python expressions (subsumes code)
  - `ctx` bound to the input prompt/records (subsumes grep via Python comprehensions)
  - `kb(entity, field)` bound as a host function inside the sandbox (subsumes structured KB)

Fixed structural vocab (only 6 tokens total, zero per-tool vocab bloat):
  <|eval|>, <|end_eval|>, <|result|>, <|end_result|>, <|ans|>, <|eos|>

Compares:
  E0: No tools (4MB W2A4 Monarch baseline)
  E1: Unified <|eval|> (masked <|result|> loss, 100% autonomous decoding & execution)
  E2: Unified <|eval|> + 0-RTT B3 Same-Page Hybrid Engram (2KB Hash + 2KB Monarch)
"""

import ast
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import W2A4Linear
from binlm_v7_monarch import MonarchW2A4Linear
from binlm_v8_arch import (
    EngramGate,
    FastRMSNorm,
    MonarchPageOperator,
    Unified1PageEngramBank,
    build_canonical_vocab_map,
    wsd_lr_scale,
)

DATA_DIR = Path("/home/ubuntu/prose-data/bpe8k")
BENCH_JSON = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json")

# Only 6 structural tokens total (1 universal builtin: <|eval|>)
SP = {
    "<|eval|>": 8192,
    "<|end_eval|>": 8193,
    "<|result|>": 8194,
    "<|end_result|>": 8195,
    "<|ans|>": 8196,
    "<|eos|>": 8197,
}
VOCAB = 8200

KB_STORE = {
    "mercury": {"moons": "0", "type": "rocky", "orbit": "88"},
    "venus": {"moons": "0", "type": "rocky", "orbit": "225"},
    "earth": {"moons": "1", "type": "rocky", "orbit": "365"},
    "mars": {"moons": "2", "type": "rocky", "orbit": "687"},
    "jupiter": {"moons": "95", "type": "gas", "orbit": "4333"},
    "saturn": {"moons": "146", "type": "gas", "orbit": "10759"},
    "titan": {"moons": "0", "type": "moon", "orbit": "16"},
    "europa": {"moons": "0", "type": "moon", "orbit": "4"},
    "paris": {"country": "France", "pop": "2161", "river": "Seine"},
    "tokyo": {"country": "Japan", "pop": "13960", "river": "Sumida"},
    "cairo": {"country": "Egypt", "pop": "9540", "river": "Nile"},
    "lima": {"country": "Peru", "pop": "9752", "river": "Rimac"},
    "oslo": {"country": "Norway", "pop": "697", "river": "Akerselva"},
    "rome": {"country": "Italy", "pop": "2873", "river": "Tiber"},
    "iron": {"symbol": "Fe", "num": "26", "state": "solid"},
    "gold": {"symbol": "Au", "num": "79", "state": "solid"},
    "neon": {"symbol": "Ne", "num": "10", "state": "gas"},
    "zinc": {"symbol": "Zn", "num": "30", "state": "solid"},
    "uranus": {"moons": "28", "type": "ice", "orbit": "30687"},
    "neptune": {"moons": "16", "type": "ice", "orbit": "60190"},
    "pluto": {"moons": "5", "type": "dwarf", "orbit": "90560"},
    "bern": {"country": "Switzerland", "pop": "134", "river": "Aare"},
    "seoul": {"country": "Korea", "pop": "9776", "river": "Han"},
    "lead": {"symbol": "Pb", "num": "82", "state": "solid"},
    "silver": {"symbol": "Ag", "num": "47", "state": "solid"},
    "argon": {"symbol": "Ar", "num": "18", "state": "gas"},
}
KB_TRAIN = [
    "mercury", "venus", "earth", "mars", "jupiter", "saturn", "titan", "europa",
    "paris", "tokyo", "cairo", "lima", "oslo", "rome", "iron", "gold", "neon", "zinc",
]
KB_EVAL = ["uranus", "neptune", "pluto", "bern", "seoul", "lead", "silver", "argon"]

LOG_KEYS_TR = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "kappa", "nova", "pulse", "quark", "nexus"]
LOG_KEYS_EV = ["zephyr", "cygnus", "orion", "lyra", "vega", "draco", "hydra", "cetus"]

_SAFE_BUILTINS = {
    "sum": sum, "len": len, "min": min, "max": max, "sorted": sorted,
    "abs": abs, "round": round, "int": int, "float": float, "str": str,
    "list": list, "set": set, "dict": dict, "range": range, "enumerate": enumerate, "zip": zip,
}


def _host_kb(entity: str, field: str) -> str:
    return KB_STORE.get(str(entity).strip().lower(), {}).get(str(field).strip().lower(), "NOT_FOUND")


def run_eval_sandbox(expr: str, ctx: str = "") -> str:
    """Safe sandboxed Python expression evaluator with `ctx` and `kb(e, f)` in scope."""
    expr = expr.strip()
    if not expr or len(expr) > 160 or "__" in expr or "import" in expr:
        return "ERR"
    try:
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Lambda)):
                return "ERR"
        res = eval(
            compile(tree, "<eval>", "eval"),
            {"__builtins__": _SAFE_BUILTINS, "ctx": ctx, "kb": _host_kb, "re": re},
            {},
        )
        return str(res)[:80]
    except Exception:
        return "ERR"


def make_episode(rng: random.Random, task_kind: str, split: str) -> dict:
    """Every task uses the EXACT same <|eval|> interface (arithmetic, list code, ctx grep, kb())."""
    if task_kind == "calc":
        lo, hi = (11, 74) if split == "train" else (75, 99)
        a, b, c = rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(10, 99)
        op = rng.choice(["+", "-"])
        expr = f"({a}*{b}){op}{c}"
        prompt = f"Q: Compute {expr} ="
        ctx = prompt
        ans = run_eval_sandbox(expr, ctx)
        return {"kind": "calc", "prompt": prompt, "ctx": ctx, "expr": expr, "res": ans, "ans": ans}

    if task_kind == "code":
        lo, hi = (10, 69) if split == "train" else (70, 99)
        nums = [rng.randint(lo, hi) for _ in range(rng.randint(4, 6))]
        sub = rng.choice(["sort", "sum_even", "range"])
        if sub == "sort":
            prompt = f"Q: Sort {nums} ascending."
            expr = f"sorted({nums})"
        elif sub == "sum_even":
            prompt = f"Q: Sum even numbers in {nums}."
            expr = f"sum(x for x in {nums} if x%2==0)"
        else:
            prompt = f"Q: Max minus min of {nums}."
            expr = f"max({nums})-min({nums})"
        ctx = prompt
        ans = run_eval_sandbox(expr, ctx)
        return {"kind": "code", "prompt": prompt, "ctx": ctx, "expr": expr, "res": ans, "ans": ans}

    if task_kind == "kb":
        # Note: in eval split, test both unseen entities and unseen fields via kb(e, f)
        ent = rng.choice(KB_TRAIN if split == "train" else KB_EVAL)
        field = rng.choice(list(KB_STORE[ent].keys()))
        prompt = f"Q: What is the {field} of {ent}?"
        expr = f"kb('{ent}','{field}')"
        ctx = prompt
        ans = run_eval_sandbox(expr, ctx)
        return {"kind": "kb", "prompt": prompt, "ctx": ctx, "expr": expr, "res": ans, "ans": ans}

    # grep via ctx: scan structured records in `ctx` with a 1-line Python expression!
    pool = LOG_KEYS_TR if split == "train" else LOG_KEYS_EV
    n_rec = 8
    chosen = rng.sample(pool, k=min(n_rec, len(pool)))
    lines = [f"{k}={rng.randint(100, 999)}" for k in chosen]
    target = rng.choice(chosen)
    ctx = "\n".join(lines)
    prompt = f"Logs:\n{ctx}\nQ: Value of {target}?"
    expr = f"dict(l.split('=') for l in ctx.splitlines())['{target}']"
    ans = run_eval_sandbox(expr, ctx)
    return {"kind": "grep", "prompt": prompt, "ctx": ctx, "expr": expr, "res": ans, "ans": ans}


def encode_episode(tok: Tokenizer, ep: dict, use_eval: bool) -> tuple[list[int], list[int]]:
    p_ids = tok.encode(ep["prompt"]).ids
    a_ids = tok.encode(" " + ep["ans"]).ids + [SP["<|eos|>"]]
    if not use_eval:
        ids = p_ids + [SP["<|ans|>"]] + a_ids
        mask = [0] * len(p_ids) + [1] * (1 + len(a_ids))
        return ids[:161], mask[:161]
    e_ids = [SP["<|eval|>"]] + tok.encode(ep["expr"]).ids + [SP["<|end_eval|>"]]
    r_ids = [SP["<|result|>"]] + tok.encode(ep["res"]).ids + [SP["<|end_result|>"]]
    ids = p_ids + e_ids + r_ids + [SP["<|ans|>"]] + a_ids
    mask = [0] * len(p_ids) + [1] * len(e_ids) + [0] * len(r_ids) + [1] * (1 + len(a_ids))
    return ids[:161], mask[:161]


class EvalBlock(nn.Module):
    def __init__(self, d: int, h: int, kv_h: int, m: int, g: int = 4, use_eng: bool = False, e_dim: int = 256):
        super().__init__()
        self.h, self.kv_h, self.hd = h, kv_h, d // h
        self.n1 = FastRMSNorm(d)
        self.qkv = MonarchW2A4Linear(d, d + 2 * kv_h * self.hd, groups=g)
        self.qn, self.kn = FastRMSNorm(self.hd), FastRMSNorm(self.hd)
        self.o = MonarchW2A4Linear(d, d, groups=g)
        self.n2 = FastRMSNorm(d)
        self.up = MonarchW2A4Linear(d, 2 * m, groups=g)
        self.dn = MonarchW2A4Linear(m, d, groups=g)
        self.engram_gate = EngramGate(e_dim, d) if use_eng else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, e_vec: torch.Tensor | None = None):
        B, T, D = x.shape
        if self.engram_gate is not None and e_vec is not None:
            x = self.engram_gate(x, e_vec)
        qkv = self.qkv(self.n1(x))
        kvd = self.kv_h * self.hd
        q = self.qn(qkv[..., :D].view(B, T, self.h, self.hd).transpose(1, 2))
        k = self.kn(qkv[..., D : D + kvd].view(B, T, self.kv_h, self.hd).transpose(1, 2))
        v = qkv[..., D + kvd :].view(B, T, self.kv_h, self.hd).transpose(1, 2)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q = torch.cat((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1)
        k = torch.cat((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1)
        if self.kv_h != self.h:
            rep = self.h // self.kv_h
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        u1, u2 = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.dn(F.silu(u1) * u2)


class UnifiedEvalMonarchLM(nn.Module):
    def __init__(self, canon_map: torch.Tensor, d: int = 640, L: int = 8, h: int = 10, kv_h: int = 5, m: int = 1920, g: int = 4, use_b3: bool = False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        nn.init.uniform_(self.emb.weight, -0.08, 0.08)
        hd = d // h
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        fr = torch.outer(torch.arange(164, dtype=torch.float32), inv_f)
        self.register_buffer("cos", fr.cos()[None, None], persistent=False)
        self.register_buffer("sin", fr.sin()[None, None], persistent=False)
        self.engram_bank = Unified1PageEngramBank(canon_map, n_pages=2048, slots_per_page=256, head_dim=32, sparse_grad=False) if use_b3 else None
        self.monarch_op = MonarchPageOperator(canon_map, n_pages=2048, d_op=128, g=4, sparse_grad=False) if use_b3 else None
        if use_b3:
            self.monarch_norm = FastRMSNorm(d)
            self.monarch_in = W2A4Linear(d, 128)
            self.monarch_out = W2A4Linear(128, d)
            self.monarch_gate = nn.Parameter(torch.tensor(0.25))
        self.blocks = nn.ModuleList([EvalBlock(d, h, kv_h, m, g, use_eng=(use_b3 and i in (1, 5)), e_dim=256) for i in range(L)])
        self.nf = FastRMSNorm(d)
        self.head = W2A4Linear(d, VOCAB)
        self.hb = nn.Parameter(torch.zeros(VOCAB))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        s = self.emb.weight.detach().abs().mean().clamp(min=1e-4)
        w = self.emb(ids)
        wn = w / s
        q = torch.where(wn >= 0.0, torch.where(wn >= 1.0, 3.0, 1.0), torch.where(wn < -1.0, -3.0, -1.0))
        wc = wn.clamp(-2.0, 2.0) * 1.5
        x = (q + (wc - wc.detach())) * (s / 1.5)
        e_vec = self.engram_bank.lookup(ids.clamp(max=8191)) if self.engram_bank is not None else None
        cos, sin = self.cos[:, :, :T].to(x.dtype), self.sin[:, :, :T].to(x.dtype)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, e_vec=e_vec)
            if self.monarch_op is not None and i == 2:
                y = self.monarch_op.apply_page(ids.clamp(max=8191), self.monarch_in(self.monarch_norm(x)))
                x = x + self.monarch_gate * self.monarch_out(y)
        return self.head(self.nf(x)) + self.hb.to(x.dtype)


@torch.no_grad()
def eval_prose(model, tok, docs, device):
    model.eval()
    nll, tb = 0.0, 0
    for text in docs:
        ids = tok.encode(text).ids
        if len(ids) < 8:
            continue
        tb += max(1, len(tok.decode(ids[1:]).encode("utf-8")))
        for st in range(0, len(ids) - 1, 160):
            ch = ids[st : st + 161]
            if len(ch) < 2:
                continue
            x = torch.tensor([ch[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ch[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                nll += F.cross_entropy(model(x).float().view(-1, VOCAB), y.view(-1), reduction="sum").item()
    return nll / (tb * math.log(2))


@torch.no_grad()
def eval_unified(model, tok, eval_eps: dict[str, list[dict]], use_eval: bool, device):
    model.eval()
    out = {}
    for kind, eps in eval_eps.items():
        ok, invoked, valid_exec, tot_nll, tot_b = 0, 0, 0, 0.0, 0
        for ep in eps:
            p_ids = tok.encode(ep["prompt"]).ids
            ans_toks = tok.encode(" " + ep["ans"]).ids
            ans_eos = ans_toks + [SP["<|eos|>"]]
            tot_b += max(1, len((" " + ep["ans"]).encode("utf-8")))
            if use_eval:
                cur = list(p_ids)
                gen = []
                for _ in range(44):
                    xp = torch.tensor([cur[-160:]], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        nxt = int(model(xp)[0, -1].float().argmax().item())
                    gen.append(nxt)
                    cur.append(nxt)
                    if nxt == SP["<|end_eval|>"] or (len(gen) == 1 and nxt != SP["<|eval|>"]):
                        break
                if gen and gen[0] == SP["<|eval|>"]:
                    invoked += 1
                    expr = tok.decode([t for t in gen[1:] if t < 8192]).strip()
                    res = run_eval_sandbox(expr, ep["ctx"])
                    if res != "ERR":
                        valid_exec += 1
                    r_ids = [SP["<|result|>"]] + tok.encode(res).ids + [SP["<|end_result|>"]]
                    ctx_ids = p_ids + gen + r_ids + [SP["<|ans|>"]]
                else:
                    ctx_ids = p_ids + [SP["<|ans|>"]]
            else:
                ctx_ids = p_ids + [SP["<|ans|>"]]

            full = ctx_ids + ans_eos
            x = torch.tensor([full[-160:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(x)[0].float()
            ans_lg = lg[-len(ans_eos):]
            tot_nll += F.cross_entropy(ans_lg[:-1], torch.tensor(ans_toks, device=device), reduction="sum").item()
            if ans_lg.argmax(dim=-1).tolist() == ans_eos:
                ok += 1
        n = len(eps)
        out[kind] = {
            "acc": round(100.0 * ok / n, 1),
            "invoke_pct": round(100.0 * invoked / n, 1),
            "exec_ok_pct": round(100.0 * valid_exec / n, 1),
            "ans_bpb": round(tot_nll / (tot_b * math.log(2)), 4),
        }
    return out


def run_variant(name: str, use_eval: bool, use_b3: bool, tok, canon_map, st_arr, wk_arr, eval_eps, docs, device, steps: int = 600):
    torch.manual_seed(42)
    rng = random.Random(100)
    tr_eps = [encode_episode(tok, make_episode(rng, k, "train"), use_eval) for k in ("calc", "code", "kb", "grep") for _ in range(1500)]
    rng.shuffle(tr_eps)

    model = UnifiedEvalMonarchLM(canon_map, use_b3=use_b3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    n_st, n_wk = len(st_arr) - 165, len(wk_arr) - 165

    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step, steps)
        for pg in opt.param_groups:
            pg["lr"] = 2.5e-3 * sc
        xs, ys, ms = [], [], []
        for _ in range(12):
            arr = st_arr if rng.random() < 0.5 else wk_arr
            i = rng.randint(0, (n_st if arr is st_arr else n_wk) - 1)
            seq = arr[i : i + 161].astype(np.int64)
            xs.append(seq[:-1]); ys.append(seq[1:]); ms.append(np.ones(160, dtype=np.float32))
        for _ in range(20):
            seq, msk = tr_eps[rng.randrange(len(tr_eps))]
            L = len(seq)
            p = np.zeros(161, dtype=np.int64); p[:L] = seq
            mm = np.zeros(161, dtype=np.float32); mm[:L] = msk
            xs.append(p[:-1]); ys.append(p[1:]); ms.append(mm[1:])

        bx = torch.from_numpy(np.stack(xs)).to(device)
        by = torch.from_numpy(np.stack(ys)).to(device)
        bm = torch.from_numpy(np.stack(ms)).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(bx)
            per = F.cross_entropy(lg.view(-1, VOCAB), by.view(-1), reduction="none").view_as(bm)
            loss = (per * bm).sum() / bm.sum().clamp(min=1.0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    el = time.time() - t0
    prose = 0.5 * (eval_prose(model, tok, docs["stories"], device) + eval_prose(model, tok, docs["wiki"], device))
    res = eval_unified(model, tok, eval_eps, use_eval, device)
    mean_acc = sum(v["acc"] for v in res.values()) / 4.0
    print(
        f"[{name:16s}] Prose={prose:.4f} | MEAN={mean_acc:5.1f}% | "
        f"calc={res['calc']['acc']:5.1f}% code={res['code']['acc']:5.1f}% "
        f"kb={res['kb']['acc']:5.1f}% grep={res['grep']['acc']:5.1f}% "
        f"(exec_ok: calc={res['calc']['exec_ok_pct']:.0f}% code={res['code']['exec_ok_pct']:.0f}% "
        f"kb={res['kb']['exec_ok_pct']:.0f}% grep={res['grep']['exec_ok_pct']:.0f}%) ({el:.1f}s)",
        flush=True,
    )
    return {"name": name, "prose_bpb": round(prose, 4), "mean_acc": round(mean_acc, 1), "per_task": res, "sec": round(el, 1)}


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    st_arr = np.memmap(DATA_DIR / "stories.u16", dtype=np.uint16, mode="r")
    wk_arr = np.memmap(DATA_DIR / "wiki.u16", dtype=np.uint16, mode="r")
    bench = json.loads(BENCH_JSON.read_text())
    docs = {
        "stories": [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10],
        "wiki": [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10],
    }

    rng_ev = random.Random(999)
    eval_eps = {k: [make_episode(rng_ev, k, "eval") for _ in range(40)] for k in ("calc", "code", "kb", "grep")}

    results = []
    for name, use_eval, use_b3 in [
        ("E0_no_tools", False, False),
        ("E1_unified_eval", True, False),
        ("E2_eval_plus_B3", True, True),
    ]:
        results.append(run_variant(name, use_eval, use_b3, tok, canon_map, st_arr, wk_arr, eval_eps, docs, device))
    Path("/tmp/ablate_unified_eval.json").write_text(json.dumps(results, indent=2))
    print("\nUNIFIED EVAL DONE -> /tmp/ablate_unified_eval.json", flush=True)


if __name__ == "__main__":
    main()
