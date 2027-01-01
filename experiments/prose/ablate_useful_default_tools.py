"""Benchmark of 4 Universal, High-Leverage Default Tools on a 4 MB W2A4 Monarch (T4):
  Universal Builtin Tools (fixed ~10 vocab tokens total, zero task-specific bloat):
    1. <|calc|> (1 ms)  : exact multi-step arithmetic / ratios / expressions
    2. <|code|> (5 ms)  : sandboxed Python micro-REPL (sort, count, sum, filter, string/list ops)
    3. <|kb|>   (5 ms)  : structured Entity-Attribute Fact KB (strictly unseen held-out entities!)
    4. <|grep|> (2 ms)  : exact in-context multi-record / log line scanner (solves needle recall)

Compares on matched 600 steps (50% real Stories+Wiki prose + 50% 4-tool episodes):
  D0: No-Tools Baseline (~4 MB W2A4 Monarch)
  D1: 4 Universal Default Tools (autonomous tool routing + real execution at test time, <|result|> masked)
  D2: D1 + 0-RTT B3 Same-Page Hybrid Engram (2 KB Hash + 2 KB c_{t-1} Monarch, 8.39 MB off-VRAM)

Evaluates on strictly disjoint held-out test sets (0% train/test overlap) + benchmark/test.json prose bpb.
"""

import ast
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from ablate_monarch_bigrams import MonarchPageOperator
from binlm_v6 import W2A4Linear
from binlm_v7_monarch import MonarchW2A4Linear
from binlm_v8_arch import (
    EngramGate,
    FastRMSNorm,
    Unified1PageEngramBank,
    _apply_rope,
    _precompute_rope,
    build_canonical_vocab_map,
    quant_w_2plane_ste_given_scale,
    wsd_lr_scale,
)
from binlm_v8_engram import evaluate_benchmark

DATA_DIR = Path("/home/ubuntu/prose-data")
BENCH_TEST = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json")

BASE_V = 8192
VOCAB_SIZE = 8224
SP = {
    "<|call|>": 8192,
    "<|calc|>": 8193,
    "<|code|>": 8194,
    "<|kb|>": 8195,
    "<|grep|>": 8196,
    "<|end_call|>": 8197,
    "<|result|>": 8198,
    "<|end_result|>": 8199,
    "<|ans|>": 8200,
    "<|eos|>": 8201,
}
TOOL_IDS = {
    "calc": SP["<|calc|>"],
    "code": SP["<|code|>"],
    "kb": SP["<|kb|>"],
    "grep": SP["<|grep|>"],
}
ID_TO_TOOL = {v: k for k, v in TOOL_IDS.items()}

# ---------------- Structured External Fact KB (Disjoint Train vs Held-Out Eval Entities!) ----------------

KB_TRAIN_ENTITIES = [
    ("mercury", 1, 88, 2440), ("venus", 2, 225, 6052), ("earth", 3, 365, 6371),
    ("mars", 4, 687, 3390), ("jupiter", 5, 4333, 69911), ("saturn", 6, 10759, 58232),
    ("helium", 2, 4, 4), ("lithium", 3, 7, 180), ("carbon", 6, 12, 3550),
    ("nitrogen", 7, 14, 77), ("oxygen", 8, 16, 90), ("neon", 10, 20, 27),
    ("sodium", 11, 23, 371), ("silicon", 14, 28, 1687), ("iron", 26, 56, 1811),
    ("copper", 29, 64, 1358), ("silver", 47, 108, 1235), ("gold", 79, 197, 1337),
    ("austin", 30, 97, 964), ("boston", 42, 71, 654), ("denver", 39, 105, 715),
    ("seattle", 47, 122, 737), ("miami", 25, 80, 442), ("chicago", 41, 87, 2746),
]
KB_EVAL_ENTITIES = [
    ("uranus", 7, 30687, 25362), ("neptune", 8, 60190, 24622), ("pluto", 9, 90560, 1188),
    ("boron", 5, 11, 2349), ("argon", 18, 40, 87), ("zinc", 30, 65, 693),
    ("tin", 50, 119, 505), ("lead", 82, 207, 601), ("cobalt", 27, 59, 1768),
    ("tokyo", 35, 139, 13960), ("paris", 48, 2, 2161), ("london", 51, 0, 8982),
    ("berlin", 52, 13, 3645), ("rome", 41, 12, 2873), ("madrid", 40, 3, 3223),
]
KB_FIELDS = ["code", "period", "metric"]
KB_STORE: dict[tuple[str, str], str] = {}
for name, f0, f1, f2 in KB_TRAIN_ENTITIES + KB_EVAL_ENTITIES:
    KB_STORE[(name, "code")] = str(f0)
    KB_STORE[(name, "period")] = str(f1)
    KB_STORE[(name, "metric")] = str(f2)

LOG_KEYS_TR = ["alpha", "beta", "gamma", "delta", "sigma", "omega", "nova", "atlas", "orion", "lyra", "vega", "draco", "titan", "amber", "jade", "quartz"]
LOG_KEYS_EV = ["zephyr", "cygnus", "cobalt", "kappa", "theta", "lambda", "epsilon", "zeta", "helios", "nexus", "prism", "vortex"]


# ---------------- Real Sandboxed Tool Executors ----------------

def exec_tool(tool_name: str, arg_str: str, context_lines: list[str] | None = None) -> str:
    arg = arg_str.strip()
    try:
        if tool_name == "calc":
            # Safe arithmetic AST evaluator
            node = ast.parse(arg, mode="eval")
            for n in ast.walk(node):
                if not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub)):
                    return "ERR"
            return str(int(eval(compile(node, "<calc>", "eval"), {"__builtins__": {}})))
        elif tool_name == "code":
            # Safe Python micro-REPL with pure builtins (sorted, sum, len, max, min, reversed)
            safe_env = {"__builtins__": {}, "sorted": sorted, "sum": sum, "len": len, "max": max, "min": min, "abs": abs}
            res = eval(arg, safe_env, {})
            if isinstance(res, list):
                return ",".join(str(x) for x in res)
            return str(res)
        elif tool_name == "kb":
            parts = [p.strip().lower() for p in arg.split("|")]
            if len(parts) == 2:
                return KB_STORE.get((parts[0], parts[1]), "NONE")
            return "NONE"
        elif tool_name == "grep":
            if not context_lines:
                return "NONE"
            pat = arg.lower()
            for ln in context_lines:
                if pat in ln.lower():
                    return ln.strip()
            return "NONE"
    except Exception:
        return "ERR"
    return "ERR"


# ---------------- Episode Generators (Strictly Disjoint Train / Eval) ----------------

def make_episode(tok: Tokenizer, rng: random.Random, tool_name: str, split: str = "train"):
    """Returns (prompt_str, tool_name, tool_arg, result_str, ans_str, context_lines)."""
    ctx_lines: list[str] = []
    if tool_name == "calc":
        lo, hi = (12, 74) if split == "train" else (75, 99)
        kind = rng.choice(["mul_add", "sub_mul", "three_sum"])
        if kind == "mul_add":
            a, b, c = rng.randint(lo, hi), rng.randint(11, 49), rng.randint(10, 99)
            expr = f"({a}*{b})+{c}"
            prompt = f"Q: compute ({a} * {b}) + {c}."
        elif kind == "sub_mul":
            a, b, c = rng.randint(lo, hi), rng.randint(11, 49), rng.randint(10, 99)
            expr = f"({a}*{b})-{c}"
            prompt = f"Q: compute ({a} * {b}) - {c}."
        else:
            a, b, c = rng.randint(lo * 10, hi * 10), rng.randint(100, 999), rng.randint(100, 999)
            expr = f"{a}+{b}+{c}"
            prompt = f"Q: sum {a} + {b} + {c}."
        res = exec_tool("calc", expr)
        return prompt, "calc", expr, res, res, ctx_lines

    elif tool_name == "code":
        lo, hi = (10, 69) if split == "train" else (70, 99)
        nums = [rng.randint(lo, hi) for _ in range(5)]
        op = rng.choice(["sort", "sum_even", "second_max", "range_span"])
        arr_s = "[" + ",".join(str(x) for x in nums) + "]"
        if op == "sort":
            prompt = f"Q: sort {arr_s}."
            expr = f"sorted({arr_s})"
        elif op == "sum_even":
            prompt = f"Q: sum even numbers in {arr_s}."
            expr = f"sum([x for x in {arr_s} if x%2==0])"
        elif op == "second_max":
            prompt = f"Q: second largest in {arr_s}."
            expr = f"sorted({arr_s})[-2]"
        else:
            prompt = f"Q: max minus min of {arr_s}."
            expr = f"max({arr_s})-min({arr_s})"
        res = exec_tool("code", expr)
        return prompt, "code", expr, res, res, ctx_lines

    elif tool_name == "kb":
        pool = KB_TRAIN_ENTITIES if split == "train" else KB_EVAL_ENTITIES
        ent = rng.choice(pool)[0]
        fld = rng.choice(KB_FIELDS)
        prompt = f"Q: what is the {fld} of {ent}?"
        arg = f"{ent}|{fld}"
        res = exec_tool("kb", arg)
        return prompt, "kb", arg, res, res, ctx_lines

    else:  # grep over 10-record log/table in context
        pool = LOG_KEYS_TR if split == "train" else LOG_KEYS_EV
        keys = rng.sample(pool, 10)
        vals = [rng.randint(100, 999) for _ in range(10)]
        ctx_lines = [f"{k}={v}" for k, v in zip(keys, vals)]
        tgt_i = rng.randrange(10)
        tgt_k, tgt_v = keys[tgt_i], vals[tgt_i]
        prompt = "LOGS: " + "; ".join(ctx_lines) + f" | Q: value for {tgt_k}?"
        arg = f"{tgt_k}="
        res = exec_tool("grep", arg, ctx_lines)
        return prompt, "grep", arg, res, str(tgt_v), ctx_lines


def encode_episode(tok: Tokenizer, ep, use_tools: bool):
    prompt, tool_name, arg, res, ans, _ = ep
    p_ids = tok.encode(prompt + " ").ids
    a_ids = [SP["<|ans|>"]] + tok.encode(ans).ids + [SP["<|eos|>"]]
    if use_tools:
        c_ids = [SP["<|call|>"], TOOL_IDS[tool_name]] + tok.encode(arg).ids + [SP["<|end_call|>"]]
        r_ids = [SP["<|result|>"]] + tok.encode(res).ids + [SP["<|end_result|>"]]
        seq = p_ids + c_ids + r_ids + a_ids
        # Mask prompt + <|result|> body so model only learns tool call + grounded answer!
        lm = [0] * len(p_ids) + [1] * len(c_ids) + [0] * len(r_ids) + [1] * len(a_ids)
    else:
        seq = p_ids + a_ids
        lm = [0] * len(p_ids) + [1] * len(a_ids)
    return seq, lm


# ---------------- Model (~4 MB W2A4 Monarch + optional B3 Engram) ----------------

class DefaultToolBlock(nn.Module):
    def __init__(self, d: int, h: int, kv_h: int, m: int, g: int, has_engram: bool = False):
        super().__init__()
        self.h, self.kv_h, self.hd = h, kv_h, d // h
        self.n1, self.n2 = FastRMSNorm(d), FastRMSNorm(d)
        self.qn, self.kn = FastRMSNorm(self.hd), FastRMSNorm(self.hd)
        self.wq = MonarchW2A4Linear(d, d, g)
        self.wk = W2A4Linear(d, kv_h * self.hd)
        self.wv = W2A4Linear(d, kv_h * self.hd)
        self.wo = MonarchW2A4Linear(d, d, g)
        self.w1 = MonarchW2A4Linear(d, m, g)
        self.w3 = MonarchW2A4Linear(d, m, g)
        self.w2 = MonarchW2A4Linear(m, d, g)
        self.engram_gate = EngramGate(512, d) if has_engram else None

    def forward(self, x, cos, sin, e_vec=None):
        if self.engram_gate is not None and e_vec is not None:
            x = self.engram_gate(x, e_vec)
        B, T, D = x.shape
        h_in = self.n1(x)
        q = self.qn(self.wq(h_in).view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.kn(self.wk(h_in).view(B, T, self.kv_h, self.hd)).transpose(1, 2)
        v = self.wv(h_in).view(B, T, self.kv_h, self.hd).transpose(1, 2)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.kv_h != self.h))
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.n2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))


class DefaultToolMonarchLM(nn.Module):
    def __init__(self, canon_map: torch.Tensor, use_b3: bool = False, d: int = 640, L: int = 8, h: int = 10, kv_h: int = 5, m: int = 1920, g: int = 4, max_t: int = 256):
        super().__init__()
        self.cfg = {"max_t": 160, "vocab": VOCAB_SIZE}
        self.emb = nn.Parameter(torch.empty(VOCAB_SIZE, d).normal_(0.0, 0.02))
        cos, sin = _precompute_rope(d // h, max_t)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        engram_layers = (1, 4) if use_b3 else ()
        if use_b3:
            cm = torch.cat([canon_map, torch.arange(canon_map.max().item() + 1, canon_map.max().item() + 1 + (VOCAB_SIZE - len(canon_map)))])
            self.engram_bank = Unified1PageEngramBank(cm, n_pages=2048, slots_per_page=128, head_dim=64, sparse_grad=False)
            self.monarch_op = MonarchPageOperator(cm, n_pages=2048, m_dim=128, groups=4)
            self.monarch_in = W2A4Linear(d, 128)
            self.monarch_out = W2A4Linear(128, d)
            self.monarch_norm = FastRMSNorm(d)
            self.monarch_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.engram_bank = None
            self.monarch_op = None
        self.blocks = nn.ModuleList([DefaultToolBlock(d, h, kv_h, m, g, has_engram=(i in engram_layers)) for i in range(L)])
        self.nf = FastRMSNorm(d)
        self.head = W2A4Linear(d, VOCAB_SIZE)

    def forward(self, ids: torch.Tensor, **kwargs) -> torch.Tensor:
        T = ids.shape[1]
        with torch.no_grad():
            s = self.emb.abs().mean().clamp(min=1e-4)
        x = quant_w_2plane_ste_given_scale(F.embedding(ids, self.emb), s) * (s / 1.5)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        e_vec = self.engram_bank.lookup(ids) if self.engram_bank is not None else None
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, e_vec=e_vec)
            if self.monarch_op is not None and i == 2:
                u = self.monarch_in(self.monarch_norm(x))
                y = self.monarch_op.apply_page(ids, u)
                x = x + self.monarch_gate * self.monarch_out(y)
        return self.head(self.nf(x))


@torch.no_grad()
def greedy_until(model, prefix: list[int], stop_id: int, max_new: int, device) -> list[int]:
    cur = list(prefix)
    out = []
    for _ in range(max_new):
        x = torch.tensor([cur[-160:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            nxt = int(model(x)[0, -1].argmax().item())
        out.append(nxt)
        cur.append(nxt)
        if nxt == stop_id:
            break
    return out


@torch.no_grad()
def eval_all_tools(model, tok: Tokenizer, use_tools: bool, device):
    """End-to-end autonomous evaluation: model generates tool call, real tool executes, model generates final answer!"""
    model.eval()
    rng = random.Random(77777)
    per_tool = {}
    route_ok, route_tot = 0, 0
    for tname in ("calc", "code", "kb", "grep"):
        ok = 0
        n_ep = 40
        tot_nll, tot_bytes = 0.0, 0
        for _ in range(n_ep):
            ep = make_episode(tok, rng, tname, split="eval")
            prompt, _, _, _, gold_ans, ctx_lines = ep
            p_ids = tok.encode(prompt + " ").ids
            ans_toks = tok.encode(gold_ans).ids
            tot_bytes += max(1, len(gold_ans.encode("utf-8")))

            if use_tools:
                # 1. Autonomously decode tool call: <|call|> <|tool|> arg... <|end_call|>
                call_out = greedy_until(model, p_ids, SP["<|end_call|>"], max_new=36, device=device)
                route_tot += 1
                if len(call_out) >= 3 and call_out[0] == SP["<|call|>"] and call_out[1] in ID_TO_TOOL:
                    pred_tool = ID_TO_TOOL[call_out[1]]
                    if pred_tool == tname:
                        route_ok += 1
                    arg_ids = [t for t in call_out[2:] if t < BASE_V]
                    arg_str = tok.decode(arg_ids)
                    real_res = exec_tool(pred_tool, arg_str, ctx_lines)
                else:
                    real_res = "ERR"
                r_ids = [SP["<|result|>"]] + tok.encode(real_res).ids + [SP["<|end_result|>"]]
                ctx = p_ids + call_out + r_ids + [SP["<|ans|>"]]
            else:
                ctx = p_ids + [SP["<|ans|>"]]

            # Score exact answer NLL (target bytes) & greedy exact-match including terminating <|eos|>!
            ans_eos = ans_toks + [SP["<|eos|>"]]
            full = ctx + ans_eos
            x = torch.tensor([full[-160:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(x)[0].float()
            L_e = len(ans_eos)
            ans_lg = lg[-L_e:]
            tot_nll += F.cross_entropy(ans_lg[:-1], torch.tensor(ans_toks, device=device), reduction="sum").item()
            if ans_lg.argmax(dim=-1).tolist() == ans_eos:
                ok += 1

        per_tool[tname] = {
            "acc": round(100.0 * ok / n_ep, 1),
            "ans_bpb": round(tot_nll / (tot_bytes * math.log(2)), 4),
        }
    return {
        "per_tool": per_tool,
        "mean_acc": round(float(np.mean([v["acc"] for v in per_tool.values()])), 1),
        "mean_ans_bpb": round(float(np.mean([v["ans_bpb"] for v in per_tool.values()])), 4),
        "route_acc": round(100.0 * route_ok / max(1, route_tot), 1) if use_tools else 0.0,
    }


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    stories = np.memmap(DATA_DIR / "bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    # Pre-generate 3200 training episodes (800 per tool, strictly train split) for zero CPU bottleneck!
    rng_tr = random.Random(42)
    ep_pool = [make_episode(tok, rng_tr, t, split="train") for t in ("calc", "code", "kb", "grep") for _ in range(800)]
    encoded_no = [encode_episode(tok, ep, use_tools=False) for ep in ep_pool]
    encoded_yes = [encode_episode(tok, ep, use_tools=True) for ep in ep_pool]

    configs = [
        ("D0_no_tools",      {"tools": False, "b3": False}),
        ("D1_4_def_tools",   {"tools": True,  "b3": False}),
        ("D2_tools_plus_B3", {"tools": True,  "b3": True}),
    ]
    results = []
    steps, B, T = 600, 32, 160
    offs = np.arange(T + 1)[None, :]

    for name, cfg in configs:
        torch.manual_seed(42)
        np.random.seed(42)
        rng_np = np.random.default_rng(42)
        rng_py = random.Random(42)
        model = DefaultToolMonarchLM(canon_map, use_b3=cfg["b3"]).to(device)
        core_p, emb_p, mem_p = [], [], []
        for pn, p in model.named_parameters():
            if "engram_bank." in pn or "monarch_op." in pn:
                mem_p.append(p)
            elif pn == "emb":
                emb_p.append(p)
            else:
                core_p.append(p)
        groups = [
            {"params": core_p, "lr": 1.8e-3, "weight_decay": 0.01},
            {"params": emb_p,  "lr": 1.8e-3, "weight_decay": 0.0},
        ]
        if mem_p:
            groups.append({"params": mem_p, "lr": 9.0e-3, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
        scaler = torch.amp.GradScaler("cuda")
        pool = encoded_yes if cfg["tools"] else encoded_no

        t0 = time.time()
        for step in range(1, steps + 1):
            model.train()
            sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.20, min_scale=0.05)
            opt.param_groups[0]["lr"] = 1.8e-3 * sc
            opt.param_groups[1]["lr"] = 1.8e-3 * sc
            if mem_p:
                opt.param_groups[2]["lr"] = 9.0e-3 * sc

            x_np = np.zeros((B, T), dtype=np.int64)
            y_np = np.full((B, T), -100, dtype=np.int64)
            # 50% prose (Stories + Wiki)
            s1 = rng_np.integers(0, len(stories) - T - 1, size=8)
            s2 = rng_np.integers(0, len(wiki) - T - 1, size=8)
            prose_arr = np.concatenate([stories[s1[:, None] + offs], wiki[s2[:, None] + offs]], axis=0).astype(np.int64)
            x_np[:16] = prose_arr[:, :-1]
            y_np[:16] = prose_arr[:, 1:]
            # 50% 4-tool episodes
            for i in range(16, B):
                seq, lm = rng_py.choice(pool)
                L = min(len(seq), T + 1)
                x_np[i, : L - 1] = seq[: L - 1]
                for t in range(L - 1):
                    if lm[t + 1] == 1:
                        y_np[i, t] = seq[t + 1]

            x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x).reshape(-1, VOCAB_SIZE).float(), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        dt = time.time() - t0
        prose = evaluate_benchmark(model, tok, BENCH_TEST, device)
        ev = eval_all_tools(model, tok, use_tools=cfg["tools"], device=device)
        row = {"name": name, "sec": round(dt, 1), "prose": prose, **ev}
        results.append(row)
        pt = ev["per_tool"]
        print(
            f"[{name:16s}] Prose={prose['mean']:.4f} | Route={ev['route_acc']:5.1f}% | "
            f"MEAN Acc={ev['mean_acc']:5.1f}% (ans_bpb={ev['mean_ans_bpb']:.3f}) | "
            f"calc={pt['calc']['acc']:5.1f}% code={pt['code']['acc']:5.1f}% kb={pt['kb']['acc']:5.1f}% grep={pt['grep']['acc']:5.1f}% ({dt:.1f}s)",
            flush=True,
        )
        Path("/tmp/ablate_useful_default_tools.json").write_text(json.dumps(results, indent=2))
    print("\nUSEFUL DEFAULT TOOLS DONE -> /tmp/ablate_useful_default_tools.json")


if __name__ == "__main__":
    main()
