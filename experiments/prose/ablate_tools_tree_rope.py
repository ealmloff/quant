"""Track 1 One-Change-at-a-Time Ablations (~4 MB W2A4 Monarch on T4):
  T0: Flat 1D JSON baseline (causal RoPE, raw JSON strings, full-sequence loss)
  T1: + Atomic tool tokens (dedicated tokens replacing JSON boilerplate)
  T2: + <|result|> / <|doc|> loss masking (ignore_index=-100 on external spans)
  T3: + Tree-RoPE (pos=tree_depth) + Fork-Join attention mask + branch_id emb
  T4: + Programmatic Stage-1 multi-doc/calc pseudo-tool pretraining mix
  T5: + B3 Same-Page Hybrid Engram (2 KB Hash + 2 KB c_{t-1} Monarch, 8.39 MB)

Evaluated on:
  - Held-out prose test.json (Stories + Wiki bpb)
  - Held-out structured tool-call exact match (exact tool + args)
  - Held-out K=2, 4, 8 parallel-branch synthesis accuracy
  - Order/position sensitivity on K=4 & K=8 branches (flip rate + logp std across permutations)
"""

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
from binlm_v7_monarch import MonarchW2A4Linear, _fused_swiglu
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

# Base BPE vocab is 8192; add 32 atomic special tokens [8192..8223] -> V=8224 (divisible by 32)
BASE_V = 8192
VOCAB_SIZE = 8224
SPECIAL_NAMES = [
    "<|call|>", "<|end_call|>", "<|result|>", "<|end_result|>",
    "<|fork|>", "<|branch|>", "<|join|>", "<|ans|>", "<|eos|>",
    "<|arg_a|>", "<|arg_b|>", "<|arg_q|>", "<|arg_k|>",
    "<|tool:search|>", "<|tool:calc|>", "<|tool:sql|>", "<|tool:fetch|>",
    "<|tool:convert|>", "<|tool:code|>", "<|tool:weather|>", "<|tool:schedule|>",
]
SP = {name: BASE_V + i for i, name in enumerate(SPECIAL_NAMES)}
TOOLS = ["search", "calc", "sql", "fetch", "convert", "code", "weather", "schedule"]

ENTITIES = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "kappa",
    "lambda", "sigma", "omega", "orion", "lyra", "vega", "draco", "cygnus",
    "atlas", "nova", "titan", "zephyr", "cobalt", "amber", "quartz", "jade",
]
METRICS = ["score", "price", "count", "rate", "mass", "depth", "power", "speed"]
CITIES = ["austin", "boston", "denver", "miami", "seattle", "chicago", "tokyo", "paris"]
UNITS = ["km", "mi", "kg", "lb", "c", "f", "ms", "gb"]


# ---------------- Tree-RoPE + Fork-Join W2A4 Monarch Model ----------------

class TreeMonarchBlock(nn.Module):
    def __init__(self, d: int, h: int, kv_h: int, m: int, g: int, has_engram: bool = False):
        super().__init__()
        self.h = h
        self.kv_h = kv_h
        self.hd = d // h
        self.n1 = FastRMSNorm(d)
        self.n2 = FastRMSNorm(d)
        self.qn = FastRMSNorm(self.hd)
        self.kn = FastRMSNorm(self.hd)
        self.wq = MonarchW2A4Linear(d, d, g)
        self.wk = W2A4Linear(d, kv_h * self.hd)
        self.wv = W2A4Linear(d, kv_h * self.hd)
        self.wo = MonarchW2A4Linear(d, d, g)
        self.w1 = MonarchW2A4Linear(d, m, g)
        self.w3 = MonarchW2A4Linear(d, m, g)
        self.w2 = MonarchW2A4Linear(m, d, g)
        self.engram_gate = EngramGate(512, d) if has_engram else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        e_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.engram_gate is not None and e_vec is not None:
            x = self.engram_gate(x, e_vec)
        B, T, D = x.shape
        h_in = self.n1(x)
        q = self.qn(self.wq(h_in).view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.kn(self.wk(h_in).view(B, T, self.kv_h, self.hd)).transpose(1, 2)
        v = self.wv(h_in).view(B, T, self.kv_h, self.hd).transpose(1, 2)
        # cos, sin: [B, 1, T, hd/2] (per-token tree_depth) or [1, 1, T, hd/2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.kv_h != self.h))
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=(self.kv_h != self.h))
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class TreeToolMonarchLM(nn.Module):
    def __init__(
        self,
        canon_map: torch.Tensor,
        use_tree_rope: bool = False,
        use_b3_engram: bool = False,
        d: int = 640,
        L: int = 8,
        h: int = 10,
        kv_h: int = 5,
        m: int = 1920,
        g: int = 4,
        max_t: int = 256,
    ):
        super().__init__()
        self.d = d
        self.cfg = {"max_t": 160, "vocab": VOCAB_SIZE}
        self.use_tree_rope = use_tree_rope
        self.use_b3_engram = use_b3_engram
        self.emb = nn.Parameter(torch.empty(VOCAB_SIZE, d).normal_(0.0, 0.02))
        self.branch_emb = nn.Embedding(16, d) if use_tree_rope else None
        if self.branch_emb is not None:
            nn.init.normal_(self.branch_emb.weight, 0.0, 0.01)

        cos, sin = _precompute_rope(d // h, max_t)
        self.register_buffer("rope_cos", cos.squeeze(0).squeeze(0), persistent=False)  # [max_t, hd/2]
        self.register_buffer("rope_sin", sin.squeeze(0).squeeze(0), persistent=False)

        engram_layers = (1, 4) if use_b3_engram else ()
        if use_b3_engram:
            # Pad canon_map for special tokens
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

        self.blocks = nn.ModuleList([
            TreeMonarchBlock(d, h, kv_h, m, g, has_engram=(i in engram_layers))
            for i in range(L)
        ])
        self.nf = FastRMSNorm(d)
        self.head = W2A4Linear(d, VOCAB_SIZE)

    def forward(
        self,
        ids: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        branch_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        B, T = ids.shape
        with torch.no_grad():
            emb_s = self.emb.abs().mean().clamp(min=1e-4)
        e_raw = F.embedding(ids, self.emb)
        x = quant_w_2plane_ste_given_scale(e_raw, emb_s) * (emb_s / 1.5)
        if self.use_tree_rope:
            br = branch_ids if branch_ids is not None else torch.zeros_like(ids)
            x = x + self.branch_emb(br)

        if self.use_tree_rope and pos_ids is not None:
            cos = self.rope_cos[pos_ids].unsqueeze(1).to(x.dtype)  # [B, 1, T, hd/2]
            sin = self.rope_sin[pos_ids].unsqueeze(1).to(x.dtype)
            mask = attn_mask
        else:
            cos = self.rope_cos[:T][None, None, :, :].to(x.dtype)
            sin = self.rope_sin[:T][None, None, :, :].to(x.dtype)
            mask = None

        br_mask = None
        if self.use_tree_rope and branch_ids is not None and (self.engram_bank is not None or self.monarch_op is not None):
            # Mask Engram/Monarch outputs at the first 2 tokens of each parallel branch so c_{t-1}/c_{t-2} never read across sibling branches
            br_prev = F.pad(branch_ids[:, :-1], (1, 0), value=0)
            b0 = (branch_ids != br_prev) & (branch_ids > 0)
            b1 = F.pad(b0[:, :-1], (1, 0), value=False)
            br_mask = (~(b0 | b1)).unsqueeze(-1)
        e_vec = self.engram_bank.lookup(ids) if self.engram_bank is not None else None
        if e_vec is not None and br_mask is not None:
            e_vec = e_vec * br_mask.to(e_vec.dtype)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, attn_mask=mask, e_vec=e_vec)
            if self.monarch_op is not None and i == 2:
                u = self.monarch_in(self.monarch_norm(x))
                y = self.monarch_op.apply_page(ids, u)
                if br_mask is not None:
                    y = y * br_mask.to(y.dtype)
                x = x + self.monarch_gate * self.monarch_out(y)
        return self.head(self.nf(x))


# ---------------- Synthetic Task Generators (Tool Call + K-Branch Synthesis + Pseudo-Tools) ----------------

def _enc(tok: Tokenizer, s: str) -> list[int]:
    return tok.encode(s).ids


def build_tool_call_sample(tok: Tokenizer, rng: random.Random, atomic: bool, mask_result: bool, seq_len: int, split: str = "train"):
    """Generates a structured tool-calling episode: prompt -> tool call -> result -> grounded answer.
    Uses strictly disjoint entity/city/number ranges between split='train' and split='eval' (0% overlap).
    """
    tool = rng.choice(TOOLS)
    ent_pool = ENTITIES[:16] if split == "train" else ENTITIES[16:]
    city_pool = CITIES[:5] if split == "train" else CITIES[5:]
    a_lo, a_hi = (10, 69) if split == "train" else (70, 95)
    b_lo, b_hi = (10, 69) if split == "train" else (70, 95)
    ent = rng.choice(ent_pool)
    metric = rng.choice(METRICS)
    city = rng.choice(city_pool)
    a = rng.randint(a_lo, a_hi)
    b = rng.randint(b_lo, b_hi)
    unit = rng.choice(UNITS)

    if tool == "calc":
        prompt = f"Q: compute {a} plus {b}?"
        ans_val = str(a + b)
        raw_call = f'{{"tool":"calc","a":{a},"b":{b}}}'
        at_call = [SP["<|call|>"], SP["<|tool:calc|>"], SP["<|arg_a|>"], *_enc(tok, str(a)), SP["<|arg_b|>"], *_enc(tok, str(b)), SP["<|end_call|>"]]
        res_txt = ans_val
    elif tool == "search":
        prompt = f"Q: find {metric} for {ent}?"
        ans_val = str(rng.randint(100, 999))
        raw_call = f'{{"tool":"search","q":"{ent} {metric}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:search|>"], SP["<|arg_q|>"], *_enc(tok, f"{ent} {metric}"), SP["<|end_call|>"]]
        res_txt = f"{ent} {metric} is {ans_val}"
    elif tool == "sql":
        prompt = f"Q: query table {ent} column {metric}?"
        ans_val = str(rng.randint(10, 500))
        raw_call = f'{{"tool":"sql","q":"SELECT {metric} FROM {ent}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:sql|>"], SP["<|arg_q|>"], *_enc(tok, f"{ent} {metric}"), SP["<|end_call|>"]]
        res_txt = f"row={ans_val}"
    elif tool == "fetch":
        prompt = f"Q: fetch doc {ent} key {metric}?"
        ans_val = str(rng.randint(10, 999))
        raw_call = f'{{"tool":"fetch","q":"{ent}","k":"{metric}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:fetch|>"], SP["<|arg_q|>"], *_enc(tok, ent), SP["<|arg_k|>"], *_enc(tok, metric), SP["<|end_call|>"]]
        res_txt = f"{metric}:{ans_val}"
    elif tool == "convert":
        prompt = f"Q: convert {a} to {unit}?"
        ans_val = str(a * 2)
        raw_call = f'{{"tool":"convert","a":{a},"k":"{unit}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:convert|>"], SP["<|arg_a|>"], *_enc(tok, str(a)), SP["<|arg_k|>"], *_enc(tok, unit), SP["<|end_call|>"]]
        res_txt = f"{ans_val} {unit}"
    elif tool == "code":
        prompt = f"Q: run {a} times {b % 9 + 2}?"
        m2 = b % 9 + 2
        ans_val = str(a * m2)
        raw_call = f'{{"tool":"code","a":{a},"b":{m2}}}'
        at_call = [SP["<|call|>"], SP["<|tool:code|>"], SP["<|arg_a|>"], *_enc(tok, str(a)), SP["<|arg_b|>"], *_enc(tok, str(m2)), SP["<|end_call|>"]]
        res_txt = ans_val
    elif tool == "weather":
        prompt = f"Q: weather in {city}?"
        ans_val = str(rng.randint(40, 95))
        raw_call = f'{{"tool":"weather","q":"{city}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:weather|>"], SP["<|arg_q|>"], *_enc(tok, city), SP["<|end_call|>"]]
        res_txt = f"{ans_val}F"
    else:
        prompt = f"Q: schedule {ent} at {city}?"
        ans_val = f"{a % 12 + 1}pm"
        raw_call = f'{{"tool":"schedule","q":"{ent}","k":"{city}"}}'
        at_call = [SP["<|call|>"], SP["<|tool:schedule|>"], SP["<|arg_q|>"], *_enc(tok, ent), SP["<|arg_k|>"], *_enc(tok, city), SP["<|end_call|>"]]
        res_txt = f"booked {ans_val}"

    p_ids = _enc(tok, prompt + " ")
    c_ids = at_call if atomic else _enc(tok, raw_call)
    r_open = [SP["<|result|>"]] if atomic else _enc(tok, " RESULT: ")
    r_body = _enc(tok, res_txt)
    r_close = [SP["<|end_result|>"]] if atomic else _enc(tok, " ")
    a_ids = ([SP["<|ans|>"]] if atomic else _enc(tok, "ANS: ")) + _enc(tok, ans_val) + [SP["<|eos|>"]]

    ids = p_ids + c_ids + r_open + r_body + r_close + a_ids
    # Build target labels (masked on prompt and optionally on result body)
    loss_mask = (
        [0] * len(p_ids)
        + [1] * len(c_ids)
        + [0 if mask_result else 1] * (len(r_open) + len(r_body) + len(r_close))
        + [1] * len(a_ids)
    )
    return ids, loss_mask, len(p_ids), c_ids, ans_val


def build_kbranch_sample(
    tok: Tokenizer,
    rng: random.Random,
    K: int,
    atomic: bool,
    mask_result: bool,
    branch_order: list[int] | None = None,
):
    """Parallel K-branch synthesis: K independent RAG/tool branches, one target entity (or max value) to extract/synthesize.
    Returns ids, loss_mask, pos_ids (tree_depth), branch_ids, fork_join_mask, join_idx, ans_str.
    """
    ents = rng.sample(ENTITIES, K)
    vals = [rng.randint(10, 99) for _ in range(K)]
    # Task: either lookup a specific entity among K branches OR find entity with MAX value
    task_type = rng.choice(["lookup", "max"])
    if task_type == "lookup":
        tgt_i = rng.randrange(K)
        q_txt = f"Q: given {K} reports, what is {ents[tgt_i]} score? "
        ans_str = str(vals[tgt_i])
    else:
        tgt_i = int(np.argmax(vals))
        q_txt = f"Q: given {K} reports, which has highest score? "
        ans_str = ents[tgt_i]

    order = branch_order if branch_order is not None else list(range(K))
    p_ids = _enc(tok, q_txt) + ([SP["<|fork|>"]] if atomic else _enc(tok, "DOCS: "))
    prefix_len = len(p_ids)

    ids = list(p_ids)
    loss_mask = [0] * prefix_len
    pos_ids = list(range(prefix_len))
    branch_ids = [0] * prefix_len
    # Track branch span ranges for fork-join attention mask
    branch_spans: list[tuple[int, int]] = []
    max_depth = prefix_len

    for b_idx, orig_i in enumerate(order):
        start = len(ids)
        b_toks = ([SP["<|branch|>"]] if atomic else _enc(tok, " [doc] ")) + _enc(tok, f"{ents[orig_i]} score is {vals[orig_i]}.")
        ids.extend(b_toks)
        loss_mask.extend([0 if mask_result else 1] * len(b_toks))
        # Tree-RoPE: every parallel branch starts at exact same depth = prefix_len!
        pos_ids.extend(range(prefix_len, prefix_len + len(b_toks)))
        branch_ids.extend([(b_idx + 1) % 15 + 1] * len(b_toks))
        branch_spans.append((start, len(ids)))
        max_depth = max(max_depth, prefix_len + len(b_toks))

    join_start = len(ids)
    a_prefix = [SP["<|join|>"], SP["<|ans|>"]] if atomic else _enc(tok, " ANS: ")
    a_body = _enc(tok, ans_str) + [SP["<|eos|>"]]
    ids.extend(a_prefix + a_body)
    loss_mask.extend([0] * len(a_prefix) + [1] * len(a_body))
    pos_ids.extend(range(max_depth, max_depth + len(a_prefix) + len(a_body)))
    branch_ids.extend([0] * (len(a_prefix) + len(a_body)))
    return ids, loss_mask, pos_ids, branch_ids, prefix_len, branch_spans, join_start + len(a_prefix), ans_str


def build_pseudo_tool_sample(tok: Tokenizer, rng: random.Random, atomic: bool, mask_result: bool):
    """Programmatic Stage-1 multi-doc + calc pseudo-tool (simulating Δ bpb self-supervised tool call)."""
    e1, e2 = rng.sample(ENTITIES, 2)
    v1, v2 = rng.randint(10, 49), rng.randint(10, 49)
    total = v1 + v2
    p_ids = _enc(tok, f"Q: total of {e1} and {e2}? ") + ([SP["<|fork|>"]] if atomic else _enc(tok, "DOCS: "))
    prefix_len = len(p_ids)
    ids = list(p_ids)
    loss_mask = [0] * prefix_len
    pos_ids = list(range(prefix_len))
    branch_ids = [0] * prefix_len
    branch_spans = []
    max_depth = prefix_len
    for b_idx, (e, v) in enumerate([(e1, v1), (e2, v2)]):
        st = len(ids)
        bt = ([SP["<|branch|>"]] if atomic else _enc(tok, " [doc] ")) + _enc(tok, f"{e} is {v}.")
        ids.extend(bt)
        loss_mask.extend([0 if mask_result else 1] * len(bt))
        pos_ids.extend(range(prefix_len, prefix_len + len(bt)))
        branch_ids.extend([b_idx + 1] * len(bt))
        branch_spans.append((st, len(ids)))
        max_depth = max(max_depth, prefix_len + len(bt))

    # Join -> programmatic calc call -> result -> answer
    j_toks = [SP["<|join|>"]] if atomic else _enc(tok, " ")
    c_toks = [SP["<|call|>"], SP["<|tool:calc|>"], SP["<|arg_a|>"], *_enc(tok, str(v1)), SP["<|arg_b|>"], *_enc(tok, str(v2)), SP["<|end_call|>"]]
    r_toks = [SP["<|result|>"], *_enc(tok, str(total)), SP["<|end_result|>"]]
    a_toks = [SP["<|ans|>"], *_enc(tok, str(total)), SP["<|eos|>"]]
    tail = j_toks + c_toks + r_toks + a_toks
    ids.extend(tail)
    loss_mask.extend([0] * len(j_toks) + [1] * len(c_toks) + [0 if mask_result else 1] * len(r_toks) + [1] * len(a_toks))
    pos_ids.extend(range(max_depth, max_depth + len(tail)))
    branch_ids.extend([0] * len(tail))
    return ids, loss_mask, pos_ids, branch_ids, prefix_len, branch_spans


def make_fork_join_mask(T: int, prefix_len: int, branch_spans: list[tuple[int, int]]) -> np.ndarray:
    """Boolean causal mask [T, T] where True = allowed to attend.
    Parallel branches attend ONLY to prefix + causal own branch; post-join attends to all prior tokens.
    """
    m = np.tril(np.ones((T, T), dtype=bool))
    for i, (s_i, e_i) in enumerate(branch_spans):
        for j, (s_j, e_j) in enumerate(branch_spans):
            if i != j:
                s_i_c, e_i_c = min(s_i, T), min(e_i, T)
                s_j_c, e_j_c = min(s_j, T), min(e_j, T)
                if s_i_c < e_i_c and s_j_c < e_j_c:
                    m[s_i_c:e_i_c, s_j_c:e_j_c] = False
    return m


# ---------------- Training & Held-Out Evaluation ----------------

def sample_batch(
    tok: Tokenizer,
    stories: np.ndarray,
    wiki: np.ndarray,
    rng_np: np.random.Generator,
    rng_py: random.Random,
    B: int,
    T: int,
    atomic: bool,
    mask_result: bool,
    use_tree: bool,
    use_pseudo: bool,
):
    ids_b = np.zeros((B, T + 1), dtype=np.int64)
    lbl_b = np.full((B, T), -100, dtype=np.int64)
    pos_b = np.tile(np.arange(T, dtype=np.int64)[None, :], (B, 1))
    br_b = np.zeros((B, T), dtype=np.int64)
    msk_b = np.broadcast_to(np.tril(np.ones((T, T), dtype=bool))[None, :, :], (B, T, T)).copy()

    offs = np.arange(T + 1)[None, :]
    n_prose = B // 2  # 50% prose
    half_p = n_prose // 2
    s1 = rng_np.integers(0, len(stories) - T - 1, size=half_p)
    s2 = rng_np.integers(0, len(wiki) - T - 1, size=n_prose - half_p)
    prose_arr = np.concatenate([stories[s1[:, None] + offs], wiki[s2[:, None] + offs]], axis=0).astype(np.int64)
    ids_b[:n_prose] = prose_arr
    lbl_b[:n_prose] = prose_arr[:, 1:]

    for i in range(n_prose, B):
        r = rng_py.random()
        if use_pseudo and r < 0.25:
            seq, lm, pos, br, plen, spans = build_pseudo_tool_sample(tok, rng_py, atomic, mask_result)
        elif r < 0.60:
            K = rng_py.choice([2, 4, 8])
            seq, lm, pos, br, plen, spans, _, _ = build_kbranch_sample(tok, rng_py, K, atomic, mask_result)
        else:
            seq, lm, _, _, _ = build_tool_call_sample(tok, rng_py, atomic, mask_result, T)
            pos = list(range(len(seq)))
            br = [0] * len(seq)
            plen, spans = len(seq), []

        L = min(len(seq), T + 1)
        ids_b[i, :L] = seq[:L]
        # Next-token targets: lbl_b[i, t] predicts ids_b[i, t+1] if lm[t+1] == 1
        for t in range(L - 1):
            if lm[t + 1] == 1:
                lbl_b[i, t] = seq[t + 1]
        if use_tree:
            Lp = min(len(pos), T)
            pos_b[i, :Lp] = np.minimum(pos[:Lp], 255)
            br_b[i, :Lp] = br[:Lp]
            if spans:
                msk_b[i] = make_fork_join_mask(T, plen, spans)

    return (
        torch.from_numpy(ids_b[:, :-1]),
        torch.from_numpy(lbl_b),
        torch.from_numpy(pos_b),
        torch.from_numpy(br_b),
        torch.from_numpy(msk_b).unsqueeze(1),  # [B, 1, T, T]
    )


@torch.no_grad()
def greedy_decode(model, prefix_ids, pos_ids, branch_ids, attn_mask, max_new: int, stop_id: int, device):
    cur = list(prefix_ids)
    cur_pos = list(pos_ids)
    cur_br = list(branch_ids)
    out = []
    for _ in range(max_new):
        T = len(cur)
        x = torch.tensor([cur], dtype=torch.long, device=device)
        if model.use_tree_rope:
            p = torch.tensor([cur_pos], dtype=torch.long, device=device)
            b = torch.tensor([cur_br], dtype=torch.long, device=device)
            # Extend mask by 1 row/col (attends to all prior)
            m = torch.ones((1, 1, T, T), dtype=torch.bool, device=device).tril()
            base_T = attn_mask.shape[-1]
            m[:, :, :base_T, :base_T] = attn_mask
            logits = model(x, pos_ids=p, branch_ids=b, attn_mask=m)
        else:
            logits = model(x)
        nxt = int(logits[0, -1].argmax().item())
        out.append(nxt)
        if nxt == stop_id:
            break
        cur.append(nxt)
        cur_pos.append(min(cur_pos[-1] + 1, 255))
        cur_br.append(0)
    return out


@torch.no_grad()
def eval_tasks(model: TreeToolMonarchLM, tok: Tokenizer, atomic: bool, device: torch.device):
    """Fast exact evaluation (single forward pass per episode for exact token match + permutation variance)."""
    model.eval()
    rng = random.Random(12345)

    # 1. Structured Tool-Call Exact Match (100 unseen episodes, exact argmax match across entire call span)
    tc_ok = 0
    n_tc = 100
    for _ in range(n_tc):
        seq, _, plen, gold_call, _ = build_tool_call_sample(tok, rng, atomic, True, 192, split="eval")
        x = torch.tensor([seq[: plen + len(gold_call)]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)
        preds = lg[0, plen - 1 : plen - 1 + len(gold_call)].argmax(dim=-1).tolist()
        if preds == gold_call:
            tc_ok += 1
    tool_em = 100.0 * tc_ok / n_tc

    # 2. K=2, 4, 8 Parallel-Branch Synthesis Accuracy + K=4,8 Order Variance
    k_acc = {}
    order_flip = {}
    order_logp_std = {}
    for K in (2, 4, 8):
        ok = 0
        n_ep = 60
        flips = 0
        stds = []
        for ep in range(n_ep):
            ep_seed = 90000 + K * 1000 + ep
            seq, _, pos, br, plen, spans, join_pos, gold_ans = build_kbranch_sample(tok, random.Random(ep_seed), K, atomic, True)
            gold_toks = _enc(tok, gold_ans)
            end_i = join_pos + len(gold_toks)
            x = torch.tensor([seq[:end_i]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if model.use_tree_rope:
                    m_np = make_fork_join_mask(end_i, plen, spans)
                    m_t = torch.from_numpy(m_np).unsqueeze(0).unsqueeze(0).to(device)
                    lg = model(x, pos_ids=torch.tensor([pos[:end_i]], device=device), branch_ids=torch.tensor([br[:end_i]], device=device), attn_mask=m_t)
                else:
                    lg = model(x)
            preds = lg[0, join_pos - 1 : join_pos - 1 + len(gold_toks)].argmax(dim=-1).tolist()
            if preds == gold_toks:
                ok += 1

            # Order/position variance on K=4, 8 (4 cyclic permutations of identical branches!)
            if K in (4, 8) and ep < 30:
                preds_perm = []
                lps_perm = []
                gold_tok = gold_toks[0]
                for shift in range(4):
                    ord_p = [(j + shift) % K for j in range(K)]
                    s2, _, p2, b2, pl2, sp2, jp2, _ = build_kbranch_sample(tok, random.Random(ep_seed), K, atomic, True, branch_order=ord_p)
                    pr2 = s2[:jp2]
                    x2 = torch.tensor([pr2], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        if model.use_tree_rope:
                            m2 = torch.from_numpy(make_fork_join_mask(len(pr2), pl2, sp2)).unsqueeze(0).unsqueeze(0).to(device)
                            lg2 = model(x2, pos_ids=torch.tensor([p2[:jp2]], device=device), branch_ids=torch.tensor([b2[:jp2]], device=device), attn_mask=m2)
                        else:
                            lg2 = model(x2)
                    lp = F.log_softmax(lg2[0, -1].float(), dim=-1)[gold_tok].item()
                    lps_perm.append(lp)
                    preds_perm.append(int(lg2[0, -1].argmax().item()))
                if len(set(preds_perm)) > 1:
                    flips += 1
                stds.append(float(np.std(lps_perm)))

        k_acc[f"K{K}"] = round(100.0 * ok / n_ep, 1)
        if K in (4, 8):
            order_flip[f"K{K}"] = round(100.0 * flips / 30, 1)
            order_logp_std[f"K{K}"] = round(float(np.mean(stds)), 4)

    return {"tool_em": round(tool_em, 1), "k_acc": k_acc, "order_flip": order_flip, "order_logp_std": order_logp_std}


def run_ablation(name: str, cfg: dict, tok: Tokenizer, canon_map: torch.Tensor, stories: np.ndarray, wiki: np.ndarray, steps: int = 600):
    torch.manual_seed(42)
    np.random.seed(42)
    rng_np = np.random.default_rng(42)
    rng_py = random.Random(42)
    device = torch.device("cuda")

    model = TreeToolMonarchLM(
        canon_map,
        use_tree_rope=cfg["tree"],
        use_b3_engram=cfg["b3"],
    ).to(device)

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

    B, T = 32, 160
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.20, min_scale=0.05)
        opt.param_groups[0]["lr"] = 1.8e-3 * sc
        opt.param_groups[1]["lr"] = 1.8e-3 * sc
        if mem_p:
            opt.param_groups[2]["lr"] = 9.0e-3 * sc

        x, y, pos, br, msk = sample_batch(
            tok, stories, wiki, rng_np, rng_py, B, T,
            atomic=cfg["atomic"], mask_result=cfg["mask_res"],
            use_tree=cfg["tree"], use_pseudo=cfg["pseudo"],
        )
        x, y = x.to(device), y.to(device)
        pos, br, msk = pos.to(device), br.to(device), msk.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x, pos_ids=pos, branch_ids=br, attn_mask=msk)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE).float(), y.reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    dt = time.time() - t0
    tps = (steps * B * T) / dt / 1e3
    prose = evaluate_benchmark(model, tok, BENCH_TEST, device)
    tasks = eval_tasks(model, tok, cfg["atomic"], device)
    row = {"name": name, "cfg": cfg, "tps_k": round(tps, 1), "prose": prose, "tasks": tasks}
    print(
        f"[{name:16s}] {tps:4.1f}k tok/s | Prose={prose['mean']:.4f} | "
        f"ToolEM={tasks['tool_em']:5.1f}% | K2={tasks['k_acc']['K2']:5.1f}% K4={tasks['k_acc']['K4']:5.1f}% K8={tasks['k_acc']['K8']:5.1f}% | "
        f"Flip(K4/K8)={tasks['order_flip']['K4']:4.1f}%/{tasks['order_flip']['K8']:4.1f}% | "
        f"σ_lp(K8)={tasks['order_logp_std']['K8']:.4f}",
        flush=True,
    )
    return row


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    stories = np.memmap(DATA_DIR / "bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    configs = [
        ("T0_flat1D_json",  {"atomic": False, "mask_res": False, "tree": False, "pseudo": False, "b3": False}),
        ("T1_atomic_tok",   {"atomic": True,  "mask_res": False, "tree": False, "pseudo": False, "b3": False}),
        ("T2_mask_result",  {"atomic": True,  "mask_res": True,  "tree": False, "pseudo": False, "b3": False}),
        ("T3_tree_rope",    {"atomic": True,  "mask_res": True,  "tree": True,  "pseudo": False, "b3": False}),
        ("T4_pseudo_tools", {"atomic": True,  "mask_res": True,  "tree": True,  "pseudo": True,  "b3": False}),
        ("T5_plus_B3_eng",  {"atomic": True,  "mask_res": True,  "tree": True,  "pseudo": True,  "b3": True}),
    ]
    out = []
    for name, cfg in configs:
        out.append(run_ablation(name, cfg, tok, canon_map, stories, wiki, steps=600))
        Path("/tmp/ablate_tools_tree_rope.json").write_text(json.dumps(out, indent=2))
    print("\nTRACK 1 DONE -> /tmp/ablate_tools_tree_rope.json")
