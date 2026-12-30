"""Track 3 — Fast Offline-Filtered Time-Aware Toolformer (Δ bpb > α · cost_ms) on T4:
  - Fixed minimal vocab: ~8 structural + universal builtin tokens (<|call|>, <|calc|>, <|lookup|>,
    <|end_call|>, <|result|>, <|end_result|>) — zero arbitrary tool proliferation.
  - Step 1: Train M0 (4 MB W2A4 Monarch, no tools) on Wiki + Math prose.
  - Step 2 (Offline CPU+GPU filter, zero training slowdown):
      * Candidate `calc` calls (cost = 1 ms) on arithmetic expressions.
      * Candidate `lookup` calls (cost = 50 ms) using train-only TF-IDF Wiki index (strictly excluding target doc).
      * Score each candidate with M0's exact Δ bpb = bpb(no_tool) - bpb(with_tool) and keep ONLY calls
        satisfying Δ bpb > α · cost_ms (combining Toolformer with latency-aware cost!).
  - Step 3: Train M1 (offline-filtered tools + masked <|result|> loss) and M2 (M1 + 0-RTT B3 Engram)
    at full GPU speed on the exact same step budget, and compare exact held-out Wiki bpb, Math bpb,
    and Math exact-match accuracy vs M0.
"""

import json
import math
import random
import re
import time
from collections import Counter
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

DATA_DIR = Path("/home/ubuntu/prose-data")
BENCH_TEST = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json")

VOCAB_SIZE = 8224
SP = {
    "<|call|>": 8192,
    "<|calc|>": 8193,
    "<|lookup|>": 8194,
    "<|end_call|>": 8195,
    "<|result|>": 8196,
    "<|end_result|>": 8197,
}
COST_CALC_MS = 1.0
COST_LOOKUP_MS = 50.0
ALPHA_BPB_PER_MS = 0.001  # calc needs Δbpb > 0.001, lookup needs Δbpb > 0.050!


class TrainOnlyWikiIndex:
    STOP = {
        "the", "and", "was", "for", "that", "with", "from", "this", "are", "were",
        "have", "has", "had", "not", "but", "his", "her", "its", "they", "their",
        "been", "also", "which", "into", "after", "more", "other", "than", "when",
        "one", "two", "first", "new", "used", "about", "such", "some", "most",
    }

    def __init__(self, passages: list[str]):
        self.passages = passages
        self.N = len(passages)
        self.inv: dict[str, list[tuple[int, int]]] = {}
        df = Counter()
        for doc_id, txt in enumerate(passages):
            tf = Counter(self._tok(txt))
            for w, c in tf.items():
                df[w] += 1
                self.inv.setdefault(w, []).append((doc_id, c))
        self.idf = {w: math.log((self.N + 1) / (c + 1)) for w, c in df.items() if c < self.N * 0.25}

    def _tok(self, txt: str) -> list[str]:
        return [w for w in re.findall(r"[a-z]{3,}", txt.lower()) if w not in self.STOP]

    def lookup(self, query: str, exclude_doc_id: int = -1, max_chars: int = 120) -> str:
        q_words = self._tok(query)[-6:]
        if not q_words:
            return ""
        scores: Counter = Counter()
        for w in q_words:
            idf = self.idf.get(w, 0.0)
            if idf <= 0.0:
                continue
            for doc_id, tf in self.inv.get(w, ())[:400]:
                if doc_id == exclude_doc_id:
                    continue
                scores[doc_id] += idf * (1.0 + math.log(tf))
        if not scores:
            return ""
        best_id, best_score = scores.most_common(1)[0]
        if best_score < 4.5:
            return ""
        return self.passages[best_id][:max_chars].strip()


def make_math_item(rng: random.Random) -> tuple[str, str, str, str]:
    op = rng.choice(["+", "-", "*"])
    if op == "*":
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        ans, expr, verb = str(a * b), f"{a}*{b}", rng.choice(["times", "multiplied by"])
    elif op == "+":
        a, b = rng.randint(120, 999), rng.randint(120, 999)
        ans, expr, verb = str(a + b), f"{a}+{b}", rng.choice(["plus", "added to"])
    else:
        a = rng.randint(300, 999)
        b = rng.randint(100, a - 10)
        ans, expr, verb = str(a - b), f"{a}-{b}", rng.choice(["minus", "less"])
    pre = rng.choice([
        f"The total of {a} {verb} {b} equals ",
        f"Computing {a} {verb} {b} gives ",
        f"A value of {a} {verb} {b} is exactly ",
    ])
    return pre, expr, ans, "."


class MonarchBlock(nn.Module):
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


class CostToolMonarchLM(nn.Module):
    def __init__(self, canon_map: torch.Tensor, use_b3: bool = False, d: int = 640, L: int = 8, h: int = 10, kv_h: int = 5, m: int = 1920, g: int = 4, max_t: int = 256):
        super().__init__()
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
        self.blocks = nn.ModuleList([MonarchBlock(d, h, kv_h, m, g, has_engram=(i in engram_layers)) for i in range(L)])
        self.nf = FastRMSNorm(d)
        self.head = W2A4Linear(d, VOCAB_SIZE)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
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


def train_model(model, wiki_pool, math_pool, steps: int = 500, device=torch.device("cuda")):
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
    rng = random.Random(42)
    B, T = 32, 160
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
        for i in range(B):
            seq, lm = rng.choice(wiki_pool) if i < 24 else rng.choice(math_pool)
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
    return time.time() - t0


@torch.no_grad()
def score_delta_bpb_plain(model, tok, prefix_ids, cont_ids, hint_ids, device):
    """Cold-start-free Δ bpb using plain-text context (no unseen special tokens for M0):
    Δ bpb = bpb(cont | prefix) - bpb(cont | hint + prefix).
    """
    model.eval()
    cont_bytes = max(1, len(tok.decode(cont_ids).encode("utf-8")))
    s_no = (prefix_ids + cont_ids)[:160]
    p0 = len(prefix_ids)
    if p0 >= len(s_no):
        return 0.0
    x0 = torch.tensor([s_no[:-1]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg0 = model(x0)[0].float()
    nll0 = F.cross_entropy(lg0[p0 - 1 : len(s_no) - 1], torch.tensor(s_no[p0:], device=device), reduction="sum").item()
    bpb0 = nll0 / (max(1, len(tok.decode(s_no[p0:]).encode("utf-8"))) * math.log(2))

    # Plain-text hint prepended before prefix (M0 already understands prose!)
    s_yes = (hint_ids + prefix_ids + cont_ids)[:160]
    p1 = len(hint_ids) + len(prefix_ids)
    if p1 >= len(s_yes):
        return 0.0
    x1 = torch.tensor([s_yes[:-1]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg1 = model(x1)[0].float()
    nll1 = F.cross_entropy(lg1[p1 - 1 : len(s_yes) - 1], torch.tensor(s_yes[p1:], device=device), reduction="sum").item()
    bpb1 = nll1 / (max(1, len(tok.decode(s_yes[p1:]).encode("utf-8"))) * math.log(2))
    return bpb0 - bpb1


@torch.no_grad()
def eval_model(model, tok, index, wiki_test, math_test, use_tools: bool, device, call_thresh: float = 0.15):
    """Autonomous test-time tool invocation: model decides whether to emit <|call|> (prob >= call_thresh)."""
    model.eval()
    w_nll, w_bytes, w_calls = 0.0, 0, 0
    for txt in wiki_test:
        ids = tok.encode(txt).ids[:115]
        if len(ids) < 30:
            continue
        tgt_bytes = len(tok.decode(ids).encode("utf-8"))
        if use_tools:
            # Check whether trained model actually wants to call a tool after prefix[:24]
            xp = torch.tensor([ids[:24]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_call = F.softmax(model(xp)[0, -1].float(), dim=-1)[SP["<|call|>"]].item()
            snip = index.lookup(tok.decode(ids[:24]), exclude_doc_id=-1, max_chars=110) if p_call >= call_thresh else ""
            if snip:
                w_calls += 1
                c_ids = [SP["<|call|>"], SP["<|lookup|>"], SP["<|end_call|>"]]
                r_ids = [SP["<|result|>"]] + tok.encode(snip).ids[:30] + [SP["<|end_result|>"]]
                full = ids[:24] + c_ids + r_ids + ids[24:]
                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(x)[0].float()
                nll_pre = F.cross_entropy(lg[:23], torch.tensor(full[1:24], device=device), reduction="sum").item()
                cs = 24 + len(c_ids) + len(r_ids)
                nll_cont = F.cross_entropy(lg[cs - 1 : len(full) - 1], torch.tensor(full[cs:], device=device), reduction="sum").item()
                w_nll += nll_pre + nll_cont
                w_bytes += tgt_bytes
                continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)[0].float()
        w_nll += F.cross_entropy(lg, torch.tensor(ids[1:], device=device), reduction="sum").item()
        w_bytes += tgt_bytes
    wiki_bpb = w_nll / (w_bytes * math.log(2))

    m_nll, m_bytes, m_ok, m_calls = 0.0, 0, 0, 0
    for pre, expr, ans, suf in math_test:
        p_ids = tok.encode(pre).ids
        a_ids = tok.encode(ans + suf).ids
        ans_only = tok.encode(ans).ids
        tgt_bytes = len((pre + ans + suf).encode("utf-8"))
        do_calc = False
        pred_expr = ""
        if use_tools:
            # Autonomously decode <|call|> <|calc|> expr <|end_call|> (never supply gold expression!)
            cur = list(p_ids)
            dec = []
            for _ in range(24):
                xp = torch.tensor([cur[-160:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg_step = model(xp)[0, -1].float()
                if not dec:
                    if F.softmax(lg_step, dim=-1)[SP["<|call|>"]].item() < call_thresh:
                        break
                    nxt = SP["<|call|>"]
                else:
                    nxt = int(lg_step.argmax().item())
                dec.append(nxt)
                cur.append(nxt)
                if nxt == SP["<|end_call|>"]:
                    break
            if len(dec) >= 3 and dec[0] == SP["<|call|>"] and dec[1] == SP["<|calc|>"]:
                pred_expr = tok.decode([t for t in dec[2:] if t < 8192]).strip()
                do_calc = bool(pred_expr)
        if do_calc:
            m_calls += 1
            c_ids = [SP["<|call|>"], SP["<|calc|>"]] + tok.encode(pred_expr).ids + [SP["<|end_call|>"]]
            try:
                val = str(eval(pred_expr, {"__builtins__": {}}))
            except Exception:
                val = "ERR"
            r_ids = [SP["<|result|>"]] + tok.encode(val).ids + [SP["<|end_result|>"]]
            full = p_ids + c_ids + r_ids + a_ids
            x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(x)[0].float()
            nll_pre = F.cross_entropy(lg[: len(p_ids) - 1], torch.tensor(full[1 : len(p_ids)], device=device), reduction="sum").item()
            cs = len(p_ids) + len(c_ids) + len(r_ids)
            nll_ans = F.cross_entropy(lg[cs - 1 : len(full) - 1], torch.tensor(full[cs:], device=device), reduction="sum").item()
            m_nll += nll_pre + nll_ans
            pred = lg[cs - 1 : cs - 1 + len(ans_only)].argmax(dim=-1).tolist()
        else:
            full = p_ids + a_ids
            x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(x)[0].float()
            m_nll += F.cross_entropy(lg, torch.tensor(full[1:], device=device), reduction="sum").item()
            pred = lg[len(p_ids) - 1 : len(p_ids) - 1 + len(ans_only)].argmax(dim=-1).tolist()
        if pred == ans_only:
            m_ok += 1
        m_bytes += tgt_bytes
    math_bpb = m_nll / (m_bytes * math.log(2))
    return {
        "wiki_bpb": round(wiki_bpb, 4),
        "math_bpb": round(math_bpb, 4),
        "mean_bpb": round(0.5 * (wiki_bpb + math_bpb), 4),
        "math_acc": round(100.0 * m_ok / len(math_test), 1),
        "wiki_lookup_pct": round(100.0 * w_calls / max(1, len(wiki_test)), 1),
        "math_calc_pct": round(100.0 * m_calls / max(1, len(math_test)), 1),
    }


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    canon_map, _ = build_canonical_vocab_map(tok)
    wiki_u16 = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")
    bench = json.loads(BENCH_TEST.read_text())
    wiki_test = [x["prompt"] + x["target"] for x in bench if x["domain"] == "wiki"]

    # Build train-only Wiki index (4000 passages, strictly zero test leakage)
    passages = [tok.decode(wiki_u16[i * 140 : (i + 1) * 140].tolist()) for i in range(4000)]
    index = TrainOnlyWikiIndex(passages)
    wiki_plain = [(tok.encode(passages[i]).ids[:161], [1] * 161) for i in range(1500)]
    rng_tr, rng_te = random.Random(42), random.Random(99999)
    math_raw_tr = [make_math_item(rng_tr) for _ in range(1500)]
    math_plain = [(tok.encode(pre + ans + suf).ids, [1] * 161) for pre, _, ans, suf in math_raw_tr]
    math_test = [make_math_item(rng_te) for _ in range(200)]

    # Step 1: Train M0 (4 MB no-tool baseline)
    torch.manual_seed(42)
    m0 = CostToolMonarchLM(canon_map, use_b3=False).to(device)
    dt0 = train_model(m0, wiki_plain, math_plain, steps=500, device=device)
    ev0 = eval_model(m0, tok, index, wiki_test, math_test, use_tools=False, device=device)
    results = [{"name": "M0_no_tools", "sec": round(dt0, 1), **ev0}]
    print(f"[M0_no_tools    ] Wiki={ev0['wiki_bpb']:.4f} Math={ev0['math_bpb']:.4f} MEAN={ev0['mean_bpb']:.4f} | MathAcc={ev0['math_acc']:5.1f}% ({dt0:.1f}s)", flush=True)

    # Step 2: Cold-start-free offline Δ bpb > α·cost_ms filtering using M0 in plain-text context!
    wiki_filtered = []
    kept_lookup, total_lookup = 0, 0
    for doc_id in range(1500):
        full_ids = tok.encode(passages[doc_id]).ids[:161]
        ids = full_ids[:120]
        if len(ids) < 50:
            wiki_filtered.append((full_ids, [1] * len(full_ids)))
            continue
        snip = index.lookup(tok.decode(ids[:24]), exclude_doc_id=doc_id, max_chars=110)
        if not snip:
            wiki_filtered.append((full_ids, [1] * len(full_ids)))
            continue
        total_lookup += 1
        snip_ids = tok.encode(snip + "\n").ids[:30]
        dbpb = score_delta_bpb_plain(m0, tok, ids[:24], ids[24:], snip_ids, device)
        if dbpb > ALPHA_BPB_PER_MS * COST_LOOKUP_MS:
            kept_lookup += 1
            c_ids = [SP["<|call|>"], SP["<|lookup|>"], SP["<|end_call|>"]]
            r_ids = [SP["<|result|>"]] + tok.encode(snip).ids[:30] + [SP["<|end_result|>"]]
            seq = (ids[:24] + c_ids + r_ids + ids[24:])[:161]
            lm = ([1] * 24 + [1] * len(c_ids) + [0] * len(r_ids) + [1] * len(ids[24:]))[:161]
            wiki_filtered.append((seq, lm))
        else:
            wiki_filtered.append((full_ids, [1] * len(full_ids)))

    math_filtered = []
    kept_calc = 0
    for pre, expr, ans, suf in math_raw_tr:
        p_ids = tok.encode(pre).ids
        a_ids = tok.encode(ans + suf).ids
        hint_ids = tok.encode(f"Result: {ans}. ").ids
        dbpb = score_delta_bpb_plain(m0, tok, p_ids, a_ids, hint_ids, device)
        if dbpb > ALPHA_BPB_PER_MS * COST_CALC_MS:
            kept_calc += 1
            c_ids = [SP["<|call|>"], SP["<|calc|>"]] + tok.encode(expr).ids + [SP["<|end_call|>"]]
            r_ids = [SP["<|result|>"]] + tok.encode(ans).ids + [SP["<|end_result|>"]]
            seq = p_ids + c_ids + r_ids + a_ids
            lm = [1] * len(p_ids) + [1] * len(c_ids) + [0] * len(r_ids) + [1] * len(a_ids)
            math_filtered.append((seq, lm))
        else:
            seq = p_ids + a_ids
            math_filtered.append((seq, [1] * len(seq)))

    print(f"Offline Δbpb > α·cost_ms filter: kept {kept_lookup}/{total_lookup} lookup calls (cost=50ms, τ={ALPHA_BPB_PER_MS*COST_LOOKUP_MS:.3f} bpb) & {kept_calc}/{len(math_raw_tr)} calc calls (cost=1ms)", flush=True)

    # Step 3: Train M1 (offline-filtered tools) and M2 (+ B3 Engram) at full GPU speed!
    for name, use_b3 in [("M1_cost_tools", False), ("M2_tools_plus_B3", True)]:
        torch.manual_seed(42)
        m = CostToolMonarchLM(canon_map, use_b3=use_b3).to(device)
        dt = train_model(m, wiki_filtered, math_filtered, steps=500, device=device)
        ev = eval_model(m, tok, index, wiki_test, math_test, use_tools=True, device=device)
        row = {"name": name, "sec": round(dt, 1), "kept_lookup": f"{kept_lookup}/{total_lookup}", **ev}
        results.append(row)
        print(f"[{name:16s}] Wiki={ev['wiki_bpb']:.4f} Math={ev['math_bpb']:.4f} MEAN={ev['mean_bpb']:.4f} | MathAcc={ev['math_acc']:5.1f}% | WikiLookup={ev['wiki_lookup_pct']:4.1f}% ({dt:.1f}s)", flush=True)
        Path("/tmp/ablate_toolformer_cost_bpb.json").write_text(json.dumps(results, indent=2))
    print("\nTRACK 3 DONE -> /tmp/ablate_toolformer_cost_bpb.json")


if __name__ == "__main__":
    main()
