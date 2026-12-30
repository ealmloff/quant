"""Fine-tune pretrained 21.35 MB BinLM-v7-Monarch (.b7m) on Prose + raw JavaScript <|eval|>
and export `web/fusor-monarch/binlm_v7_eval_js.b7m` for live in-browser WebGPU + JS eval!

Pure Bitter Lesson design:
  - ONE builtin tool token: <|eval|> ... <|end_eval|> (executes raw JavaScript in the browser!)
  - Fixed structural vocab (6 tokens added to 8192 BPE -> vocab=8200, native .b7m compatible):
      8192: <|eval|>
      8193: <|end_eval|>
      8194: <|result|>
      8195: <|end_result|>
      8196: <|ans|>
      8197: <|eos|>
  - Warm-starts from pretrained `web/fusor-monarch/binlm_v7_21m.b7m` (0.9982 bpb) so prose fluency
    stays intact while the model learns raw JS expressions across arithmetic, Math.*, arrays,
    strings, and radix conversions with masked <|result|> loss.
"""

import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v7_monarch import BinLMV7Monarch
from binlm_v8_arch import wsd_lr_scale
from export_b7m import export_model

ROOT = Path("/home/ubuntu/repos/quant")
WEB_DIR = ROOT / "web" / "fusor-monarch"
DATA_DIR = Path("/home/ubuntu/prose-data/bpe8k")
BASE_B7M = WEB_DIR / "binlm_v7_21m.b7m"
TOK_PATH = WEB_DIR / "tokenizer_21m.json"
OUT_B7M = WEB_DIR / "binlm_v7_eval_js.b7m"
BENCH_JSON = ROOT / "experiments" / "prose" / "benchmark" / "test.json"

SP = {
    "<|eval|>": 8192,
    "<|end_eval|>": 8193,
    "<|result|>": 8194,
    "<|end_result|>": 8195,
    "<|ans|>": 8196,
    "<|eos|>": 8197,
}
VOCAB = 8200


def load_b7m_into_v7(b7m_path: Path, new_vocab: int = VOCAB) -> BinLMV7Monarch:
    """Unpack 2-bit .b7m weights into a BinLMV7Monarch with expanded vocab (8192 -> 8200)."""
    data = b7m_path.read_bytes()
    assert data[:4] == b"B7M1", f"Bad magic: {data[:4]}"
    off = 4
    old_v, d, layers, heads, mlp_dim, max_t, groups = struct.unpack_from("<7I", data, off)
    off += 28

    def read_w2(shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        sw, nbytes = struct.unpack_from("<fI", data, off)
        off += 8
        pk = np.frombuffer(data, dtype=np.uint8, count=nbytes, offset=off)
        off += nbytes
        c0 = pk & 3
        c1 = (pk >> 2) & 3
        c2 = (pk >> 4) & 3
        c3 = (pk >> 6) & 3
        codes = np.stack([c0, c1, c2, c3], axis=1).reshape(-1)[: int(np.prod(shape))]
        q_int = codes.astype(np.float32) * 2.0 - 3.0  # in {-3, -1, +1, +3}
        # Reconstruct latent weights so quant_w_2plane_ste reproduces exact q_int * sw:
        # need mean(|w|) == 1.5 * sw, |w| < 1.5*sw where |q_int|==1, and |w| >= 1.5*sw where |q_int|==3.
        s_target = 1.5 * sw
        is_hi = np.abs(q_int) > 1.5
        p_hi = float(is_hi.mean())
        p_lo = 1.0 - p_hi
        if 0.0 < p_hi < 1.0:
            # Choose lo in (0, 1) and hi >= 1 such that p_lo*lo + p_hi*hi == 1.0
            lo = min(0.65, max(0.05, (1.0 - 1.15 * p_hi) / p_lo)) if (1.0 - 1.15 * p_hi) > 0 else 0.05
            hi = max(1.05, (1.0 - p_lo * lo) / p_hi)
            mag = np.where(is_hi, hi, lo).astype(np.float32) * s_target
        else:
            mag = np.full_like(q_int, s_target)
        w = np.sign(q_int) * mag
        return torch.from_numpy(w.reshape(shape))

    def read_f32(shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        (nbytes,) = struct.unpack_from("<I", data, off)
        off += 4
        arr = np.frombuffer(data, dtype=np.float32, count=nbytes // 4, offset=off).copy()
        off += nbytes
        return torch.from_numpy(arr.reshape(shape))

    model = BinLMV7Monarch(new_vocab, d, layers, heads, mlp_dim, max_t, groups)
    with torch.no_grad():
        emb_old = read_w2((old_v, d))
        model.emb.data[:old_v].copy_(emb_old)
        model.emb.data[old_v:].normal_(0.0, float(emb_old.std().item()))
        for blk in model.blocks:
            blk.n1.weight.data.copy_(read_f32(tuple(blk.n1.weight.shape)))
            blk.qkv.w1.data.copy_(read_w2(tuple(blk.qkv.w1.shape)))
            blk.qkv.w2.data.copy_(read_w2(tuple(blk.qkv.w2.shape)))
            blk.pos_bias.data.copy_(read_f32(tuple(blk.pos_bias.shape)))
            blk.o.w1.data.copy_(read_w2(tuple(blk.o.w1.shape)))
            blk.o.w2.data.copy_(read_w2(tuple(blk.o.w2.shape)))
            blk.n2.weight.data.copy_(read_f32(tuple(blk.n2.weight.shape)))
            blk.up12.w1.data.copy_(read_w2(tuple(blk.up12.w1.shape)))
            blk.up12.w2.data.copy_(read_w2(tuple(blk.up12.w2.shape)))
            blk.down.w1.data.copy_(read_w2(tuple(blk.down.w1.shape)))
            blk.down.w2.data.copy_(read_w2(tuple(blk.down.w2.shape)))
        model.norm_f.weight.data.copy_(read_f32(tuple(model.norm_f.weight.shape)))
        hw_old = read_w2((old_v, d))
        model.head.weight.data[:old_v].copy_(hw_old)
        model.head.weight.data[old_v:].normal_(0.0, float(hw_old.std().item()) * 0.5)
        hb_old = read_f32((old_v,))
        model.head_b.data[:old_v].copy_(hb_old)
        model.head_b.data[old_v:].zero_()

    assert off == len(data), f"Unread bytes: {len(data) - off}"
    print(f"Loaded pretrained {b7m_path.name}: V={old_v}->{new_vocab}, D={d}, L={layers}, H={heads}, M={mlp_dim}, G={groups}", flush=True)
    return model


WORDS = [
    "hello", "world", "quantum", "binary", "monarch", "browser", "matrix", "vector",
    "rocket", "planet", "forest", "silver", "golden", "dragon", "python", "script",
    "tensor", "kernel", "memory", "signal", "cipher", "puzzle", "bridge", "harbor",
]


def _js_num(val: float) -> str:
    if isinstance(val, int) or float(val).is_integer():
        return str(int(round(val)))
    return f"{val:.10g}"


def _pick_pair(rng: random.Random, lo: int, hi: int, split: str) -> tuple[int, int]:
    """Strictly disjoint (a, b) pairs between train and eval while covering all BPE number tokens."""
    while True:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        is_ev = ((a * 31 + b) % 7 == 0)
        if (split == "eval") == is_ev:
            return a, b


def make_js_episode(rng: random.Random, split: str) -> dict:
    """Diverse raw JavaScript <|eval|> episodes (strictly disjoint problem instances train vs eval)."""
    kind = rng.choices(
        ["arith", "math_fn", "arr_sort", "arr_sum", "arr_range", "str_rev", "radix"],
        weights=[30, 15, 15, 15, 10, 8, 7],
    )[0]

    if kind == "arith":
        sub = rng.choice(["mul_add", "mul", "add_sub", "pct"])
        if sub == "mul_add":
            a, b = _pick_pair(rng, 11, 99, split)
            c = rng.randint(10, 99)
            op = rng.choice(["+", "-"])
            expr = f"({a}*{b}){op}{c}"
            res = str(a * b + c if op == "+" else a * b - c)
            prompt = rng.choice([f"What is {a} * {b} {op} {c}?", f"Compute {expr} =", f"Calculate ({a}*{b}){op}{c}."])
        elif sub == "mul":
            a, b = _pick_pair(rng, 12, 250, split)
            expr = f"{a}*{b}"
            res = str(a * b)
            prompt = rng.choice([f"What is {a} * {b}?", f"Calculate {a} * {b} =", f"Q: {a} * {b}?"])
        elif sub == "add_sub":
            a, b = _pick_pair(rng, 100, 999, split)
            c = rng.randint(10, 199)
            expr = f"{a}+{b}-{c}"
            res = str(a + b - c)
            prompt = rng.choice([f"What is {a} + {b} - {c}?", f"Compute {a}+{b}-{c} ="])
        else:
            while True:
                p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
                a = rng.randint(11, 99)
                if (split == "eval") == ((p + a) % 7 == 0):
                    break
            x = a * 20
            expr = f"({p}/100)*{x}"
            res = str((p * x) // 100)
            prompt = f"What is {p}% of {x}?"
        return {"kind": "arith", "prompt": prompt, "expr": expr, "res": res}

    if kind == "math_fn":
        sub = rng.choice(["sqrt", "pow"])
        if sub == "sqrt":
            while True:
                k = rng.randint(5, 99)
                if (split == "eval") == (k % 7 == 0):
                    break
            n = k * k
            expr = f"Math.sqrt({n})"
            res = str(k)
            prompt = rng.choice([f"What is the square root of {n}?", f"Compute sqrt({n})."])
        else:
            while True:
                base = rng.randint(2, 6)
                exp = rng.randint(3, 12)
                if (split == "eval") == ((base + exp) % 5 == 0):
                    break
            expr = f"Math.pow({base},{exp})"
            res = str(base ** exp)
            prompt = rng.choice([f"What is {base} to the power of {exp}?", f"Compute {base}^{exp}."])
        return {"kind": "math_fn", "prompt": prompt, "expr": expr, "res": res}

    if kind == "arr_sort":
        while True:
            nums = [rng.randint(10, 99) for _ in range(rng.randint(4, 5))]
            if (split == "eval") == (sum(nums) % 7 == 0):
                break
        s_nums = "[" + ",".join(str(x) for x in nums) + "]"
        expr = f"{s_nums}.sort((a,b)=>a-b)"
        res = ",".join(str(x) for x in sorted(nums))
        prompt = rng.choice([f"Sort {s_nums} ascending.", f"Order {s_nums} from smallest to largest."])
        return {"kind": "arr_sort", "prompt": prompt, "expr": expr, "res": res}

    if kind == "arr_sum":
        while True:
            nums = [rng.randint(10, 99) for _ in range(rng.randint(4, 5))]
            if (split == "eval") == (sum(nums) % 7 == 0):
                break
        s_nums = "[" + ",".join(str(x) for x in nums) + "]"
        if rng.random() < 0.5:
            expr = f"{s_nums}.reduce((a,b)=>a+b,0)"
            res = str(sum(nums))
            prompt = f"Sum {s_nums}."
        else:
            expr = f"{s_nums}.filter(x=>x%2===0).reduce((a,b)=>a+b,0)"
            res = str(sum(x for x in nums if x % 2 == 0))
            prompt = f"Sum even numbers in {s_nums}."
        return {"kind": "arr_sum", "prompt": prompt, "expr": expr, "res": res}

    if kind == "arr_range":
        while True:
            nums = [rng.randint(10, 99) for _ in range(rng.randint(4, 5))]
            if (split == "eval") == (sum(nums) % 7 == 0):
                break
        s_nums = ",".join(str(x) for x in nums)
        expr = f"Math.max({s_nums})-Math.min({s_nums})"
        res = str(max(nums) - min(nums))
        prompt = f"Max minus min of [{s_nums}]."
        return {"kind": "arr_range", "prompt": prompt, "expr": expr, "res": res}

    if kind == "str_rev":
        w = rng.choice(WORDS[:18] if split == "train" else WORDS[18:])
        expr = f'"{w}".split("").reverse().join("")'
        res = w[::-1]
        prompt = f'Reverse the string "{w}".'
        return {"kind": "str_rev", "prompt": prompt, "expr": expr, "res": res}

    # radix
    while True:
        n = rng.randint(16, 400)
        if (split == "eval") == (n % 7 == 0):
            break
    base, name = rng.choice([(16, "hex"), (2, "binary")])
    expr = f"({n}).toString({base})"
    res = format(n, "x") if base == 16 else format(n, "b")
    prompt = f"Convert {n} to {name}."
    return {"kind": "radix", "prompt": prompt, "expr": expr, "res": res}


def encode_js_episode(tok: Tokenizer, ep: dict) -> tuple[list[int], list[int]]:
    p_ids = tok.encode(ep["prompt"]).ids
    e_ids = [SP["<|eval|>"]] + tok.encode(ep["expr"]).ids + [SP["<|end_eval|>"]]
    r_ids = [SP["<|result|>"]] + tok.encode(ep["res"]).ids + [SP["<|end_result|>"]]
    a_ids = [SP["<|ans|>"]] + tok.encode(" " + ep["res"]).ids + [SP["<|eos|>"]]
    ids = p_ids + e_ids + r_ids + a_ids
    # Mask prompt & <|result|> tokens from loss; train on <|eval|>...<|end_eval|> and <|ans|>...<|eos|>
    mask = [0] * len(p_ids) + [1] * len(e_ids) + [0] * len(r_ids) + [1] * len(a_ids)
    return ids[:161], mask[:161]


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
def eval_js_exact(model, tok, eval_eps, device):
    model.eval()
    expr_ok, ans_ok, invoke = 0, 0, 0
    samples = []
    for ep in eval_eps:
        p_ids = tok.encode(ep["prompt"]).ids
        cur = list(p_ids)
        gen = []
        for _ in range(64):
            xp = torch.tensor([cur[-160:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                nxt = int(model(xp)[0, -1].float().argmax().item())
            gen.append(nxt)
            cur.append(nxt)
            if nxt == SP["<|end_eval|>"] or (len(gen) == 1 and nxt != SP["<|eval|>"]):
                break
        if gen and gen[0] == SP["<|eval|>"]:
            invoke += 1
            pred_expr = tok.decode([t for t in gen[1:] if t < 8192]).strip()
            if pred_expr.replace(" ", "") == ep["expr"].replace(" ", ""):
                expr_ok += 1
            # Feed ground-truth result when expression matches, else "ERR"
            res_str = ep["res"] if pred_expr.replace(" ", "") == ep["expr"].replace(" ", "") else "ERR"
            ctx = p_ids + gen + [SP["<|result|>"]] + tok.encode(res_str).ids + [SP["<|end_result|>"], SP["<|ans|>"]]
        else:
            pred_expr = ""
            ctx = p_ids + [SP["<|ans|>"]]

        ans_eos = tok.encode(" " + ep["res"]).ids + [SP["<|eos|>"]]
        full = ctx + ans_eos
        x = torch.tensor([full[-160:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)[0].float()[-len(ans_eos):]
        if lg.argmax(dim=-1).tolist() == ans_eos:
            ans_ok += 1
        if len(samples) < 6:
            samples.append((ep["prompt"], pred_expr, ep["expr"], ep["res"]))
    n = len(eval_eps)
    return {
        "invoke_pct": round(100.0 * invoke / n, 1),
        "expr_em_pct": round(100.0 * expr_ok / n, 1),
        "ans_em_pct": round(100.0 * ans_ok / n, 1),
        "samples": samples,
    }


def build_aligned_prose_pool(tok_21m: Tokenizer, n_chunks: int = 8000) -> list[np.ndarray]:
    """Decode bpe8k stories/wiki back to text and re-encode with tokenizer_21m.json so token IDs match 100%."""
    tok_bpe8k = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    st_arr = np.memmap(DATA_DIR / "stories.u16", dtype=np.uint16, mode="r")
    wk_arr = np.memmap(DATA_DIR / "wiki.u16", dtype=np.uint16, mode="r")
    rng = random.Random(7)
    pool = []
    for _ in range(n_chunks):
        arr = st_arr if rng.random() < 0.5 else wk_arr
        i = rng.randint(0, len(arr) - 240)
        txt = tok_bpe8k.decode(arr[i : i + 220].tolist())
        ids = tok_21m.encode(txt).ids
        if len(ids) >= 161:
            pool.append(np.array(ids[:161], dtype=np.int64))
    print(f"Built {len(pool)} aligned prose chunks with tokenizer_21m.json", flush=True)
    return pool


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    prose_pool = build_aligned_prose_pool(tok, n_chunks=6000)
    bench = json.loads(BENCH_JSON.read_text())
    docs_st = [d["prompt"] + d["target"] for d in bench if d["domain"] == "stories"][:10]
    docs_wk = [d["prompt"] + d["target"] for d in bench if d["domain"] == "wiki"][:10]

    model = load_b7m_into_v7(BASE_B7M, new_vocab=VOCAB).to(device)
    b_st = eval_prose(model, tok, docs_st, device)
    b_wk = eval_prose(model, tok, docs_wk, device)
    print(f"[Pretrained Base] Stories={b_st:.4f} Wiki={b_wk:.4f} Mean={0.5*(b_st+b_wk):.4f}", flush=True)

    rng = random.Random(42)
    tr_eps = [encode_js_episode(tok, make_js_episode(rng, "train")) for _ in range(16000)]
    rng_ev = random.Random(999)
    eval_eps = [make_js_episode(rng_ev, "eval") for _ in range(80)]

    steps = 700
    lr_max = 3.0e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()

    model.train()
    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step, steps, warmup_frac=0.10, decay_frac=0.25, min_scale=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr_max * sc

        xs, ys, ms = [], [], []
        # True 50/50 balanced loss: 0.4 * prose_loss + 0.6 * tool_loss (so short tool spans get full gradient!)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(2):
            xs.clear(); ys.clear(); ms.clear()
            for _ in range(6):
                seq = prose_pool[rng.randrange(len(prose_pool))]
                xs.append(seq[:-1]); ys.append(seq[1:]); ms.append(np.ones(160, dtype=np.float32))
            for _ in range(10):
                seq, msk = tr_eps[rng.randrange(len(tr_eps))]
                L = len(seq)
                p = np.zeros(161, dtype=np.int64); p[:L] = seq
                mm = np.zeros(161, dtype=np.float32); mm[:L] = msk
                xs.append(p[:-1]); ys.append(p[1:]); ms.append(mm[1:])

            bx = torch.from_numpy(np.stack(xs)).to(device)
            by = torch.from_numpy(np.stack(ys)).to(device)
            bm = torch.from_numpy(np.stack(ms)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(bx)
                per = F.cross_entropy(lg.view(-1, VOCAB), by.view(-1), reduction="none").view_as(bm)
                l_prose = (per[:6] * bm[:6]).sum() / bm[:6].sum().clamp(min=1.0)
                l_tool = (per[6:] * bm[6:]).sum() / bm[6:].sum().clamp(min=1.0)
                loss = (0.35 * l_prose + 0.65 * l_tool) / 2.0
            scaler.scale(loss).backward()
            tot_loss += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == steps:
            el = time.time() - t0
            print(f"step {step:4d}/{steps} | loss={tot_loss:.4f} | lr={lr_max*sc:.2e} | {el:.1f}s", flush=True)

    f_st = eval_prose(model, tok, docs_st, device)
    f_wk = eval_prose(model, tok, docs_wk, device)
    ev = eval_js_exact(model, tok, eval_eps, device)
    print(f"\n[Final JS-Eval] Stories={f_st:.4f} Wiki={f_wk:.4f} Mean={0.5*(f_st+f_wk):.4f}", flush=True)
    print(f"[Unseen JS Eval] Invoke={ev['invoke_pct']}% | ExprEM={ev['expr_em_pct']}% | AnsEM={ev['ans_em_pct']}%", flush=True)
    for pr, pe, ge, rs in ev["samples"]:
        print(f"  Prompt: {pr} -> Pred: {pe!r} (Gold: {ge!r} => {rs})", flush=True)

    export_model(model, OUT_B7M)
    Path("/tmp/train_js_eval_demo.json").write_text(json.dumps({
        "base_prose": round(0.5 * (b_st + b_wk), 4),
        "final_prose": round(0.5 * (f_st + f_wk), 4),
        "eval": ev,
        "out_b7m": str(OUT_B7M),
    }, indent=2))


if __name__ == "__main__":
    main()
