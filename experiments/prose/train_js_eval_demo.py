"""Fine-tune pretrained 21.35 MB BinLM-v7-Monarch (.b7m) on Prose + Reasoning + raw JS <|eval|>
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
  - Warm-starts with exact packed-scale parity from `web/fusor-monarch/binlm_v7_21m.b7m` (0.945 bpb)
    so prose fluency stays intact while the model learns:
      1. Arbitrary-string copying (random/OOV strings like "sesesewuuii", base64 btoa/atob, reverse, length, case, char counts)
      2. Multi-step reasoning word problems (concise reasoning + 1-2 <|eval|> calls + exact answer)
      3. General JS expressions (arithmetic, Math.*, arrays, filtering/sorting/dedup, JSON, radix/bitwise)
"""

import base64
import json
import math
import random
import string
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
    """Unpack 2-bit .b7m weights into a BinLMV7Monarch with exact packed-scale parity."""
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
        q_int = codes.astype(np.float32) * 2.0 - 3.0
        s_target = 1.5 * sw
        is_hi = np.abs(q_int) > 1.5
        p_hi = float(is_hi.mean())
        p_lo = 1.0 - p_hi
        if 0.0 < p_hi < 1.0:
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


ITEMS = ["apples", "books", "pens", "boxes", "coins", "marbles", "tickets", "cookies", "chairs", "cups"]
NAMES = ["Alice", "Bob", "Cara", "Dan", "Eva", "Leo", "Maya", "Noah", "Sam", "Zoe"]
CONSONANTS = "bcdfghjklmnpqrstvwxyz"
VOWELS = "aeiou"


def _str_hash(s: str) -> int:
    h = 0
    for ch in s:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h


def _rand_str(rng: random.Random, split: str, min_len: int = 2, max_len: int = 11) -> str:
    """Arbitrary random/pseudo-word/alphanumeric strings (strictly disjoint train vs eval)."""
    while True:
        style = rng.randrange(4)
        n = rng.randint(min_len, max_len)
        if style == 0:
            # Random lowercase letters (teaches exact character/subword copying like "sesesewuuii")
            s = "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
        elif style == 1:
            # Syllable-like gibberish / pseudo-words
            s = "".join(rng.choice(CONSONANTS if i % 2 == 0 else VOWELS) for i in range(n))
        elif style == 2:
            # Short alphanumeric token / code
            s = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(rng.randint(2, 8)))
        else:
            # Mixed case short word or 2-word phrase
            if rng.random() < 0.5:
                s = "".join(rng.choice(string.ascii_letters) for _ in range(rng.randint(2, 7)))
            else:
                w1 = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 5)))
                w2 = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 5)))
                s = f"{w1} {w2}"
        if (split == "eval") == (_str_hash(s) % 7 == 0):
            return s


def _pick_pair(rng: random.Random, lo: int, hi: int, split: str) -> tuple[int, int]:
    while True:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if (split == "eval") == (((a * 31 + b) % 7) == 0):
            return a, b


def make_js_episode(rng: random.Random, split: str) -> dict:
    """Broad JS <|eval|> + Reasoning episodes (strictly disjoint train vs eval).

    Each episode has:
      - prompt: str
      - steps: list of (thought_prefix: str, expr: str, res: str)   [1 or 2 turns!]
      - ans: str
    """
    kind = rng.choices(
        [
            "reason_word",
            "reason_multi",
            "str_b64",
            "str_ops",
            "arith",
            "math_fn",
            "arr_ops",
            "radix_bit",
            "json_logic",
        ],
        weights=[22, 10, 14, 16, 12, 7, 10, 5, 4],
    )[0]

    if kind == "reason_word":
        sub = rng.choice(["inventory", "shopping", "rate", "discount", "average", "unit"])
        item = rng.choice(ITEMS)
        name = rng.choice(NAMES)
        if sub == "inventory":
            while True:
                a = rng.randint(10, 95)
                b = rng.randint(1, a - 1)
                if (split == "eval") == (((a * 31 + b) % 7) == 0):
                    break
            if rng.random() < 0.5:
                prompt = rng.choice([
                    f"A store has {a} {item} and sells {b}. How many remain?",
                    f"{name} has {a} {item} and gives away {b}. How many are left?",
                ])
                thought = f" Subtract {b} from {a}:"
                expr = f"{a}-{b}"
                res = str(a - b)
            else:
                c = rng.randint(3, 50)
                prompt = rng.choice([
                    f"A store has {a} {item}, sells {b}, and buys {c} more. How many now?",
                    f"{name} starts with {a} {item}, loses {b}, then finds {c}. Total?",
                ])
                thought = f" Start with {a}, subtract {b}, add {c}:"
                expr = f"{a}-{b}+{c}"
                res = str(a - b + c)
        elif sub == "shopping":
            q1, p1 = _pick_pair(rng, 2, 15, split)
            q2 = rng.randint(2, 12)
            p2 = rng.randint(2, 20)
            i1, i2 = rng.sample(ITEMS, 2)
            prompt = f"{name} buys {q1} {i1} at ${p1} each and {q2} {i2} at ${p2} each. Total cost?"
            thought = f" Multiply quantity by price and sum:"
            expr = f"{q1}*{p1}+{q2}*{p2}"
            res = str(q1 * p1 + q2 * p2)
        elif sub == "rate":
            spd, hrs = _pick_pair(rng, 2, 18, split)
            spd = spd * 5
            prompt = rng.choice([
                f"A train travels at {spd} mph for {hrs} hours. How many miles does it travel?",
                f"A machine makes {spd} parts per hour. How many in {hrs} hours?",
            ])
            thought = f" Multiply rate {spd} by {hrs}:"
            expr = f"{spd}*{hrs}"
            res = str(spd * hrs)
        elif sub == "discount":
            while True:
                p = rng.choice([10, 20, 25, 30, 40, 50])
                k = rng.randint(1, 25)
                if (split == "eval") == ((p + k) % 7 == 0):
                    break
            price = k * 20  # always multiple of 20 so (price * (100 - p)) / 100 is an exact integer in JS
            prompt = f"An item costs ${price} and is {p}% off. What is the sale price?"
            thought = f" Apply {p}% discount to {price}:"
            expr = f"{price}*(100-{p})/100"
            res = str((price * (100 - p)) // 100)
        elif sub == "average":
            while True:
                k = rng.randint(3, 5)
                base = rng.randint(10, 60)
                nums = [base + rng.randint(-8, 12) for _ in range(k)]
                if sum(nums) % k == 0 and ((split == "eval") == (sum(nums) % 7 == 0)):
                    break
            s_nums = ",".join(str(x) for x in nums)
            prompt = f"What is the average of [{s_nums}]?"
            thought = f" Sum the {k} numbers and divide by {k}:"
            expr = f"({ '+'.join(str(x) for x in nums) })/{k}"
            res = str(sum(nums) // k)
        else:
            while True:
                c = rng.randint(-10, 40) * 5
                if (split == "eval") == (abs(c) % 7 == 0):
                    break
            prompt = rng.choice([
                f"Convert {c} degrees Celsius to Fahrenheit.",
                f"What is {c}C in Fahrenheit?",
            ])
            thought = f" Use F = C * 9 / 5 + 32:"
            expr = f"{c}*9/5+32"
            res = str((c * 9) // 5 + 32)
        return {"kind": kind, "prompt": prompt, "steps": [(thought, expr, res)], "ans": res}

    if kind == "reason_multi":
        # 2-step chained reasoning with TWO <|eval|> calls!
        sub = rng.choice(["split_bill", "profit"])
        if sub == "split_bill":
            while True:
                people = rng.randint(2, 6)
                per = rng.randint(10, 45)
                tip = rng.randint(1, 8) * people
                subtotal = people * per
                if (split == "eval") == ((subtotal + tip) % 7 == 0):
                    break
            prompt = f"{people} friends split a ${subtotal} bill plus a ${tip} tip equally. How much does each pay?"
            s1_res = str(subtotal + tip)
            s2_res = str((subtotal + tip) // people)
            steps = [
                (" First add bill and tip:", f"{subtotal}+{tip}", s1_res),
                (f" Divide by {people}:", f"{s1_res}/{people}", s2_res),
            ]
            return {"kind": kind, "prompt": prompt, "steps": steps, "ans": s2_res}
        else:
            qty, buy_p = _pick_pair(rng, 4, 25, split)
            sell_p = buy_p + rng.randint(3, 18)
            item = rng.choice(ITEMS)
            prompt = f"A shop buys {qty} {item} for ${buy_p} each and sells them for ${sell_p} each. What is the total profit?"
            diff = str(sell_p - buy_p)
            tot = str(qty * (sell_p - buy_p))
            steps = [
                (" Profit per item:", f"{sell_p}-{buy_p}", diff),
                (f" Multiply by {qty}:", f"{diff}*{qty}", tot),
            ]
            return {"kind": kind, "prompt": prompt, "steps": steps, "ans": tot}

    if kind == "str_b64":
        s = _rand_str(rng, split, min_len=2, max_len=10)
        b64 = base64.b64encode(s.encode("utf-8")).decode("ascii")
        if rng.random() < 0.7:
            prompt = rng.choice([
                f'text "{s}" converted to base64:',
                f'Convert "{s}" to base64.',
                f'Base64 encode "{s}".',
                f'What is "{s}" in base64?',
            ])
            expr = f'btoa("{s}")'
            res = b64
        else:
            prompt = rng.choice([
                f'Decode base64 "{b64}".',
                f'base64 "{b64}" to text:',
                f'What is atob("{b64}")?',
            ])
            expr = f'atob("{b64}")'
            res = s
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    if kind == "str_ops":
        sub = rng.choice(["rev", "rev", "len", "upper", "count_ch", "palin"])
        s = _rand_str(rng, split, min_len=3, max_len=12)
        if sub == "rev":
            prompt = rng.choice([
                f'Reverse the string "{s}".',
                f'Reverse "{s}".',
                f'What is "{s}" backwards?',
            ])
            expr = f'"{s}".split("").reverse().join("")'
            res = s[::-1]
        elif sub == "len":
            prompt = rng.choice([
                f'How many characters are in "{s}"?',
                f'Length of "{s}".',
            ])
            expr = f'"{s}".length'
            res = str(len(s))
        elif sub == "upper":
            prompt = rng.choice([
                f'Convert "{s}" to uppercase.',
                f'Uppercase "{s}":',
            ])
            expr = f'"{s}".toUpperCase()'
            res = s.upper()
        elif sub == "count_ch":
            ch = rng.choice(s.replace(" ", "") or "a")
            prompt = f'How many times does "{ch}" appear in "{s}"?'
            expr = f'"{s}".split("{ch}").length-1'
            res = str(s.count(ch))
        else:
            if rng.random() < 0.5:
                half = _rand_str(rng, split, min_len=2, max_len=5).replace(" ", "")
                s = half + half[::-1]
            prompt = f'Is "{s}" a palindrome?'
            expr = f'"{s}"==="{s}".split("").reverse().join("")'
            res = "true" if s == s[::-1] else "false"
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    if kind == "arith":
        sub = rng.choice(["mul_add", "mul", "add_sub", "pct", "mod"])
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
        elif sub == "mod":
            a, b = _pick_pair(rng, 25, 400, split)
            b = max(3, b % 37 + 3)
            expr = f"{a}%{b}"
            res = str(a % b)
            prompt = f"What is the remainder when {a} is divided by {b}?"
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
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    if kind == "math_fn":
        sub = rng.choice(["sqrt", "pow", "fact"])
        if sub == "sqrt":
            while True:
                k = rng.randint(5, 99)
                if (split == "eval") == (k % 7 == 0):
                    break
            n = k * k
            expr = f"Math.sqrt({n})"
            res = str(k)
            prompt = rng.choice([f"What is the square root of {n}?", f"Compute sqrt({n})."])
        elif sub == "pow":
            while True:
                base = rng.randint(2, 6)
                exp = rng.randint(3, 12)
                if (split == "eval") == ((base + exp) % 5 == 0):
                    break
            expr = f"Math.pow({base},{exp})"
            res = str(base ** exp)
            prompt = rng.choice([f"What is {base} to the power of {exp}?", f"Compute {base}^{exp}."])
        else:
            while True:
                n = rng.randint(3, 10)
                if (split == "eval") == (n in (6, 9)):
                    break
            arr = ",".join(str(i) for i in range(1, n + 1))
            expr = f"[{arr}].reduce((a,b)=>a*b,1)"
            res = str(math.factorial(n))
            prompt = rng.choice([f"What is {n} factorial?", f"Compute {n}!."])
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    if kind == "arr_ops":
        while True:
            nums = [rng.randint(10, 99) for _ in range(rng.randint(4, 5))]
            if (split == "eval") == (sum(nums) % 7 == 0):
                break
        s_nums = "[" + ",".join(str(x) for x in nums) + "]"
        sub = rng.choice(["sort_asc", "sort_desc", "sum", "even_sum", "range", "dedup"])
        if sub == "sort_asc":
            expr = f"{s_nums}.sort((a,b)=>a-b)"
            res = ",".join(str(x) for x in sorted(nums))
            prompt = rng.choice([f"Sort {s_nums} ascending.", f"Order {s_nums} from smallest to largest."])
        elif sub == "sort_desc":
            expr = f"{s_nums}.sort((a,b)=>b-a)"
            res = ",".join(str(x) for x in sorted(nums, reverse=True))
            prompt = f"Sort {s_nums} descending."
        elif sub == "sum":
            expr = f"{s_nums}.reduce((a,b)=>a+b,0)"
            res = str(sum(nums))
            prompt = f"Sum {s_nums}."
        elif sub == "even_sum":
            expr = f"{s_nums}.filter(x=>x%2===0).reduce((a,b)=>a+b,0)"
            res = str(sum(x for x in nums if x % 2 == 0))
            prompt = f"Sum even numbers in {s_nums}."
        elif sub == "range":
            csv = ",".join(str(x) for x in nums)
            expr = f"Math.max({csv})-Math.min({csv})"
            res = str(max(nums) - min(nums))
            prompt = f"Max minus min of [{csv}]."
        else:
            nums[1] = nums[0]
            s_nums = "[" + ",".join(str(x) for x in nums) + "]"
            seen = list(dict.fromkeys(nums))
            expr = f"[...new Set({s_nums})]"
            res = ",".join(str(x) for x in seen)
            prompt = f"Remove duplicates from {s_nums}."
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    if kind == "radix_bit":
        sub = rng.choice(["to_hex", "to_bin", "from_hex", "xor"])
        if sub in ("to_hex", "to_bin"):
            while True:
                n = rng.randint(16, 400)
                if (split == "eval") == (n % 7 == 0):
                    break
            base, name = (16, "hex") if sub == "to_hex" else (2, "binary")
            expr = f"({n}).toString({base})"
            res = format(n, "x") if base == 16 else format(n, "b")
            prompt = f"Convert {n} to {name}."
        elif sub == "from_hex":
            while True:
                n = rng.randint(16, 511)
                if (split == "eval") == (n % 7 == 0):
                    break
            hx = format(n, "x")
            expr = f'parseInt("{hx}",16)'
            res = str(n)
            prompt = f'Convert hex "{hx}" to decimal.'
        else:
            a, b = _pick_pair(rng, 5, 255, split)
            expr = f"{a}^{b}"
            res = str(a ^ b)
            prompt = f"What is {a} XOR {b}?"
        return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}

    # json_logic
    a, b = _pick_pair(rng, 10, 99, split)
    key = rng.choice(["x", "y", "val", "n", "id"])
    prompt = f'Extract "{key}" from JSON {{"{key}":{a},"z":{b}}}.'
    expr = f'JSON.parse(\'{{"{key}":{a},"z":{b}}}\').{key}'
    res = str(a)
    return {"kind": kind, "prompt": prompt, "steps": [("", expr, res)], "ans": res}


def encode_js_episode(tok: Tokenizer, ep: dict) -> tuple[list[int], list[int]]:
    p_ids = tok.encode(ep["prompt"]).ids
    ids = list(p_ids)
    mask = [0] * len(p_ids)
    for thought, expr, res in ep["steps"]:
        if thought:
            t_ids = tok.encode(thought).ids
            ids.extend(t_ids)
            mask.extend([1] * len(t_ids))
        e_ids = [SP["<|eval|>"]] + tok.encode(expr).ids + [SP["<|end_eval|>"]]
        r_ids = [SP["<|result|>"]] + tok.encode(res).ids + [SP["<|end_result|>"]]
        ids.extend(e_ids)
        mask.extend([1] * len(e_ids))
        ids.extend(r_ids)
        mask.extend([0] * len(r_ids))  # Mask <|result|> from loss!
    a_ids = [SP["<|ans|>"]] + tok.encode(" " + ep["ans"]).ids + [SP["<|eos|>"]]
    ids.extend(a_ids)
    mask.extend([1] * len(a_ids))
    return ids[:193], mask[:193]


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
def eval_js_exact(model, tok, eval_eps, device, run_js=None):
    """Evaluate unseen single/multi-step episodes with autonomous thought + <|eval|> decoding."""
    model.eval()
    expr_ok, ans_ok, invoke = 0, 0, 0
    samples = []
    for ep in eval_eps:
        p_ids = tok.encode(ep["prompt"]).ids
        cur = list(p_ids)
        first_expr = ""
        saw_eval = False
        all_matched = True

        # Autonomously decode every eval turn in the episode (never inject reference follow-up calls!)
        for turn_i, (_, gold_expr, gold_res) in enumerate(ep["steps"]):
            in_eval = False
            eval_buf = []
            turn_expr = ""
            turn_saw_eval = False
            for _ in range(96):
                xp = torch.tensor([cur[-192:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    nxt = int(model(xp)[0, -1].float().argmax().item())
                cur.append(nxt)
                if nxt == SP["<|eval|>"]:
                    in_eval = True
                    turn_saw_eval = True
                    eval_buf = []
                elif in_eval and nxt == SP["<|end_eval|>"]:
                    turn_expr = tok.decode(eval_buf).strip()
                    break
                elif in_eval and nxt < 8192:
                    eval_buf.append(nxt)
                elif nxt in (SP["<|eos|>"], SP["<|ans|>"]):
                    break
            if turn_i == 0:
                first_expr = turn_expr
                saw_eval = turn_saw_eval
            if turn_saw_eval:
                matched = (turn_expr == gold_expr.strip())
                if not matched:
                    all_matched = False
                if run_js is not None:
                    ok, out, _ = run_js(turn_expr)
                    res_str = out if ok else "ERR"
                else:
                    res_str = gold_res if matched else "ERR"
                cur = cur + [SP["<|result|>"]] + tok.encode(res_str).ids + [SP["<|end_result|>"]]
            else:
                all_matched = False
                break

        if saw_eval:
            invoke += 1
            if all_matched:
                expr_ok += 1
            ctx = cur if cur[-1] == SP["<|ans|>"] else cur + [SP["<|ans|>"]]
        else:
            ctx = p_ids + [SP["<|ans|>"]]

        ans_eos = tok.encode(" " + ep["ans"]).ids + [SP["<|eos|>"]]
        full = ctx + ans_eos
        x = torch.tensor([full[-192:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(x)[0].float()[-len(ans_eos):]
        if lg.argmax(dim=-1).tolist() == ans_eos:
            ans_ok += 1
        if len(samples) < 10:
            samples.append((ep["kind"], ep["prompt"], first_expr, gold_expr, ep["ans"]))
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
        i = rng.randint(0, len(arr) - 260)
        txt = tok_bpe8k.decode(arr[i : i + 250].tolist())
        ids = tok_21m.encode(txt).ids
        if len(ids) >= 193:
            pool.append(np.array(ids[:193], dtype=np.int64))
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
    tr_eps = [encode_js_episode(tok, make_js_episode(rng, "train")) for _ in range(36000)]
    rng_ev = random.Random(999)
    eval_eps = [make_js_episode(rng_ev, "eval") for _ in range(100)]

    steps = 1600
    lr_max = 3.0e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()

    model.train()
    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.25, min_scale=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr_max * sc

        xs, ys, ms = [], [], []
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(2):
            xs.clear(); ys.clear(); ms.clear()
            for _ in range(5):
                seq = prose_pool[rng.randrange(len(prose_pool))]
                xs.append(seq[:-1]); ys.append(seq[1:]); ms.append(np.ones(192, dtype=np.float32))
            for _ in range(11):
                seq, msk = tr_eps[rng.randrange(len(tr_eps))]
                L = len(seq)
                p = np.zeros(193, dtype=np.int64); p[:L] = seq
                mm = np.zeros(193, dtype=np.float32); mm[:L] = msk
                xs.append(p[:-1]); ys.append(p[1:]); ms.append(mm[1:])

            bx = torch.from_numpy(np.stack(xs)).to(device)
            by = torch.from_numpy(np.stack(ys)).to(device)
            bm = torch.from_numpy(np.stack(ms)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(bx)
                per = F.cross_entropy(lg.view(-1, VOCAB), by.view(-1), reduction="none").view_as(bm)
                l_prose = (per[:5] * bm[:5]).sum() / bm[:5].sum().clamp(min=1.0)
                l_tool = (per[5:] * bm[5:]).sum() / bm[5:].sum().clamp(min=1.0)
                loss = (0.30 * l_prose + 0.70 * l_tool) / 2.0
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

    # Also test Evan's exact real-world probes!
    probes = [
        {"kind": "probe_b64", "prompt": 'text "hi" converted to base64:', "steps": [("", 'btoa("hi")', "aGk=")], "ans": "aGk="},
        {"kind": "probe_rev", "prompt": 'Reverse the string "sesesewuuii".', "steps": [("", '"sesesewuuii".split("").reverse().join("")', "iiuuweseses")], "ans": "iiuuweseses"},
        {"kind": "probe_reason", "prompt": "A store has 12 apples and sells 5. How many remain?", "steps": [(" Subtract 5 from 12:", "12-5", "7")], "ans": "7"},
    ]
    probe_ev = eval_js_exact(model, tok, probes, device)

    print(f"\n[Final JS-Eval] Stories={f_st:.4f} Wiki={f_wk:.4f} Mean={0.5*(f_st+f_wk):.4f}", flush=True)
    print(f"[Unseen JS Eval] Invoke={ev['invoke_pct']}% | ExprEM={ev['expr_em_pct']}% | AnsEM={ev['ans_em_pct']}%", flush=True)
    for kd, pr, pe, ge, rs in ev["samples"]:
        print(f"  [{kd}] {pr} -> Pred: {pe!r} (Gold: {ge!r} => {rs})", flush=True)
    print("\n[User Probes]", flush=True)
    for kd, pr, pe, ge, rs in probe_ev["samples"]:
        print(f"  [{kd}] {pr} -> Pred: {pe!r} (Gold: {ge!r} => {rs})", flush=True)

    export_model(model, OUT_B7M)
    Path("/tmp/train_js_eval_demo.json").write_text(json.dumps({
        "base_prose": round(0.5 * (b_st + b_wk), 4),
        "final_prose": round(0.5 * (f_st + f_wk), 4),
        "eval": ev,
        "probes": probe_ev,
        "out_b7m": str(OUT_B7M),
    }, indent=2))


if __name__ == "__main__":
    main()
