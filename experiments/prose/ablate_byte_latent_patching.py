"""Track 2 Matched-VRAM (~4.0 MB packed) A/B on T4:
  P0: BPE-8k Baseline (V=8192, D=640, L=8 — 2.62 MB spent on BPE emb+head!)
  P1: Byte-Latent Patching (V=256, local byte enc/dec <0.3 MB, reclaims ~2.3 MB into
      deeper W2A4 Monarch trunk L=20 at EXACT matched ~4.0 MB packed VRAM!)
  P2: P1 Byte-Latent Patching + 0-RTT 4 KB Byte-Engram (8.39 MB off-VRAM)

All 3 trained on the EXACT same byte budget (~12M UTF-8 bytes of Stories + Wiki)
and evaluated on exact UTF-8 bits-per-byte (bpb) on:
  1. benchmark/test.json (Stories + Wiki)
  2. Held-out JSON / numbers / code snippets (exact byte bpb)
"""

import json
import math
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
    _apply_rope,
    _precompute_rope,
    quant_w_2plane_ste_given_scale,
    wsd_lr_scale,
)

DATA_DIR = Path("/home/ubuntu/prose-data")
BENCH_TEST = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark/test.json")

STRUCTURED_SNIPPETS = [
    '{"tool":"sql_query","args":{"table":"users_2026","limit":42,"offset":128,"filters":["active","verified"]}}',
    '{"tool":"calc","args":{"expr":"(14829 * 37) + 90412 / 16","precision":6,"units":"usd"}}',
    'def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n',
    '{"id":"evt_908172","ts":"2026-12-30T12:45:09Z","metrics":{"bpb":1.3677,"mb":33.55,"tps":16240},"ok":true}',
    'SELECT dept_id, COUNT(*) AS n, AVG(salary) FROM employees WHERE hire_year >= 2022 GROUP BY dept_id ORDER BY n DESC LIMIT 10;',
    '{"tool":"fetch_doc","args":{"url":"https://api.example.com/v2/items?page=14&sort=desc","timeout_ms":2500}}',
]


class MonarchBlock(nn.Module):
    def __init__(self, d: int, h: int, kv_h: int, m: int, g: int, has_engram: bool = False):
        super().__init__()
        self.h, self.kv_h, self.hd = h, kv_h, d // h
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, e_vec: torch.Tensor | None = None) -> torch.Tensor:
        if self.engram_gate is not None and e_vec is not None:
            x = x + self.engram_gate(x, e_vec)
        B, T, D = x.shape
        h_in = self.n1(x)
        q = self.qn(self.wq(h_in).view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.kn(self.wk(h_in).view(B, T, self.kv_h, self.hd)).transpose(1, 2)
        v = self.wv(h_in).view(B, T, self.kv_h, self.hd).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.kv_h != self.h))
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class BPEBaselineLM(nn.Module):
    """P0: Standard BPE-8k W2A4 Monarch (~4.0 MB packed)."""

    def __init__(self, V: int = 8192, d: int = 640, L: int = 8, h: int = 10, kv_h: int = 5, m: int = 1920, g: int = 4, max_t: int = 256):
        super().__init__()
        self.V = V
        self.emb = nn.Parameter(torch.empty(V, d).normal_(0.0, 0.02))
        cos, sin = _precompute_rope(d // h, max_t)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([MonarchBlock(d, h, kv_h, m, g) for _ in range(L)])
        self.nf = FastRMSNorm(d)
        self.head = W2A4Linear(d, V)

    def packed_mb(self) -> float:
        # 2-bit packed core size
        w_cnt = self.emb.numel() + sum(p.numel() for n, p in self.named_parameters() if n != "emb" and p.ndim >= 2)
        return (w_cnt * 2) / 8 / 1e6

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        with torch.no_grad():
            s = self.emb.abs().mean().clamp(min=1e-4)
        x = quant_w_2plane_ste_given_scale(F.embedding(ids, self.emb), s) * (s / 1.5)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.nf(x))


class BytePatchEngramBank(nn.Module):
    """0-RTT 4 KB Byte-Engram keyed by previous 4-byte patch signature p_{t-1}."""

    P2 = (1000003, 1000033, 1000037, 1000039)
    P3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(self, n_pages: int = 2048, slots_per_page: int = 256, head_dim: int = 64):
        super().__init__()
        self.n_pages = n_pages
        self.slots_per_page = slots_per_page
        self.head_dim = head_dim
        self.e_dim = 8 * head_dim
        self.register_buffer("p2", torch.tensor(self.P2, dtype=torch.long), persistent=False)
        self.register_buffer("p3", torch.tensor(self.P3, dtype=torch.long), persistent=False)
        self.register_buffer("shifts", torch.arange(1, 5, dtype=torch.long), persistent=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots_per_page, head_dim).normal_(0.0, 0.02))

    def lookup(self, patch_bytes: torch.Tensor) -> torch.Tensor:
        """patch_bytes: [B, N_p, P] uint8/long -> canonical 32-bit patch hash."""
        B, Np, P = patch_bytes.shape
        # Lowercase ASCII bytes for canonicalization (A-Z -> a-z)
        pb = torch.where((patch_bytes >= 65) & (patch_bytes <= 90), patch_bytes + 32, patch_bytes)
        sig = (pb[:, :, 0] << 24) | (pb[:, :, 1] << 16) | (pb[:, :, 2] << 8) | pb[:, :, 3]
        s1 = F.pad(sig[:, :-1], (1, 0), value=0)
        s2 = F.pad(sig[:, :-2], (2, 0), value=0)
        page = (s1 * 1000081) & (self.n_pages - 1)
        base = (page * self.slots_per_page).unsqueeze(-1)
        m = self.slots_per_page - 1
        su = sig.unsqueeze(-1)
        s2u = s2.unsqueeze(-1)
        idx2 = base + (((su * self.p2) ^ (su >> self.shifts)) & m)
        idx3 = base + (((s2u * self.p3) ^ (su * (self.p3 * 13 + 7))) & m)
        all_idx = torch.cat((idx2, idx3), dim=-1)
        with torch.no_grad():
            sc = self.tab[::16].abs().mean().clamp(min=1e-4)
        raw = F.embedding(all_idx, self.tab)
        q = quant_w_2plane_ste_given_scale(raw, sc) * (sc / 1.5)
        return q.reshape(B, Np, self.e_dim)

    def off_vram_mb(self) -> float:
        return (self.tab.numel() * 2) / 8 / 1e6


class ByteLatentMonarchLM(nn.Module):
    """P1 / P2: Byte-Latent Patching (P=4 bytes/patch) + deeper W2A4 Monarch trunk at matched ~4.0 MB packed VRAM!
    Strict causality:
      - Patch k summarizes bytes [4k, 4k+1, 4k+2, 4k+3].
      - Global Monarch trunk processes patches causally -> h_patch[k] sees bytes <= 4k+3.
      - Local Byte Decoder predicts byte t (inside patch p = t//4, sub-offset r = t%4) using:
          * global context h_patch[p - 1] (all previous patches < p, shifted right by 1 patch!)
          * causal local byte attention over bytes [<= t - 1] (strictly causal 1-step-ahead byte prediction!).
    """

    def __init__(
        self,
        patch_size: int = 4,
        d_byte: int = 256,
        d: int = 640,
        L: int = 20,
        h: int = 10,
        kv_h: int = 5,
        m: int = 1920,
        g: int = 4,
        max_p: int = 256,
        use_byte_engram: bool = False,
    ):
        super().__init__()
        self.P = patch_size
        self.d_byte = d_byte
        self.d = d
        self.use_byte_engram = use_byte_engram

        # Tiny byte embedding & local causal encoder/decoder (V=256!)
        self.byte_emb = nn.Embedding(256, d_byte)
        self.enc_conv = nn.Conv1d(d_byte, d_byte, kernel_size=4, padding=0, groups=4)
        self.patch_in = W2A4Linear(patch_size * d_byte, d)

        cos, sin = _precompute_rope(d // h, max_p)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        engram_layers = (2, 10) if use_byte_engram else ()
        self.engram_bank = BytePatchEngramBank(n_pages=2048, slots_per_page=256, head_dim=64) if use_byte_engram else None
        self.blocks = nn.ModuleList([MonarchBlock(d, h, kv_h, m, g, has_engram=(i in engram_layers)) for i in range(L)])
        self.nf = FastRMSNorm(d)

        # Local Byte Decoder: projects global patch context h_patch[p-1] + sub-position emb + causal byte history
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d))
        self.global_to_byte = W2A4Linear(d, d_byte)
        self.sub_pos_emb = nn.Embedding(patch_size, d_byte)
        self.dec_block = MonarchBlock(d_byte, h=4, kv_h=2, m=d_byte * 3, g=4)
        cos_b, sin_b = _precompute_rope(d_byte // 4, max_p * patch_size)
        self.register_buffer("byte_cos", cos_b, persistent=False)
        self.register_buffer("byte_sin", sin_b, persistent=False)
        self.dec_norm = FastRMSNorm(d_byte)
        self.byte_head = W2A4Linear(d_byte, 256)

    def packed_mb(self) -> float:
        w_cnt = 0
        for n, p in self.named_parameters():
            if n.startswith("engram_bank."):
                continue
            if p.ndim >= 2:
                w_cnt += p.numel()
        return (w_cnt * 2) / 8 / 1e6

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """byte_ids: [B, T_b] (T_b divisible by P) -> logits [B, T_b, 256] predicting byte_ids[:, t+1]."""
        B, Tb = byte_ids.shape
        Np = Tb // self.P
        bx = self.byte_emb(byte_ids)  # [B, Tb, d_byte]

        # Causal local conv over bytes (left-pad by 3 so position t only sees <= t)
        bc = F.silu(self.enc_conv(F.pad(bx.transpose(1, 2), (3, 0))).transpose(1, 2))
        bx_enc = bx + bc

        # Form patches [B, Np, P * d_byte] -> global Monarch trunk [B, Np, d]
        patches = bx_enc.view(B, Np, self.P * self.d_byte)
        x = self.patch_in(patches)
        cos = self.rope_cos[:, :, :Np, :].to(x.dtype)
        sin = self.rope_sin[:, :, :Np, :].to(x.dtype)
        e_vec = self.engram_bank.lookup(byte_ids.view(B, Np, self.P)) if self.engram_bank is not None else None
        for blk in self.blocks:
            x = blk(x, cos, sin, e_vec=e_vec)
        h_global = self.nf(x)  # [B, Np, d]

        # STRICT CAUSALITY SHIFT:
        # At byte index t (predicting byte t+1):
        #   - bytes t = 0..2 (within patch 0) only have bos_patch (no completed patch yet)
        #   - byte t = 3 (last byte of patch 0, predicting byte 4) can see h_global[:, 0]!
        #   - in general, byte t can see h_global[:, (t - 3) // 4] when t >= 3 (shifted right by P-1 bytes!).
        # Expand h_global [B, Np, d] -> [B, Np, P, d] -> [B, Tb, d], then shift right by (P - 1) bytes with bos_patch!
        h_rep = h_global.unsqueeze(2).expand(B, Np, self.P, self.d).reshape(B, Tb, self.d)
        bos = self.bos_patch.expand(B, self.P - 1, self.d).to(h_rep.dtype)
        h_ctx = torch.cat([bos, h_rep[:, :-(self.P - 1), :]], dim=1)  # [B, Tb, d] — strictly causal!

        sub_idx = (torch.arange(Tb, device=byte_ids.device) % self.P).unsqueeze(0)
        dec_in = bx + self.global_to_byte(h_ctx) + self.sub_pos_emb(sub_idx)
        cb = self.byte_cos[:, :, :Tb, :].to(dec_in.dtype)
        sb = self.byte_sin[:, :, :Tb, :].to(dec_in.dtype)
        dec_out = self.dec_block(dec_in, cb, sb)
        return self.byte_head(self.dec_norm(dec_out))


# ---------------- Byte Corpus Preparation & Evaluation ----------------

def decode_u16_to_bytes(arr: np.ndarray, tok: Tokenizer, n_tokens: int = 2_000_000) -> np.ndarray:
    """Decode a contiguous slice of BPE tokens into exact UTF-8 uint8 bytes."""
    chunk = 50_000
    parts = []
    for i in range(0, min(len(arr), n_tokens), chunk):
        txt = tok.decode(arr[i : i + chunk].tolist())
        parts.append(np.frombuffer(txt.encode("utf-8"), dtype=np.uint8))
    return np.concatenate(parts)


@torch.no_grad()
def eval_bpe_bpb(model: BPEBaselineLM, tok: Tokenizer, texts: list[str], device: torch.device) -> float:
    model.eval()
    total_nll, total_bytes = 0.0, 0
    for txt in texts:
        ids = tok.encode(txt).ids
        if len(ids) < 2:
            continue
        # Chunk at 160 tokens matching training window
        for s in range(0, len(ids) - 1, 160):
            seg = ids[s : s + 161]
            if len(seg) < 2:
                continue
            x = torch.tensor([seg[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([seg[1:]], dtype=torch.long, device=device)
            lg = model(x)
            total_nll += F.cross_entropy(lg.reshape(-1, model.V).float(), y.reshape(-1), reduction="sum").item()
        total_bytes += len(txt.encode("utf-8"))
    return total_nll / (total_bytes * math.log(2))


@torch.no_grad()
def eval_byte_bpb(model: ByteLatentMonarchLM, texts: list[str], device: torch.device) -> float:
    model.eval()
    total_nll, total_bytes = 0.0, 0
    W = 640  # 160 patches * 4 bytes (exact same receptive field as 160 BPE tokens!)
    for txt in texts:
        b = list(txt.encode("utf-8"))
        if len(b) < 2:
            continue
        for s in range(0, len(b) - 1, W):
            seg = b[s : s + W + 1]
            if len(seg) < 2:
                continue
            inp = seg[:-1]
            tgt = seg[1:]
            # Pad to multiple of P=4 for patching; compute loss ONLY on real bytes
            n_real = len(inp)
            pad_len = (-n_real) % model.P
            inp_p = inp + [0] * pad_len
            x = torch.tensor([inp_p], dtype=torch.long, device=device)
            lg = model(x)[:, :n_real, :]
            y = torch.tensor([tgt], dtype=torch.long, device=device)
            total_nll += F.cross_entropy(lg.reshape(-1, 256).float(), y.reshape(-1), reduction="sum").item()
        total_bytes += len(b)
    return total_nll / (total_bytes * math.log(2))


def train_and_eval():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(DATA_DIR / "bpe8k/tokenizer.json"))
    stories_u16 = np.memmap(DATA_DIR / "bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki_u16 = np.memmap(DATA_DIR / "bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    print("Preparing exact matched UTF-8 byte streams from stories.u16 + wiki.u16...", flush=True)
    stories_b = decode_u16_to_bytes(stories_u16, tok, n_tokens=1_500_000)
    wiki_b = decode_u16_to_bytes(wiki_u16, tok, n_tokens=1_500_000)

    bench = json.loads(BENCH_TEST.read_text())
    st_texts = [x["prompt"] + x["target"] for x in bench if x["domain"] == "stories"]
    wk_texts = [x["prompt"] + x["target"] for x in bench if x["domain"] == "wiki"]

    steps = 600
    results = []

    # ---- P0: BPE-8k Baseline (~4.0 MB packed, B=32, T=160 tokens ≈ 640 bytes/seq) ----
    torch.manual_seed(42)
    np.random.seed(42)
    m0 = BPEBaselineLM(V=8192, d=640, L=8, h=10, kv_h=5, m=1920, g=4).to(device)
    print(f"P0 BPE-8k core packed_mb = {m0.packed_mb():.2f} MB (L=8)", flush=True)
    opt0 = torch.optim.AdamW([
        {"params": [p for n, p in m0.named_parameters() if n != "emb"], "lr": 1.8e-3, "weight_decay": 0.01},
        {"params": [m0.emb], "lr": 1.8e-3, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), fused=True)
    scaler0 = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(42)
    B, T = 32, 160
    offs = np.arange(T + 1)[None, :]
    t0 = time.time()
    for step in range(1, steps + 1):
        m0.train()
        sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.20, min_scale=0.05)
        for pg in opt0.param_groups:
            pg["lr"] = 1.8e-3 * sc
        s1 = rng.integers(0, 1_500_000 - T - 1, size=B // 2)
        s2 = rng.integers(0, 1_500_000 - T - 1, size=B // 2)
        arr = np.concatenate([stories_u16[s1[:, None] + offs], wiki_u16[s2[:, None] + offs]], axis=0)
        bt = torch.from_numpy(arr.astype(np.int64)).to(device)
        opt0.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m0(bt[:, :-1]).reshape(-1, 8192).float(), bt[:, 1:].reshape(-1))
        scaler0.scale(loss).backward()
        scaler0.unscale_(opt0)
        torch.nn.utils.clip_grad_norm_(m0.parameters(), 1.0)
        scaler0.step(opt0)
        scaler0.update()
    dt0 = time.time() - t0
    r0 = {
        "name": "P0_BPE8k_L8",
        "core_mb": round(m0.packed_mb(), 2),
        "off_vram_mb": 0.0,
        "stories_bpb": round(eval_bpe_bpb(m0, tok, st_texts, device), 4),
        "wiki_bpb": round(eval_bpe_bpb(m0, tok, wk_texts, device), 4),
        "struct_bpb": round(eval_bpe_bpb(m0, tok, STRUCTURED_SNIPPETS, device), 4),
        "sec": round(dt0, 1),
    }
    r0["mean_bpb"] = round(0.5 * (r0["stories_bpb"] + r0["wiki_bpb"]), 4)
    results.append(r0)
    print(f"[P0_BPE8k_L8       core={r0['core_mb']:.2f}MB] Stories={r0['stories_bpb']:.4f} Wiki={r0['wiki_bpb']:.4f} MEAN={r0['mean_bpb']:.4f} | Struct/JSON/Code={r0['struct_bpb']:.4f} ({dt0:.1f}s)", flush=True)

    # ---- P1 & P2: Byte-Latent Patching (P=4, L=20 -> exact matched ~4.0 MB packed!) ----
    for name, use_eng in [("P1_BytePatch_L20", False), ("P2_BytePatch_Eng", True)]:
        torch.manual_seed(42)
        np.random.seed(42)
        # L=19 gives ~4.00 MB packed core (exact match to P0's 3.90 MB!)
        m = ByteLatentMonarchLM(patch_size=4, d_byte=256, d=640, L=19, h=10, kv_h=5, m=1920, g=4, use_byte_engram=use_eng).to(device)
        off_mb = m.engram_bank.off_vram_mb() if use_eng else 0.0
        print(f"{name} core packed_mb = {m.packed_mb():.2f} MB (L=19) + off_vram = {off_mb:.2f} MB", flush=True)
        core_p = [p for n, p in m.named_parameters() if not n.startswith("engram_bank.")]
        mem_p = [p for n, p in m.named_parameters() if n.startswith("engram_bank.")]
        groups = [{"params": core_p, "lr": 1.8e-3, "weight_decay": 0.01}]
        if mem_p:
            groups.append({"params": mem_p, "lr": 9.0e-3, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
        scaler = torch.amp.GradScaler("cuda")

        rng = np.random.default_rng(42)
        B_b, Tb = 32, 640  # 640 UTF-8 bytes = exact same ~160 BPE tokens per sequence!
        offs_b = np.arange(Tb + 1)[None, :]
        t0 = time.time()
        for step in range(1, steps + 1):
            m.train()
            sc = wsd_lr_scale(step, steps, warmup_frac=0.08, decay_frac=0.20, min_scale=0.05)
            opt.param_groups[0]["lr"] = 1.8e-3 * sc
            if mem_p:
                opt.param_groups[1]["lr"] = 9.0e-3 * sc
            s1 = rng.integers(0, len(stories_b) - Tb - 1, size=B_b // 2)
            s2 = rng.integers(0, len(wiki_b) - Tb - 1, size=B_b // 2)
            arr = np.concatenate([stories_b[s1[:, None] + offs_b], wiki_b[s2[:, None] + offs_b]], axis=0)
            bt = torch.from_numpy(arr.astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(bt[:, :-1]).reshape(-1, 256).float(), bt[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        dt = time.time() - t0
        r = {
            "name": name,
            "core_mb": round(m.packed_mb(), 2),
            "off_vram_mb": round(off_mb, 2),
            "stories_bpb": round(eval_byte_bpb(m, st_texts, device), 4),
            "wiki_bpb": round(eval_byte_bpb(m, wk_texts, device), 4),
            "struct_bpb": round(eval_byte_bpb(m, STRUCTURED_SNIPPETS, device), 4),
            "sec": round(dt, 1),
        }
        r["mean_bpb"] = round(0.5 * (r["stories_bpb"] + r["wiki_bpb"]), 4)
        results.append(r)
        print(f"[{name:18s} core={r['core_mb']:.2f}MB] Stories={r['stories_bpb']:.4f} Wiki={r['wiki_bpb']:.4f} MEAN={r['mean_bpb']:.4f} | Struct/JSON/Code={r['struct_bpb']:.4f} ({dt:.1f}s)", flush=True)
        Path("/tmp/ablate_byte_latent.json").write_text(json.dumps(results, indent=2))

    Path("/tmp/ablate_byte_latent.json").write_text(json.dumps(results, indent=2))
    print("\nTRACK 2 DONE -> /tmp/ablate_byte_latent.json")


if __name__ == "__main__":
    train_and_eval()
