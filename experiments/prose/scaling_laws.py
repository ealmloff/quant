"""Fast matched-byte scaling-law sweep: W2A4 vs W1A4 vs W1A4+MAG32 (mod powers) vs Q4_K.

Every point uses the exact same seed=42, 600 steps, B=32, T=160 (3.07M tokens),
wiki_frac=0.70, and teacher KD alpha=0.60 so every point is strictly comparable
with our existing 7.3 MB A/B points (W2A4=1.2999, W1A4=1.3120, Q4_K=1.3082).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from ablate_a4_rms import quant_a_4plane_rms
from bench_q4k_ab import FloatLM, quantize_q4k_tensor
from binlm_v6 import RMSNorm, quant_w_2plane_ste

MAGNITUDES_32 = [
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 4, 4, 4, 4, 4, 8,
]


def quant_w_1bit_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
    wc = wn.clamp(-1.5, 1.5)
    return q + (wc - wc.detach()), s


def quant_w_1bit_mag32_ste(w: torch.Tensor, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Each weight is 1 bit {-1, +1} scaled by fixed positional mod-32 power-of-2 mag in {1,2,4,8}.
    w_div = w / mag
    s = w_div.detach().abs().mean().clamp(min=1e-4)
    wn = w_div / s
    q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
    wc = wn.clamp(-1.5, 1.5)
    return (q + (wc - wc.detach())) * mag, s


class FlexBitPlaneLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, mode: str):
        super().__init__()
        self.mode = mode  # "w2a4", "w1a4", "w1a4_mag32"
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))
        if mode == "w1a4_mag32":
            m = torch.tensor([MAGNITUDES_32[i % 32] for i in range(in_f)], dtype=torch.float32)
            self.register_buffer("mag", m.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq, step_x = quant_a_4plane_rms(x)
        if self.mode == "w2a4":
            s_w = self.weight.detach().abs().mean().clamp(min=1e-4) / 1.5
            wq = quant_w_2plane_ste(self.weight).to(x.dtype)
            acc = F.linear(xq * 0.0625, wq)
            return acc * (16.0 * step_x * s_w.to(x.dtype))
        elif self.mode == "w1a4":
            wq, s_w = quant_w_1bit_ste(self.weight)
            acc = F.linear(xq * 0.0625, wq.to(x.dtype))
            return acc * (16.0 * step_x * s_w.to(x.dtype))
        elif self.mode == "w1a4_mag32":
            wq, s_w = quant_w_1bit_mag32_ste(self.weight, self.mag)
            acc = F.linear(xq * 0.0625, wq.to(x.dtype))
            return acc * (16.0 * step_x * s_w.to(x.dtype))
        raise ValueError(self.mode)


class FlexBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, mode: str):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = FlexBitPlaneLinear(d, 3 * d, mode)
        self.o = FlexBitPlaneLinear(d, d, mode)
        self.n2 = RMSNorm(d)
        self.up12 = FlexBitPlaneLinear(d, 2 * mlp_dim, mode)
        self.down = FlexBitPlaneLinear(mlp_dim, d, mode)

        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.5, 8.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        qkv = self.qkv(self.n1(x)).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        sc = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH)) + self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
        sc = sc.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)
        ctx = torch.matmul(F.softmax(sc.float(), dim=-1).to(q.dtype), v)
        ctx = ctx.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self.o(ctx)
        u1, u2 = self.up12(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(u1) * u2)


class FlexBitPlaneLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, mode: str):
        super().__init__()
        self.mode = mode
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, mode=mode)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([FlexBlock(d, heads, mlp_dim, max_t, mode) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = FlexBitPlaneLinear(d, vocab, mode)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def weight_count(self) -> int:
        n = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            n += b.qkv.weight.numel() + b.o.weight.numel() + b.up12.weight.numel() + b.down.weight.numel()
        return n

    def packed_mb(self) -> float:
        bits = 2 if self.mode == "w2a4" else 1
        wb = self.weight_count() * bits / 8.0
        meta = (len(self.blocks) * (2 * self.cfg["d"] + self.cfg["heads"] * self.cfg["max_t"]) + self.cfg["d"]) * 2
        meta += self.cfg["vocab"] * 4 + (len(self.blocks) * 4 + 2) * 4
        return (wb + meta) / 1e6

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.mode == "w2a4":
            s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
            e_q = quant_w_2plane_ste(self.emb) * s_e
        else:
            e_q, s_e = quant_w_1bit_ste(self.emb)
            e_q = e_q * s_e
        x = F.embedding(ids, e_q)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


@torch.no_grad()
def eval_manifest(model, tok: Tokenizer, manifest: Path, device: torch.device, max_t: int = 256):
    model.eval()
    rows = json.loads(manifest.read_text())
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    for row in rows:
        p_ids = tok.encode(row["prompt"]).ids
        t_ids = tok.encode(row["target"]).ids
        full = (p_ids + t_ids)[-max_t - 1 :]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        n_t = len(t_ids)
        nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += len(row["target"].encode())
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=s, wiki=w, mean=0.5 * (s + w))


def run_point(name: str, mode: str, layers: int, d: int, heads: int, mlp_dim: int,
              steps: int, batch_size: int, grad_accum: int, seq_len: int,
              stories: np.ndarray, wiki: np.ndarray, tok: Tokenizer, teacher, device: torch.device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    if mode == "q4k":
        model = FloatLM(vocab=8192, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=256).to(device)
        lr = 1.5e-3
    else:
        model = FlexBitPlaneLM(vocab=8192, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=256, mode=mode).to(device)
        lr = 3.0e-3

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    def sample_batch(bs):
        n_w = int(round(bs * 0.70))
        n_s = bs - n_w
        xs, ys = [], []
        for arr, n in ((stories, n_s), (wiki, n_w)):
            if n <= 0:
                continue
            starts = rng.integers(0, len(arr) - seq_len - 1, size=n)
            for s in starts:
                chunk = arr[s : s + seq_len + 1]
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
        return torch.tensor(np.asarray(xs), dtype=torch.long, device=device), torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        frac = (step - 1) / max(steps - 1, 1)
        cur_lr = 1e-4 + 0.5 * (lr - 1e-4) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, y = sample_batch(batch_size)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
                with torch.no_grad():
                    t_logits = teacher(x)
                T_kd = 1.5
                kl = F.kl_div(
                    F.log_softmax(logits.float() / T_kd, dim=-1),
                    F.softmax(t_logits.float() / T_kd, dim=-1),
                    reduction="batchmean",
                ) * (T_kd * T_kd)
                loss = (0.4 * ce + 0.6 * kl) / grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    elapsed = time.time() - t0
    if mode == "q4k":
        # Quantize weights to Q4_K (4.5 bits/wt)
        n_wts = 0
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if p.ndim == 2:
                    p.copy_(quantize_q4k_tensor(p))
                    n_wts += p.numel()
        packed_mb = (n_wts * 4.5 / 8.0) / 1e6
    else:
        n_wts = model.weight_count()
        packed_mb = model.packed_mb()

    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    res = dict(
        name=name, mode=mode, layers=layers, d=d, heads=heads, mlp_dim=mlp_dim,
        weights_m=round(n_wts / 1e6, 2), packed_mb=round(packed_mb, 2),
        elapsed_s=round(elapsed, 1), dev=dev, test=test,
    )
    print(f"[RESULT] {name:16s} | {mode:10s} | L={layers} D={d:3d} | {packed_mb:5.2f} MB | {n_wts/1e6:6.2f}M wts | "
          f"dev={dev['mean']:.4f} | test={test['mean']:.4f} (S={test['stories']:.4f} W={test['wiki']:.4f}) | {elapsed:.1f}s", flush=True)
    del model, opt, scaler
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/scaling_laws.json")
    ap.add_argument("--only", default="", help="Comma-separated subset of names to run")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    from teacher_lm import FloatTeacher
    t_ckpt = torch.load("/home/ubuntu/prose-data/runs/teacher_63m_s3/best.pt", map_location=device, weights_only=True)
    teacher = FloatTeacher(**t_ckpt["cfg"]).to(device).eval()
    teacher.load_state_dict(t_ckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Matched-byte scaling sweep:
    # S2 (~7.3 MB): W1A4_MAG32 (we already have W2A4=1.2999, W1A4=1.3120, Q4_K=1.3082 at exact same seed/steps!)
    # S1 (~2.7 MB): W2A4, W1A4, W1A4_MAG32, Q4_K
    # S3 (~14.5 MB): W2A4, W1A4, W1A4_MAG32, Q4_K
    grid = [
        # Immediate answer to Evan's W1A4 + MAG32 question at 7.3 MB:
        ("s2_w1a4_mag32", "w1a4_mag32", 6, 768, 12, 2304, 32, 1),
        # ~2.7 MB scale (super fast, ~45-60s each):
        ("s1_w2a4",       "w2a4",       4, 384,  6, 1152, 32, 1),
        ("s1_w1a4",       "w1a4",       4, 512,  8, 1536, 32, 1),
        ("s1_w1a4_mag32", "w1a4_mag32", 4, 512,  8, 1536, 32, 1),
        ("s1_q4k",        "q4k",        4, 256,  4,  768, 32, 1),
        # ~14.5 MB scale (~2.5-3.5 min each):
        ("s3_w2a4",       "w2a4",       8, 640, 10, 1920, 16, 2),
        ("s3_w1a4",       "w1a4",       8, 896, 14, 2688, 16, 2),
        ("s3_w1a4_mag32", "w1a4_mag32", 8, 896, 14, 2688, 16, 2),
        ("s3_q4k",        "q4k",        8, 448,  7, 1344, 16, 2),
    ]

    only_set = {s.strip() for s in args.only.split(",") if s.strip()}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else []

    for name, mode, L, D, H, M, bs, ga in grid:
        if only_set and name not in only_set:
            continue
        res = run_point(name, mode, L, D, H, M, args.steps, bs, ga, 160, stories, wiki, tok, teacher, device)
        results = [r for r in results if r["name"] != name] + [res]
        out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
