"""Fast matched-byte (~3.2-3.7 MB) A/B of Looped Monarch-2b vs non-looped Monarch-2b (3.67 MB -> 1.3245).

Every point uses exact seed=42, 600 steps, B=32, T=160 (3.07M tokens), wiki_frac=0.70, KD alpha=0.60.
Each unique Monarch block is reused across `n_loops` passes with separate per-loop RMSNorms and loop embeddings.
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

from bench_factored import BitLinear, eval_manifest
from binlm_v6 import RMSNorm, quant_w_2plane_ste
from binlm_v7_monarch import MonarchW2A4Linear


class LoopedMonarchBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, groups: int, n_loops: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        # Shared 2-bit Monarch weights across all loops
        self.qkv = MonarchW2A4Linear(d, 3 * d, groups=groups)
        self.o = MonarchW2A4Linear(d, d, groups=groups)
        self.up12 = MonarchW2A4Linear(d, 2 * mlp_dim, groups=groups)
        self.down = MonarchW2A4Linear(mlp_dim, d, groups=groups)
        # Per-loop lightweight norms & pos_bias (tiny metadata, huge expressivity across passes)
        self.n1 = nn.ModuleList([RMSNorm(d) for _ in range(n_loops)])
        self.n2 = nn.ModuleList([RMSNorm(d) for _ in range(n_loops)])
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.5, 8.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward_loop(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        qkv = self.qkv(self.n1[loop_idx](x)).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        sc = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH)) + self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
        sc = sc.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)
        ctx = torch.matmul(F.softmax(sc.float(), dim=-1).to(q.dtype), v)
        ctx = ctx.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self.o(ctx)
        u1, u2 = self.up12(self.n2[loop_idx](x)).chunk(2, dim=-1)
        return x + self.down(F.silu(u1) * u2)


class LoopedMonarchLM(nn.Module):
    def __init__(self, vocab: int, d: int, n_unique: int, n_loops: int, heads: int, mlp_dim: int, max_t: int, groups: int = 4):
        super().__init__()
        self.n_unique = n_unique
        self.n_loops = n_loops
        self.cfg = dict(vocab=vocab, d=d, n_unique=n_unique, n_loops=n_loops, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.loop_emb = nn.Parameter(torch.zeros(n_loops, d))
        self.blocks = nn.ModuleList([LoopedMonarchBlock(d, heads, mlp_dim, max_t, groups, n_loops) for _ in range(n_unique)])
        self.norm_f = RMSNorm(d)
        self.head = BitLinear(d, vocab, bits=2)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def packed_mb(self) -> float:
        total_bits = (self.emb.numel() + self.head.weight.numel()) * 2
        for b in self.blocks:
            for p in (b.qkv, b.o, b.up12, b.down):
                for param in p.parameters():
                    total_bits += param.numel() * 2
        # FP16 norms, pos_bias, loop_emb + FP32 head_b
        d = self.cfg["d"]
        meta = (self.n_unique * (2 * self.n_loops * d + self.cfg["heads"] * self.cfg["max_t"]) + self.n_loops * d + d) * 2
        meta += self.cfg["vocab"] * 4
        return (total_bits / 8.0 + meta) / 1e6

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        e_q = quant_w_2plane_ste(self.emb) * s_e
        x = F.embedding(ids, e_q)
        for lp in range(self.n_loops):
            x = x + self.loop_emb[lp].to(x.dtype)
            for blk in self.blocks:
                x = blk.forward_loop(x, lp)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


def run_one(name, n_unique, n_loops, d, heads, mlp_dim, groups, bs, ga, tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    model = LoopedMonarchLM(8192, d, n_unique, n_loops, heads, mlp_dim, 256, groups).to(device)
    mb = model.packed_mb()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    steps, seq_len = 600, 160

    def sample_batch():
        n_w = int(round(bs * 0.70))
        n_s = bs - n_w
        xs, ys = [], []
        for arr, n in ((stories, n_s), (wiki, n_w)):
            starts = rng.integers(0, len(arr) - seq_len - 1, size=n)
            for s in starts:
                chunk = arr[s : s + seq_len + 1]
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
        return torch.tensor(np.asarray(xs), dtype=torch.long, device=device), torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        frac = (step - 1) / (steps - 1)
        cur_lr = 1e-4 + 0.5 * (3e-3 - 1e-4) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            x, y = sample_batch()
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
                loss = (0.4 * ce + 0.6 * kl) / ga
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    elapsed = time.time() - t0
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    print(f"[LOOP] {name:16s} | {n_unique}u x {n_loops}lp ({n_unique*n_loops:2d} eff L) D={d} | {mb:5.2f} MB | "
          f"dev={dev['mean']:.4f} | test={test['mean']:.4f} (S={test['stories']:.4f} W={test['wiki']:.4f}) | {elapsed:.1f}s", flush=True)
    del model, opt, scaler
    torch.cuda.empty_cache()


def main():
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

    run_one("loop_3x2_d640", 3, 2, 640, 10, 1920, 4, 32, 1, tok, stories, wiki, teacher, device)
    run_one("loop_3x4_d640", 3, 4, 640, 10, 1920, 4, 16, 2, tok, stories, wiki, teacher, device)
    run_one("loop_2x4_d768", 2, 4, 768, 12, 2304, 4, 16, 2, tok, stories, wiki, teacher, device)


if __name__ == "__main__":
    main()
