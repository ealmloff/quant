"""Monarch-2b / Monarch-1b / Q4_K matched-byte scaling-law sweep (seed=42, 600 steps, 3.07M tokens)."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from bench_factored import BitLinear, MonarchBitLinear, eval_manifest, quant_w_1bit_ste
from bench_q4k_ab import FloatLM, quantize_q4k_tensor
from binlm_v6 import RMSNorm, quant_w_2plane_ste


class MonarchBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, groups: int, body_bits: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.qkv = MonarchBitLinear(d, 3 * d, groups=groups, bits=body_bits)
        self.o = MonarchBitLinear(d, d, groups=groups, bits=body_bits)
        self.up12 = MonarchBitLinear(d, 2 * mlp_dim, groups=groups, bits=body_bits)
        self.down = MonarchBitLinear(mlp_dim, d, groups=groups, bits=body_bits)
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


class MonarchLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int,
                 groups: int = 4, body_bits: int = 2, eh_bits: int = 2):
        super().__init__()
        self.body_bits = body_bits
        self.eh_bits = eh_bits
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlock(d, heads, mlp_dim, max_t, groups, body_bits) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = BitLinear(d, vocab, bits=eh_bits)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def packed_mb(self) -> float:
        total_bits = (self.emb.numel() + self.head.weight.numel()) * self.eh_bits
        for b in self.blocks:
            for p in (b.qkv, b.o, b.up12, b.down):
                for param in p.parameters():
                    total_bits += param.numel() * self.body_bits
        meta = (len(self.blocks) * (2 * self.cfg["d"] + self.cfg["heads"] * self.cfg["max_t"]) + self.cfg["d"]) * 2
        meta += self.cfg["vocab"] * 4
        return (total_bits / 8.0 + meta) / 1e6

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.eh_bits == 2:
            s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
            e_q = quant_w_2plane_ste(self.emb) * s_e
        else:
            e_q, s_e = quant_w_1bit_ste(self.emb)
            e_q = e_q * s_e
        x = F.embedding(ids, e_q)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


def run_point(name, kind, layers, d, heads, mlp_dim, groups, body_bits, eh_bits, bs, ga,
              tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    if kind == "q4k":
        model = FloatLM(8192, d, layers, heads, mlp_dim, 256).to(device)
        lr = 1.5e-3
    else:
        model = MonarchLM(8192, d, layers, heads, mlp_dim, 256, groups, body_bits, eh_bits).to(device)
        lr = 3.0e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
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
        cur_lr = 1e-4 + 0.5 * (lr - 1e-4) * (1.0 + math.cos(math.pi * frac))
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
    if kind == "q4k":
        n_wts = 0
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim == 2:
                    p.copy_(quantize_q4k_tensor(p))
                    n_wts += p.numel()
        mb = (n_wts * 4.5 / 8.0) / 1e6
    else:
        mb = model.packed_mb()

    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    res = dict(name=name, kind=kind, layers=layers, d=d, groups=groups, body_bits=body_bits,
               eh_bits=eh_bits, packed_mb=round(mb, 2), elapsed_s=round(elapsed, 1), dev=dev, test=test)
    print(f"[MSCALE] {name:18s} | L={layers:2d} D={d:3d} G={groups} | {mb:5.2f} MB | "
          f"dev={dev['mean']:.4f} | test={test['mean']:.4f} (S={test['stories']:.4f} W={test['wiki']:.4f}) | {elapsed:.1f}s", flush=True)
    del model, opt, scaler
    torch.cuda.empty_cache()
    return res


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

    grid = [
        ("monarch2b_1.8mb", "monarch",  4, 384,  6, 1152, 4, 2, 2, 32, 1),
        ("q4k_2.0mb",       "q4k",      4, 160,  4,  480, 1, 4, 4, 32, 1),
        ("monarch1b_3.3mb", "monarch",  8, 640, 10, 1920, 4, 1, 2, 32, 1),
        ("monarch2b_6.9mb", "monarch", 10, 896, 14, 2688, 4, 2, 2, 16, 2),
    ]
    out_path = Path("/home/ubuntu/prose-data/runs/monarch_scaling.json")
    results = []
    for row in grid:
        results.append(run_point(*row, tok, stories, wiki, teacher, device))
        out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
