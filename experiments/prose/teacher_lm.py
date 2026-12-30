"""Fast FP16 Float Teacher (RoPE + SwiGLU + SDPA) on our V=8192 BPE corpus for BinLM distillation.

Training-side helper only — NEVER used at inference! The deployed BinLM model is
100% strictly binary in its forward pass and completely standalone.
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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class FloatBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * mlp_dim, bias=False)
        self.w3 = nn.Linear(mlp_dim, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, T, 3, H, DH).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        # RoPE
        def rope(t):
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1).flatten(-2)
        q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).contiguous().view(B, T, D))
        u1, u2 = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u1) * u2)
        return x


class FloatTeacher(nn.Module):
    def __init__(self, vocab: int, d: int = 768, layers: int = 8, heads: int = 12, mlp_dim: int = 2048, max_t: int = 256):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([FloatBlock(d, heads, mlp_dim) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight  # tied
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        dh = d // heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2).float() / dh))
        t = torch.arange(max_t).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids)
        cos = self.cos[:, :, :T, :].to(x.dtype)
        sin = self.sin[:, :, :T, :].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.norm(x))


@torch.no_grad()
def eval_dev(model, tok, path, device):
    model.eval()
    rows = json.loads(path.read_text())
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    for row in rows:
        p = tok.encode(row["prompt"]).ids
        t = tok.encode(row["target"]).ids
        ids = p + t
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inp)[0].float()
        nll = F.cross_entropy(logits[len(p) - 1 :], torch.tensor(t, device=device), reduction="sum").item()
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += len(row["target"].encode())
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=s, wiki=w, mean=0.5 * (s + w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", default="")
    ap.add_argument("--wiki-frac", type=float, default=0.5)
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/teacher_63m")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    vocab = tok.get_vocab_size()
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    model = FloatTeacher(vocab=vocab, d=768, layers=8, heads=12, mlp_dim=2048, max_t=256).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed teacher from {args.resume}", flush=True)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"FloatTeacher: {nparams/1e6:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    B, T, accum = args.batch_size, args.seq_len, args.grad_accum
    best = 999.0
    t0 = time.time()
    rloss = 0.0

    for step in range(1, args.steps + 1):
        if step <= 100:
            lr = args.lr * step / 100
        else:
            prog = (step - 100) / max(1, args.steps - 100)
            lr = 1e-4 + 0.5 * (args.lr - 1e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(accum):
            n_wiki = int(round(B * args.wiki_frac))
            n_story = B - n_wiki
            s_idx = rng.integers(0, len(stories) - T - 1, size=n_story)
            w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
            bnp = np.empty((B, T + 1), dtype=np.int64)
            for i, idx in enumerate(s_idx):
                bnp[i] = stories[idx : idx + T + 1]
            for i, idx in enumerate(w_idx):
                bnp[n_story + i] = wiki[idx : idx + T + 1]
            bt = torch.from_numpy(bnp).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(bt[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, vocab), bt[:, 1:].reshape(-1)) / accum
            scaler.scale(loss).backward()
            sl += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        rloss += sl

        if step % 100 == 0 or step == 1:
            dt = time.time() - t0
            print(f"step {step:4d}/{args.steps} | {dt:5.1f}s | {(step*B*T*accum)/dt/1e3:5.1f}k tok/s | loss={rloss/(100 if step>1 else 1):.4f}", flush=True)
            rloss = 0.0
        if step % 500 == 0 or step == args.steps:
            res = eval_dev(model, tok, bench / "dev.json", device)
            print(f"  >>> TEACHER DEV step {step}: stories={res['stories']:.4f} | wiki={res['wiki']:.4f} | mean={res['mean']:.4f} bpb", flush=True)
            if res["mean"] < best:
                best = res["mean"]
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, dev=res), out / "best.pt")


if __name__ == "__main__":
    main()
