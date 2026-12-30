"""Size-matched W1A4 (1-bit weights {-1,+1} x 4-bit RMS bit-plane activations, 4x BMMA) A/B vs W2A4 (1.2999) and Q4_K (1.3082).

Exact same L=6, 600 steps, seed=42, B=32, T=160, teacher KD, ~7.32 MB packed weights (D=768, H=12, M=2304).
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


def quant_w_1bit(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
    wc = wn.clamp(-1.5, 1.5)
    return q + (wc - wc.detach())


def quant_a_4plane_rms(x: torch.Tensor, clip_sigmas: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    rms = torch.sqrt(x.detach().float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    exp = torch.round(torch.log2((rms * clip_sigmas / 15.0).clamp(min=1e-6)))
    step = torch.pow(2.0, exp)
    xn = x.float() / step
    idx = torch.clamp(torch.floor((xn + 16.0) * 0.5), 0.0, 15.0)
    q = 2.0 * idx - 15.0
    xc = xn.clamp(-15.0, 15.0)
    return (q + (xc - xc.detach())).to(x.dtype), step.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class W1A4Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.up12 = nn.Linear(d, 2 * mlp_dim, bias=False)
        self.down = nn.Linear(mlp_dim, d, bias=False)
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.5, 8.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def _bmma_lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        # 1-bit weight {-1,+1} x 4-bit activation {-15,-13,...,+15} = 4 exact 1-bit XOR+popcount BMMA ops!
        xq, step_x = quant_a_4plane_rms(x)
        s_w = lin.weight.detach().abs().mean().clamp(min=1e-4)
        wq = quant_w_1bit(lin.weight).to(x.dtype)
        acc = F.linear(xq * 0.0625, wq)
        return acc * (16.0 * step_x * s_w.to(x.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        qkv = self._bmma_lin(self.n1(x), self.qkv).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        sc = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH)) + self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
        sc = sc.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)
        ctx = torch.matmul(F.softmax(sc.float(), dim=-1).to(q.dtype), v)
        ctx = ctx.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self._bmma_lin(ctx, self.o)
        u1, u2 = self._bmma_lin(self.n2(x), self.up12).chunk(2, dim=-1)
        x = x + self._bmma_lin(F.silu(u1) * u2, self.down)
        return x


class W1A4LM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([W1A4Block(d, heads, mlp_dim, max_t) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def weight_count(self) -> int:
        n = self.emb.numel() + self.head_w.numel()
        for b in self.blocks:
            n += b.qkv.weight.numel() + b.o.weight.numel() + b.up12.weight.numel() + b.down.weight.numel()
        return n

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        se = self.emb.detach().abs().mean().clamp(min=1e-4)
        x = F.embedding(ids, quant_w_1bit(self.emb) * se)
        for b in self.blocks:
            x = b(x)
        xn = self.norm_f(x)
        xq, step_x = quant_a_4plane_rms(xn)
        sw = self.head_w.detach().abs().mean().clamp(min=1e-4)
        hw = quant_w_1bit(self.head_w).to(xq.dtype)
        logits = F.linear(xq * 0.0625, hw) * (16.0 * step_x * sw.to(xq.dtype))
        return logits.float() + self.head_b.float()


@torch.no_grad()
def eval_split(model, tok, manifest: Path, device):
    model.eval()
    rows = json.loads(manifest.read_text())
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    max_t = model.cfg["max_t"]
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


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")
    from teacher_lm import FloatTeacher
    tckpt = torch.load("/home/ubuntu/prose-data/runs/teacher_63m_s3/best.pt", map_location=device, weights_only=True)
    teacher = FloatTeacher(**tckpt["cfg"]).to(device).eval()
    teacher.load_state_dict(tckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = W1A4LM(tok.get_vocab_size(), 768, 6, 12, 2304, 256).to(device)
    mb = model.weight_count() / 8 / 1e6
    print(f"W1A4_wide L=6 D=768 H=12 M=2304 | weights={model.weight_count()/1e6:.2f}M (1-bit) | packed={mb:.2f} MB", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    B, T, steps = 32, 160, 600
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = 3e-3 * step / 60 if step <= 60 else 1e-4 + 0.5 * (3e-3 - 1e-4) * (1.0 + math.cos(math.pi * (step - 60) / (steps - 60)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        n_wiki = int(round(B * 0.65))
        s_idx = rng.integers(0, len(stories) - T - 1, size=B - n_wiki)
        w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
        bnp = np.concatenate([stories[s_idx[:, None] + offs], wiki[w_idx[:, None] + offs]], axis=0).astype(np.int64)
        bt = torch.from_numpy(bnp).to(device, non_blocking=True)
        inp, tgt = bt[:, :-1], bt[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inp)
            ce = F.cross_entropy(logits.reshape(-1, tok.get_vocab_size()), tgt.reshape(-1))
            with torch.no_grad():
                t_logits = teacher(inp)
            kd = F.kl_div(F.log_softmax(logits.float(), dim=-1), F.softmax(t_logits.float(), dim=-1), reduction="batchmean") / T
            loss = 0.45 * ce + 0.55 * kd
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 200 == 0:
            dev = eval_split(model, tok, bench / "dev.json", device)
            print(f"  step {step:4d}/600 | {time.time()-t0:5.1f}s | dev S={dev['stories']:.4f} W={dev['wiki']:.4f} mean={dev['mean']:.4f}", flush=True)

    test = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> TEST [W1A4_wide ({mb:.2f} MB, 4x BMMA)]: S={test['stories']:.4f} | W={test['wiki']:.4f} | mean={test['mean']:.4f} bpb", flush=True)


if __name__ == "__main__":
    main()
