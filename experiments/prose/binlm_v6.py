"""BinLM-v6 (W2A4): 2-bit-plane packed weights x 4-bit-plane RMS-scaled activations (8x 1-bit BMMA).

- Every weight matrix is stored as 2 packed 1-bit binary planes (W = 2*W1 + W0 in {-3, -1, +1, +3}, 2.0 bits/wt).
- Every activation entering a matmul is quantized on-the-fly to 4 packed 1-bit binary planes:
    X = 8*X3 + 4*X2 + 2*X1 + X0 in {-15, -13, ..., +13, +15}  (0 extra stored weight bytes!)
  using a per-token power-of-2 RMS scale step_x = 2^round(log2(rms * 3 / 15)).
- Every matmul expands algebraically into 8 exact 1-bit XOR+popcount BMMA ops + integer bit-shifts:
    X @ W^T = (B31 << 4) + ((B30 + B21) << 3) + ((B20 + B11) << 2) + ((B10 + B01) << 1) + B00
  followed by scalar rescaling (step_x * s_w).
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


def quant_w_2plane_ste(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(
        wn >= 0,
        torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
        torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
    )
    wc = wn.clamp(-2.0, 2.0) * 1.5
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


class W2A4Linear(nn.Module):
    """2-bit-plane weight x 4-bit-plane RMS-scaled activation linear layer (8x 1-bit BMMA)."""

    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq, step_x = quant_a_4plane_rms(x)
        s_w = self.weight.detach().abs().mean().clamp(min=1e-4) / 1.5
        wq = quant_w_2plane_ste(self.weight).to(x.dtype)
        # Scale xq by 1/16 inside FP16 autocast to prevent 65504 overflow; exact int32 BMMA at deployment!
        acc = F.linear(xq * 0.0625, wq)
        return acc * (16.0 * step_x * s_w.to(x.dtype))


class BinBlockV6(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = W2A4Linear(d, 3 * d)
        self.o = W2A4Linear(d, d)
        self.n2 = RMSNorm(d)
        self.up12 = W2A4Linear(d, 2 * mlp_dim)
        self.down = W2A4Linear(mlp_dim, d)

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
        x = x + self.down(F.silu(u1) * u2)
        return x


class BinLMV6(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([BinBlockV6(d, heads, mlp_dim, max_t) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def weight_count(self) -> int:
        n = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            n += b.qkv.weight.numel() + b.o.weight.numel() + b.up12.weight.numel() + b.down.weight.numel()
        return n

    def packed_bytes(self) -> int:
        # 2 bits/weight + fp16 RMSNorm weights + fp16 pos_bias + fp32 head_b + scalar scales
        wb = self.weight_count() // 4
        meta = (len(self.blocks) * (2 * self.cfg["d"] + self.cfg["heads"] * self.cfg["max_t"]) + self.cfg["d"]) * 2
        meta += self.cfg["vocab"] * 4 + (len(self.blocks) * 4 + 2) * 4
        return wb + meta

    def forward(self, ids: torch.Tensor, grad_ckpt: bool = False) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        e_q = quant_w_2plane_ste(self.emb) * s_e
        x = F.embedding(ids, e_q)
        for blk in self.blocks:
            if grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


@torch.no_grad()
def verify_packed_v6(model: BinLMV6, sample_ids: torch.Tensor) -> float:
    """Independent packed uint8 8x (2-plane W x 4-plane X) XOR+popcount NumPy verifier."""
    model.eval()
    ref = model(sample_ids.to(next(model.parameters()).device)).cpu().numpy()[0]
    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack1(pm1: np.ndarray) -> np.ndarray:
        return np.packbits((pm1 >= 0).astype(np.uint8), axis=-1, bitorder="little")

    def split_w2(wq: np.ndarray):
        w1 = np.where(wq >= 0, 1, -1).astype(np.int32)
        w0 = (wq - 2 * w1).astype(np.int32)
        return pack1(w1), pack1(w0)

    def split_x4(xq: np.ndarray):
        # xq in {-15, -13, ..., +15} -> idx = (xq + 15) // 2 in [0..15] -> 4 bits in {-1, +1}
        idx = ((xq + 15) // 2).astype(np.int32)
        return [pack1(2 * ((idx >> b) & 1) - 1) for b in (3, 2, 1, 0)]  # [X3, X2, X1, X0]

    def bmma1(xp: np.ndarray, wp: np.ndarray, k: int) -> np.ndarray:
        T, N = xp.shape[0], wp.shape[0]
        out = np.empty((T, N), dtype=np.int32)
        for t in range(T):
            out[t] = k - 2 * POP[np.bitwise_xor(wp, xp[t : t + 1, :])].sum(axis=-1, dtype=np.int32)
        return out

    def w2a4_mm(x: np.ndarray, lin: W2A4Linear) -> np.ndarray:
        rms = np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
        step = np.power(2.0, np.round(np.log2(np.clip(rms * 3.0 / 15.0, 1e-6, None))))
        idx = np.clip(np.floor((x / step + 16.0) * 0.5), 0.0, 15.0).astype(np.int32)
        xq = 2 * idx - 15
        wq = quant_w_2plane_ste(lin.weight.detach()).round().cpu().numpy().astype(np.int32)
        sw = float(lin.weight.detach().abs().mean().clamp(min=1e-4).item()) / 1.5
        k = x.shape[-1]
        x3, x2, x1, x0 = split_x4(xq)
        w1, w0 = split_w2(wq)
        acc = (
            (bmma1(x3, w1, k) << 4)
            + ((bmma1(x3, w0, k) + bmma1(x2, w1, k)) << 3)
            + ((bmma1(x2, w0, k) + bmma1(x1, w1, k)) << 2)
            + ((bmma1(x1, w0, k) + bmma1(x0, w1, k)) << 1)
            + bmma1(x0, w0, k)
        )
        return acc.astype(np.float32) * step.astype(np.float32) * sw

    def rmsn(x: np.ndarray, mod: RMSNorm) -> np.ndarray:
        w = mod.weight.detach().cpu().numpy().astype(np.float32)
        return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + mod.eps) * w

    ids = sample_ids[0].cpu().numpy()
    T = len(ids)
    D, H = model.cfg["d"], model.cfg["heads"]
    DH = D // H
    se = float(model.emb.detach().abs().mean().clamp(min=1e-4).item()) / 1.5
    eq = quant_w_2plane_ste(model.emb.detach()).round().cpu().numpy().astype(np.float32) * se
    x = eq[ids]

    for blk in model.blocks:
        qkv = w2a4_mm(rmsn(x, blk.n1), blk.qkv).reshape(T, 3, H, DH)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        pb = blk.pos_bias.detach().cpu().numpy().astype(np.float32)
        ctx = np.empty((T, H, DH), dtype=np.float32)
        for h in range(H):
            for i in range(T):
                sc = np.array([float(np.dot(q[i, h], k[j, h])) / math.sqrt(DH) + float(pb[h, i - j]) for j in range(i + 1)], dtype=np.float32)
                p = np.exp(sc - sc.max())
                p /= p.sum()
                ctx[i, h] = (p[:, None] * v[: i + 1, h, :]).sum(axis=0)
        x = x + w2a4_mm(ctx.reshape(T, D), blk.o)
        up = w2a4_mm(rmsn(x, blk.n2), blk.up12)
        M = up.shape[-1] // 2
        u1, u2 = up[:, :M], up[:, M:]
        h_act = (u1 / (1.0 + np.exp(-np.clip(u1, -20, 20)))) * u2
        x = x + w2a4_mm(h_act, blk.down)

    logits = w2a4_mm(rmsn(x, model.norm_f), model.head) + model.head_b.detach().cpu().numpy().astype(np.float32)
    return float(np.max(np.abs(logits - ref)))


@torch.no_grad()
def evaluate_benchmark(model: BinLMV6, tok: Tokenizer, manifest: Path, device: torch.device):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--mlp-dim", type=int, default=3072)
    ap.add_argument("--max-t", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wiki-frac", type=float, default=0.72)
    ap.add_argument("--teacher", default="/home/ubuntu/prose-data/runs/teacher_63m_s3/best.pt")
    ap.add_argument("--kd-alpha", type=float, default=0.60)
    ap.add_argument("--resume", default="")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/binlm_v6_180m")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    vocab = tok.get_vocab_size()
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")

    model = BinLMV6(vocab, args.d, args.layers, args.heads, args.mlp_dim, args.max_t).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed from {args.resume}", flush=True)

    print(
        f"BinLM-v6 (W2A4 8x BMMA) L={args.layers} D={args.d} H={args.heads}(dh={args.d//args.heads}) "
        f"M={args.mlp_dim} | weights={model.weight_count()/1e6:.2f}M (2-bit-plane) "
        f"| packed_size={model.packed_bytes()/1e6:.2f} MB",
        flush=True,
    )

    sample = torch.randint(0, vocab, (1, 8), device=device)
    pdiff = verify_packed_v6(model, sample)
    print(f"Pre-train packed uint8 8x XOR+popcount parity: max_diff={pdiff:.2e}", flush=True)

    teacher = None
    if args.teacher:
        from teacher_lm import FloatTeacher

        tckpt = torch.load(args.teacher, map_location=device, weights_only=True)
        teacher = FloatTeacher(**tckpt["cfg"]).to(device).eval()
        teacher.load_state_dict(tckpt["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Loaded float teacher from {args.teacher}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    B, T, accum = args.batch_size, args.seq_len, args.grad_accum
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    best = 999.0
    t0 = time.time()
    rloss = 0.0

    for step in range(1, args.steps + 1):
        if step <= 100:
            lr = args.lr * step / 100
        else:
            prog = (step - 100) / max(1, args.steps - 100)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(accum):
            n_wiki = int(round(B * args.wiki_frac))
            s_idx = rng.integers(0, len(stories) - T - 1, size=B - n_wiki)
            w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
            bnp = np.concatenate([stories[s_idx[:, None] + offs], wiki[w_idx[:, None] + offs]], axis=0).astype(np.int64)
            bt = torch.from_numpy(bnp).to(device, non_blocking=True)
            inp, tgt = bt[:, :-1], bt[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, grad_ckpt=args.grad_ckpt)
                ce = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
                if teacher is not None and args.kd_alpha > 0:
                    with torch.no_grad():
                        t_logits = teacher(inp)
                    kd = F.kl_div(
                        F.log_softmax(logits.float(), dim=-1),
                        F.softmax(t_logits.float(), dim=-1),
                        reduction="batchmean",
                    ) / T
                    kd_a = args.kd_alpha * (1.0 - 0.5 * (step / args.steps))
                    loss = ((1.0 - kd_a) * ce + kd_a * kd) / accum
                else:
                    loss = ce / accum
            scaler.scale(loss).backward()
            sl += ce.item() / accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        rloss += sl

        if step % 100 == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"step {step:5d}/{args.steps} | {dt:6.1f}s | {(step*B*T*accum)/dt/1e3:5.1f}k tok/s "
                f"| lr={lr:.2e} | train_ce={rloss/(100 if step>1 else 1):.4f}",
                flush=True,
            )
            rloss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate_benchmark(model, tok, bench / "dev.json", device)
            print(
                f"  >>> DEV (W2A4 8x BMMA) step {step}: "
                f"stories={res['stories']:.4f} bpb | wiki={res['wiki']:.4f} bpb | mean={res['mean']:.4f} bpb "
                f"(GPT-2 dev: 0.9074 / 1.2219 / 1.0647)",
                flush=True,
            )
            if res["mean"] < best:
                best = res["mean"]
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, step=step, dev=res), out / "best.pt")
                print(f"  >>> Saved new best ({best:.4f} bpb) to {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
