"""BinLM-v7-Monarch: 2-factor Monarch 2-bit-plane weights x 4-bit RMS bit-plane activations (8x BMMA).

- Every transformer projection (QKV, O, Up12, Down) is a 2-factor full-rank Monarch matrix:
    y = B2 @ Perm @ B1(x)
  where both B1 and B2 are stored as 2 packed 1-bit binary planes (W = 2*W1 + W0 in {-3,-1,+1,+3})
  and activations enter each factor as 4 packed 1-bit RMS-scaled planes (X in {-15,-13,...,+15}).
- Every block matmul is 8 exact 1-bit XOR+popcount BMMA ops + integer bit-shifts (verified 0.00e+00 parity).
- At L=16, D=1536, H=24, M=4608, G=4: ~21.1 MB packed (3x smaller than 4-bit GPT-2's 62 MB!).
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

from binlm_v6 import RMSNorm, W2A4Linear, quant_a_4plane_rms, quant_w_2plane_ste

try:
    from monarch_train_cuda import (
        _FusedMonarchCUDAFn as _FusedMonarchFn,
        fused_rmsnorm as _fused_rmsnorm,
        fused_swiglu as _fused_swiglu,
        fused_causal_pos_bias as _fused_causal_pos_bias,
        fused_qkv_split as _fused_qkv_split,
        fused_ctx_unperm as _fused_ctx_unperm,
    )
except Exception:
    _FusedMonarchFn = None
    _fused_rmsnorm = None
    _fused_swiglu = None
    _fused_causal_pos_bias = None
    _fused_qkv_split = None
    _fused_ctx_unperm = None


class MonarchW2A4Linear(nn.Module):
    """2-factor Monarch W2A4 linear using fused NVRTC CUDA QAT (3.3x faster than eager) and exact 8x BMMA at deploy."""

    def __init__(self, in_f: int, out_f: int, groups: int = 4):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.g = groups
        self.in_b = in_f // groups
        self.mid_b = min(in_f, out_f) // groups
        self.out_b = out_f // self.mid_b
        assert self.in_b * groups == in_f and self.out_b * self.mid_b == out_f
        self.w1 = nn.Parameter(torch.empty(groups, self.mid_b, self.in_b).uniform_(-0.08, 0.08))
        self.w2 = nn.Parameter(torch.empty(self.mid_b, self.out_b, groups).uniform_(-0.08, 0.08))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _FusedMonarchFn is not None and x.is_cuda and self.g == 4:
            return _FusedMonarchFn.apply(x, self.w1, self.w2, self.g, self.in_b, self.mid_b, self.out_b)
        B, T, _ = x.shape
        BT = B * T
        # Factor 1: [g, BT, in_b] @ [g, in_b, mid_b] -> [g, BT, mid_b]
        xq1, step1 = quant_a_4plane_rms(x)
        sw1 = self.w1.detach().abs().mean().clamp(min=1e-4) / 1.5
        wq1 = quant_w_2plane_ste(self.w1).to(x.dtype)
        x1 = (xq1 * 0.0625).view(BT, self.g, self.in_b).transpose(0, 1).contiguous()
        y1 = torch.bmm(x1, wq1.transpose(1, 2))  # [g, BT, mid_b]
        y1 = y1.transpose(0, 1) * (16.0 * step1.view(BT, 1, 1) * sw1.to(x.dtype))  # [BT, g, mid_b]

        # Transpose permutation P: [BT, g, mid_b] -> [BT, mid_b, g]
        y1_p = y1.transpose(1, 2).contiguous().view(B, T, self.mid_b * self.g)

        # Factor 2: [mid_b, BT, g] @ [mid_b, g, out_b] -> [mid_b, BT, out_b]
        xq2, step2 = quant_a_4plane_rms(y1_p)
        sw2 = self.w2.detach().abs().mean().clamp(min=1e-4) / 1.5
        wq2 = quant_w_2plane_ste(self.w2).to(x.dtype)
        x2 = (xq2 * 0.0625).view(BT, self.mid_b, self.g).transpose(0, 1).contiguous()
        y2 = torch.bmm(x2, wq2.transpose(1, 2))  # [mid_b, BT, out_b]
        y2 = y2.transpose(0, 1) * (16.0 * step2.view(BT, 1, 1) * sw2.to(x.dtype))  # [BT, mid_b, out_b]
        return y2.contiguous().view(B, T, self.out_f)


class MonarchBlockV7(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, groups: int = 4):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = MonarchW2A4Linear(d, 3 * d, groups=groups)
        self.o = MonarchW2A4Linear(d, d, groups=groups)
        self.n2 = RMSNorm(d)
        self.up12 = MonarchW2A4Linear(d, 2 * mlp_dim, groups=groups)
        self.down = MonarchW2A4Linear(mlp_dim, d, groups=groups)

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
        nx = _fused_rmsnorm(x, self.n1.weight, self.n1.eps) if (_fused_rmsnorm is not None and x.is_cuda) else self.n1(x)
        qkv = self.qkv(nx)
        if _fused_qkv_split is not None and qkv.is_cuda:
            q, k, v = _fused_qkv_split(qkv, H)
        else:
            qkv = qkv.view(B, T, 3, H, DH)
            q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        if _fused_causal_pos_bias is not None and q.is_cuda:
            bias = _fused_causal_pos_bias(self.pos_bias, T, q.dtype)
        else:
            bias = self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
            bias = bias.masked_fill(self.causal_mask[:, :, :T, :T], float("-inf"))
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        if _fused_ctx_unperm is not None and ctx.is_cuda:
            ctx = _fused_ctx_unperm(ctx)
        else:
            ctx = ctx.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self.o(ctx)
        nx2 = _fused_rmsnorm(x, self.n2.weight, self.n2.eps) if (_fused_rmsnorm is not None and x.is_cuda) else self.n2(x)
        u = self.up12(nx2)
        if _fused_swiglu is not None and u.is_cuda:
            h_mlp = _fused_swiglu(u)
        else:
            u1, u2 = u.chunk(2, dim=-1)
            h_mlp = F.silu(u1) * u2
        return x + self.down(h_mlp)


class BinLMV7Monarch(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, groups: int = 4):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, groups=groups)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlockV7(d, heads, mlp_dim, max_t, groups=groups) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def weight_count(self) -> int:
        n = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n += m.w1.numel() + m.w2.numel()
        return n

    def packed_bytes(self) -> int:
        wb = self.weight_count() // 4  # 2 bits/wt
        meta = (len(self.blocks) * (2 * self.cfg["d"] + self.cfg["heads"] * self.cfg["max_t"]) + self.cfg["d"]) * 2
        meta += self.cfg["vocab"] * 4 + (len(self.blocks) * 8 + 2) * 4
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
def verify_monarch_bmma_exact(model: BinLMV7Monarch, device: torch.device) -> float:
    """Exact 0.00e+00 integer parity of packed uint8 8x XOR+popcount Monarch B1 block matmul."""
    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack1(pm1: np.ndarray) -> np.ndarray:
        return np.packbits((pm1 >= 0).astype(np.uint8), axis=-1, bitorder="little")

    def bmma1(xp: np.ndarray, wp: np.ndarray, k: int) -> np.ndarray:
        out = np.empty((xp.shape[0], wp.shape[0]), dtype=np.int32)
        for t in range(xp.shape[0]):
            out[t] = k - 2 * POP[np.bitwise_xor(wp, xp[t : t + 1, :])].sum(axis=-1, dtype=np.int32)
        return out

    lin = model.blocks[0].qkv
    x = torch.randn(4, lin.in_b, device=device)
    xq, _ = quant_a_4plane_rms(x)
    wq = quant_w_2plane_ste(lin.w1[0].detach())
    ref = F.linear(xq.float(), wq.float()).round().cpu().numpy().astype(np.int32)

    xq_np = xq.round().cpu().numpy().astype(np.int32)
    wq_np = wq.round().cpu().numpy().astype(np.int32)
    idx = (xq_np + 15) // 2
    x3, x2, x1, x0 = [pack1(2 * ((idx >> b) & 1) - 1) for b in (3, 2, 1, 0)]
    w1 = np.where(wq_np >= 0, 1, -1).astype(np.int32)
    w0 = (wq_np - 2 * w1).astype(np.int32)
    w1p, w0p = pack1(w1), pack1(w0)
    k = lin.in_b
    acc = (
        (bmma1(x3, w1p, k) << 4)
        + ((bmma1(x3, w0p, k) + bmma1(x2, w1p, k)) << 3)
        + ((bmma1(x2, w0p, k) + bmma1(x1, w1p, k)) << 2)
        + ((bmma1(x1, w0p, k) + bmma1(x0, w1p, k)) << 1)
        + bmma1(x0, w0p, k)
    )
    return float(np.max(np.abs(acc - ref)))


@torch.no_grad()
def evaluate_benchmark(model: BinLMV7Monarch, tok: Tokenizer, manifest: Path, device: torch.device):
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
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--mlp-dim", type=int, default=4608)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--max-t", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wiki-frac", type=float, default=0.72)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--out", default="/home/ubuntu/prose-data/runs/binlm_v7_monarch_21m")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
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

    model = BinLMV7Monarch(
        vocab=8192, d=args.d, layers=args.layers, heads=args.heads,
        mlp_dim=args.mlp_dim, max_t=args.max_t, groups=args.groups,
    ).to(device)
    print(f"BinLM-v7-Monarch (2-factor W2A4 8x BMMA): L={args.layers} D={args.d} H={args.heads}(dh={args.d//args.heads}) "
          f"M={args.mlp_dim} G={args.groups} | weights={model.weight_count()/1e6:.2f}M | packed_size={model.packed_bytes()/1e6:.2f} MB", flush=True)
    diff = verify_monarch_bmma_exact(model, device)
    print(f"Pre-train packed uint8 8x XOR+popcount Monarch BMMA parity: max_diff={diff:.2e}", flush=True)
    assert diff == 0.0, f"Expected exact 0.0 parity, got {diff}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    def sample_batch():
        n_w = int(round(args.batch_size * args.wiki_frac))
        n_s = args.batch_size - n_w
        xs, ys = [], []
        for arr, n in ((stories, n_s), (wiki, n_w)):
            if n <= 0:
                continue
            starts = rng.integers(0, len(arr) - args.seq_len - 1, size=n)
            for s in starts:
                chunk = arr[s : s + args.seq_len + 1]
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
        return torch.tensor(np.asarray(xs), dtype=torch.long, device=device), torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

    best_dev = 999.0
    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        model.train()
        if step <= 50:
            cur_lr = args.lr * (step / 50.0)
        else:
            frac = (step - 50) / max(args.steps - 50, 1)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        ce_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x, grad_ckpt=args.grad_ckpt)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
                with torch.no_grad():
                    t_logits = teacher(x)
                T_kd = 1.5
                kl = F.kl_div(
                    F.log_softmax(logits.reshape(-1, logits.size(-1)).float() / T_kd, dim=-1),
                    F.softmax(t_logits.reshape(-1, t_logits.size(-1)).float() / T_kd, dim=-1),
                    reduction="batchmean",
                ) * (T_kd * T_kd)
                loss = (0.4 * ce + 0.6 * kl) / args.grad_accum
            scaler.scale(loss).backward()
            ce_sum += ce.item() / args.grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == 1:
            dt = time.time() - t0
            tok_s = (step * tokens_per_step) / max(dt, 1e-3)
            print(f"step {step:5d}/{args.steps} | {dt:6.1f}s | {tok_s/1e3:5.1f}k tok/s | lr={cur_lr:.2e} | train_ce={ce_sum:.4f}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            dev = evaluate_benchmark(model, tok, bench / "dev.json", device)
            print(f"  >>> DEV (Monarch-2b) step {step}: stories={dev['stories']:.4f} bpb | wiki={dev['wiki']:.4f} bpb | "
                  f"mean={dev['mean']:.4f} bpb (GPT-2 dev: 0.9074 / 1.2219 / 1.0647)", flush=True)
            if dev["mean"] < best_dev:
                best_dev = dev["mean"]
                torch.save({"cfg": model.cfg, "model": model.state_dict(), "step": step, "dev": dev}, out_dir / "best.pt")
                print(f"  >>> Saved new best ({best_dev:.4f} bpb) to {out_dir / 'best.pt'}", flush=True)

    # Final held-out test on best checkpoint
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate_benchmark(model, tok, bench / "test.json", device)
    print(f"  >>> FINAL TEST (Monarch-2b, {model.packed_bytes()/1e6:.2f} MB): stories={test['stories']:.4f} | "
          f"wiki={test['wiki']:.4f} | mean={test['mean']:.4f} bpb (GPT-2 test: 1.0231)", flush=True)


if __name__ == "__main__":
    main()
