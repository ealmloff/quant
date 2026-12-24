"""BinLM-v3: Strictly binary-matmul, zero-float forward-pass transformer (Bi-Real integer residual).

Forward pass uses ONLY:
  - 1-bit weights in {-1, +1} (packed 1 bit/weight at inference)
  - 1-bit activations in {-1, +1} entering EVERY linear layer (QKV, O, Up12, Down, Head)
  - 100% pure binary XOR+popcount for EVERY matrix multiplication
  - Exact int32 thresholds (training BatchNorm1d folds 100% into int32 thresholds!)
  - Binary causal attention: integer XOR+popcount Q*K + integer relative bias ->
    integer power-of-2 bit-shift weights -> binary V aggregation
  - Bitwise XNOR-GLU MLP
  - Pure integer shift-add residual accumulator: r_{l+1} = r_l + (acc_l >> shift)
    with x_bin = sign(r - th) before every block (zero float matmuls/norms/softmax!)

Training has no binary constraint: FP32 latent weights, AdamW, cosine LR, STE,
and float teacher KL distillation.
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


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    y = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    xc = x.clamp(-1.0, 1.0)
    return y + (xc - xc.detach())


def sign_tanh_ste(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    y = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
    s = torch.tanh(z / tau)
    return y + (s - s.detach())


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x.round() + (x - x.detach())


class BinLinearBN(nn.Module):
    """Binary linear -> BatchNorm1d (folds 100% into int32 threshold for sign() output)."""

    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.2, 0.2))
        self.bn = nn.BatchNorm1d(out_f, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((out_f,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(out_f))

    def integer_threshold(self) -> torch.Tensor:
        mu = self.bn.running_mean.float()
        sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        return torch.ceil(mu - self.beta.float() * sigma / gamma).to(torch.int32)

    def forward(self, x_bin: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_bin = sign_ste(self.weight).to(x_bin.dtype)
        acc = F.linear(x_bin, w_bin)
        if exact_int:
            return acc - self.integer_threshold().to(acc.dtype)
        B, T, C = acc.shape
        normed = self.bn(acc.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        return (normed * gamma + self.beta.float().view(1, 1, C)).to(x_bin.dtype)


class BinLinearRes(nn.Module):
    """Binary linear whose integer XOR+popcount output adds directly to integer residual stream.

    Forward (exact integer):
      acc = X_bin @ W_bin^T   (integer in [-in_f, +in_f], pure XOR+popcount)
      out = acc >> shift_bits  (exact integer arithmetic right shift, zero floats!)
    """

    def __init__(self, in_f: int, out_f: int, shift_bits: int = 3):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.shift_bits = shift_bits
        self.scale = 1.0 / float(1 << shift_bits)
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.2, 0.2))

    def forward(self, x_bin: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        w_bin = sign_ste(self.weight).to(x_bin.dtype)
        acc = F.linear(x_bin, w_bin)
        if exact_int:
            # Exact arithmetic right shift (floor division by 2^shift_bits)
            return torch.div(acc.to(torch.int32), 1 << self.shift_bits, rounding_mode="floor").to(acc.dtype)
        return acc * self.scale


class ResBinarize(nn.Module):
    """Binarize integer residual stream -> {-1, +1} via BN that folds 100% into int32 threshold!"""

    def __init__(self, d: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(d, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((d,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(d))

    def integer_threshold(self) -> torch.Tensor:
        mu = self.bn.running_mean.float()
        sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
        gamma = F.softplus(self.raw_gamma.float()) + 1e-3
        return torch.ceil(mu - self.beta.float() * sigma / gamma).to(torch.int32)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        if exact_int:
            th = self.integer_threshold().to(r.dtype)
            return torch.where(r >= th, torch.ones_like(r), -torch.ones_like(r))
        B, T, C = r.shape
        normed = self.bn(r.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        z = (normed * gamma + self.beta.float().view(1, 1, C)).to(r.dtype)
        return sign_tanh_ste(z, tau=tau)


class BinAttentionV3(nn.Module):
    """100% binary QKV + integer XOR+popcount scores + power-of-2 bit-shift attention."""

    def __init__(self, d: int, heads: int, max_t: int):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.max_t = max_t
        self.pre = ResBinarize(d)
        self.qkv = BinLinearBN(d, 3 * d)
        self.o = BinLinearRes(d, d, shift_bits=3)
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(0.05, 0.8, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        B, T, D = r.shape
        H, DH = self.heads, self.dh
        x_bin = self.pre(r, tau=tau, exact_int=exact_int)

        qkv_z = self.qkv(x_bin, exact_int=exact_int)
        qkv_b = sign_tanh_ste(qkv_z, tau=tau).view(B, T, 3, H, DH)
        q = qkv_b[:, :, 0].permute(0, 2, 1, 3)
        k = qkv_b[:, :, 1].permute(0, 2, 1, 3)
        v = qkv_b[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        pb_int = pb.round() if exact_int else round_ste(pb)
        scores = scores + pb_int.to(scores.dtype).unsqueeze(0)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)

        # Integer power-of-2 bit-shift attention weights (zero floats/exp/div!)
        m_i = scores.max(dim=-1, keepdim=True).values
        d_gap = (m_i - scores).round().clamp(min=0)
        shift = (4 - torch.div(d_gap.to(torch.int32), 2, rounding_mode="floor")).clamp(0, 4)
        w_pow2 = torch.where(d_gap <= 8, (1 << shift).to(x_bin.dtype), torch.zeros_like(scores, dtype=x_bin.dtype))
        ctx_int = torch.matmul(w_pow2, v)
        ctx_hard = torch.where(ctx_int >= 0, torch.ones_like(ctx_int), -torch.ones_like(ctx_int))

        att_scale = math.sqrt(DH) * max(tau, 0.25)
        p_soft = F.softmax(scores.float() / att_scale, dim=-1).to(x_bin.dtype)
        ctx_soft = torch.matmul(p_soft, v)
        ctx_bin = ctx_hard + (ctx_soft - ctx_soft.detach())

        ctx_flat = ctx_bin.permute(0, 2, 1, 3).contiguous().view(B, T, D)
        return r + self.o(ctx_flat, exact_int=exact_int)


class BinMLPV3(nn.Module):
    """100% binary XNOR-GLU MLP adding integer shift-scaled XOR+popcount output to residual."""

    def __init__(self, d: int, m: int):
        super().__init__()
        self.m = m
        self.pre = ResBinarize(d)
        self.up12 = BinLinearBN(d, 2 * m)
        self.down = BinLinearRes(m, d, shift_bits=3)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        x_bin = self.pre(r, tau=tau, exact_int=exact_int)
        u1, u2 = self.up12(x_bin, exact_int=exact_int).split(self.m, dim=-1)
        h_bin = sign_tanh_ste(u1, tau=tau) * sign_tanh_ste(u2, tau=tau)  # exact bitwise XNOR!
        return r + self.down(h_bin, exact_int=exact_int)


class BinBlockV3(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.attn = BinAttentionV3(d, heads, max_t)
        self.mlp = BinMLPV3(d, mlp_dim)

    def forward(self, r: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        r = self.attn(r, tau=tau, exact_int=exact_int)
        r = self.mlp(r, tau=tau, exact_int=exact_int)
        return r


class BinLMV3(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        # Binary embedding scaled by 16 (<< 4) to match integer residual scale
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.2, 0.2))
        self.blocks = nn.ModuleList([BinBlockV3(d, heads, mlp_dim, max_t) for _ in range(layers)])
        self.final_bin = ResBinarize(d)
        # Untied binary head so input token doesn't collide with output logits!
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.2, 0.2))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d))))

    def binary_weight_count(self) -> int:
        n = self.emb.numel() + self.head_w.numel()
        for blk in self.blocks:
            n += blk.attn.qkv.weight.numel() + blk.attn.o.weight.numel()
            n += blk.mlp.up12.weight.numel() + blk.mlp.down.weight.numel()
        return n

    def packed_bytes(self) -> int:
        w_bytes = (self.binary_weight_count() + 7) // 8
        aux = (self.head_b.numel() + self.final_bin.beta.numel()) * 2
        for blk in self.blocks:
            aux += (blk.attn.pre.beta.numel() + blk.attn.qkv.beta.numel()) * 2
            aux += (blk.mlp.pre.beta.numel() + blk.mlp.up12.beta.numel()) * 2
            aux += blk.attn.pos_bias.numel() * 2
        return w_bytes + aux

    def clamp_latent_(self):
        with torch.no_grad():
            self.emb.clamp_(-1.5, 1.5)
            self.head_w.clamp_(-1.5, 1.5)
            for blk in self.blocks:
                blk.attn.qkv.weight.clamp_(-1.5, 1.5)
                blk.attn.o.weight.clamp_(-1.5, 1.5)
                blk.mlp.up12.weight.clamp_(-1.5, 1.5)
                blk.mlp.down.weight.clamp_(-1.5, 1.5)

    def forward(self, ids: torch.Tensor, tau: float = 1.0, exact_int: bool = False) -> torch.Tensor:
        e_bin = sign_ste(self.emb)
        r = F.embedding(ids, e_bin) * 16.0  # exact integer {-16, +16}
        for blk in self.blocks:
            r = blk(r, tau=tau, exact_int=exact_int)
        x_final = self.final_bin(r, tau=tau, exact_int=exact_int)  # exact {-1, +1}
        hw_bin = sign_ste(self.head_w).to(x_final.dtype)
        logits_int = F.linear(x_final, hw_bin)
        scale = self.log_scale.exp().to(torch.float32)
        if exact_int:
            b_int = (self.head_b.float() / scale).round()
            return (logits_int.float() + b_int) * scale
        return logits_int.float() * scale + self.head_b.float()


@torch.no_grad()
def verify_packed_v3(model: BinLMV3, sample_ids: torch.Tensor) -> float:
    """Independent 100% bit-packed uint8 + integer XOR/popcount forward verifier."""
    model.eval()
    ref_logits = model(sample_ids, tau=1.0, exact_int=True).cpu().numpy()
    LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack_bits(t: torch.Tensor) -> np.ndarray:
        return np.packbits((t.detach().cpu().numpy() >= 0).astype(np.uint8), axis=-1)

    def bin_matmul_int(x_p: np.ndarray, w_p: np.ndarray, k_bits: int) -> np.ndarray:
        xor = np.bitwise_xor(x_p[:, None, :], w_p[None, :, :])
        return k_bits - 2 * LUT[xor].sum(axis=-1, dtype=np.int32)

    ids = sample_ids[0].cpu().numpy()
    T = len(ids)
    D, H = model.cfg["d"], model.cfg["heads"]
    DH = D // H

    emb_b = (model.emb.detach().cpu().numpy() >= 0).astype(np.int32) * 2 - 1
    r = emb_b[ids] * 16  # [T, D] int32

    for blk in model.blocks:
        # Attention
        pre_th = blk.attn.pre.integer_threshold().cpu().numpy()
        x_p = np.packbits((r >= pre_th[None, :]).astype(np.uint8), axis=-1)
        qkv_acc = bin_matmul_int(x_p, pack_bits(blk.attn.qkv.weight), D)
        qkv_th = blk.attn.qkv.integer_threshold().cpu().numpy()
        qkv_bits = (qkv_acc >= qkv_th[None, :]).astype(np.uint8).reshape(T, 3, H, DH)
        q_p = np.packbits(qkv_bits[:, 0], axis=-1)
        k_p = np.packbits(qkv_bits[:, 1], axis=-1)
        v_b = qkv_bits[:, 2]

        pb = blk.attn.pos_bias.detach().cpu().round().to(torch.int32).numpy()
        ctx_bits = np.zeros((T, H, DH), dtype=np.uint8)
        for h in range(H):
            xor = np.bitwise_xor(q_p[:, h, :][:, None, :], k_p[:, h, :][None, :, :])
            s = DH - 2 * LUT[xor].sum(axis=-1, dtype=np.int32)
            for i in range(T):
                for j in range(i + 1):
                    s[i, j] += pb[h, min(i - j, model.cfg["max_t"] - 1)]
                for j in range(i + 1, T):
                    s[i, j] = -1000000
                m_i = int(np.max(s[i]))
                acc_v = np.zeros(DH, dtype=np.int32)
                for j in range(i + 1):
                    dg = m_i - int(s[i, j])
                    if dg <= 8:
                        acc_v += (1 << (4 - (dg >> 1))) * (2 * v_b[j, h].astype(np.int32) - 1)
                ctx_bits[i, h] = (acc_v >= 0).astype(np.uint8)
        ctx_p = np.packbits(ctx_bits.reshape(T, D), axis=-1)
        o_acc = bin_matmul_int(ctx_p, pack_bits(blk.attn.o.weight), D)
        r = r + (o_acc >> blk.attn.o.shift_bits)

        # MLP
        m_th = blk.mlp.pre.integer_threshold().cpu().numpy()
        x_p = np.packbits((r >= m_th[None, :]).astype(np.uint8), axis=-1)
        M = model.cfg["mlp_dim"]
        u_acc = bin_matmul_int(x_p, pack_bits(blk.mlp.up12.weight), D)
        u_th = blk.mlp.up12.integer_threshold().cpu().numpy()
        u_bits = (u_acc >= u_th[None, :]).astype(np.uint8)
        h_p = ~np.bitwise_xor(np.packbits(u_bits[:, :M], axis=-1), np.packbits(u_bits[:, M:], axis=-1))
        d_acc = bin_matmul_int(h_p, pack_bits(blk.mlp.down.weight), M)
        r = r + (d_acc >> blk.mlp.down.shift_bits)

    f_th = model.final_bin.integer_threshold().cpu().numpy()
    xf_p = np.packbits((r >= f_th[None, :]).astype(np.uint8), axis=-1)
    head_acc = bin_matmul_int(xf_p, pack_bits(model.head_w), D)
    scale = float(model.log_scale.exp().item())
    b_int = np.round(model.head_b.detach().cpu().numpy() / scale)
    packed_logits = (head_acc.astype(np.float32) + b_int[None, :]) * scale
    return float(np.max(np.abs(packed_logits - ref_logits[0])))


@torch.no_grad()
def evaluate_benchmark(model: BinLMV3, tok: Tokenizer, split_path: Path, device: torch.device, exact_int: bool = True):
    model.eval()
    rows = json.loads(split_path.read_text())
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    losses = []
    max_t = model.cfg["max_t"]
    for row in rows:
        p_ids = tok.encode(row["prompt"]).ids
        t_ids = tok.encode(row["target"]).ids
        ids = p_ids + t_ids
        if len(ids) - 1 <= max_t:
            inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, tau=1.0, exact_int=exact_int)[0].float()
            tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
            nll = F.cross_entropy(logits[len(p_ids) - 1 :], tgt, reduction="sum").item()
        else:
            nll = 0.0
            for pos in range(len(p_ids), len(ids)):
                start = max(0, pos - max_t)
                inp = torch.tensor([ids[start:pos]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(inp, tau=1.0, exact_int=exact_int)[0, -1].float()
                nll += F.cross_entropy(logits.unsqueeze(0), torch.tensor([ids[pos]], device=device)).item()
        nbytes = len(row["target"].encode())
        losses.append(dict(id=row["id"], nll=nll, bytes=nbytes))
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += nbytes
    res = {d: (by_dom[d][0] / by_dom[d][1]) / math.log(2) for d in ["stories", "wiki"] if by_dom[d][1] > 0}
    res["mean"] = 0.5 * (res["stories"] + res["wiki"])
    return res, losses


def train(args):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size()
    stories = np.memmap(args.stories, dtype=np.uint16, mode="r")
    wiki = np.memmap(args.wiki, dtype=np.uint16, mode="r")

    model = BinLMV3(vocab=vocab, d=args.d, layers=args.layers, heads=args.heads, mlp_dim=args.mlp_dim, max_t=args.seq_len).to(device)
    print(
        f"BinLM-v3 L={args.layers} D={args.d} H={args.heads} M={args.mlp_dim} | "
        f"binary_weights={model.binary_weight_count()/1e6:.2f}M | packed_size={model.packed_bytes()/1e6:.2f} MB",
        flush=True,
    )
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed from {args.resume}", flush=True)

    if args.verify_parity:
        model.train()
        _ = model(torch.randint(0, vocab, (4, 16), device=device))
        diff = verify_packed_v3(model, torch.randint(0, vocab, (1, 16), device=device))
        print(f"Packed uint8 XOR+popcount+int-shift-residual parity: max_diff={diff:.2e}", flush=True)
        assert diff < 1e-4, f"Parity failed: {diff}"

    teacher = None
    if args.teacher:
        from teacher_lm import FloatTeacher
        t_ckpt = torch.load(args.teacher, map_location=device, weights_only=True)
        teacher = FloatTeacher(**t_ckpt["cfg"]).to(device).eval()
        teacher.load_state_dict(t_ckpt["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Loaded float teacher from {args.teacher}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mean = 999.0
    rng = np.random.default_rng(args.seed)
    B, T, accum = args.batch_size, args.seq_len, args.grad_accum
    t0 = time.time()
    running_ce = 0.0

    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        tau = 1.0 - 0.5 * (step / args.steps)

        model.train()
        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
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
            inp, tgt = bt[:, :-1], bt[:, 1:]

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, tau=tau, exact_int=False)
                ce = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(inp)
                    kd_t = args.kd_temp
                    kd = F.kl_div(
                        F.log_softmax(logits.float() / kd_t, dim=-1),
                        F.softmax(t_logits.float() / kd_t, dim=-1),
                        reduction="batchmean",
                    ) * (kd_t * kd_t) / T
                    kd_a = args.kd_alpha * (1.0 - 0.7 * (step / args.steps))
                    loss = ((1.0 - kd_a) * ce + kd_a * kd) / accum
                else:
                    loss = ce / accum
            scaler.scale(loss).backward()
            step_ce += ce.item() / accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        model.clamp_latent_()
        running_ce += step_ce

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            avg_l = running_ce / (args.log_every if step > 1 else 1)
            running_ce = 0.0
            print(
                f"step {step:5d}/{args.steps} | {dt:6.1f}s | {(step*B*T*accum)/dt/1e3:5.1f}k tok/s | "
                f"lr={lr:.2e} | tau={tau:.2f} | train_ce={avg_l:.4f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            dev_res, _ = evaluate_benchmark(model, tok, bench_dir / "dev.json", device, exact_int=True)
            print(
                f"  >>> DEV (exact binary int forward) step {step}: "
                f"stories={dev_res['stories']:.4f} bpb | wiki={dev_res['wiki']:.4f} bpb | "
                f"mean={dev_res['mean']:.4f} bpb (GPT-2 dev: 0.9074 / 1.2219 / 1.0647)",
                flush=True,
            )
            if dev_res["mean"] < best_mean:
                best_mean = dev_res["mean"]
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, step=step, dev=dev_res), out_dir / "best.pt")
                print(f"  >>> Saved new best ({best_mean:.4f} bpb) to {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    p.add_argument("--stories", default="/home/ubuntu/prose-data/bpe8k/stories.u16")
    p.add_argument("--wiki", default="/home/ubuntu/prose-data/bpe8k/wiki.u16")
    p.add_argument("--out", default="/home/ubuntu/prose-data/runs/binlm_v3")
    p.add_argument("--resume", default="")
    p.add_argument("--teacher", default="")
    p.add_argument("--kd-alpha", type=float, default=0.65)
    p.add_argument("--kd-temp", type=float, default=1.5)
    p.add_argument("--wiki-frac", type=float, default=0.65)
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--mlp-dim", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--min-lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--verify-parity", action="store_true")
    train(p.parse_args())
