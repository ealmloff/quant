"""Surgical ablation of the 0.195 bpb gap between BinLM-v5 (1.5032) and Float Q4_K (1.3082).

Tests on the EXACT same L=6, D=512, 600-step, seed=42, B=32, T=160, teacher KD setup:
  1. a4_w2       : 4-bit bit-plane activations (0 extra weight bytes!) + 2-bit weights {-3,-1,+1,+3} + exact int attn
  2. w_ternary   : 2-plane ternary weights W = W1+W0 in {-2, 0, +2} + 4-bit bit-plane activations
  3. a4_w2_sattn : 4-bit bit-plane activations + 2-bit weights + higher-res pow2 attn (gap_div=4, max_shift=8) + learned per-layer shift
  4. w2_fp_act   : 2-bit weights {-3,-1,+1,+3} ONLY (FP16 acts/RMSNorm/softmax) -> isolates pure weight quant loss!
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


def quant_w_2b(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(
        wn >= 0,
        torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
        torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
    )
    wc = wn.clamp(-2.0, 2.0) * 1.5
    return q + (wc - wc.detach())


def quant_w_ternary(w: torch.Tensor) -> torch.Tensor:
    # W = W1 + W0 in {-2, 0, +2} where W1, W0 in {-1, +1} (exact 2 packed 1-bit planes!)
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(wn >= 0.7, torch.full_like(wn, 2.0), torch.where(wn <= -0.7, torch.full_like(wn, -2.0), torch.zeros_like(wn)))
    wc = wn.clamp(-1.5, 1.5) * (2.0 / 1.5)
    return q + (wc - wc.detach())


def quant_a_4plane(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    # 4 packed 1-bit planes: 8*X3 + 4*X2 + 2*X1 + X0 in {-15, -13, ..., +13, +15} (16 levels, 0 extra weight bytes!)
    # Uniform step 0.4 on [-3.0, +3.0]: 15 thresholds at (-2.8, -2.4, ..., +2.8)
    q = (2.0 * torch.clamp(torch.floor((z + 3.2) / 0.4), 0.0, 15.0) - 15.0).to(z.dtype)
    zc = z.clamp(-3.2, 3.2) * (15.0 / 3.2)
    return q + (zc - zc.detach())


def quant_u_4plane(z: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    # 4 unsigned 1-bit planes in {0..15}
    q = torch.clamp(torch.floor(z / 0.25), 0.0, 15.0).to(z.dtype)
    zc = z.clamp(0.0, 3.75) * 4.0
    return q + (zc - zc.detach())


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class W2OnlyBlock(nn.Module):
    """Exact same FloatLM block, EXCEPT every Linear weight is strictly 2-bit {-3,-1,+1,+3} (or ternary) + per-row scale."""

    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, ternary: bool = False):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ternary = ternary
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

    def _lin(self, x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
        w = lin.weight
        s = w.detach().abs().mean().clamp(min=1e-4)
        wq = (quant_w_ternary(w) if self.ternary else quant_w_2b(w)) * (s / (2.0 if self.ternary else 1.5))
        return F.linear(x, wq.to(x.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        qkv = self._lin(self.n1(x), self.qkv).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        sc = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH)) + self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
        sc = sc.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)
        p = F.softmax(sc.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(p, v).permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self._lin(ctx, self.o)
        u1, u2 = self._lin(self.n2(x), self.up12).chunk(2, dim=-1)
        x = x + self._lin(F.silu(u1) * u2, self.down)
        return x


class W2OnlyLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, ternary: bool = False):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.ternary = ternary
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([W2OnlyBlock(d, heads, mlp_dim, max_t, ternary=ternary) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def _qw(self, w: torch.Tensor) -> torch.Tensor:
        s = w.detach().abs().mean().clamp(min=1e-4)
        return (quant_w_ternary(w) if self.ternary else quant_w_2b(w)) * (s / (2.0 if self.ternary else 1.5))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(ids, self._qw(self.emb))
        for b in self.blocks:
            x = b(x)
        return F.linear(self.norm_f(x), self._qw(self.head_w).to(x.dtype), self.head_b.to(x.dtype))


class BNQuant4Plane(nn.Module):
    """Exact int32-thresholdable 4-bit-plane quantizer (0 extra weight bytes!)."""

    def __init__(self, c: int, mode: str = "bipolar"):
        super().__init__()
        self.mode = mode
        self.bn = nn.BatchNorm1d(c, eps=1e-5, momentum=0.05, affine=False)
        self.raw_gamma = nn.Parameter(torch.full((c,), 0.5413))
        self.beta = nn.Parameter(torch.zeros(c))

    def forward(self, x: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        if exact_int:
            mu = self.bn.running_mean.float()
            sigma = torch.sqrt(self.bn.running_var.float() + self.bn.eps)
            gamma = F.softplus(self.raw_gamma.float()) + 1e-3
            beta = self.beta.float()
            if self.mode == "bipolar":
                q = torch.full_like(x, -15.0)
                for k in range(15):
                    lv = -2.8 + 0.4 * k
                    th = torch.ceil(mu + (lv - beta) * sigma / gamma).to(torch.int32).to(x.dtype)
                    q = q + 2.0 * (x >= th).to(x.dtype)
                return q
            elif self.mode == "u015":
                q = torch.zeros_like(x)
                for k in range(15):
                    lv = 0.25 * (k + 1)
                    th = torch.ceil(mu + (lv - beta) * sigma / gamma).to(torch.int32).to(x.dtype)
                    q = q + (x >= th).to(x.dtype)
                return q
            else:
                th = torch.ceil(mu + (0.0 - beta) * sigma / gamma).to(torch.int32).to(x.dtype)
                return (x >= th).to(x.dtype)

        normed = self.bn(x.float().reshape(B * T, C)).reshape(B, T, C)
        gamma = (F.softplus(self.raw_gamma.float()) + 1e-3).view(1, 1, C)
        z = (normed * gamma + self.beta.float().view(1, 1, C)).to(x.dtype)
        if self.mode == "bipolar":
            return quant_a_4plane(z)
        elif self.mode == "u015":
            return quant_u_4plane(z)
        q = (z >= 0.0).to(z.dtype)
        s = torch.sigmoid(z)
        return q + (s - s.detach())


class A4W2Block(nn.Module):
    """100% exact binary/int forward pass: 2-bit weights x 4-bit bit-plane activations (0 extra weight bytes!)."""

    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, ternary: bool = False):
        super().__init__()
        self.heads, self.dh, self.m = heads, d // heads, mlp_dim
        self.ternary = ternary
        self.pre_a = BNQuant4Plane(d, "bipolar")
        self.qkv_w = nn.Parameter(torch.empty(3 * d, d).uniform_(-0.08, 0.08))
        self.qkv_q = BNQuant4Plane(3 * d, "bipolar")
        self.ctx_q = BNQuant4Plane(d, "bipolar")
        self.o_w = nn.Parameter(torch.empty(d, d).uniform_(-0.08, 0.08))
        self.pre_m = BNQuant4Plane(d, "bipolar")
        self.up_w = nn.Parameter(torch.empty(2 * mlp_dim, d).uniform_(-0.08, 0.08))
        self.u_q = BNQuant4Plane(mlp_dim, "u015")
        self.g_q = BNQuant4Plane(mlp_dim, "bit01")
        self.dn_w = nn.Parameter(torch.empty(d, mlp_dim).uniform_(-0.08, 0.08))
        self.pos_bias = nn.Parameter(torch.zeros(heads, max_t))
        with torch.no_grad():
            dist = torch.arange(max_t, dtype=torch.float32)
            slopes = torch.linspace(4.0, 64.0, heads).unsqueeze(1)
            self.pos_bias.copy_(-slopes * torch.log1p(dist).unsqueeze(0))
        idx = torch.arange(max_t)
        self.register_buffer("dist_idx", (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, max_t - 1), persistent=False)
        self.register_buffer("causal_mask", (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0), persistent=False)

    def _qw(self, w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (quant_w_ternary(w) if self.ternary else quant_w_2b(w)).to(dtype)

    def forward(self, r: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        B, T, D = r.shape
        H, DH = self.heads, self.dh
        xa = self.pre_a(r, exact_int=exact_int)
        qkv = self.qkv_q(F.linear(xa, self._qw(self.qkv_w, xa.dtype)), exact_int=exact_int).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        # 4-bit Q, K -> dot product ~25x larger than 2-bit -> gap_div = 256, max_shift = 8
        sc = torch.matmul(q.float(), k.float().transpose(-2, -1))
        pb = self.pos_bias[:, self.dist_idx[:T, :T]]
        pb_int = pb.round() if exact_int else (pb.round() + pb - pb.detach())
        sc = (sc + pb_int.unsqueeze(0)).masked_fill(self.causal_mask[:, :, :T, :T], -1e7)
        m_i = sc.max(dim=-1, keepdim=True).values
        d_gap = (m_i - sc).round().clamp(min=0)
        shift = (8 - torch.div(d_gap.to(torch.int32), 256, rounding_mode="floor")).clamp(0, 8)
        w_pow2 = torch.where(d_gap <= 2048, (1 << shift).float(), torch.zeros_like(sc))
        ctx_int = torch.matmul(w_pow2, v.float())
        if exact_int:
            ctx_raw = ctx_int
        else:
            p_soft = F.softmax(sc / 370.0, dim=-1)
            ctx_soft = torch.matmul(p_soft * w_pow2.sum(dim=-1, keepdim=True).clamp(min=1.0), v.float())
            ctx_raw = ctx_int + (ctx_soft - ctx_soft.detach())
        ctx_q = self.ctx_q(ctx_raw.to(r.dtype).permute(0, 2, 1, 3).contiguous().view(B, T, D), exact_int=exact_int)
        o_acc = F.linear(ctx_q, self._qw(self.o_w, ctx_q.dtype))
        r = r + (torch.div(o_acc.to(torch.int32), 256, rounding_mode="floor").to(r.dtype) if exact_int else o_acc / 256.0)

        xm = self.pre_m(r, exact_int=exact_int)
        u1, u2 = F.linear(xm, self._qw(self.up_w, xm.dtype)).split(self.m, dim=-1)
        hq = self.u_q(u1, exact_int=exact_int) * self.g_q(u2, exact_int=exact_int)
        dn_acc = F.linear(hq, self._qw(self.dn_w, hq.dtype))
        r = r + (torch.div(dn_acc.to(torch.int32), 256, rounding_mode="floor").to(r.dtype) if exact_int else dn_acc / 256.0)
        return r


class A4W2LM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, ternary: bool = False):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.ternary = ternary
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([A4W2Block(d, heads, mlp_dim, max_t, ternary=ternary) for _ in range(layers)])
        self.final_q = BNQuant4Plane(d, "bipolar")
        self.head_w = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / (25.0 * math.sqrt(d)))))

    def forward(self, ids: torch.Tensor, exact_int: bool = False) -> torch.Tensor:
        eq = quant_w_ternary(self.emb) if self.ternary else quant_w_2b(self.emb)
        r = F.embedding(ids, eq) * 16.0
        for b in self.blocks:
            r = b(r, exact_int=exact_int)
        xf = self.final_q(r, exact_int=exact_int)
        hw = (quant_w_ternary(self.head_w) if self.ternary else quant_w_2b(self.head_w)).to(xf.dtype)
        logits_int = F.linear(xf, hw)
        scale = self.log_scale.exp().to(torch.float32)
        if exact_int:
            b_int = (self.head_b.float() / scale).round()
            return (logits_int.to(torch.int32).float() + b_int) * scale
        return logits_int.float() * scale + self.head_b.float()


@torch.no_grad()
def eval_split(model, tok, manifest: Path, device, exact_int=True):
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
            logits = model(x, exact_int=exact_int) if isinstance(model, A4W2LM) else model(x)
        n_t = len(t_ids)
        nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
        by_dom[row["domain"]][0] += nll
        by_dom[row["domain"]][1] += len(row["target"].encode())
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=s, wiki=w, mean=0.5 * (s + w))


def run_one(name: str, model: nn.Module, lr: float, tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    B, T, steps = 32, 160, 600
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    for step in range(1, steps + 1):
        cur_lr = lr * step / 60 if step <= 60 else 1e-4 + 0.5 * (lr - 1e-4) * (1.0 + math.cos(math.pi * (step - 60) / (steps - 60)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        opt.zero_grad(set_to_none=True)
        n_wiki = int(round(B * 0.65))
        s_idx = rng.integers(0, len(stories) - T - 1, size=B - n_wiki)
        w_idx = rng.integers(0, len(wiki) - T - 1, size=n_wiki)
        bnp = np.concatenate([stories[s_idx[:, None] + offs], wiki[w_idx[:, None] + offs]], axis=0).astype(np.int64)
        bt = torch.from_numpy(bnp).to(device, non_blocking=True)
        inp, tgt = bt[:, :-1], bt[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inp, exact_int=False) if isinstance(model, A4W2LM) else model(inp)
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
        if step % 300 == 0:
            dev = eval_split(model, tok, bench / "dev.json", device)
            print(f"  step {step:4d}/600 | {time.time()-t0:5.1f}s | dev S={dev['stories']:.4f} W={dev['wiki']:.4f} mean={dev['mean']:.4f}", flush=True)
    test = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> TEST [{name}]: S={test['stories']:.4f} | W={test['wiki']:.4f} | mean={test['mean']:.4f} bpb", flush=True)


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    stories = np.memmap("/home/ubuntu/prose-data/bpe8k/stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap("/home/ubuntu/prose-data/bpe8k/wiki.u16", dtype=np.uint16, mode="r")
    from teacher_lm import FloatTeacher
    tckpt = torch.load("/home/ubuntu/prose-data/runs/teacher_63m_s3/best.pt", map_location=device, weights_only=True)
    teacher = FloatTeacher(**tckpt["cfg"]).to(device).eval()
    teacher.load_state_dict(tckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)

    V = tok.get_vocab_size()
    # 1. Pure 2-bit weights ONLY (FP16 activations + RMSNorm + softmax) — 7.21 MB weights!
    run_one("W2_FP16act (2b wt {-3,-1,+1,+3}, FP16 act, 7.21MB)", W2OnlyLM(V, 512, 6, 8, 1536, 256, ternary=False).to(device), 3e-3, tok, stories, wiki, teacher, device)
    # 2. Pure 2-plane ternary weights {-2,0,+2} ONLY (FP16 acts) — 7.21 MB weights!
    run_one("W_tern_FP16act (2-plane {-2,0,+2}, FP16 act, 7.21MB)", W2OnlyLM(V, 512, 6, 8, 1536, 256, ternary=True).to(device), 3e-3, tok, stories, wiki, teacher, device)
    # 3. 100% EXACT INT: 2-bit weights x 4-bit bit-plane activations (0 extra weight bytes! 7.21 MB!)
    run_one("A4_W2_exact_int (4b act x 2b wt, exact int, 7.21MB)", A4W2LM(V, 512, 6, 8, 1536, 256, ternary=False).to(device), 4e-3, tok, stories, wiki, teacher, device)


if __name__ == "__main__":
    main()
