"""Fast ~2.8-3.5 MB matched-byte A/B of N-factor binary projections (Low-Rank 1-bit & Monarch 2-bit).

Baselines (seed=42, 600 steps, B=32, T=160, wiki_frac=0.70, KD alpha=0.60):
  - Dense W2A4 (L=4, D=384, 3.54 MB):   1.3483 test bpb
  - Dense W1A4 (L=4, D=512, 2.81 MB):   1.3757 test bpb
  - Float Q4_K (L=4, D=256, 4.28 MB):   1.3993 test bpb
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

from ablate_a4_rms import quant_a_4plane_rms
from binlm_v6 import RMSNorm, quant_w_2plane_ste


def quant_w_1bit_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = w.detach().abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
    wc = wn.clamp(-1.5, 1.5)
    return q + (wc - wc.detach()), s


class BitLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 1):
        super().__init__()
        self.bits = bits
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq, step_x = quant_a_4plane_rms(x)
        if self.bits == 2:
            s_w = self.weight.detach().abs().mean().clamp(min=1e-4) / 1.5
            wq = quant_w_2plane_ste(self.weight).to(x.dtype)
        else:
            wq, s_w = quant_w_1bit_ste(self.weight)
            wq = wq.to(x.dtype)
        acc = F.linear(xq * 0.0625, wq)
        return acc * (16.0 * step_x * s_w.to(x.dtype))


class LowRankBitLinear(nn.Module):
    """2-factor low-rank binary linear: y = U(V(x)), both native bit-plane BMMA."""

    def __init__(self, in_f: int, out_f: int, rank: int, bits: int = 1):
        super().__init__()
        self.v = BitLinear(in_f, rank, bits=bits)
        self.u = BitLinear(rank, out_f, bits=bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u(self.v(x))


class MonarchBitLinear(nn.Module):
    """2-factor Monarch/Butterfly binary linear: B2 @ Perm @ B1(x).
    Factorizes [in_f -> out_f] via G blocks of [in_f/G -> mid/G] followed by
    transpose permutation and [mid/G] blocks of [G -> out_f/(mid/G)].
    """

    def __init__(self, in_f: int, out_f: int, groups: int = 8, bits: int = 2):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.g = groups
        self.bits = bits
        self.in_b = in_f // groups
        self.mid_b = min(in_f, out_f) // groups
        self.out_b = out_f // self.mid_b
        assert self.in_b * groups == in_f and self.out_b * self.mid_b == out_f
        self.w1 = nn.Parameter(torch.empty(groups, self.mid_b, self.in_b).uniform_(-0.08, 0.08))
        self.w2 = nn.Parameter(torch.empty(self.mid_b, self.out_b, groups).uniform_(-0.08, 0.08))

    def _q_w(self, w: torch.Tensor, dtype):
        if self.bits == 2:
            s_w = w.detach().abs().mean().clamp(min=1e-4) / 1.5
            wq = quant_w_2plane_ste(w).to(dtype)
        else:
            wq, s_w = quant_w_1bit_ste(w)
            wq = wq.to(dtype)
        return wq, s_w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # Factor 1: block-diagonal [g, in_b, in_b]
        xq1, step1 = quant_a_4plane_rms(x)
        wq1, sw1 = self._q_w(self.w1, x.dtype)
        x1 = (xq1 * 0.0625).view(B * T, self.g, self.in_b)
        y1 = torch.einsum("bgi,goi->bgo", x1, wq1) * (16.0 * step1.view(B * T, 1, 1) * sw1)
        # Transpose permutation [B*T, g, mid_b] -> [B*T, mid_b, g]
        y1_p = y1.transpose(1, 2).contiguous().view(B, T, self.mid_b * self.g)
        # Factor 2: block-diagonal [mid_b, out_b, g]
        xq2, step2 = quant_a_4plane_rms(y1_p)
        wq2, sw2 = self._q_w(self.w2, x.dtype)
        x2 = (xq2 * 0.0625).view(B * T, self.mid_b, self.g)
        y2 = torch.einsum("bmg,mog->bmo", x2, wq2) * (16.0 * step2.view(B * T, 1, 1) * sw2)
        return y2.contiguous().view(B, T, self.out_f)


class FactoredBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, kind: str, groups: int = 8):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        if kind == "lowrank_1b":
            self.qkv = LowRankBitLinear(d, 3 * d, rank=192, bits=1)
            self.o = LowRankBitLinear(d, d, rank=192, bits=1)
            self.up12 = LowRankBitLinear(d, 2 * mlp_dim, rank=192, bits=1)
            self.down = LowRankBitLinear(mlp_dim, d, rank=192, bits=1)
        elif kind == "monarch_2b":
            self.qkv = MonarchBitLinear(d, 3 * d, groups=groups, bits=2)
            self.o = MonarchBitLinear(d, d, groups=groups, bits=2)
            self.up12 = MonarchBitLinear(d, 2 * mlp_dim, groups=groups, bits=2)
            self.down = MonarchBitLinear(mlp_dim, d, groups=groups, bits=2)
        else:
            raise ValueError(kind)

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


class FactoredLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, kind: str, groups: int = 8, eh_bits: int = 1):
        super().__init__()
        self.kind = kind
        self.bits = 1 if kind == "lowrank_1b" else 2
        self.eh_bits = eh_bits
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([FactoredBlock(d, heads, mlp_dim, max_t, kind, groups=groups) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = BitLinear(d, vocab, bits=eh_bits)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def packed_mb(self) -> float:
        total_bits = (self.emb.numel() + self.head.weight.numel()) * self.eh_bits
        for b in self.blocks:
            for p in (b.qkv, b.o, b.up12, b.down):
                for param in p.parameters():
                    total_bits += param.numel() * self.bits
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


def run_one(kind: str, layers: int, d: int, heads: int, mlp_dim: int, groups: int, eh_bits: int, tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    model = FactoredLM(8192, d, layers, heads, mlp_dim, 256, kind, groups=groups, eh_bits=eh_bits).to(device)
    mb = model.packed_mb()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    steps, bs, seq_len = 600, 32, 160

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
        x, y = sample_batch()
        opt.zero_grad(set_to_none=True)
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
            loss = 0.4 * ce + 0.6 * kl
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    elapsed = time.time() - t0
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    print(f"[FACT] {kind:14s} | L={layers} D={d:4d} G={groups} eh={eh_bits}b | {mb:5.2f} MB | "
          f"dev={dev['mean']:.4f} | test={test['mean']:.4f} (S={test['stories']:.4f} W={test['wiki']:.4f}) | {elapsed:.1f}s", flush=True)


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

    run_one("monarch_2b", 8, 768, 12, 2304, 4, 1, tok, stories, wiki, teacher, device)
    run_one("monarch_2b", 6, 640, 10, 1920, 4, 2, tok, stories, wiki, teacher, device)


if __name__ == "__main__":
    main()
