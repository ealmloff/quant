"""Fast small-scale (~2.8 MB, L=4 D=512) test of static 2D index-formula magnitude packing for W1A4.

Compares against our exact matched-seed baselines at ~2.8-3.5 MB:
  - W2A4 (3.54 MB, 2.00 b/wt):          1.3483 test bpb
  - W1A4 plain (2.81 MB, 1.00 b/wt):    1.3757 test bpb
  - Q4_K (4.28 MB, 4.50 b/wt):          1.3993 test bpb
  - W1A4 + 1D MAG32 (2.81 MB, col-tied):1.4870 test bpb

New variants (all strictly 1.00 bit/wt, static index formula at export, 0 extra bytes):
  1. w1a4_2d_mag32:  static 2D formula MAG32[(r*7 + c) % 32] (no column-tying)
  2. w1a4_2d_packed: same static 2D formula + training-time channel-permutation packing
  3. w1a4_2d_12pack: gentler static 2D formula [1,1,1,2][(r*7 + c) % 4] + channel packing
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
from binlm_v6 import RMSNorm

MAGNITUDES_32 = [
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 4, 4, 4, 4, 4, 8,
]
GENTLE_4 = [1, 1, 1, 2]


def make_2d_mag(out_f: int, in_f: int, table: list[int]) -> torch.Tensor:
    mod = len(table)
    r = torch.arange(out_f, dtype=torch.long).unsqueeze(1)
    c = torch.arange(in_f, dtype=torch.long).unsqueeze(0)
    idx = (r * 7 + c) % mod
    t = torch.tensor(table, dtype=torch.float32)
    return t[idx]


def quant_w_1bit_2d_ste(w: torch.Tensor, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Normalize by RMS of mag so overall weight variance matches plain 1-bit cleanly
    w_div = w / mag
    s = w_div.detach().abs().mean().clamp(min=1e-4)
    wn = w_div / s
    q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
    wc = wn.clamp(-1.5, 1.5)
    return (q + (wc - wc.detach())) * mag, s


class Static2DLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, table: list[int]):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f).uniform_(-0.08, 0.08))
        self.register_buffer("mag", make_2d_mag(out_f, in_f, table), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq, step_x = quant_a_4plane_rms(x)
        wq, s_w = quant_w_1bit_2d_ste(self.weight, self.mag)
        acc = F.linear(xq * 0.0625, wq.to(x.dtype))
        return acc * (16.0 * step_x * s_w.to(x.dtype))


class PackBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int, table: list[int]):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = Static2DLinear(d, 3 * d, table)
        self.o = Static2DLinear(d, d, table)
        self.n2 = RMSNorm(d)
        self.up12 = Static2DLinear(d, 2 * mlp_dim, table)
        self.down = Static2DLinear(mlp_dim, d, table)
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

    @torch.no_grad()
    def pack_mlp_channels(self, swaps_per_pass: int = 2048):
        """Function-preserving permutation of MLP hidden channels m in [0..M-1]
        to maximize alignment of |up12[m]| and |down[:, m]| with static 2D mag(r, c).
        """
        M = self.down.weight.shape[1]
        u1 = self.up12.weight[:M]
        u2 = self.up12.weight[M:]
        dn = self.down.weight
        m_u1 = self.up12.mag[:M]
        m_u2 = self.up12.mag[M:]
        m_dn = self.down.mag

        # Vectorized random-pair greedy swaps: pick disjoint pairs (a, b) and swap iff alignment improves
        a = torch.randint(0, M, (swaps_per_pass,), device=dn.device)
        b = torch.randint(0, M, (swaps_per_pass,), device=dn.device)
        # Keep alignment score = sum(|w| * log2(mag))
        lm_u1 = torch.log2(m_u1)
        lm_u2 = torch.log2(m_u2)
        lm_dn = torch.log2(m_dn)
        perm = torch.arange(M, device=dn.device)
        # Evaluate in small batches to avoid index collisions
        n_improved = 0
        for i in range(0, swaps_per_pass, 64):
            ia = a[i : i + 64]
            ib = b[i : i + 64]
            pa, pb = perm[ia], perm[ib]
            # Current score vs swapped score for each pair
            cur = (
                (u1[pa].abs() * lm_u1[ia]).sum(-1) + (u1[pb].abs() * lm_u1[ib]).sum(-1)
                + (u2[pa].abs() * lm_u2[ia]).sum(-1) + (u2[pb].abs() * lm_u2[ib]).sum(-1)
                + (dn[:, pa].abs() * lm_dn[:, ia]).sum(0) + (dn[:, pb].abs() * lm_dn[:, ib]).sum(0)
            )
            swp = (
                (u1[pb].abs() * lm_u1[ia]).sum(-1) + (u1[pa].abs() * lm_u1[ib]).sum(-1)
                + (u2[pb].abs() * lm_u2[ia]).sum(-1) + (u2[pa].abs() * lm_u2[ib]).sum(-1)
                + (dn[:, pb].abs() * lm_dn[:, ia]).sum(0) + (dn[:, pa].abs() * lm_dn[:, ib]).sum(0)
            )
            gain = swp > cur
            if gain.any():
                # Apply sequentially for those that improved to keep valid permutation
                for k in torch.nonzero(gain, as_tuple=False).flatten().tolist():
                    ii, jj = int(ia[k].item()), int(ib[k].item())
                    if ii != jj:
                        tmp = perm[ii].item()
                        perm[ii] = perm[jj]
                        perm[jj] = tmp
                        n_improved += 1
        if n_improved > 0:
            self.up12.weight[:M].copy_(u1[perm])
            self.up12.weight[M:].copy_(u2[perm])
            self.down.weight.copy_(dn[:, perm])
        return n_improved


class PackLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int, table: list[int]):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([PackBlock(d, heads, mlp_dim, max_t, table) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = Static2DLinear(d, vocab, table)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4)
        wn = self.emb / s_e
        q = torch.where(wn >= 0, torch.ones_like(wn), -torch.ones_like(wn))
        wc = wn.clamp(-1.5, 1.5)
        e_q = (q + (wc - wc.detach())) * s_e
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


def run_variant(name: str, table: list[int], do_pack: bool, tok, stories, wiki, teacher, device):
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    model = PackLM(8192, 512, 4, 8, 1536, 256, table).to(device)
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
    total_swaps = 0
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

        if do_pack and step in (100, 200, 300):
            for blk in model.blocks:
                total_swaps += blk.pack_mlp_channels(2048)

    elapsed = time.time() - t0
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    print(f"[PACK] {name:16s} | 2.81 MB (1.00 b/wt) | swaps={total_swaps:4d} | "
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

    run_variant("2d_mag32",       MAGNITUDES_32, False, tok, stories, wiki, teacher, device)
    run_variant("2d_mag32_pack",  MAGNITUDES_32, True,  tok, stories, wiki, teacher, device)
    run_variant("2d_1112_pack",   GENTLE_4,      True,  tok, stories, wiki, teacher, device)


if __name__ == "__main__":
    main()
