"""Size-matched Float + Q4_K (4.5 bits/wt) baseline for the matched-seed L=6 600-step A/B."""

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
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class FloatBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, DH = self.heads, self.dh
        qkv = self.qkv(self.n1(x)).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
        sc = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH)) + self.pos_bias[:, self.dist_idx[:T, :T]].to(q.dtype).unsqueeze(0)
        sc = sc.masked_fill(self.causal_mask[:, :, :T, :T], -1e4)
        p = F.softmax(sc.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(p, v).permute(0, 2, 1, 3).contiguous().view(B, T, D)
        x = x + self.o(ctx)
        u1, u2 = self.up12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(u1) * u2)
        return x


class FloatLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int, mlp_dim: int, max_t: int):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t)
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([FloatBlock(d, heads, mlp_dim, max_t) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=True)

    def weight_count(self) -> int:
        n = self.emb.weight.numel() + self.head.weight.numel()
        for b in self.blocks:
            n += b.qkv.weight.numel() + b.o.weight.numel() + b.up12.weight.numel() + b.down.weight.numel()
        return n

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm_f(x))


def quantize_q4k_tensor(w: torch.Tensor) -> torch.Tensor:
    """GGML Q4_K block quantization: 256-weight super-blocks (8x32 sub-blocks), 6-bit scale/min, 4-bit weights (144 B / 256 wts = 4.5 bits/wt)."""
    orig_shape = w.shape
    flat = w.float().reshape(-1)
    pad = (256 - (flat.numel() % 256)) % 256
    if pad:
        flat = F.pad(flat, (0, pad))
    # Super-blocks: [S, 8, 32]
    sb = flat.view(-1, 8, 32)
    bmin = sb.amin(dim=-1)  # [S, 8]
    bmax = sb.amax(dim=-1)  # [S, 8]
    scales = (bmax - bmin).clamp(min=1e-8) / 15.0  # [S, 8]
    mins = (-bmin).clamp(min=0.0)  # Q4_K stores non-negative min offset; handle general bmin cleanly via shift
    # For general signed min: store d_min = max(|bmin|) per super-block, 6-bit quantized
    d_scale = scales.amax(dim=-1, keepdim=True).clamp(min=1e-8) / 63.0
    q_scales = torch.round(scales / d_scale).clamp(0, 63) * d_scale  # [S, 8]
    min_abs = bmin.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 31.0
    q_bmin = torch.round(bmin / min_abs).clamp(-31, 31) * min_abs  # [S, 8]
    q_w = torch.round((sb - q_bmin.unsqueeze(-1)) / q_scales.clamp(min=1e-8).unsqueeze(-1)).clamp(0, 15)
    deq = q_w * q_scales.unsqueeze(-1) + q_bmin.unsqueeze(-1)
    deq = deq.reshape(-1)[: w.numel()].view(orig_shape).to(w.dtype)
    return deq


def apply_q4k_(model: FloatLM):
    with torch.no_grad():
        model.emb.weight.copy_(quantize_q4k_tensor(model.emb.weight))
        model.head.weight.copy_(quantize_q4k_tensor(model.head.weight))
        for b in model.blocks:
            for lin in (b.qkv, b.o, b.up12, b.down):
                lin.weight.copy_(quantize_q4k_tensor(lin.weight))


@torch.no_grad()
def eval_split(model: FloatLM, tok: Tokenizer, manifest: Path, device: torch.device):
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

    # Size-matched to 7.21 MB at Q4_K (4.5 bits/weight): L=6, D=320, H=5 (dh=64), M=960
    model = FloatLM(tok.get_vocab_size(), 320, 6, 5, 960, 256).to(device)
    n_w = model.weight_count()
    q4k_mb = n_w * 4.5 / 8 / 1e6
    print(f"FloatLM L=6 D=320 H=5 M=960 | weights={n_w/1e6:.2f}M | Q4_K size={q4k_mb:.2f} MB (FP16={n_w*2/1e6:.2f} MB)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.98), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    B, T, steps = 32, 160, 600
    offs = np.arange(T + 1, dtype=np.int64)[None, :]
    t0 = time.time()

    for step in range(1, steps + 1):
        lr = 2e-3 * step / 60 if step <= 60 else 1e-4 + 0.5 * (2e-3 - 1e-4) * (1.0 + math.cos(math.pi * (step - 60) / (steps - 60)))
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
            print(f"  step {step:4d}/{steps} | {time.time()-t0:5.1f}s | FP16 dev S={dev['stories']:.4f} W={dev['wiki']:.4f} mean={dev['mean']:.4f}", flush=True)

    dev_fp16 = eval_split(model, tok, bench / "dev.json", device)
    test_fp16 = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> FP16 ({n_w*2/1e6:.2f} MB) | dev={dev_fp16['mean']:.4f} | test={test_fp16['mean']:.4f} (S={test_fp16['stories']:.4f}, W={test_fp16['wiki']:.4f})", flush=True)

    apply_q4k_(model)
    dev_q4k = eval_split(model, tok, bench / "dev.json", device)
    test_q4k = eval_split(model, tok, bench / "test.json", device)
    print(f"  >>> Q4_K ({q4k_mb:.2f} MB) | dev={dev_q4k['mean']:.4f} | test={test_q4k['mean']:.4f} (S={test_q4k['stories']:.4f}, W={test_q4k['wiki']:.4f})", flush=True)


if __name__ == "__main__":
    main()
