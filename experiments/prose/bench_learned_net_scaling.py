"""Pure learned-weight network-lazy scaling sweep on T4:
1. 0-RTT Unified 1-Page Engram (already measured: 1.05, 4.19, 8.39, 16.78, 33.55 MB)
2. 0-RTT Learned Binary-Routed Memory (EMA(h_{t-1}) -> learned soft/hard top-1 page router, zero heuristics!)
3. 0-RTT Network-Lazy Binary MoE-FFN (h_{t-1} -> top-1 of E 2-bit FFN experts, 0-RTT prefetchable!)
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

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste, quant_a_4plane_rms
from binlm_v7_monarch import MonarchBlockV7
from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark
from bench_retrieval_strategies import EngramGate, LocalEngramBank


# ---------------------------------------------------------------------------
# 1. Learned 0-RTT Page-Routed Memory (ZERO heuristics: EMA(h_{t-1}) -> top-1 page!)
# ---------------------------------------------------------------------------
class LearnedRoutedPageBank(nn.Module):
    """Routes EMA(h_{t-1}) via a learned router (STE top-1) to 1 of N 4KB 2-bit memory pages.
    Strictly causal (uses ONLY h_{t-1}, 100% 0-RTT prefetchable before x_t is sampled!).
    """
    P = (1000003, 1000033, 1000037, 1000039)

    def __init__(self, d: int, canon_map: torch.Tensor, n_pages: int = 1024, slots: int = 256, hdim: int = 64, ema_decay: float = 0.85):
        super().__init__()
        self.d, self.n_pages, self.slots, self.hdim = d, n_pages, slots, hdim
        self.ema_decay = ema_decay
        self.e_dim = 4 * hdim
        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        # Product-key / factorized learned router (tiny, fast, scales to 4096+ pages cleanly!)
        self.router = nn.Linear(d, n_pages, bias=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots, hdim).normal_(0.0, 0.02))

    def _ema_prev(self, h: torch.Tensor) -> torch.Tensor:
        # Causal EMA of strictly previous hidden states h_{0..t-1}
        B, T, D = h.shape
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0))
        # Vectorized causal conv with exponential kernel (length 16)
        k = torch.tensor([(1.0 - self.ema_decay) * (self.ema_decay ** i) for i in range(15, -1, -1)],
                         device=h.device, dtype=h.dtype).view(1, 1, 16)
        ht = F.pad(h_prev.transpose(1, 2), (15, 0))  # [B, D, T+15]
        s = F.conv1d(ht.reshape(B * D, 1, T + 15), k).reshape(B, D, T).transpose(1, 2)
        return s

    def lookup(self, ids: torch.Tensor, h_prev_layer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self._ema_prev(h_prev_layer)                # [B, T, D]
        r_logits = self.router(s.float())               # [B, T, n_pages]
        r_probs = F.softmax(r_logits, dim=-1)
        page_id = r_probs.argmax(dim=-1)                # [B, T] hard top-1 page!
        # STE gate so router gets clean gradients while fetching ONLY 1 page!
        p_sel = r_probs.gather(-1, page_id.unsqueeze(-1))
        ste_w = (1.0 - p_sel.detach()) + p_sel          # forward = 1.0, backward = d(p_sel)

        # Load-balance aux loss (standard Switch Transformer auxiliary loss)
        f_i = F.one_hot(page_id, self.n_pages).float().mean(dim=(0, 1))
        P_i = r_probs.mean(dim=(0, 1))
        aux_loss = 0.01 * self.n_pages * (f_i * P_i).sum()

        c = self.canon_map[ids]
        base = page_id * self.slots
        m = self.slots - 1
        sw = self.tab.detach().abs().mean().clamp(min=1e-4) / 1.5
        outs = []
        for k in range(4):
            off = ((c * self.P[k]) ^ (c >> (k + 1))) & m
            outs.append(quant_w_2plane_ste(self.tab[base + off]) * sw)
        e = torch.cat(outs, dim=-1) * ste_w.to(h_prev_layer.dtype)
        return e, aux_loss

    def packed_bytes(self) -> int:
        return (self.tab.numel() * 2) // 8


# ---------------------------------------------------------------------------
# 2. 0-RTT Network-Lazy Binary MoE-FFN (h_{t-1} routes top-1 of E 2-bit experts!)
# ---------------------------------------------------------------------------
class ZeroRTTBinaryMoEFFN(nn.Module):
    """Top-1 Sparse 2-bit Binary SwiGLU MoE routed strictly from h_{t-1} (0-RTT prefetchable!).
    Every expert is W2A4 (2-bit weights, 4-bit RMS activations) -> compact ~64-128KB per expert!
    """

    def __init__(self, d: int, expert_dim: int, n_experts: int):
        super().__init__()
        self.d, self.expert_dim, self.n_experts = d, expert_dim, n_experts
        self.router = nn.Linear(d, n_experts, bias=False)
        # Packed expert weights: [E, 2*expert_dim, d] and [E, d, expert_dim]
        self.w_up = nn.Parameter(torch.empty(n_experts, 2 * expert_dim, d).uniform_(-0.04, 0.04))
        self.w_dn = nn.Parameter(torch.empty(n_experts, d, expert_dim).uniform_(-0.04, 0.04))
        self.gate = nn.Parameter(torch.tensor(0.2))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h.shape
        # Route strictly from h_{t-1} so expert weights can be prefetched 1 full step ahead (0-RTT!)
        h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0))
        r_logits = self.router(h_prev.float())           # [B, T, E]
        r_probs = F.softmax(r_logits, dim=-1)
        eid = r_probs.argmax(dim=-1)                     # [B, T]
        p_sel = r_probs.gather(-1, eid.unsqueeze(-1))
        ste_w = ((1.0 - p_sel.detach()) + p_sel).to(h.dtype)

        # Switch load-balancing loss
        f_i = F.one_hot(eid, self.n_experts).float().mean(dim=(0, 1))
        P_i = r_probs.mean(dim=(0, 1))
        aux_loss = 0.02 * self.n_experts * (f_i * P_i).sum()

        # Dispatch tokens to their single selected W2A4 expert
        h_flat = h.reshape(-1, D)
        eid_flat = eid.reshape(-1)
        out_flat = torch.zeros_like(h_flat)

        sw_up = self.w_up.detach().abs().mean().clamp(min=1e-4) / 1.5
        sw_dn = self.w_dn.detach().abs().mean().clamp(min=1e-4) / 1.5

        for e in range(self.n_experts):
            mask = (eid_flat == e)
            if not mask.any():
                continue
            xq, xs = quant_a_4plane_rms(h_flat[mask])
            xe = (xq * xs).to(h.dtype)
            wu = quant_w_2plane_ste(self.w_up[e]) * sw_up
            wd = quant_w_2plane_ste(self.w_dn[e]) * sw_dn
            u12 = F.linear(xe, wu.to(xe.dtype))
            u1, u2 = u12.chunk(2, dim=-1)
            mq, ms = quant_a_4plane_rms(F.silu(u1) * u2)
            mid = (mq * ms).to(h.dtype)
            out_flat[mask] = F.linear(mid, wd.to(mid.dtype)).to(out_flat.dtype)

        out = out_flat.reshape(B, T, D) * ste_w
        return h + self.gate * out, aux_loss

    def packed_bytes(self) -> int:
        return ((self.w_up.numel() + self.w_dn.numel()) * 2) // 8

    def expert_kb(self) -> float:
        return ((2 * self.expert_dim * self.d + self.d * self.expert_dim) * 2) / 8 / 1024


class PureLearnedNetLM(nn.Module):
    def __init__(self, vocab, d, layers, heads, mlp_dim, max_t, groups, canon_map,
                 routed_bank: LearnedRoutedPageBank | None = None,
                 local_bank: LocalEngramBank | None = None,
                 moe_cfg: dict | None = None):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, groups=groups)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlockV7(d, heads, mlp_dim, max_t, groups=groups) for _ in range(layers)])
        self.local_bank = local_bank
        self.routed_bank = routed_bank
        self.local_gates = nn.ModuleDict({str(l): EngramGate(local_bank.e_dim, d) for l in (1, 3)}) if local_bank else nn.ModuleDict()
        self.routed_gates = nn.ModuleDict({str(l): EngramGate(routed_bank.e_dim, d) for l in (2, 4)}) if routed_bank else nn.ModuleDict()
        self.moes = nn.ModuleDict({str(l): ZeroRTTBinaryMoEFFN(d, **moe_cfg) for l in (1, 3, 5)}) if moe_cfg else nn.ModuleDict()
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))
        self.last_aux = torch.tensor(0.0)

    def ext_packed_bytes(self) -> int:
        b = 0
        if self.local_bank: b += self.local_bank.packed_bytes()
        if self.routed_bank: b += self.routed_bank.packed_bytes()
        for m in self.moes.values(): b += m.packed_bytes()
        return b

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        x = F.embedding(ids, quant_w_2plane_ste(self.emb) * s_e)
        aux = x.new_tensor(0.0)
        e_loc = self.local_bank.lookup(ids) if self.local_bank is not None else None
        e_rt = None
        for li, blk in enumerate(self.blocks):
            if str(li) in self.local_gates:
                x = self.local_gates[str(li)](x, e_loc)
            if li == 2 and self.routed_bank is not None:
                e_rt, a = self.routed_bank.lookup(ids, x)
                aux = aux + a
            if str(li) in self.routed_gates:
                x = self.routed_gates[str(li)](x, e_rt)
            x = blk(x)
            if str(li) in self.moes:
                x, a = self.moes[str(li)](x)
                aux = aux + a
        self.last_aux = aux
        return self.head(self.norm_f(x)).float() + self.head_b.float()


def run_one(name, model, stories, wiki, tok, bench_dir, device, steps=400):
    bank_p, core_p = [], []
    for pn, p in model.named_parameters():
        (bank_p if ("bank.tab" in pn) else core_p).append(p)
    pgs = [{"params": core_p, "lr": 2.0e-3, "weight_decay": 0.01}]
    if bank_p:
        pgs.append({"params": bank_p, "lr": 9.0e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(42)
    BATCH, SEQ = 32, 160

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        sc = min(step / 40.0, 1.0) if step <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 40) / max(steps - 40, 1))))
        opt.param_groups[0]["lr"] = 2.0e-3 * sc
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = 9.0e-3 * sc

        xs, ys = [], []
        for arr, n in ((stories, BATCH // 2), (wiki, BATCH // 2)):
            for s in rng.integers(0, len(arr) - SEQ - 1, size=n):
                c = arr[s : s + SEQ + 1]; xs.append(c[:-1]); ys.append(c[1:])
        x = torch.tensor(np.asarray(xs), dtype=torch.long, device=device)
        y = torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 8192).float(), y.reshape(-1)) + model.last_aux
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    dt = time.time() - t0
    test = evaluate_benchmark(model, tok, bench_dir / "test.json", device)
    ext_mb = model.ext_packed_bytes() / 1e6
    rec = dict(name=name, ext_mb=round(ext_mb, 2), tok_s=round((steps * BATCH * SEQ) / dt / 1e3, 1), test=test)
    print(f"{name:40s} | ext={ext_mb:6.2f}MB | {rec['tok_s']:4.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
    return rec


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    results = {"routed_mem": [], "moe_ffn": [], "engram_plus_moe": []}

    print("=== A. 0-RTT Learned Binary-Routed Memory Scaling (zero heuristics!) ===", flush=True)
    for n_pages in (256, 1024, 4096):
        torch.manual_seed(42)
        rb = LearnedRoutedPageBank(512, canon_map, n_pages=n_pages, slots=256, hdim=64)
        m = PureLearnedNetLM(8192, 512, 6, 8, 1536, 256, 4, canon_map, routed_bank=rb).to(device)
        results["routed_mem"].append(run_one(f"Learned-Routed Mem ({n_pages}p × 4KB)", m, stories, wiki, tok, bench_dir, device))
        del m; torch.cuda.empty_cache()

    print("\n=== B. 0-RTT Network-Lazy Binary MoE-FFN Scaling (3 layers × E experts, 192KB/exp) ===", flush=True)
    for n_exp in (4, 16, 64):
        torch.manual_seed(42)
        m = PureLearnedNetLM(8192, 512, 6, 8, 1536, 256, 4, canon_map, moe_cfg=dict(expert_dim=512, n_experts=n_exp)).to(device)
        results["moe_ffn"].append(run_one(f"0-RTT Binary MoE-FFN (E={n_exp}, 192KB)", m, stories, wiki, tok, bench_dir, device))
        del m; torch.cuda.empty_cache()

    print("\n=== C. Hybrid Pure-Learned: 0-RTT Engram (8.4MB) + 0-RTT Binary MoE (E=16, 9.4MB) ===", flush=True)
    torch.manual_seed(42)
    lb = LocalEngramBank(canon_map, n_pages=2048, slots=256, hdim=64, bits=2)
    m = PureLearnedNetLM(8192, 512, 6, 8, 1536, 256, 4, canon_map, local_bank=lb, moe_cfg=dict(expert_dim=512, n_experts=16)).to(device)
    results["engram_plus_moe"].append(run_one("0-RTT Engram (8.4MB) + MoE-16 (9.4MB)", m, stories, wiki, tok, bench_dir, device))
    del m; torch.cuda.empty_cache()

    Path("/tmp/learned_net_scaling.json").write_text(json.dumps(results, indent=2))
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()
