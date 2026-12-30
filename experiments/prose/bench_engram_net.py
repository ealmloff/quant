"""Hill-climb Engram architectures for lazy loading over the network (0-RTT Prefix-Paged & Shared-Table Engram)."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste
from binlm_v7_monarch import MonarchBlockV7
from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark, quant_w1_ste


class SharedEngramBank(nn.Module):
    """Single shared 2-bit/1-bit Engram bank supporting both scattered K-head and 0-RTT Prefix-Paged addressing."""

    PRIMES = (1000003, 1000033, 1000037, 1000039)

    def __init__(
        self,
        canon_map: torch.Tensor,
        mode: str = "prefix_paged",  # "scattered" | "prefix_paged"
        table_bits: int = 2,
        # For prefix_paged:
        n_pages_2: int = 8192,
        slots_per_page_2: int = 128,
        n_pages_3: int = 8192,
        slots_per_page_3: int = 64,
        dim_2: int = 128,
        dim_3: int = 128,
        # For scattered:
        k_heads: int = 2,
        num_slots: int = 65536,
        head_dim: int = 128,
    ):
        super().__init__()
        self.mode = mode
        self.table_bits = table_bits
        self.register_buffer("canon_map", canon_map.long(), persistent=False)

        if mode == "prefix_paged":
            self.n_pages_2 = n_pages_2
            self.slots_per_page_2 = slots_per_page_2
            self.n_pages_3 = n_pages_3
            self.slots_per_page_3 = slots_per_page_3
            self.dim_2 = dim_2
            self.dim_3 = dim_3
            self.e_dim = dim_2 + dim_3
            # Flat contiguous pages: [n_pages * slots_per_page, dim]
            self.tab2 = nn.Parameter(torch.empty(n_pages_2 * slots_per_page_2, dim_2).normal_(0.0, 0.02))
            self.tab3 = nn.Parameter(torch.empty(n_pages_3 * slots_per_page_3, dim_3).normal_(0.0, 0.02))
        else:
            self.k_heads = k_heads
            self.num_slots = num_slots
            self.head_dim = head_dim
            self.e_dim = 2 * k_heads * head_dim
            self.tab2 = nn.Parameter(torch.empty(k_heads, num_slots, head_dim).normal_(0.0, 0.02))
            self.tab3 = nn.Parameter(torch.empty(k_heads, num_slots, head_dim).normal_(0.0, 0.02))

    def _quant(self, tab: torch.Tensor, gathered: torch.Tensor) -> torch.Tensor:
        if self.table_bits == 2:
            sw = tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            return quant_w_2plane_ste(gathered) * sw
        q, sw = quant_w1_ste(gathered)
        return q * sw

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Single O(1) lookup per token (shared across all Engram injection layers!)."""
        c = self.canon_map[ids]  # [B, T]
        c_m1 = F.pad(c[:, :-1], (1, 0), value=0)
        c_m2 = F.pad(c[:, :-2], (2, 0), value=0)
        B, T = ids.shape

        if self.mode == "prefix_paged":
            # 2-gram page = c_{t-1} (100% known BEFORE c_t is sampled!)
            page2 = c_m1 & (self.n_pages_2 - 1)
            off2 = ((c * 1000003) ^ (c >> 3)) & (self.slots_per_page_2 - 1)
            idx2 = page2 * self.slots_per_page_2 + off2
            e2 = self._quant(self.tab2, self.tab2[idx2])

            # 3-gram page = hash(c_{t-2}, c_{t-1}) (ALSO 100% known BEFORE c_t is sampled!)
            page3 = ((c_m2 * 1000033) ^ (c_m1 * 1000037)) & (self.n_pages_3 - 1)
            off3 = ((c * 1000039) ^ (c >> 2)) & (self.slots_per_page_3 - 1)
            idx3 = page3 * self.slots_per_page_3 + off3
            e3 = self._quant(self.tab3, self.tab3[idx3])
            return torch.cat([e2, e3], dim=-1)
        else:
            mask = self.num_slots - 1
            e2s, e3s = [], []
            for k in range(self.k_heads):
                p = self.PRIMES[k]
                i2 = ((c_m1 * p) ^ (c * (p * 31 + 17))) & mask
                i3 = ((c_m2 * p) ^ (c_m1 * (p * 13 + 7)) ^ (c * (p * 53 + 29))) & mask
                e2s.append(self._quant(self.tab2, self.tab2[k, i2]))
                e3s.append(self._quant(self.tab3, self.tab3[k, i3]))
            return torch.cat(e2s + e3s, dim=-1)

    def packed_bytes(self) -> int:
        return ((self.tab2.numel() + self.tab3.numel()) * self.table_bits) // 8

    def net_stats(self) -> str:
        if self.mode == "prefix_paged":
            p2_kb = (self.slots_per_page_2 * self.dim_2 * self.table_bits) / 8 / 1024
            p3_kb = (self.slots_per_page_3 * self.dim_3 * self.table_bits) / 8 / 1024
            return f"0-RTT prefetch ({p2_kb:.1f}KB+{p3_kb:.1f}KB pages)"
        b_tok = (self.e_dim * self.table_bits) // 8
        return f"{2*self.k_heads} scattered reads ({b_tok}B/tok)"


class EngramGate(nn.Module):
    """Per-layer lightweight binary-forward gate that injects shared Engram vector e into hidden state h."""

    def __init__(self, e_dim: int, d: int):
        super().__init__()
        self.wk = W2A4Linear(e_dim, d)
        self.wv = W2A4Linear(e_dim, d)
        self.n_q = RMSNorm(d)
        self.n_k = RMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 0.25

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        e = e.to(h.dtype)
        alpha = torch.sigmoid((self.n_q(h) * self.n_k(self.wk(e))).sum(dim=-1, keepdim=True) / math.sqrt(h.shape[-1]))
        v = alpha * self.wv(e)
        out = F.silu(self.conv(F.pad(v.transpose(1, 2), (3, 0)))).transpose(1, 2)
        return h + out


class BinLMV8Net(nn.Module):
    def __init__(self, vocab, d, layers, heads, mlp_dim, max_t, groups, bank: SharedEngramBank | None, inject_layers):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, groups=groups)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlockV7(d, heads, mlp_dim, max_t, groups=groups) for _ in range(layers)])
        self.bank = bank
        self.gates = nn.ModuleDict({str(li): EngramGate(bank.e_dim, d) for li in inject_layers}) if bank else nn.ModuleDict()
        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def core_packed_bytes(self) -> int:
        n = self.emb.numel() + self.head.weight.numel()
        for b in self.blocks:
            for m in (b.qkv, b.o, b.up12, b.down):
                n += m.w1.numel() + m.w2.numel()
        for g in self.gates.values():
            n += g.wk.weight.numel() + g.wv.weight.numel()
        return n // 4

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        x = F.embedding(ids, quant_w_2plane_ste(self.emb) * s_e)
        e = self.bank.lookup(ids) if self.bank is not None else None
        for li, blk in enumerate(self.blocks):
            if str(li) in self.gates:
                x = self.gates[str(li)](x, e)
            x = blk(x)
        return self.head(self.norm_f(x)).float() + self.head_b.float()


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    STEPS, BATCH, SEQ = 600, 32, 160
    variants = [
        ("Shared-Scattered K=1 (W2, 2 reads)", (1, 4), dict(mode="scattered", table_bits=2, k_heads=1, num_slots=131072, head_dim=128)),
        ("Prefix-Paged 0-RTT (W2, 2L: 1,4)", (1, 4), dict(mode="prefix_paged", table_bits=2, n_pages_2=8192, slots_per_page_2=64, n_pages_3=8192, slots_per_page_3=32, dim_2=128, dim_3=128)),
        ("Prefix-Paged 0-RTT (W1, 2L: 1,4)", (1, 4), dict(mode="prefix_paged", table_bits=1, n_pages_2=8192, slots_per_page_2=128, n_pages_3=8192, slots_per_page_3=64, dim_2=128, dim_3=128)),
        ("Prefix-Paged 0-RTT (W2, 3L: 1,3,5)", (1, 3, 5), dict(mode="prefix_paged", table_bits=2, n_pages_2=8192, slots_per_page_2=64, n_pages_3=8192, slots_per_page_3=32, dim_2=128, dim_3=128)),
    ]

    results = []
    for name, inject_layers, bkw in variants:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        bank = SharedEngramBank(canon_map, **bkw)
        model = BinLMV8Net(8192, 640, 8, 10, 1920, 256, 4, bank, inject_layers).to(device)

        eg_p, core_p = [], []
        for pn, p in model.named_parameters():
            (eg_p if "bank." in pn else core_p).append(p)
        opt = torch.optim.AdamW([
            {"params": core_p, "lr": 1.8e-3, "weight_decay": 0.01},
            {"params": eg_p, "lr": 9.0e-3, "weight_decay": 0.0},
        ], betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda")

        t0 = time.time()
        for step in range(1, STEPS + 1):
            model.train()
            sc = min(step / 50.0, 1.0) if step <= 50 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / max(STEPS - 50, 1))))
            opt.param_groups[0]["lr"] = 1.8e-3 * sc
            opt.param_groups[1]["lr"] = 9.0e-3 * sc

            xs, ys = [], []
            for arr, n in ((stories, BATCH // 2), (wiki, BATCH // 2)):
                for s in rng.integers(0, len(arr) - SEQ - 1, size=n):
                    c = arr[s : s + SEQ + 1]; xs.append(c[:-1]); ys.append(c[1:])
            x = torch.tensor(np.asarray(xs), dtype=torch.long, device=device)
            y = torch.tensor(np.asarray(ys), dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x).reshape(-1, 8192).float(), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        dt = time.time() - t0
        test = evaluate_benchmark(model, tok, bench_dir / "test.json", device)
        rec = dict(
            name=name,
            core_mb=round(model.core_packed_bytes() / 1e6, 2),
            bank_mb=round(bank.packed_bytes() / 1e6, 2),
            net=bank.net_stats(),
            tok_s=round((STEPS * BATCH * SEQ) / dt / 1e3, 1),
            test=test,
        )
        results.append(rec)
        print(f"{name:36s} | core={rec['core_mb']:.2f}MB bank={rec['bank_mb']:.2f}MB | {rec['net']:32s} | {rec['tok_s']:.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    Path("/tmp/engram_net_ab.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
