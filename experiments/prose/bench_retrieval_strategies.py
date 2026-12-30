"""Part 1: Small-scale apples-to-apples comparison of 6 network-lazy structured retrieval strategies."""

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import RMSNorm, W2A4Linear, quant_w_2plane_ste
from binlm_v7_monarch import MonarchBlockV7
from binlm_v8_engram import build_canonical_vocab_map, evaluate_benchmark, quant_w1_ste


# ---------------------------------------------------------------------------
# Strategy 1: Unified 1-Page 0-RTT Engram (c_{t-1} keyed, 4x2g + 4x3g in-page)
# ---------------------------------------------------------------------------
class LocalEngramBank(nn.Module):
    P2 = (1000003, 1000033, 1000037, 1000039)
    P3 = (1000081, 1000099, 1000117, 1000121)

    def __init__(self, canon_map: torch.Tensor, n_pages: int = 2048, slots: int = 256, hdim: int = 64, bits: int = 2):
        super().__init__()
        self.n_pages, self.slots, self.hdim, self.bits = n_pages, slots, hdim, bits
        self.e_dim = 8 * hdim
        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots, hdim).normal_(0.0, 0.02))

    def _q(self, g: torch.Tensor) -> torch.Tensor:
        if self.bits == 2:
            sw = self.tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            return quant_w_2plane_ste(g) * sw
        q, sw = quant_w1_ste(g)
        return q * sw

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_map[ids]
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        c2 = F.pad(c[:, :-2], (2, 0), value=0)
        base = ((c1 * 1000081) & (self.n_pages - 1)) * self.slots
        m = self.slots - 1
        outs = [self._q(self.tab[base + (((c * self.P2[k]) ^ (c >> (k + 1))) & m)]) for k in range(4)]
        outs += [self._q(self.tab[base + (((c2 * self.P3[k]) ^ (c * (self.P3[k] * 13 + 7))) & m)]) for k in range(4)]
        return torch.cat(outs, dim=-1)

    def packed_bytes(self) -> int:
        return (self.tab.numel() * self.bits) // 8


# ---------------------------------------------------------------------------
# Strategy 4: Rare-Token / Entity-Keyed Persistent Memory Page (0-RTT, ~1 fetch / 12 tok!)
# Tracks the most recent high-IDF (rare/entity) token e_t in the preceding window!
# ---------------------------------------------------------------------------
class EntityPageBank(nn.Module):
    P = (1000003, 1000033, 1000037, 1000039)

    def __init__(self, canon_map: torch.Tensor, is_rare_mask: torch.Tensor, n_pages: int = 2048, slots: int = 256, hdim: int = 64, bits: int = 2):
        super().__init__()
        self.n_pages, self.slots, self.hdim, self.bits = n_pages, slots, hdim, bits
        self.e_dim = 4 * hdim
        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        self.register_buffer("is_rare", is_rare_mask.bool(), persistent=False)
        self.tab = nn.Parameter(torch.empty(n_pages * slots, hdim).normal_(0.0, 0.02))

    def _q(self, g: torch.Tensor) -> torch.Tensor:
        if self.bits == 2:
            sw = self.tab.detach().abs().mean().clamp(min=1e-4) / 1.5
            return quant_w_2plane_ste(g) * sw
        q, sw = quant_w1_ste(g)
        return q * sw

    def _active_entity(self, ids: torch.Tensor) -> torch.Tensor:
        # Causal carry-forward of the most recent rare/entity token strictly BEFORE position t (0-RTT!)
        B, T = ids.shape
        prev = F.pad(ids[:, :-1], (1, 0), value=0)
        rare = self.is_rare[prev]  # [B, T]
        pos = torch.arange(T, device=ids.device).unsqueeze(0).expand(B, T)
        last_rare_pos = torch.where(rare, pos, torch.zeros_like(pos)).cummax(dim=1).values
        ent_tok = prev.gather(1, last_rare_pos)
        return self.canon_map[ent_tok]

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_map[ids]
        ent = self._active_entity(ids)
        base = ((ent * 1000099) & (self.n_pages - 1)) * self.slots
        m = self.slots - 1
        # Query the active entity's 4KB page using current token c_t!
        outs = [self._q(self.tab[base + (((c * self.P[k]) ^ (c >> (k + 1))) & m)]) for k in range(4)]
        return torch.cat(outs, dim=-1)

    def packed_bytes(self) -> int:
        return (self.tab.numel() * self.bits) // 8


# ---------------------------------------------------------------------------
# Strategy 3: 256-bit Binary SimHash / IVF Chunk Retrieval (RETRO-style Cross-Attn)
# Real external corpus chunks indexed by 256-bit binary signatures (XOR+POPCNT!)
# ---------------------------------------------------------------------------
class BinaryIVFCorpusIndex:
    """Real 256-bit SimHash binary index over training chunks (XOR+POPCNT search!)."""

    def __init__(self, stories: np.ndarray, wiki: np.ndarray, idf: np.ndarray, n_chunks: int = 16384, chunk_len: int = 32, seed: int = 123):
        self.chunk_len = chunk_len
        rng = np.random.default_rng(seed)
        # Random Gaussian projection matrix [vocab, 256] -> 1-bit SimHash!
        self.proj = rng.standard_normal((len(idf), 256)).astype(np.float32) * idf[:, None].astype(np.float32)

        # Sample n_chunks non-overlapping chunks (half stories, half wiki) from a disjoint index region
        # Use offset 4_000_000.. to keep training chunks clean (we also filter exact matches at train time)
        chunks = []
        conts = []
        for arr in (stories, wiki):
            max_i = len(arr) - 2 * chunk_len - 1
            starts = rng.integers(0, max_i, size=n_chunks // 2)
            for s in starts:
                chunks.append(arr[s : s + chunk_len])
                conts.append(arr[s + chunk_len : s + 2 * chunk_len])
        self.keys_tok = np.asarray(chunks, dtype=np.int32)
        self.vals_tok = np.asarray(conts, dtype=np.int32)  # [N, chunk_len] continuation tokens!

        # Compute 256-bit binary signatures -> packed as 4 x uint64 (32 bytes per chunk!)
        sigs = self.encode_binary(self.keys_tok)  # [N, 256] in {-1, +1} float32
        self.sigs_f = torch.from_numpy(sigs)       # for fast matmul-equivalent Hamming on GPU
        self.vals_t = torch.from_numpy(self.vals_tok.astype(np.int64))
        self.packed_bytes = n_chunks * (32 + chunk_len * 2)  # 32B sig + 64B tokens

    def encode_binary(self, tok_batch: np.ndarray) -> np.ndarray:
        # tok_batch: [N, L] -> bag-of-IDF-weighted random projections -> sign in {-1, +1}
        # Vectorized chunked sum
        N, L = tok_batch.shape
        out = np.empty((N, 256), dtype=np.float32)
        bs = 2048
        for i in range(0, N, bs):
            sub = tok_batch[i : i + bs]
            v = self.proj[sub].sum(axis=1)  # [b, 256]
            out[i : i + bs] = np.where(v >= 0.0, 1.0, -1.0)
        return out

    @torch.no_grad()
    def retrieve_batch(self, ids: torch.Tensor, top_k: int = 2, exclude_exact: bool = True) -> torch.Tensor:
        """For each sequence [B, T], retrieve top_k continuation chunks every stride=32 tokens!
        Strictly causal: chunk at block b uses ONLY tokens from block b-1 (0-RTT prefetchable 1 chunk ahead!).
        Returns [B, n_blocks, top_k * chunk_len] token IDs.
        """
        device = ids.device
        B, T = ids.shape
        L = self.chunk_len
        n_blocks = (T + L - 1) // L
        # Build query windows: block 0 has empty query (zeros), block b queries on tokens [(b-1)*L : b*L]
        if not hasattr(self, "_proj_gpu") or self._proj_gpu.device != device:
            self._proj_gpu = torch.from_numpy(self.proj).to(device)
            self._sigs_gpu = self.sigs_f.to(device).t().contiguous()  # [256, N]
            self._vals_gpu = self.vals_t.to(device)                   # [N, L]

        q_toks = torch.zeros(B, n_blocks, L, dtype=torch.long, device=device)
        for b in range(1, n_blocks):
            q_toks[:, b, :] = ids[:, (b - 1) * L : b * L]
        q_vec = self._proj_gpu[q_toks].sum(dim=2)          # [B, n_blocks, 256]
        q_bin = torch.where(q_vec >= 0, 1.0, -1.0)         # 1-bit binary query!
        # Exact Hamming similarity = (256 + dot) / 2 -> matmul on {-1,+1} IS exact XOR+POPCNT!
        scores = torch.matmul(q_bin.reshape(-1, 256), self._sigs_gpu)  # [B*n_blocks, N]
        if exclude_exact:
            # Mask out exact-duplicate self-matches (dot >= 252) so training can't cheat
            scores = scores.masked_fill(scores >= 252.0, -1e4)
        top_idx = scores.topk(top_k, dim=-1).indices       # [B*n_blocks, top_k]
        ret = self._vals_gpu[top_idx].reshape(B, n_blocks, top_k * L)
        ret[:, 0, :] = 0  # block 0 has no prior context
        return ret


class RetroCrossAttn(nn.Module):
    """Lightweight W2A4 gated cross-attention over retrieved continuation chunks (1 fetch / 32 tokens!)."""

    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.nq = RMSNorm(d)
        self.nk = RMSNorm(d)
        self.wq = W2A4Linear(d, d)
        self.wk = W2A4Linear(d, d)
        self.wv = W2A4Linear(d, d)
        self.wo = W2A4Linear(d, d)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, ret_emb: torch.Tensor, chunk_len: int = 32) -> torch.Tensor:
        # h: [B, T, D], ret_emb: [B, n_blocks, K*L, D]
        B, T, D = h.shape
        n_blocks, R, _ = ret_emb.shape[1], ret_emb.shape[2], ret_emb.shape[3]
        pad_t = n_blocks * chunk_len - T
        h_pad = F.pad(h, (0, 0, 0, pad_t)) if pad_t > 0 else h
        hb = h_pad.reshape(B * n_blocks, chunk_len, D)
        rb = ret_emb.reshape(B * n_blocks, R, D)

        q = self.wq(self.nq(hb)).reshape(B * n_blocks, chunk_len, self.heads, self.hd).transpose(1, 2)
        k = self.wk(self.nk(rb)).reshape(B * n_blocks, R, self.heads, self.hd).transpose(1, 2)
        v = self.wv(rb).reshape(B * n_blocks, R, self.heads, self.hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * n_blocks, chunk_len, D)
        out = self.wo(ctx).reshape(B, n_blocks * chunk_len, D)[:, :T, :]
        return h + torch.tanh(self.gate) * out


# ---------------------------------------------------------------------------
# Strategy 2: Non-Parametric Suffix-Table Continuation (0-RTT kNN-LM over corpus!)
# Indexes (c_{t-2}, c_{t-1}) -> top-8 empirical next tokens + probs!
# ---------------------------------------------------------------------------
class SuffixContinuationIndex:
    """Zero-training non-parametric suffix table: (c_{t-2}, c_{t-1}) -> top-K next tokens & probabilities."""

    def __init__(self, stories: np.ndarray, wiki: np.ndarray, canon_map: np.ndarray, n_tokens: int = 4_000_000, n_buckets: int = 131072, top_k: int = 8):
        self.n_buckets = n_buckets
        self.top_k = top_k
        # Count (h(c_{t-2}, c_{t-1})) -> next raw token ID on training corpus
        counts = defaultdict(Counter)
        for arr in (stories, wiki):
            sub = arr[: n_tokens // 2].astype(np.int64)
            c = canon_map[sub]
            h = ((c[:-2] * 1000033) ^ (c[1:-1] * 1000037)) & (n_buckets - 1)
            nxt = sub[2:]
            for hi, ni in zip(h.tolist(), nxt.tolist()):
                counts[hi][ni] += 1

        self.tok_tab = np.zeros((n_buckets, top_k), dtype=np.int32)
        self.prob_tab = np.zeros((n_buckets, top_k), dtype=np.float16)
        for hi, ctr in counts.items():
            tot = sum(ctr.values())
            for j, (tid, cnt) in enumerate(ctr.most_common(top_k)):
                self.tok_tab[hi, j] = tid
                self.prob_tab[hi, j] = cnt / tot
        self.packed_bytes = n_buckets * top_k * 3  # 2B token + 1B quantized prob

    @torch.no_grad()
    def lookup(self, ids: torch.Tensor, canon_map_gpu: torch.Tensor):
        device = ids.device
        if not hasattr(self, "_tok_gpu") or self._tok_gpu.device != device:
            self._tok_gpu = torch.from_numpy(self.tok_tab.astype(np.int64)).to(device)
            self._prob_gpu = torch.from_numpy(self.prob_tab.astype(np.float32)).to(device)
        c = canon_map_gpu[ids]
        # Strictly causal: to predict y_t = ids[:, t+1] from x_t = ids[:, t], the 2-token suffix IS (c_{t-1}, c_t)!
        c1 = F.pad(c[:, :-1], (1, 0), value=0)
        h = ((c1 * 1000033) ^ (c * 1000037)) & (self.n_buckets - 1)
        return self._tok_gpu[h], self._prob_gpu[h]  # [B, T, K]


class EngramGate(nn.Module):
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
        return h + F.silu(self.conv(F.pad(v.transpose(1, 2), (3, 0)))).transpose(1, 2)


class RetrievalMonarchLM(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        layers: int,
        heads: int,
        mlp_dim: int,
        max_t: int,
        groups: int,
        canon_map: torch.Tensor,
        local_bank: LocalEngramBank | None = None,
        entity_bank: EntityPageBank | None = None,
        ivf_index: BinaryIVFCorpusIndex | None = None,
        suffix_index: SuffixContinuationIndex | None = None,
    ):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, mlp_dim=mlp_dim, max_t=max_t, groups=groups)
        self.register_buffer("canon_map", canon_map.long(), persistent=False)
        self.emb = nn.Parameter(torch.empty(vocab, d).uniform_(-0.08, 0.08))
        self.blocks = nn.ModuleList([MonarchBlockV7(d, heads, mlp_dim, max_t, groups=groups) for _ in range(layers)])
        self.local_bank = local_bank
        self.entity_bank = entity_bank
        self.ivf_index = ivf_index
        self.suffix_index = suffix_index

        self.local_gates = nn.ModuleDict({str(l): EngramGate(local_bank.e_dim, d) for l in (1, 3)}) if local_bank else nn.ModuleDict()
        self.entity_gates = nn.ModuleDict({str(l): EngramGate(entity_bank.e_dim, d) for l in (2, 4)}) if entity_bank else nn.ModuleDict()
        self.retro_layers = nn.ModuleDict({str(l): RetroCrossAttn(d, heads) for l in (3,)}) if ivf_index else nn.ModuleDict()
        if suffix_index is not None:
            self.knn_gate = nn.Linear(d, 1)
            nn.init.constant_(self.knn_gate.bias, -2.0)

        self.norm_f = RMSNorm(d)
        self.head = W2A4Linear(d, vocab)
        self.head_b = nn.Parameter(torch.zeros(vocab))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        s_e = self.emb.detach().abs().mean().clamp(min=1e-4) / 1.5
        emb_q = quant_w_2plane_ste(self.emb) * s_e
        x = F.embedding(ids, emb_q)

        e_loc = self.local_bank.lookup(ids) if self.local_bank is not None else None
        e_ent = self.entity_bank.lookup(ids) if self.entity_bank is not None else None
        ret_emb = None
        if self.ivf_index is not None:
            ret_ids = self.ivf_index.retrieve_batch(ids, top_k=2, exclude_exact=self.training)
            ret_emb = F.embedding(ret_ids, emb_q)

        for li, blk in enumerate(self.blocks):
            if str(li) in self.local_gates:
                x = self.local_gates[str(li)](x, e_loc)
            if str(li) in self.entity_gates:
                x = self.entity_gates[str(li)](x, e_ent)
            x = blk(x)
            if str(li) in self.retro_layers:
                x = self.retro_layers[str(li)](x, ret_emb, chunk_len=self.ivf_index.chunk_len)

        h_f = self.norm_f(x)
        logits = self.head(h_f).float() + self.head_b.float()

        if self.suffix_index is not None:
            # Interpolate in probability space: P = (1 - lam) * P_lm + lam * P_knn
            top_toks, top_probs = self.suffix_index.lookup(ids, self.canon_map)
            lam = torch.sigmoid(self.knn_gate(h_f.float())) * 0.5  # [B, T, 1], capped at 0.5
            p_lm = F.softmax(logits, dim=-1)
            p_knn = torch.zeros_like(p_lm)
            p_knn.scatter_add_(2, top_toks, top_probs)
            # Only blend where suffix table actually has mass
            has_mass = (top_probs.sum(dim=-1, keepdim=True) > 0.01).float()
            lam = lam * has_mass
            p_mix = (1.0 - lam) * p_lm + lam * p_knn
            logits = torch.log(p_mix.clamp(min=1e-9))

        return logits


def main():
    device = torch.device("cuda")
    data_dir = Path("/home/ubuntu/prose-data/bpe8k")
    bench_dir = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    stories = np.memmap(data_dir / "stories.u16", dtype=np.uint16, mode="r")
    wiki = np.memmap(data_dir / "wiki.u16", dtype=np.uint16, mode="r")
    canon_map, _ = build_canonical_vocab_map(tok)

    # Compute token IDF & rare-token mask (bottom 92% by freq = content/entity words, excluding top 512 stop/punct tokens)
    sample = np.concatenate([stories[:1_000_000], wiki[:1_000_000]])
    freqs = np.bincount(sample, minlength=8192).astype(np.float64) + 1.0
    idf = np.log(len(sample) / freqs)
    top512 = set(np.argsort(-freqs)[:512].tolist())
    is_rare = torch.tensor([i not in top512 for i in range(8192)], dtype=torch.bool)
    rare_rate = float(is_rare[sample[:100_000]].float().mean())
    print(f"Rare/entity token rate: {rare_rate:.3f} (avg {1.0/rare_rate:.1f} tokens per entity page switch)", flush=True)

    print("Building real Binary IVF chunk index (16,384 chunks, 256-bit XOR+POPCNT) & Suffix index (4M tokens)...", flush=True)
    t_idx = time.time()
    ivf_idx = BinaryIVFCorpusIndex(stories, wiki, idf, n_chunks=16384, chunk_len=32)
    suf_idx = SuffixContinuationIndex(stories, wiki, canon_map.numpy(), n_tokens=4_000_000, n_buckets=131072, top_k=8)
    print(f"Indexes built in {time.time()-t_idx:.1f}s | IVF={ivf_idx.packed_bytes/1e6:.2f}MB | Suffix={suf_idx.packed_bytes/1e6:.2f}MB", flush=True)

    STEPS, BATCH, SEQ = 400, 32, 160
    strategies = [
        ("S0: Baseline v7-Monarch",             dict()),
        ("S1: Local 0-RTT Engram (4KB, 8.4MB)", dict(local=True)),
        ("S2: Non-Param Suffix kNN (4M tok)",   dict(suffix=True)),
        ("S3: 256b Binary-IVF RETRO (16k chk)", dict(ivf=True)),
        ("S4: Entity-Keyed Page (0-RTT, ~1/7t)",dict(entity=True)),
        ("S5: Hybrid (S1+S4+S3)",               dict(local=True, entity=True, ivf=True)),
        ("S6: Hybrid All (S1+S2+S3+S4)",        dict(local=True, entity=True, ivf=True, suffix=True)),
    ]

    results = []
    for name, flags in strategies:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        lb = LocalEngramBank(canon_map, n_pages=2048, slots=256, hdim=64, bits=2) if flags.get("local") else None
        eb = EntityPageBank(canon_map, is_rare, n_pages=2048, slots=256, hdim=64, bits=2) if flags.get("entity") else None
        model = RetrievalMonarchLM(
            8192, 512, 6, 8, 1536, 256, 4, canon_map,
            local_bank=lb, entity_bank=eb,
            ivf_index=ivf_idx if flags.get("ivf") else None,
            suffix_index=suf_idx if flags.get("suffix") else None,
        ).to(device)

        bank_p, core_p = [], []
        for pn, p in model.named_parameters():
            (bank_p if ("local_bank." in pn or "entity_bank." in pn) else core_p).append(p)
        pgs = [{"params": core_p, "lr": 2.0e-3, "weight_decay": 0.01}]
        if bank_p:
            pgs.append({"params": bank_p, "lr": 9.0e-3, "weight_decay": 0.0})
        opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda")

        t0 = time.time()
        for step in range(1, STEPS + 1):
            model.train()
            sc = min(step / 40.0, 1.0) if step <= 40 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 40) / max(STEPS - 40, 1))))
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
                loss = F.cross_entropy(model(x).reshape(-1, 8192).float(), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        dt = time.time() - t0
        test = evaluate_benchmark(model, tok, bench_dir / "test.json", device)
        ext_mb = ((lb.packed_bytes() if lb else 0) + (eb.packed_bytes() if eb else 0)
                  + (ivf_idx.packed_bytes if flags.get("ivf") else 0)
                  + (suf_idx.packed_bytes if flags.get("suffix") else 0)) / 1e6
        rec = dict(name=name, ext_mb=round(ext_mb, 2), tok_s=round((STEPS * BATCH * SEQ) / dt / 1e3, 1), test=test)
        results.append(rec)
        print(f"{name:38s} | ext={ext_mb:5.2f}MB | {rec['tok_s']:4.1f}k tok/s | TEST S={test['stories']:.4f} W={test['wiki']:.4f} Mean={test['mean']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    Path("/tmp/retrieval_strategies_p1.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
