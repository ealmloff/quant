"""Evaluate a trained BinLM-v3 checkpoint on the full prose benchmark suite & export packed 1-bit weights."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from benchmark import PROMPTS
from binlm_v3 import BinLMV3, evaluate_benchmark, verify_packed_v3


@torch.no_grad()
def score_rows(model: BinLMV3, tok: Tokenizer, rows, device: torch.device):
    model.eval()
    max_t = model.cfg["max_t"]
    losses = []
    for row in rows:
        p_ids = tok.encode(row["prompt"]).ids
        t_ids = tok.encode(row["target"]).ids
        ids = p_ids + t_ids
        if len(ids) - 1 <= max_t:
            inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, tau=1.0, exact_int=True)[0].float()
            nll = F.cross_entropy(
                logits[len(p_ids) - 1 :],
                torch.tensor(t_ids, dtype=torch.long, device=device),
                reduction="sum",
            ).item()
        else:
            nll = 0.0
            for pos in range(len(p_ids), len(ids)):
                start = max(0, pos - max_t)
                inp = torch.tensor([ids[start:pos]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(inp, tau=1.0, exact_int=True)[0, -1].float()
                nll += F.cross_entropy(
                    logits.unsqueeze(0), torch.tensor([ids[pos]], device=device)
                ).item()
        losses.append(dict(id=row["id"], nll=nll, bytes=len(row["target"].encode())))
    return losses


@torch.no_grad()
def eval_names(model: BinLMV3, tok: Tokenizer, manifest: Path, device: torch.device):
    from names import examples

    rows = examples(manifest)
    losses = score_rows(model, tok, rows, device)
    both = 0
    results = []
    for i in range(0, len(losses), 4):
        orig_true, orig_false, swap_false, swap_true = [losses[i + j]["nll"] for j in range(4)]
        c = int(orig_true < orig_false) + int(swap_true < swap_false)
        both += int(c == 2)
        base = rows[i]["id"].rsplit(".", 1)[0]
        results.append(dict(id=base, correct=c, orig_true=orig_true, orig_false=orig_false, swap_true=swap_true, swap_false=swap_false))
    return both, len(results), results


@torch.no_grad()
def eval_facts(model: BinLMV3, tok: Tokenizer, device: torch.device):
    from facts import single_examples, binding_examples

    s_rows = single_examples()
    s_losses = {x["id"]: x["nll"] for x in score_rows(model, tok, s_rows, device)}
    s_groups = {}
    for r in s_rows:
        s_groups.setdefault(r["group"], []).append((r["correct"], s_losses[r["id"]]))
    s_ok = sum(1 for g in s_groups.values() if min(g, key=lambda kv: kv[1])[0])

    b_rows = binding_examples()
    b_losses = {x["id"]: x["nll"] for x in score_rows(model, tok, b_rows, device)}
    b_groups = {}
    for r in b_rows:
        b_groups.setdefault(r["group"], []).append((r["correct"], b_losses[r["id"]]))
    b_ok = sum(1 for g in b_groups.values() if min(g, key=lambda kv: kv[1])[0])
    return s_ok, len(s_groups), b_ok, len(b_groups)


@torch.no_grad()
def generate_samples(model: BinLMV3, tok: Tokenizer, device: torch.device, max_new: int = 96):
    model.eval()
    max_t = model.cfg["max_t"]
    samples = []
    for prompt in PROMPTS:
        torch.manual_seed(42)
        ids = list(tok.encode(prompt).ids)
        for _ in range(max_new):
            inp = torch.tensor([ids[-max_t:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inp, tau=1.0, exact_int=True)[0, -1].float() / 0.8
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            mask = cdf - sp > 0.92
            sp[mask] = 0.0
            sp /= sp.sum()
            nxt = int(si[torch.multinomial(sp, 1)].item())
            if nxt == 0:
                break
            ids.append(nxt)
        samples.append(tok.decode(ids))
    return samples


def export_packed_binary(model: BinLMV3, out_path: Path):
    """Export standalone 1-bit packed uint8 weights + int16/int32 integer thresholds."""
    def pack(t: torch.Tensor) -> np.ndarray:
        return np.packbits((t.detach().cpu().numpy() >= 0).astype(np.uint8), axis=-1)

    arrays = dict(
        emb=pack(model.emb),
        head_w=pack(model.head_w),
        head_b_int=np.round(model.head_b.detach().cpu().numpy() / float(model.log_scale.exp().item())).astype(np.int32),
        scale=np.array([float(model.log_scale.exp().item())], dtype=np.float32),
        final_th=model.final_bin.integer_threshold().cpu().numpy().astype(np.int16),
    )
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_apre_th"] = blk.attn.pre.integer_threshold().cpu().numpy().astype(np.int16)
        arrays[f"b{i}_qkv_w"] = pack(blk.attn.qkv.weight)
        arrays[f"b{i}_qkv_th"] = blk.attn.qkv.integer_threshold().cpu().numpy().astype(np.int16)
        arrays[f"b{i}_pb"] = blk.attn.pos_bias.detach().cpu().round().numpy().astype(np.int16)
        arrays[f"b{i}_o_w"] = pack(blk.attn.o.weight)
        arrays[f"b{i}_mpre_th"] = blk.mlp.pre.integer_threshold().cpu().numpy().astype(np.int16)
        arrays[f"b{i}_up12_w"] = pack(blk.mlp.up12.weight)
        arrays[f"b{i}_up12_th"] = blk.mlp.up12.integer_threshold().cpu().numpy().astype(np.int16)
        arrays[f"b{i}_dn_w"] = pack(blk.mlp.down.weight)
    np.savez(out_path, **arrays)
    return out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    ap.add_argument("--out-dir", default="/home/ubuntu/repos/quant/experiments/prose/binlm-v3")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = BinLMV3(**ckpt["cfg"]).to(device).eval()
    model.load_state_dict(ckpt["model"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")

    # 1. Exact bit-packed integer XOR+popcount parity on real benchmark tokens
    sample_ids = torch.tensor([tok.encode(PROMPTS[0]).ids[:16]], dtype=torch.long, device=device)
    max_diff = verify_packed_v3(model, sample_ids)
    print(f"Packed uint8 XOR+popcount parity on benchmark prompt: max_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-4

    # 2. Export standalone packed 1-bit checkpoint
    packed_path = out_dir / "model_packed.npz"
    packed_bytes = export_packed_binary(model, packed_path)
    print(
        f"Exported standalone 1-bit packed checkpoint: {packed_path} "
        f"({packed_bytes/1e6:.2f} MB, {model.binary_weight_count()/1e6:.2f}M 1-bit weights)",
        flush=True,
    )

    # 3. Full held-out bpb evaluation (dev, test, confirm)
    summary = dict(
        cfg=ckpt["cfg"],
        binary_weights=model.binary_weight_count(),
        packed_bytes=packed_bytes,
        parity_max_diff=max_diff,
    )
    for split in ["dev", "test", "confirm"]:
        res, losses = evaluate_benchmark(model, tok, bench / f"{split}.json", device, exact_int=True)
        samples = generate_samples(model, tok, device) if split == "test" else []
        (out_dir / f"learned-{split}.json").write_text(json.dumps(dict(losses=losses, samples=samples)))
        summary[split] = res
        print(
            f"{split:7s}: stories={res['stories']:.4f} bpb | wiki={res['wiki']:.4f} bpb | "
            f"mean={res['mean']:.4f} bpb | byte_ppl={2**res['mean']:.3f}",
            flush=True,
        )

    # 4. Name-swap recall (test + confirm)
    n_ok, n_tot, n_res = eval_names(model, tok, bench / "test.json", device)
    fn_ok, fn_tot, fn_res = eval_names(model, tok, bench / "confirm.json", device)
    (out_dir / "learned-names.json").write_text(json.dumps(n_res))
    (out_dir / "learned-fresh-names.json").write_text(json.dumps(fn_res))
    summary["names"] = f"{n_ok}/{n_tot}"
    summary["fresh_names"] = f"{fn_ok}/{fn_tot}"
    print(f"Name-swap recall: test={n_ok}/{n_tot} | fresh(confirm)={fn_ok}/{fn_tot}", flush=True)

    # 5. Fact recall & binding
    try:
        s_ok, s_tot, b_ok, b_tot = eval_facts(model, tok, device)
        summary["facts_single"] = f"{s_ok}/{s_tot}"
        summary["facts_binding"] = f"{b_ok}/{b_tot}"
        print(f"Facts: single={s_ok}/{s_tot} | binding={b_ok}/{b_tot}", flush=True)
    except Exception as e:
        print(f"Facts eval note: {e}", flush=True)

    # 6. T4 eval throughput (B=64, T=32 = 2048 tok/batch, matching earlier T4 table)
    dummy = torch.randint(0, tok.get_vocab_size(), (64, 32), device=device)
    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(dummy, exact_int=True)
    torch.cuda.synchronize()
    t0 = time.time()
    iters = 30
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(dummy, exact_int=True)
    torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000.0 / iters
    summary["t4_fp16_emul_eval_ms"] = ms
    summary["t4_fp16_emul_eval_tok_s"] = 2048.0 / (ms / 1000.0)
    print(f"T4 PyTorch-emulated eval (B=64,T=32): {ms:.2f} ms ({summary['t4_fp16_emul_eval_tok_s']:,.0f} tok/s)", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Sample generation 0:", samples[0][:300] if samples else "", flush=True)


if __name__ == "__main__":
    main()
