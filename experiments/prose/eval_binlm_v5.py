"""Evaluate a trained BinLM-v5 (2-bit-plane) checkpoint on the full prose benchmark suite,
verify packed uint8 XOR+popcount parity and native Turing CUDA BMMA parity/speed,
and export a standalone packed 2-bit-plane checkpoint."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from benchmark import PROMPTS
from binlm_v5 import BinLMV5, quant_w_2plane_ste, verify_packed_v5
from binlm_v5_cuda import NativeBMMAV5Engine


@torch.no_grad()
def score_rows(model: BinLMV5, tok: Tokenizer, rows, device: torch.device):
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
        losses.append(dict(id=row["id"], domain=row.get("domain", ""), nll=nll, bytes=len(row["target"].encode())))
    return losses


@torch.no_grad()
def eval_split(model: BinLMV5, tok: Tokenizer, manifest: Path, device: torch.device):
    rows = json.loads(manifest.read_text())
    losses = score_rows(model, tok, rows, device)
    by_dom = {"stories": [0.0, 0], "wiki": [0.0, 0]}
    for row, item in zip(rows, losses):
        by_dom[row["domain"]][0] += item["nll"]
        by_dom[row["domain"]][1] += item["bytes"]
    s = (by_dom["stories"][0] / by_dom["stories"][1]) / math.log(2)
    w = (by_dom["wiki"][0] / by_dom["wiki"][1]) / math.log(2)
    return dict(stories=s, wiki=w, mean=0.5 * (s + w)), losses


@torch.no_grad()
def eval_names(model: BinLMV5, tok: Tokenizer, manifest: Path, device: torch.device):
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
def eval_facts(model: BinLMV5, tok: Tokenizer, device: torch.device):
    from facts import pairs

    examples = list(pairs())
    rows = [
        dict(id=f"{tag}.{pi}.{ai}", domain="facts", prompt=p, target=" " + t)
        for tag, prompts, answers in examples
        for pi, p in enumerate(prompts)
        for ai, t in enumerate(answers)
    ]
    losses = score_rows(model, tok, rows, device)
    fact_results = []
    s_ok = s_tot = b_ok = b_tot = 0
    for idx, (tag, _, _) in enumerate(examples):
        l00, l01, l10, l11 = [losses[4 * idx + j]["nll"] for j in range(4)]
        both = int((l00 < l01) and (l11 < l10))
        fact_results.append(dict(id=tag, both=both, l00=l00, l01=l01, l10=l10, l11=l11))
        if tag.startswith("single-"):
            s_tot += 1
            s_ok += both
        else:
            b_tot += 1
            b_ok += both
    return s_ok, s_tot, b_ok, b_tot, fact_results


@torch.no_grad()
def generate_samples(model: BinLMV5, tok: Tokenizer, device: torch.device, max_new: int = 96):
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


def export_packed_v5(model: BinLMV5, out_path: Path) -> int:
    """Export standalone 2x1-bit packed uint8 weight planes + int32/int16 thresholds."""
    def pack2(param: torch.Tensor):
        wq = quant_w_2plane_ste(param.detach()).round().cpu().numpy().astype(np.int32)
        p1 = np.packbits((wq >= 0).astype(np.uint8), axis=-1, bitorder="little")
        p0 = np.packbits(((wq - 2 * np.where(wq >= 0, 1, -1)) >= 0).astype(np.uint8), axis=-1, bitorder="little")
        return p1, p0

    def ths(mod):
        return np.stack([t.detach().cpu().numpy().astype(np.int16) for t in mod.integer_thresholds()], axis=0)

    e1, e0 = pack2(model.emb)
    h1, h0 = pack2(model.head_w)
    scale = float(model.log_scale.exp().item())
    arrays = dict(
        emb_p1=e1, emb_p0=e0,
        head_w1=h1, head_w0=h0,
        head_b_int=np.round(model.head_b.detach().cpu().numpy() / scale).astype(np.int32),
        scale=np.array([scale], dtype=np.float32),
        final_th=ths(model.final_q),
    )
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_apre_th"] = ths(blk.attn.pre)
        arrays[f"b{i}_qkv_w1"], arrays[f"b{i}_qkv_w0"] = pack2(blk.attn.qkv_lin.weight)
        arrays[f"b{i}_qkv_th"] = ths(blk.attn.qkv_q)
        arrays[f"b{i}_pb"] = blk.attn.pos_bias.detach().cpu().round().numpy().astype(np.int16)
        arrays[f"b{i}_ctx_th"] = ths(blk.attn.ctx_q)
        arrays[f"b{i}_o_w1"], arrays[f"b{i}_o_w0"] = pack2(blk.attn.o.weight)
        arrays[f"b{i}_mpre_th"] = ths(blk.mlp.pre)
        arrays[f"b{i}_up_w1"], arrays[f"b{i}_up_w0"] = pack2(blk.mlp.up12_lin.weight)
        arrays[f"b{i}_u_th"] = ths(blk.mlp.u_q)
        arrays[f"b{i}_g_th"] = ths(blk.mlp.g_q)
        arrays[f"b{i}_dn_w1"], arrays[f"b{i}_dn_w0"] = pack2(blk.mlp.down.weight)
    np.savez(out_path, **arrays)
    return out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    ap.add_argument("--out-dir", default="/home/ubuntu/repos/quant/experiments/prose/binlm-v5")
    ap.add_argument("--packed-out", default="/home/ubuntu/prose-data/runs/binlm_v5_180m/model_packed.npz")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = BinLMV5(**ckpt["cfg"]).to(device).eval()
    model.load_state_dict(ckpt["model"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")

    # 1. Packed uint8 bit-plane XOR+popcount NumPy parity
    sample_ids = torch.tensor([tok.encode(PROMPTS[0]).ids[:16]], dtype=torch.long, device=device)
    np_diff = verify_packed_v5(model, sample_ids)
    print(f"Packed uint8 bit-plane XOR+popcount parity: max_diff={np_diff:.2e}", flush=True)
    assert np_diff < 1e-4

    # 2. Native Turing CUDA 2-bit-plane BMMA parity & T4 speed
    eng = NativeBMMAV5Engine(model, max_M=4096)
    s_np = sample_ids.cpu().numpy().astype(np.int32)
    with torch.no_grad():
        ref = model(sample_ids, exact_int=True).cpu().numpy()
    got = eng.forward(s_np)
    cuda_diff = float(np.max(np.abs(got - ref)))
    tok_full, ms_full = eng.benchmark(B=64, T=32, iters=50, include_head=1)
    tok_body, ms_body = eng.benchmark(B=64, T=32, iters=50, include_head=0)
    eng.close()
    print(
        f"Native CUDA 2-bit-plane BMMA: parity={cuda_diff:.2e} | "
        f"full={tok_full:,.0f} tok/s ({ms_full:.2f} ms) | body={tok_body:,.0f} tok/s ({ms_body:.2f} ms)",
        flush=True,
    )
    assert cuda_diff < 1e-4

    # 3. Export standalone packed checkpoint (outside git to keep repo light)
    packed_path = Path(args.packed_out)
    packed_path.parent.mkdir(parents=True, exist_ok=True)
    packed_bytes = export_packed_v5(model, packed_path)
    print(
        f"Exported standalone 2-bit-plane packed checkpoint: {packed_path} "
        f"({packed_bytes/1e6:.2f} MB, {model.weight_count()/1e6:.2f}M weights)",
        flush=True,
    )

    # 4. Full held-out bpb evaluation (dev, test, confirm)
    summary = dict(
        cfg=ckpt["cfg"],
        weights=model.weight_count(),
        packed_bytes_theoretical=model.packed_bytes(),
        packed_bytes_npz=packed_bytes,
        numpy_parity_max_diff=np_diff,
        cuda_bmma_parity_max_diff=cuda_diff,
        t4_native_bmma_full_tok_s=tok_full,
        t4_native_bmma_full_ms=ms_full,
        t4_native_bmma_body_tok_s=tok_body,
        t4_native_bmma_body_ms=ms_body,
    )
    samples = []
    for split in ["dev", "test", "confirm"]:
        res, losses = eval_split(model, tok, bench / f"{split}.json", device)
        sp_samples = generate_samples(model, tok, device) if split == "test" else []
        if split == "test":
            samples = sp_samples
        (out_dir / f"learned-{split}.json").write_text(json.dumps(dict(losses=losses, samples=sp_samples)))
        summary[split] = res
        print(
            f"{split:7s}: stories={res['stories']:.4f} bpb | wiki={res['wiki']:.4f} bpb | "
            f"mean={res['mean']:.4f} bpb | byte_ppl={2**res['mean']:.3f}",
            flush=True,
        )

    # 5. Name-swap recall (test + confirm)
    n_ok, n_tot, n_res = eval_names(model, tok, bench / "test.json", device)
    fn_ok, fn_tot, fn_res = eval_names(model, tok, bench / "confirm.json", device)
    (out_dir / "learned-names.json").write_text(json.dumps(n_res))
    (out_dir / "learned-fresh-names.json").write_text(json.dumps(fn_res))
    summary["names"] = f"{n_ok}/{n_tot}"
    summary["fresh_names"] = f"{fn_ok}/{fn_tot}"
    print(f"Name-swap recall: test={n_ok}/{n_tot} | fresh(confirm)={fn_ok}/{fn_tot}", flush=True)

    # 6. Fact recall & binding
    s_ok, s_tot, b_ok, b_tot, f_res = eval_facts(model, tok, device)
    (out_dir / "learned-facts.json").write_text(json.dumps(f_res))
    summary["facts_single"] = f"{s_ok}/{s_tot}"
    summary["facts_binding"] = f"{b_ok}/{b_tot}"
    print(f"Facts: single={s_ok}/{s_tot} | binding={b_ok}/{b_tot}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Sample generation 0:", samples[0][:300] if samples else "", flush=True)


if __name__ == "__main__":
    main()
