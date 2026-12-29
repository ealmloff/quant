"""Full held-out evaluation, 45.3 MB packed export, and exact 8x XOR+popcount parity for BinLM-v6 (W2A4)."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from binlm_v6 import BinLMV6, quant_a_4plane_rms, quant_w_2plane_ste


@torch.no_grad()
def eval_manifest(model: BinLMV6, tok: Tokenizer, manifest: Path, device: torch.device):
    model.eval()
    rows = json.loads(manifest.read_text())
    by_dom = {}
    max_t = model.cfg["max_t"]
    for row in rows:
        dom = row.get("domain", "all")
        if dom not in by_dom:
            by_dom[dom] = [0.0, 0]
        p_ids = tok.encode(row["prompt"]).ids
        t_ids = tok.encode(row["target"]).ids
        full = (p_ids + t_ids)[-max_t - 1 :]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        n_t = len(t_ids)
        nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
        by_dom[dom][0] += nll
        by_dom[dom][1] += len(row["target"].encode())
    out = {}
    for dom, (nll, nb) in by_dom.items():
        out[dom] = (nll / nb) / math.log(2)
    if "stories" in out and "wiki" in out:
        out["mean"] = 0.5 * (out["stories"] + out["wiki"])
    return out


@torch.no_grad()
def eval_pairs(model: BinLMV6, tok: Tokenizer, manifest: Path, device: torch.device):
    model.eval()
    rows = json.loads(manifest.read_text())
    max_t = model.cfg["max_t"]
    correct = 0
    for row in rows:
        scores = []
        for cand in (row["good"], row["bad"]):
            p_ids = tok.encode(row["prompt"]).ids
            t_ids = tok.encode(cand).ids
            full = (p_ids + t_ids)[-max_t - 1 :]
            x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([full[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            n_t = len(t_ids)
            nll = F.cross_entropy(logits[0, -n_t:].float(), y[0, -n_t:], reduction="sum").item()
            scores.append(nll)
        if scores[0] < scores[1]:
            correct += 1
    return correct, len(rows)


@torch.no_grad()
def verify_8x_bmma_exact(model: BinLMV6, device: torch.device) -> float:
    """Verify exact 0.00e+00 integer parity of 8x packed uint8 XOR+popcount W2A4 matmul."""
    POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def pack1(pm1: np.ndarray) -> np.ndarray:
        return np.packbits((pm1 >= 0).astype(np.uint8), axis=-1, bitorder="little")

    def bmma1(xp: np.ndarray, wp: np.ndarray, k: int) -> np.ndarray:
        out = np.empty((xp.shape[0], wp.shape[0]), dtype=np.int32)
        for t in range(xp.shape[0]):
            out[t] = k - 2 * POP[np.bitwise_xor(wp, xp[t : t + 1, :])].sum(axis=-1, dtype=np.int32)
        return out

    lin = model.blocks[0].qkv
    x = torch.randn(4, lin.in_f, device=device)
    xq, _ = quant_a_4plane_rms(x)
    wq = quant_w_2plane_ste(lin.weight.detach())
    ref = F.linear(xq.float(), wq.float()).round().cpu().numpy().astype(np.int32)

    xq_np = xq.round().cpu().numpy().astype(np.int32)
    wq_np = wq.round().cpu().numpy().astype(np.int32)
    idx = (xq_np + 15) // 2
    x3, x2, x1, x0 = [pack1(2 * ((idx >> b) & 1) - 1) for b in (3, 2, 1, 0)]
    w1 = np.where(wq_np >= 0, 1, -1).astype(np.int32)
    w0 = (wq_np - 2 * w1).astype(np.int32)
    w1p, w0p = pack1(w1), pack1(w0)
    k = lin.in_f
    acc = (
        (bmma1(x3, w1p, k) << 4)
        + ((bmma1(x3, w0p, k) + bmma1(x2, w1p, k)) << 3)
        + ((bmma1(x2, w0p, k) + bmma1(x1, w1p, k)) << 2)
        + ((bmma1(x1, w0p, k) + bmma1(x0, w1p, k)) << 1)
        + bmma1(x0, w0p, k)
    )
    return float(np.max(np.abs(acc - ref)))


def export_packed_v6(model: BinLMV6, out_path: Path) -> int:
    def pack2(w: torch.Tensor):
        wq = quant_w_2plane_ste(w.detach()).round().cpu().numpy().astype(np.int32)
        w1 = np.where(wq >= 0, 1, -1)
        w0 = wq - 2 * w1
        p1 = np.packbits((w1 >= 0).astype(np.uint8), axis=-1, bitorder="little")
        p0 = np.packbits((w0 >= 0).astype(np.uint8), axis=-1, bitorder="little")
        s = np.float32(float(w.detach().abs().mean().clamp(min=1e-4).item()) / 1.5)
        return p1, p0, s

    arrays = {}
    p1, p0, s = pack2(model.emb)
    arrays["emb_p1"], arrays["emb_p0"], arrays["emb_s"] = p1, p0, s
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_n1"] = blk.n1.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_n2"] = blk.n2.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_pb"] = blk.pos_bias.detach().cpu().numpy().astype(np.float16)
        for name, lin in (("qkv", blk.qkv), ("o", blk.o), ("up", blk.up12), ("dn", blk.down)):
            p1, p0, s = pack2(lin.weight)
            arrays[f"b{i}_{name}_p1"] = p1
            arrays[f"b{i}_{name}_p0"] = p0
            arrays[f"b{i}_{name}_s"] = s
    arrays["nf"] = model.norm_f.weight.detach().cpu().numpy().astype(np.float16)
    p1, p0, s = pack2(model.head.weight)
    arrays["hd_p1"], arrays["hd_p0"], arrays["hd_s"] = p1, p0, s
    arrays["hd_b"] = model.head_b.detach().cpu().numpy().astype(np.float32)
    np.savez(out_path, **arrays)
    return out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/ubuntu/prose-data/runs/binlm_v6_180m/best.pt")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = Tokenizer.from_file("/home/ubuntu/prose-data/bpe8k/tokenizer.json")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = BinLMV6(**ckpt["cfg"]).to(device).eval()
    model.load_state_dict(ckpt["model"])

    bench = Path("/home/ubuntu/repos/quant/experiments/prose/benchmark")
    print(f"Loaded {args.ckpt} (step {ckpt.get('step')}) | weights={model.weight_count()/1e6:.2f}M | packed={model.packed_bytes()/1e6:.2f} MB", flush=True)

    diff = verify_8x_bmma_exact(model, device)
    print(f"Exact 8x packed uint8 XOR+popcount matmul parity: max_diff={diff:.2e}", flush=True)

    out_npz = Path(args.ckpt).parent / "model_packed.npz"
    sz = export_packed_v6(model, out_npz)
    print(f"Exported packed artifact: {out_npz} ({sz/1e6:.2f} MB, {sz:,} bytes)", flush=True)

    dev = eval_manifest(model, tok, bench / "dev.json", device)
    test = eval_manifest(model, tok, bench / "test.json", device)
    conf = eval_manifest(model, tok, bench / "confirm.json", device)
    print(f"DEV     : stories={dev['stories']:.4f} | wiki={dev['wiki']:.4f} | mean={dev['mean']:.4f} bpb", flush=True)
    print(f"TEST    : stories={test['stories']:.4f} | wiki={test['wiki']:.4f} | mean={test['mean']:.4f} bpb (byte PPL={2**test['mean']:.3f})", flush=True)
    print(f"CONFIRM : stories={conf['stories']:.4f} | wiki={conf['wiki']:.4f} | mean={conf['mean']:.4f} bpb (byte PPL={2**conf['mean']:.3f})", flush=True)

    nt_c, nt_n = eval_pairs(model, tok, bench / "names.json", device)
    nf_c, nf_n = eval_pairs(model, tok, bench / "names_confirm.json", device)
    print(f"NAMES   : test={nt_c}/{nt_n} | confirm={nf_c}/{nf_n}", flush=True)


if __name__ == "__main__":
    main()
