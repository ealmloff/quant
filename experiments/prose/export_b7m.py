"""Export any BinLM-v7-Monarch PyTorch checkpoint (.pt) to a 2-bit packed .b7m file for fusor WebGPU/WASM."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from binlm_v6 import quant_w_2plane_ste
from binlm_v7_monarch import BinLMV7Monarch

MAGIC = b"B7M1"


def pack_w2(w: torch.Tensor):
    """Pack FP32 weights into 2 bit-planes (hi, lo) matching quant_w_2plane_ste: q = 2*w1 + w0 in {-3,-1,+1,+3}."""
    with torch.no_grad():
        wf = w.detach().float().cpu()
        s = float(wf.abs().mean().clamp(min=1e-4).item())
        sw = s / 1.5
        wn = wf / s
        q = torch.where(
            wn >= 0,
            torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
            torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
        ).to(torch.int8).numpy().reshape(-1)
        # Map {-3, -1, +1, +3} -> 2-bit code {0, 1, 2, 3}: code = (q + 3) // 2
        code = ((q + 3) >> 1).astype(np.uint8)
        pad = (-len(code)) % 4
        if pad:
            code = np.concatenate([code, np.zeros(pad, dtype=np.uint8)])
        code = code.reshape(-1, 4)
        packed = (code[:, 0] | (code[:, 1] << 2) | (code[:, 2] << 4) | (code[:, 3] << 6)).astype(np.uint8)
        return sw, packed.tobytes()


def export_model(model: BinLMV7Monarch, out_path: Path):
    model.eval()
    cfg = {
        "vocab": int(model.emb.shape[0]),
        "d": int(model.emb.shape[1]),
        "layers": len(model.blocks),
        "heads": int(model.blocks[0].heads),
        "mlp_dim": int(model.blocks[0].down.in_f),
        "max_t": int(model.blocks[0].pos_bias.shape[1]),
        "groups": int(model.blocks[0].qkv.g),
    }
    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<7I", cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["mlp_dim"], cfg["max_t"], cfg["groups"])

    def write_w2(t: torch.Tensor):
        sw, pk = pack_w2(t)
        buf.extend(struct.pack("<fI", sw, len(pk)))
        buf.extend(pk)

    def write_f32(t: torch.Tensor):
        arr = t.detach().float().cpu().contiguous().numpy().tobytes()
        buf.extend(struct.pack("<I", len(arr)))
        buf.extend(arr)

    write_w2(model.emb)
    for blk in model.blocks:
        write_f32(blk.n1.weight)
        write_w2(blk.qkv.w1)
        write_w2(blk.qkv.w2)
        write_f32(blk.pos_bias)
        write_w2(blk.o.w1)
        write_w2(blk.o.w2)
        write_f32(blk.n2.weight)
        write_w2(blk.up12.w1)
        write_w2(blk.up12.w2)
        write_w2(blk.down.w1)
        write_w2(blk.down.w2)
    write_f32(model.norm_f.weight)
    write_w2(model.head.weight)
    write_f32(model.head_b)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(f"Exported {out_path} ({len(buf)/1e6:.2f} MB) | cfg={cfg}")
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="Path to best.pt checkpoint (omit for random test export)")
    ap.add_argument("--out", required=True, help="Output .b7m path")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--mlp-dim", type=int, default=4608)
    ap.add_argument("--max-t", type=int, default=256)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--dump-ref", help="Optional path to dump JSON reference logits for parity tests")
    args = ap.parse_args()

    torch.manual_seed(42)
    m = BinLMV7Monarch(args.vocab, args.d, args.layers, args.heads, args.mlp_dim, args.max_t, args.groups)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
    export_model(m, Path(args.out))

    if args.dump_ref:
        ids = torch.tensor([[1, 5, 12, 3]], dtype=torch.long)
        with torch.no_grad():
            logits = m(ids)[0, -1].float().tolist()
        Path(args.dump_ref).write_text(json.dumps({"ids": ids[0].tolist(), "last_logits": logits}))
        print(f"Wrote reference logits to {args.dump_ref}")


if __name__ == "__main__":
    main()
