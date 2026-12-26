"""Python ctypes wrapper for native Turing 2-bit-plane BMMA CUDA inference (binlm_v5_cuda.cpp)."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch

from binlm_v5 import quant_w_2plane_ste


def _build_or_load(so_path: Path = Path("/tmp/libbinlm_v5_cuda.so")) -> ctypes.CDLL:
    src = Path(__file__).resolve().parent / "binlm_v5_cuda.cpp"
    if not so_path.exists() or src.stat().st_mtime > so_path.stat().st_mtime:
        nv = "/home/ubuntu/.local/lib/python3.10/site-packages/nvidia"
        cmd = [
            "g++", "-O3", "-shared", "-fPIC",
            f"-I{nv}/cuda_runtime/include",
            f"-I{nv}/cuda_nvcc/include",
            f"-I{nv}/cuda_nvrtc/include",
            f"-I{nv}/cuda_cccl/include",
            str(src),
            "-lcuda",
            f"{nv}/cuda_runtime/lib/libcudart.so.12",
            f"{nv}/cuda_nvrtc/lib/libnvrtc.so.12",
            f"-Wl,-rpath,{nv}/cuda_runtime/lib:{nv}/cuda_nvrtc/lib",
            "-o", str(so_path),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.binlm_v5_create.restype = ctypes.c_void_p
    lib.binlm_v5_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.binlm_v5_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.binlm_v5_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.binlm_v5_benchmark.restype = ctypes.c_float
    lib.binlm_v5_benchmark.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.binlm_v5_destroy.argtypes = [ctypes.c_void_p]
    return lib


def pack_u32(pm1: np.ndarray) -> np.ndarray:
    bits = (pm1 >= 0).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8.view(np.uint32))


def pack_2plane_w(param: torch.Tensor):
    w_q = quant_w_2plane_ste(param.detach()).round().cpu().numpy().astype(np.int32)
    p1 = np.where(w_q >= 0, 1, -1).astype(np.int32)
    p0 = (w_q - 2 * p1).astype(np.int32)
    return pack_u32(p1), pack_u32(p0), w_q


def get_3th(mod):
    ths = [np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.int32) for t in mod.integer_thresholds()]
    return ths[0], ths[1], ths[2]


class NativeBMMAV5Engine:
    def __init__(self, model, max_M: int = 4096):
        self.lib = _build_or_load()
        self.V = model.cfg["vocab"]
        self.D = model.cfg["d"]
        self.L = model.cfg["layers"]
        self.H = model.cfg["heads"]
        self.MLP = model.cfg["mlp_dim"]
        self.max_t = model.cfg["max_t"]

        att0 = model.blocks[0].attn
        emb1, emb0, _ = pack_2plane_w(model.emb)
        f0, f1, f2 = get_3th(model.final_q)
        hw1, hw0, _ = pack_2plane_w(model.head_w)
        head_scale = float(model.log_scale.exp().item())
        hb_raw = model.head_b.detach().cpu().numpy().astype(np.float32)
        head_b = np.ascontiguousarray(np.round(hb_raw / head_scale) * head_scale, dtype=np.float32)

        self.handle = self.lib.binlm_v5_create(
            self.V, self.D, self.L, self.H, self.MLP, self.max_t,
            att0.gap_div, att0.max_shift,
            ctypes.c_float(head_scale), max_M,
            emb1.ctypes.data, emb0.ctypes.data,
            f0.ctypes.data, f1.ctypes.data, f2.ctypes.data,
            hw1.ctypes.data, hw0.ctypes.data, head_b.ctypes.data,
        )

        for l, blk in enumerate(model.blocks):
            pa0, pa1, pa2 = get_3th(blk.attn.pre)
            qkv1, qkv0, _ = pack_2plane_w(blk.attn.qkv_lin.weight)
            qt0, qt1, qt2 = get_3th(blk.attn.qkv_q)
            pb = np.ascontiguousarray(np.round(blk.attn.pos_bias.detach().cpu().numpy()), dtype=np.int32)
            ct0, ct1, ct2 = get_3th(blk.attn.ctx_q)
            ow1, ow0, _ = pack_2plane_w(blk.attn.o.weight)

            pm0, pm1, pm2 = get_3th(blk.mlp.pre)
            up1, up0, _ = pack_2plane_w(blk.mlp.up12_lin.weight)
            ut0, ut1, ut2 = get_3th(blk.mlp.u_q)
            gt0 = np.ascontiguousarray(blk.mlp.g_q.integer_thresholds()[0].detach().cpu().numpy(), dtype=np.int32)
            # Concatenate [u_th, g_th] into 2*MLP arrays (second half uses up_th0 only)
            up_th0 = np.ascontiguousarray(np.concatenate([ut0, gt0]), dtype=np.int32)
            up_th1 = np.ascontiguousarray(np.concatenate([ut1, np.zeros_like(gt0)]), dtype=np.int32)
            up_th2 = np.ascontiguousarray(np.concatenate([ut2, np.zeros_like(gt0)]), dtype=np.int32)

            dn1, dn0, dn_q = pack_2plane_w(blk.mlp.down.weight)
            dn_rs = np.ascontiguousarray(dn_q.sum(axis=-1, dtype=np.int32), dtype=np.int32)

            self.lib.binlm_v5_set_layer(
                self.handle, l,
                pa0.ctypes.data, pa1.ctypes.data, pa2.ctypes.data,
                qkv1.ctypes.data, qkv0.ctypes.data,
                qt0.ctypes.data, qt1.ctypes.data, qt2.ctypes.data,
                pb.ctypes.data,
                ct0.ctypes.data, ct1.ctypes.data, ct2.ctypes.data,
                ow1.ctypes.data, ow0.ctypes.data, blk.attn.o.shift_bits,
                pm0.ctypes.data, pm1.ctypes.data, pm2.ctypes.data,
                up1.ctypes.data, up0.ctypes.data,
                up_th0.ctypes.data, up_th1.ctypes.data, up_th2.ctypes.data,
                dn1.ctypes.data, dn0.ctypes.data,
                dn_rs.ctypes.data, blk.mlp.down.shift_bits,
            )

    def forward(self, ids: np.ndarray) -> np.ndarray:
        ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
        B, T = ids_i32.shape
        out = np.empty((B, T, self.V), dtype=np.float32)
        self.lib.binlm_v5_forward(self.handle, ids_i32.ctypes.data, B, T, out.ctypes.data)
        return out

    def benchmark(self, B: int = 64, T: int = 32, iters: int = 50, include_head: int = 1):
        ids = np.ascontiguousarray(np.random.randint(0, self.V, size=(B, T), dtype=np.int32))
        ms = float(self.lib.binlm_v5_benchmark(self.handle, ids.ctypes.data, B, T, iters, include_head))
        tok_s = (B * T) / (ms * 1e-3)
        return tok_s, ms

    def close(self):
        if getattr(self, "handle", None):
            self.lib.binlm_v5_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
