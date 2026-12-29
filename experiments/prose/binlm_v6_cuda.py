"""Python ctypes wrapper for native Turing W2A4 8x BMMA CUDA inference (binlm_v6_cuda.cpp)."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch

from binlm_v6 import quant_w_2plane_ste


def _build_or_load(so_path: Path = Path("/tmp/libbinlm_v6_cuda.so")) -> ctypes.CDLL:
    src = Path(__file__).resolve().parent / "binlm_v6_cuda.cpp"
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
    lib.binlm_v6_create.restype = ctypes.c_void_p
    lib.binlm_v6_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.binlm_v6_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
    ]
    lib.binlm_v6_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.binlm_v6_benchmark.restype = ctypes.c_float
    lib.binlm_v6_benchmark.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.binlm_v6_destroy.argtypes = [ctypes.c_void_p]
    return lib


def pack_u32(pm1: np.ndarray) -> np.ndarray:
    bits = (pm1 >= 0).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8.view(np.uint32))


def pack_2plane_w(param: torch.Tensor):
    w_q = quant_w_2plane_ste(param.detach()).round().cpu().numpy().astype(np.int32)
    p1 = np.where(w_q >= 0, 1, -1).astype(np.int32)
    p0 = (w_q - 2 * p1).astype(np.int32)
    s_w = float(param.detach().abs().mean().clamp(min=1e-4).item()) / 1.5
    return pack_u32(p1), pack_u32(p0), s_w


class NativeBMMAV6Engine:
    def __init__(self, model, max_M: int = 4096):
        self.lib = _build_or_load()
        self.V = model.cfg["vocab"]
        self.D = model.cfg["d"]
        self.L = model.cfg["layers"]
        self.H = model.cfg["heads"]
        self.MLP = model.cfg["mlp_dim"]
        self.max_t = model.cfg["max_t"]

        emb1, emb0, emb_s = pack_2plane_w(model.emb)
        nf_w = np.ascontiguousarray(model.norm_f.weight.detach().cpu().numpy(), dtype=np.float32)
        hd1, hd0, hd_s = pack_2plane_w(model.head.weight)
        hd_b = np.ascontiguousarray(model.head_b.detach().cpu().numpy(), dtype=np.float32)

        self.handle = self.lib.binlm_v6_create(
            self.V, self.D, self.L, self.H, self.MLP, self.max_t, max_M,
            emb1.ctypes.data, emb0.ctypes.data, ctypes.c_float(emb_s),
            nf_w.ctypes.data,
            hd1.ctypes.data, hd0.ctypes.data, ctypes.c_float(hd_s), hd_b.ctypes.data,
        )

        for l, blk in enumerate(model.blocks):
            n1 = np.ascontiguousarray(blk.n1.weight.detach().cpu().numpy(), dtype=np.float32)
            n2 = np.ascontiguousarray(blk.n2.weight.detach().cpu().numpy(), dtype=np.float32)
            pb = np.ascontiguousarray(blk.pos_bias.detach().cpu().numpy(), dtype=np.float32)
            qkv1, qkv0, qkv_s = pack_2plane_w(blk.qkv.weight)
            o1, o0, o_s = pack_2plane_w(blk.o.weight)
            up1, up0, up_s = pack_2plane_w(blk.up12.weight)
            dn1, dn0, dn_s = pack_2plane_w(blk.down.weight)
            self.lib.binlm_v6_set_layer(
                self.handle, l,
                n1.ctypes.data, n2.ctypes.data, pb.ctypes.data,
                qkv1.ctypes.data, qkv0.ctypes.data, ctypes.c_float(qkv_s),
                o1.ctypes.data, o0.ctypes.data, ctypes.c_float(o_s),
                up1.ctypes.data, up0.ctypes.data, ctypes.c_float(up_s),
                dn1.ctypes.data, dn0.ctypes.data, ctypes.c_float(dn_s),
            )

    def forward(self, ids: np.ndarray) -> np.ndarray:
        ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
        B, T = ids_i32.shape
        out = np.empty((B, T, self.V), dtype=np.float32)
        self.lib.binlm_v6_forward(self.handle, ids_i32.ctypes.data, B, T, out.ctypes.data)
        return out

    def benchmark(self, B: int = 64, T: int = 32, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
        ids_i32 = np.ascontiguousarray(np.random.randint(0, self.V, size=(B, T), dtype=np.int32))
        ms = float(self.lib.binlm_v6_benchmark(self.handle, ids_i32.ctypes.data, B, T, warmup, iters))
        tok_s = (B * T) / (ms * 1e-3)
        return ms, tok_s

    def close(self):
        if getattr(self, "handle", None):
            self.lib.binlm_v6_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
