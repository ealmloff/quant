"""Python ctypes wrapper for native Turing 1-bit BMMA CUDA inference (binlm_cuda.cpp)."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch


def _build_or_load(so_path: Path = Path("/tmp/libbinlm_cuda.so")) -> ctypes.CDLL:
    src = Path(__file__).resolve().parent / "binlm_cuda.cpp"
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
    lib.binlm_create.restype = ctypes.c_void_p
    lib.binlm_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.binlm_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.binlm_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.binlm_forward_device.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.binlm_set_ids.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.binlm_sync.argtypes = []
    return lib


def pack_u32(w: np.ndarray) -> np.ndarray:
    """Pack {-1, +1} (or >=0 float) [N, K] into contiguous uint32 [N, K/32] little-endian bitorder."""
    bits = (w >= 0).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8.view(np.uint32))


class NativeBMMAEngine:
    def __init__(self, model, max_M: int = 4096):
        self.lib = _build_or_load()
        cfg = model.cfg
        self.V = cfg["vocab"]
        self.D = cfg["d"]
        self.L = cfg["layers"]
        self.H = cfg["heads"]
        self.MLP = cfg["mlp_dim"]
        self.max_t = cfg["max_t"]
        mlp_type_str = cfg.get("mlp_type", "xnor")
        self.mlp_type = 0 if mlp_type_str == "and" else 1
        head_scale = float(model.log_scale.exp().item())

        emb_pk = pack_u32(model.emb.detach().cpu().numpy())
        final_th = np.ascontiguousarray(model.final_bin.integer_threshold().cpu().numpy(), dtype=np.int32)
        head_w = pack_u32(model.head_w.detach().cpu().numpy())
        hb_raw = model.head_b.detach().cpu().numpy().astype(np.float32)
        head_b = np.ascontiguousarray(np.round(hb_raw / head_scale) * head_scale, dtype=np.float32)

        self.handle = self.lib.binlm_create(
            self.V, self.D, self.L, self.H, self.MLP, self.max_t, self.mlp_type,
            head_scale,
            emb_pk.ctypes.data, final_th.ctypes.data, head_w.ctypes.data, head_b.ctypes.data,
            max_M,
        )

        for l, blk in enumerate(model.blocks):
            pre_a_th = np.ascontiguousarray(blk.attn.pre.integer_threshold().cpu().numpy(), dtype=np.int32)
            qkv_w = pack_u32(blk.attn.qkv.weight.detach().cpu().numpy())
            qkv_th = np.ascontiguousarray(blk.attn.qkv.integer_threshold().cpu().numpy(), dtype=np.int32)
            pos_bias = np.ascontiguousarray(np.round(blk.attn.pos_bias.detach().cpu().numpy()), dtype=np.int32)
            o_w = pack_u32(blk.attn.o.weight.detach().cpu().numpy())
            o_shift = int(blk.attn.o.shift_bits)

            pre_m_th = np.ascontiguousarray(blk.mlp.pre.integer_threshold().cpu().numpy(), dtype=np.int32)
            up_w = pack_u32(blk.mlp.up12.weight.detach().cpu().numpy())
            up_th = np.ascontiguousarray(blk.mlp.up12.integer_threshold().cpu().numpy(), dtype=np.int32)
            dn_w_raw = np.where(blk.mlp.down.weight.detach().cpu().numpy() >= 0, 1, -1).astype(np.int32)
            dn_w = pack_u32(dn_w_raw)
            dn_shift = int(blk.mlp.down.shift_bits)

            if self.mlp_type == 0:
                dn_rowbias = np.ascontiguousarray(dn_w_raw.sum(axis=-1), dtype=np.int32)
                dn_rb_ptr = dn_rowbias.ctypes.data
                dn_pre_rsh = 1
            else:
                dn_rb_ptr = 0
                dn_pre_rsh = 0

            self.lib.binlm_set_layer(
                self.handle, l,
                pre_a_th.ctypes.data,
                qkv_w.ctypes.data, qkv_th.ctypes.data,
                pos_bias.ctypes.data,
                o_w.ctypes.data, o_shift,
                pre_m_th.ctypes.data,
                up_w.ctypes.data, up_th.ctypes.data,
                dn_w.ctypes.data, dn_rb_ptr, dn_pre_rsh, dn_shift,
            )

    def forward(self, ids: np.ndarray) -> np.ndarray:
        ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
        B, T = ids_i32.shape
        out = np.empty((B, T, self.V), dtype=np.float32)
        self.lib.binlm_forward(self.handle, ids_i32.ctypes.data, B, T, out.ctypes.data)
        return out

    def benchmark(self, B: int = 64, T: int = 32, iters: int = 50, include_head: int = 1) -> tuple[float, float]:
        import time
        ids = np.random.randint(0, self.V, size=(B, T), dtype=np.int32)
        self.lib.binlm_set_ids(self.handle, ids.ctypes.data, B * T)
        for _ in range(5):
            self.lib.binlm_forward_device(self.handle, B, T, include_head)
        self.lib.binlm_sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            self.lib.binlm_forward_device(self.handle, B, T, include_head)
        self.lib.binlm_sync()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        tok_s = (B * T) / (ms / 1000.0)
        return ms, tok_s
