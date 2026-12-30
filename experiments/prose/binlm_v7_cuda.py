"""Python ctypes wrapper + parity verifier + T4 benchmark for native Turing CUDA BinLM-v7-Monarch."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch

from binlm_v6 import quant_w_2plane_ste
from binlm_v7_monarch import BinLMV7Monarch

SO_PATH = Path("/home/ubuntu/repos/quant/experiments/prose/libbinlm_v7_cuda.so")
CPP_PATH = Path("/home/ubuntu/repos/quant/experiments/prose/binlm_v7_cuda.cpp")


def ensure_lib() -> ctypes.CDLL:
    if not SO_PATH.exists() or CPP_PATH.stat().st_mtime > SO_PATH.stat().st_mtime:
        nv = "/home/ubuntu/.local/lib/python3.10/site-packages/nvidia"
        cmd = [
            "g++", "-O3", "-shared", "-fPIC",
            f"-I{nv}/cuda_runtime/include",
            f"-I{nv}/cuda_nvcc/include",
            f"-I{nv}/cuda_nvrtc/include",
            f"-I{nv}/cuda_cccl/include",
            str(CPP_PATH),
            "-lcuda",
            f"{nv}/cuda_runtime/lib/libcudart.so.12",
            f"{nv}/cuda_nvrtc/lib/libnvrtc.so.12",
            f"-Wl,-rpath,{nv}/cuda_runtime/lib:{nv}/cuda_nvrtc/lib",
            "-o", str(SO_PATH),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.binlm_v7_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u32p, u32p, ctypes.c_float, f32p, u32p, u32p, ctypes.c_float, f32p,
    ]
    lib.binlm_v7_create.restype = ctypes.c_void_p
    lib.binlm_v7_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, f32p, f32p, f32p,
        u32p, u32p, ctypes.c_float, u8p, u8p, ctypes.c_float,
        u32p, u32p, ctypes.c_float, u8p, u8p, ctypes.c_float,
        u32p, u32p, ctypes.c_float, u8p, u8p, ctypes.c_float,
        u32p, u32p, ctypes.c_float, u8p, u8p, ctypes.c_float,
    ]
    lib.binlm_v7_forward.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
    lib.binlm_v7_benchmark.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.binlm_v7_benchmark.restype = ctypes.c_float
    lib.binlm_v7_destroy.argtypes = [ctypes.c_void_p]
    return lib


def pack_w2_u32(w: torch.Tensor):
    with torch.no_grad():
        s = float(w.abs().mean().clamp(min=1e-4) / 1.5)
        wq = quant_w_2plane_ste(w).cpu().numpy()
        p1 = (wq >= 0).astype(np.uint8)
        p0 = ((wq == -1) | (wq == 3)).astype(np.uint8)
        b1 = np.packbits(p1, axis=-1, bitorder="little").view(np.uint32)
        b0 = np.packbits(p0, axis=-1, bitorder="little").view(np.uint32)
        return np.ascontiguousarray(b1), np.ascontiguousarray(b0), s


def pack_w2_u8(w: torch.Tensor):
    # w: [mid_b, out_b, G] with G <= 8 -> packed u8 [mid_b, out_b]
    with torch.no_grad():
        s = float(w.abs().mean().clamp(min=1e-4) / 1.5)
        wq = quant_w_2plane_ste(w).cpu().numpy()
        p1 = (wq >= 0).astype(np.uint8)
        p0 = ((wq == -1) | (wq == 3)).astype(np.uint8)
        b1 = np.packbits(p1, axis=-1, bitorder="little").squeeze(-1)
        b0 = np.packbits(p0, axis=-1, bitorder="little").squeeze(-1)
        return np.ascontiguousarray(b1), np.ascontiguousarray(b0), s


class BinLMV7CudaEngine:
    def __init__(self, model: BinLMV7Monarch, max_M: int = 2048):
        self.lib = ensure_lib()
        self.cfg = model.cfg
        c = self.cfg
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)

        ep1, ep0, es = pack_w2_u32(model.emb)
        nf = np.ascontiguousarray(model.norm_f.weight.detach().cpu().float().numpy())
        hp1, hp0, hs = pack_w2_u32(model.head.weight)
        hb = np.ascontiguousarray(model.head_b.detach().cpu().float().numpy())

        self.handle = self.lib.binlm_v7_create(
            c["vocab"], c["d"], c["layers"], c["heads"], c["mlp_dim"], c["groups"], c["max_t"], max_M,
            ep1.ctypes.data_as(u32p), ep0.ctypes.data_as(u32p), es,
            nf.ctypes.data_as(f32p),
            hp1.ctypes.data_as(u32p), hp0.ctypes.data_as(u32p), hs, hb.ctypes.data_as(f32p),
        )
        for l, blk in enumerate(model.blocks):
            n1 = np.ascontiguousarray(blk.n1.weight.detach().cpu().float().numpy())
            n2 = np.ascontiguousarray(blk.n2.weight.detach().cpu().float().numpy())
            pb = np.ascontiguousarray(blk.pos_bias.detach().cpu().float().numpy())
            q1a, q1b, qs1 = pack_w2_u32(blk.qkv.w1)
            q2a, q2b, qs2 = pack_w2_u8(blk.qkv.w2)
            o1a, o1b, os1 = pack_w2_u32(blk.o.w1)
            o2a, o2b, os2 = pack_w2_u8(blk.o.w2)
            u1a, u1b, us1 = pack_w2_u32(blk.up12.w1)
            u2a, u2b, us2 = pack_w2_u8(blk.up12.w2)
            d1a, d1b, ds1 = pack_w2_u32(blk.down.w1)
            d2a, d2b, ds2 = pack_w2_u8(blk.down.w2)
            self.lib.binlm_v7_set_layer(
                self.handle, l,
                n1.ctypes.data_as(f32p), n2.ctypes.data_as(f32p), pb.ctypes.data_as(f32p),
                q1a.ctypes.data_as(u32p), q1b.ctypes.data_as(u32p), qs1, q2a.ctypes.data_as(u8p), q2b.ctypes.data_as(u8p), qs2,
                o1a.ctypes.data_as(u32p), o1b.ctypes.data_as(u32p), os1, o2a.ctypes.data_as(u8p), o2b.ctypes.data_as(u8p), os2,
                u1a.ctypes.data_as(u32p), u1b.ctypes.data_as(u32p), us1, u2a.ctypes.data_as(u8p), u2b.ctypes.data_as(u8p), us2,
                d1a.ctypes.data_as(u32p), d1b.ctypes.data_as(u32p), ds1, d2a.ctypes.data_as(u8p), d2b.ctypes.data_as(u8p), ds2,
            )

    def forward(self, ids: np.ndarray) -> np.ndarray:
        B, T = ids.shape
        ids_c = np.ascontiguousarray(ids, dtype=np.int32)
        out = np.empty((B, T, self.cfg["vocab"]), dtype=np.float32)
        self.lib.binlm_v7_forward(
            self.handle,
            ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, T,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def benchmark(self, B: int = 64, T: int = 32, warmup: int = 10, iters: int = 40):
        ids = np.ascontiguousarray(np.random.randint(0, self.cfg["vocab"], size=(B, T), dtype=np.int32))
        ms = float(self.lib.binlm_v7_benchmark(
            self.handle, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, T, warmup, iters
        ))
        return ms, (B * T) / (ms / 1000.0)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.binlm_v7_destroy(self.handle)
            self.handle = None


def bench_cfg(name, L, D, H, M, G):
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = BinLMV7Monarch(vocab=8192, d=D, layers=L, heads=H, mlp_dim=M, max_t=256, groups=G).to(device).eval()
    eng = BinLMV7CudaEngine(model, max_M=2048)

    # Full end-to-end 16-layer parity check against PyTorch FP32 reference!
    ids = np.random.default_rng(7).integers(0, 8192, size=(2, 32), dtype=np.int32)
    with torch.no_grad():
        ref = model(torch.tensor(ids, dtype=torch.long, device=device)).cpu().numpy()
    got = eng.forward(ids)
    max_diff = float(np.max(np.abs(ref - got)))
    mean_diff = float(np.mean(np.abs(ref - got)))

    ms, tok_s = eng.benchmark(B=64, T=32, warmup=10, iters=40)
    print(f"[CUDA] {name:20s} | {model.packed_bytes()/1e6:5.2f} MB | parity max={max_diff:.2e} mean={mean_diff:.2e} | "
          f"B=64 T=32: {ms:5.2f} ms -> {tok_s/1e3:6.1f}k tok/s (vs GPT-2 86.8k: {tok_s/86750:.2f}x)", flush=True)
    eng.close()
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    bench_cfg("Monarch-2b 21MB", 16, 1536, 24, 4608, 4)
    bench_cfg("Monarch-2b 13MB", 12, 1280, 20, 3840, 4)
    bench_cfg("Monarch-2b 6.9MB", 10, 896, 14, 2688, 4)
