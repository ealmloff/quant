"""Fused CUDA autograd module for BinLM-v7-Monarch W2A4 QAT training (FP16/BF16/FP32).

Zero Triton/Python.h/nvcc dependency — compiles via NVRTC in <1s on T4/L4/A100/H100/G4!
"""

import ctypes
import glob
import os
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

_LIB = None


def _find_nvidia_paths():
    inc, lib = [], []
    roots = [
        "/usr/local/cuda",
        "/home/ubuntu/.local/lib/python3.10/site-packages/nvidia",
    ]
    for sp in torch.__path__:
        p = Path(sp).parent / "nvidia"
        if p.exists():
            roots.append(str(p))
    for r in roots:
        if not os.path.exists(r):
            continue
        for sub in ("cuda_runtime", "cuda_nvrtc", "cuda_nvcc", ""):
            p_inc = os.path.join(r, sub, "include") if sub else os.path.join(r, "include")
            if os.path.isdir(p_inc) and p_inc not in inc:
                inc.append(p_inc)
            for lsub in ("lib", "lib64"):
                p_lib = os.path.join(r, sub, lsub) if sub else os.path.join(r, lsub)
                if os.path.isdir(p_lib) and p_lib not in lib:
                    lib.append(p_lib)
    return inc, lib


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    src = Path(__file__).with_name("monarch_train_cuda.cpp")
    so = src.with_name("libmonarch_train_cuda.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        inc, lib = _find_nvidia_paths()
        cmd = ["g++", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)]
        for i in inc:
            cmd.append(f"-I{i}")
        cudart_so, nvrtc_so = None, None
        for l in lib:
            cmd.append(f"-L{l}")
            cmd.append(f"-Wl,-rpath,{l}")
            if not cudart_so:
                m = glob.glob(os.path.join(l, "libcudart.so*"))
                if m:
                    cudart_so = sorted(m)[0]
            if not nvrtc_so:
                m = glob.glob(os.path.join(l, "libnvrtc.so*"))
                if m:
                    nvrtc_so = sorted(m)[0]
        cmd += [cudart_so or "-lcudart", nvrtc_so or "-lnvrtc", "-lcuda"]
        subprocess.check_call(cmd)
    lib_obj = ctypes.CDLL(str(so))
    lib_obj.monarch_train_init.restype = ctypes.c_int
    assert lib_obj.monarch_train_init() == 0, "monarch_train_init failed"

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float
    lib_obj.monarch_quant_trans_fwd.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib_obj.monarch_b1_bwd_untrans.argtypes  = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib_obj.monarch_b2_fwd.argtypes          = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_f, c_i, c_i, c_i, c_i, c_vp]
    lib_obj.monarch_b2_bwd_dy1.argtypes      = [c_vp, c_vp, c_vp, c_vp, c_vp, c_f, c_i, c_i, c_i, c_i, c_vp]
    lib_obj.monarch_b2_bwd_dw2.argtypes      = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    _LIB = lib_obj
    return _LIB


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    raise ValueError(f"Unsupported dtype: {dt}")


@torch.no_grad()
def _quant_w_2plane(w: torch.Tensor):
    """Exact match to binlm_v6.quant_w_2plane_ste + sw = s / 1.5."""
    s = w.abs().mean().clamp(min=1e-4)
    wn = w / s
    q = torch.where(
        wn >= 0,
        torch.where(wn >= 1.0, torch.full_like(wn, 3.0), torch.ones_like(wn)),
        torch.where(wn < -1.0, torch.full_like(wn, -3.0), -torch.ones_like(wn)),
    )
    w_mask = (wn.abs() <= 2.0)
    return q, w_mask, float((s / 1.5).item())


class _FusedMonarchCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, g: int, in_b: int, mid_b: int, out_b: int):
        lib = _get_lib()
        B, T, D = x.shape
        BT = B * T
        dt = x.dtype
        dtc = _dtype_code(dt)
        stream = torch.cuda.current_stream().cuda_stream
        x_2d = x.contiguous().view(BT, D)

        # 1. Fused quant_a_4plane_rms + transpose -> x1 [g, BT, in_b], step1 [BT], mask1 [BT, D]
        x1 = torch.empty((g, BT, in_b), device=x.device, dtype=dt)
        step1 = torch.empty((BT,), device=x.device, dtype=torch.float32)
        mask1 = torch.empty((BT, D), device=x.device, dtype=torch.uint8)
        lib.monarch_quant_trans_fwd(
            x_2d.data_ptr(), x1.data_ptr(), step1.data_ptr(), mask1.data_ptr(),
            BT, g, in_b, dtc, stream,
        )

        # 2. Factor 1 cuBLAS bmm (large K=in_b, saturates Tensor Cores!)
        wq1_f, w1_mask, sw1 = _quant_w_2plane(w1)
        wq1 = wq1_f.to(dt)
        y1 = torch.bmm(x1, wq1.transpose(1, 2))  # [g, BT, mid_b]
        dt_y = y1.dtype
        dtc_y = _dtype_code(dt_y)

        # 3. Fused quant_a_4plane_rms(y1) + P + DP4A B2 matmul -> out [BT, mid_b*out_b]
        wq2_f, w2_mask, sw2 = _quant_w_2plane(w2)
        wq2_i8 = wq2_f.to(torch.int8).contiguous()  # [mid_b, out_b, 4] == [mid_b*out_b] int32!
        out = torch.empty((BT, mid_b * out_b), device=x.device, dtype=dt_y)
        q2_i32 = torch.empty((BT, mid_b), device=x.device, dtype=torch.int32)
        m2 = torch.empty((BT, mid_b), device=x.device, dtype=torch.uint8)
        step2 = torch.empty((BT,), device=x.device, dtype=torch.float32)
        lib.monarch_b2_fwd(
            y1.data_ptr(), step1.data_ptr(), wq2_i8.data_ptr(),
            out.data_ptr(), q2_i32.data_ptr(), m2.data_ptr(), step2.data_ptr(),
            16.0 * sw1, sw2, BT, mid_b, out_b, dtc_y, stream,
        )

        ctx.save_for_backward(x1, step1, mask1, wq1, w1_mask, wq2_i8, w2_mask, q2_i32, m2, step2)
        ctx.meta = (B, T, g, in_b, mid_b, out_b, sw1, sw2)
        return out.view(B, T, mid_b * out_b)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _get_lib()
        x1, step1, mask1, wq1, w1_mask, wq2_i8, w2_mask, q2_i32, m2, step2 = ctx.saved_tensors
        B, T, g, in_b, mid_b, out_b, sw1, sw2 = ctx.meta
        BT = B * T
        dt = grad_out.dtype
        dtc_g = _dtype_code(dt)
        stream = torch.cuda.current_stream().cuda_stream
        dout = grad_out.contiguous().view(BT, mid_b * out_b)

        # 1. Fused B2 backward -> dY1 [g, BT, mid_b]
        dy1 = torch.empty((g, BT, mid_b), device=dout.device, dtype=dt)
        lib.monarch_b2_bwd_dy1(
            dout.data_ptr(), wq2_i8.data_ptr(), m2.data_ptr(), step1.data_ptr(), dy1.data_ptr(),
            16.0 * sw1 * sw2, BT, mid_b, out_b, dtc_g, stream,
        )

        # 2. Fused B2 backward -> dW2 [mid_b, out_b, 4] (masked by |wn| <= 2.0)
        dw2 = torch.empty((mid_b, out_b, g), device=dout.device, dtype=torch.float32)
        lib.monarch_b2_bwd_dw2(
            dout.data_ptr(), q2_i32.data_ptr(), step2.data_ptr(), dw2.data_ptr(),
            BT, mid_b, out_b, dtc_g, stream,
        )
        dw2 = dw2 * w2_mask

        # 3. B1 backward via cuBLAS bmm + fused un-transpose
        wq1_g = wq1 if wq1.dtype == dt else wq1.to(dt)
        x1_g = x1 if x1.dtype == dt else x1.to(dt)
        dx1 = torch.bmm(dy1, wq1_g)  # [g, BT, in_b]
        dx = torch.empty((BT, g * in_b), device=dout.device, dtype=dx1.dtype)
        lib.monarch_b1_bwd_untrans(
            dx1.data_ptr(), mask1.data_ptr(), dx.data_ptr(), step1.data_ptr(),
            BT, g, in_b, _dtype_code(dx1.dtype), stream,
        )

        dw1 = torch.bmm(dy1.transpose(1, 2), x1_g).float() * (1.0 / sw1) * w1_mask
        return dx.view(B, T, g * in_b), dw1, dw2, None, None, None, None


class FusedMonarchW2A4Linear(nn.Module):
    """Drop-in replacement for MonarchW2A4Linear (exact same state_dict keys w1, w2!)."""

    def __init__(self, in_f: int, out_f: int, groups: int = 4):
        super().__init__()
        assert groups == 4, "FusedMonarchW2A4Linear requires groups=4"
        self.in_f = in_f
        self.out_f = out_f
        self.g = groups
        self.in_b = in_f // groups
        self.mid_b = min(in_f, out_f) // groups
        self.out_b = out_f // self.mid_b
        self.w1 = nn.Parameter(torch.empty(groups, self.mid_b, self.in_b).uniform_(-0.08, 0.08))
        self.w2 = nn.Parameter(torch.empty(self.mid_b, self.out_b, groups).uniform_(-0.08, 0.08))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FusedMonarchCUDAFn.apply(x, self.w1, self.w2, self.g, self.in_b, self.mid_b, self.out_b)


if __name__ == "__main__":
    import time
    from binlm_v7_monarch import MonarchW2A4Linear

    device = "cuda"
    torch.manual_seed(0)
    print("=== PARITY CHECK (FP32) ===")
    for in_f, out_f in [(1536, 4608), (1536, 1536), (1536, 9216), (4608, 1536)]:
        ref = MonarchW2A4Linear(in_f, out_f, 4).to(device)
        fus = FusedMonarchW2A4Linear(in_f, out_f, 4).to(device)
        fus.w1.data.copy_(ref.w1.data)
        fus.w2.data.copy_(ref.w2.data)
        x1 = torch.randn(4, 64, in_f, device=device, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = ref(x1)
        y2 = fus(x2)
        dy = torch.randn_like(y1)
        y1.backward(dy)
        y2.backward(dy)
        print(
            f"  {in_f:4d}->{out_f:4d}: fwd={(y1-y2).abs().max().item():.2e} "
            f"dx={(x1.grad-x2.grad).abs().max().item():.2e} "
            f"dw1={(ref.w1.grad-fus.w1.grad).abs().max().item():.2e} "
            f"dw2={(ref.w2.grad-fus.w2.grad).abs().max().item():.2e}"
        )

    print("\n=== SINGLE PROJECTION SPEED (B=16, T=160, FP16 fwd+bwd) ===")
    x = torch.randn(16, 160, 1536, device=device, dtype=torch.float16, requires_grad=True)
    for label, mod in [
        ("Eager MonarchW2A4 (1536->9216)", MonarchW2A4Linear(1536, 9216, 4).to(device)),
        ("Fused CUDA Monarch (1536->9216)", FusedMonarchW2A4Linear(1536, 9216, 4).to(device)),
        ("Dense FP16 Linear (1536->9216)", nn.Linear(1536, 9216, bias=False).to(device)),
    ]:
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = mod(x)
            y.sum().backward()
            mod.zero_grad(set_to_none=True)
            x.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = mod(x)
            y.sum().backward()
            mod.zero_grad(set_to_none=True)
            x.grad = None
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 25
        print(f"  {label:32s}: {ms:6.2f} ms")
