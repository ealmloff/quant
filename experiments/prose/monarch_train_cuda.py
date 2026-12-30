"""Ultra-fast fused NVRTC CUDA autograd ops for BinLM-v7-Monarch W2A4 QAT training.

Zero Triton/Python.h/nvcc dependency, ZERO .item() CPU-GPU syncs, compiles in <1s on T4/L4/A100/H100/G4!
Provides:
  - _FusedMonarchCUDAFn (fused B1 quant+transpose, 1-pass weight quant, fused DP4A B2, coalesced B2 backward)
  - fused_rmsnorm (1-pass CUDA RMSNorm fwd + bwd)
  - fused_swiglu (1-pass CUDA SwiGLU fwd + bwd)
"""

import ctypes
import glob
import hashlib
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
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:8]
    so = src.with_name(f"libmonarch_train_cuda_{h}.so")
    if not so.exists():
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

    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib_obj.monarch_quant_w.argtypes         = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib_obj.monarch_quant_trans_fwd.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_b1_bwd_untrans.argtypes  = [vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_scale_mask_dw.argtypes   = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib_obj.monarch_b2_fwd.argtypes          = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_b2_bwd_dy1.argtypes      = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_b2_bwd_dw2.argtypes      = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_rmsnorm_fwd.argtypes     = [vp, vp, vp, vp, ci, ci, cf, ci, vp]
    lib_obj.monarch_rmsnorm_bwd.argtypes     = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_swiglu_fwd.argtypes          = [vp, vp, ci, ci, ci, vp]
    lib_obj.monarch_swiglu_bwd.argtypes          = [vp, vp, vp, ci, ci, ci, vp]
    lib_obj.monarch_causal_pos_bias_fwd.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib_obj.monarch_causal_pos_bias_bwd.argtypes = [vp, vp, ci, ci, ci, ci, ci, vp]
    lib_obj.monarch_qkv_split_fwd.argtypes       = [vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib_obj.monarch_qkv_merge_bwd.argtypes       = [vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib_obj.monarch_ctx_perm.argtypes            = [vp, vp, ci, ci, ci, ci, ci, ci, vp]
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


def _quant_w_gpu(lib, w: torch.Tensor, out_dtype: torch.dtype, int8_out: bool, stream):
    """Zero-sync 1-pass GPU weight quantizer."""
    w_f32 = w.detach().float().contiguous()
    s_in = w_f32.abs().mean().view(1)
    q_out = torch.empty(w.shape, device=w.device, dtype=torch.int8 if int8_out else out_dtype)
    mask = torch.empty(w.shape, device=w.device, dtype=torch.uint8)
    sw_out = torch.empty((1,), device=w.device, dtype=torch.float32)
    lib.monarch_quant_w(
        w_f32.data_ptr(), s_in.data_ptr(), q_out.data_ptr(), mask.data_ptr(), sw_out.data_ptr(),
        w.numel(), 1 if int8_out else 0, _dtype_code(out_dtype), stream,
    )
    return q_out, mask, sw_out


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

        # 2. 1-pass GPU W1 quant + cuBLAS bmm (0 CPU-GPU syncs!)
        wq1, w1_mask, sw1 = _quant_w_gpu(lib, w1, dt, False, stream)
        y1 = torch.bmm(x1, wq1.transpose(1, 2))  # [g, BT, mid_b]
        dt_y = y1.dtype
        dtc_y = _dtype_code(dt_y)

        # 3. 1-pass GPU W2 int8 quant + fused RMS quant(Y1) + P + DP4A B2 matmul
        wq2_i8, w2_mask, sw2 = _quant_w_gpu(lib, w2, dt_y, True, stream)
        out = torch.empty((BT, mid_b * out_b), device=x.device, dtype=dt_y)
        q2_i32 = torch.empty((BT, mid_b), device=x.device, dtype=torch.int32)
        m2 = torch.empty((BT, mid_b), device=x.device, dtype=torch.uint8)
        step2 = torch.empty((BT,), device=x.device, dtype=torch.float32)
        lib.monarch_b2_fwd(
            y1.data_ptr(), step1.data_ptr(), wq2_i8.data_ptr(),
            out.data_ptr(), q2_i32.data_ptr(), m2.data_ptr(), step2.data_ptr(),
            sw1.data_ptr(), sw2.data_ptr(), BT, mid_b, out_b, dtc_y, stream,
        )

        ctx.save_for_backward(x1, step1, mask1, wq1, w1_mask, sw1, wq2_i8, w2_mask, sw2, q2_i32, m2, step2)
        ctx.meta = (B, T, g, in_b, mid_b, out_b)
        return out.view(B, T, mid_b * out_b)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _get_lib()
        x1, step1, mask1, wq1, w1_mask, sw1, wq2_i8, w2_mask, sw2, q2_i32, m2, step2 = ctx.saved_tensors
        B, T, g, in_b, mid_b, out_b = ctx.meta
        BT = B * T
        dt = grad_out.dtype
        dtc_g = _dtype_code(dt)
        stream = torch.cuda.current_stream().cuda_stream
        dout = grad_out.contiguous().view(BT, mid_b * out_b)

        # 1. Fused B2 backward -> dY1 [g, BT, mid_b]
        dy1 = torch.empty((g, BT, mid_b), device=dout.device, dtype=dt)
        lib.monarch_b2_bwd_dy1(
            dout.data_ptr(), wq2_i8.data_ptr(), m2.data_ptr(), step1.data_ptr(), dy1.data_ptr(),
            sw1.data_ptr(), sw2.data_ptr(), BT, mid_b, out_b, dtc_g, stream,
        )

        # 2. 100% COALESCED B2 backward -> dW2 [mid_b, out_b, 4] (w2_mask fused!)
        dw2 = torch.empty((mid_b, out_b, g), device=dout.device, dtype=torch.float32)
        lib.monarch_b2_bwd_dw2(
            dout.data_ptr(), q2_i32.data_ptr(), step2.data_ptr(), w2_mask.data_ptr(), dw2.data_ptr(),
            BT, mid_b, out_b, dtc_g, stream,
        )

        # 3. B1 backward via cuBLAS bmm + fused un-transpose + fused scale/mask dW1
        wq1_g = wq1 if wq1.dtype == dt else wq1.to(dt)
        x1_g = x1 if x1.dtype == dt else x1.to(dt)
        dx1 = torch.bmm(dy1, wq1_g)
        dx = torch.empty((BT, g * in_b), device=dout.device, dtype=dx1.dtype)
        lib.monarch_b1_bwd_untrans(
            dx1.data_ptr(), mask1.data_ptr(), dx.data_ptr(), step1.data_ptr(),
            BT, g, in_b, _dtype_code(dx1.dtype), stream,
        )

        dw1_raw = torch.bmm(dy1.transpose(1, 2), x1_g)
        dw1 = torch.empty(w1_mask.shape, device=dout.device, dtype=torch.float32)
        lib.monarch_scale_mask_dw(
            dw1_raw.data_ptr(), w1_mask.data_ptr(), sw1.data_ptr(), dw1.data_ptr(),
            dw1.numel(), 1, _dtype_code(dw1_raw.dtype), stream,
        )
        return dx.view(B, T, g * in_b), dw1, dw2, None, None, None, None


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        lib = _get_lib()
        orig_shape = x.shape
        D = orig_shape[-1]
        BT = x.numel() // D
        x_2d = x.contiguous().view(BT, D)
        w_f = weight.float().contiguous()
        y = torch.empty_like(x_2d)
        rstd = torch.empty((BT,), device=x.device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_rmsnorm_fwd(
            x_2d.data_ptr(), w_f.data_ptr(), y.data_ptr(), rstd.data_ptr(),
            BT, D, float(eps), _dtype_code(x.dtype), stream,
        )
        ctx.save_for_backward(x_2d, w_f, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _get_lib()
        x_2d, w_f, rstd = ctx.saved_tensors
        BT, D = x_2d.shape
        dy_2d = grad_out.contiguous().view(BT, D)
        dx = torch.empty_like(x_2d)
        dw = torch.zeros((D,), device=x_2d.device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_rmsnorm_bwd(
            dy_2d.data_ptr(), x_2d.data_ptr(), w_f.data_ptr(), rstd.data_ptr(),
            dx.data_ptr(), dw.data_ptr(),
            BT, D, _dtype_code(dy_2d.dtype), _dtype_code(x_2d.dtype), stream,
        )
        return dx.view(ctx.orig_shape), dw, None


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor):
        lib = _get_lib()
        orig_shape = u.shape
        M = orig_shape[-1] // 2
        BT = u.numel() // (2 * M)
        u_2d = u.contiguous().view(BT, 2 * M)
        out = torch.empty((BT, M), device=u.device, dtype=u.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_swiglu_fwd(u_2d.data_ptr(), out.data_ptr(), BT, M, _dtype_code(u.dtype), stream)
        ctx.save_for_backward(u_2d)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _get_lib()
        (u_2d,) = ctx.saved_tensors
        BT, two_M = u_2d.shape
        M = two_M // 2
        dy_2d = grad_out.contiguous().view(BT, M)
        du = torch.empty_like(u_2d)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_swiglu_bwd(
            dy_2d.data_ptr(), u_2d.data_ptr(), du.data_ptr(),
            BT, M, _dtype_code(u_2d.dtype), stream,
        )
        return du.view(ctx.orig_shape)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _FusedRMSNormFn.apply(x, weight, eps)


def fused_swiglu(u: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLUFn.apply(u)


class _FusedCausalPosBiasFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos_bias: torch.Tensor, T: int, out_dtype: torch.dtype):
        lib = _get_lib()
        H, max_t = pos_bias.shape
        pb = pos_bias.float().contiguous()
        bias = torch.empty((1, H, T, T), device=pos_bias.device, dtype=out_dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_causal_pos_bias_fwd(
            pb.data_ptr(), bias.data_ptr(), H, T, max_t, _dtype_code(out_dtype), stream,
        )
        ctx.meta = (H, T, max_t)
        return bias

    @staticmethod
    def backward(ctx, grad_bias: torch.Tensor):
        lib = _get_lib()
        H, T, max_t = ctx.meta
        gb = grad_bias.contiguous()
        B_bias = gb.shape[0]
        d_pos = torch.zeros((H, max_t), device=gb.device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_causal_pos_bias_bwd(
            gb.data_ptr(), d_pos.data_ptr(), B_bias, H, T, max_t, _dtype_code(gb.dtype), stream,
        )
        return d_pos, None, None


class _FusedQKVSplitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, H: int):
        lib = _get_lib()
        B, T, three_D = qkv.shape
        D = three_D // 3
        DH = D // H
        qkv_c = qkv.contiguous()
        q = torch.empty((B, H, T, DH), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty((B, H, T, DH), device=qkv.device, dtype=qkv.dtype)
        v = torch.empty((B, H, T, DH), device=qkv.device, dtype=qkv.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_qkv_split_fwd(
            qkv_c.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            B, T, H, DH, _dtype_code(qkv.dtype), stream,
        )
        ctx.meta = (B, T, H, DH)
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        lib = _get_lib()
        B, T, H, DH = ctx.meta
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        dqkv = torch.empty((B, T, 3 * H * DH), device=dq.device, dtype=dq.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_qkv_merge_bwd(
            dq_c.data_ptr(), dk_c.data_ptr(), dv_c.data_ptr(), dqkv.data_ptr(),
            B, T, H, DH, _dtype_code(dq.dtype), stream,
        )
        return dqkv, None


class _FusedCtxUnpermFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        lib = _get_lib()
        B, H, T, DH = x.shape
        x_c = x.contiguous()
        out = torch.empty((B, T, H * DH), device=x.device, dtype=x.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_ctx_perm(
            x_c.data_ptr(), out.data_ptr(), B, T, H, DH, 0, _dtype_code(x.dtype), stream,
        )
        ctx.meta = (B, T, H, DH)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _get_lib()
        B, T, H, DH = ctx.meta
        dy_c = grad_out.contiguous()
        dx = torch.empty((B, H, T, DH), device=grad_out.device, dtype=grad_out.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        lib.monarch_ctx_perm(
            dy_c.data_ptr(), dx.data_ptr(), B, T, H, DH, 1, _dtype_code(grad_out.dtype), stream,
        )
        return dx


def fused_causal_pos_bias(pos_bias: torch.Tensor, T: int, out_dtype: torch.dtype) -> torch.Tensor:
    return _FusedCausalPosBiasFn.apply(pos_bias, T, out_dtype)


def fused_qkv_split(qkv: torch.Tensor, H: int):
    return _FusedQKVSplitFn.apply(qkv, H)


def fused_ctx_unperm(x: torch.Tensor) -> torch.Tensor:
    return _FusedCtxUnpermFn.apply(x)
