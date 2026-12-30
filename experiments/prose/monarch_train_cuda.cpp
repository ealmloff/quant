// Ultra-fast fused CUDA kernels for BinLM-v7-Monarch W2A4 QAT training (FP16 + BF16 + FP32).
// Compiled via NVRTC at runtime (<1s compile, zero Triton/Python.h/nvcc dependency).
//
// ZERO CPU-GPU syncs (.item() eliminated via device-side scale pointers!):
//   1. quant_w_2plane_k: 1-pass weight quantizer (mean_abs -> q + mask + sw on GPU)
//   2. quant_a_rms_trans_k: 1-pass activation RMS quant + transpose [BT, G*in_b] -> [G, BT, in_b]
//   3. monarch_b2_fwd_k: 1-pass RMS quant(Y1) + P + coalesced DP4A B2 matmul
//   4. monarch_b2_bwd_dy1_k: fused B2 dY1 backward with STE mask
//   5. monarch_b2_bwd_dw2_k: 100% COALESCED tiled B2 dW2 backward (32 cols/warp x 4 warps!)
//   6. rmsnorm_fwd_k / rmsnorm_bwd_k: 1-pass fused RMSNorm
//   7. swiglu_fwd_k / swiglu_bwd_k: 1-pass fused SwiGLU (silu(u1) * u2)

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static const char* kTrainKernels = R"CUDA(
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float load_elem(const void* p, int idx, int dtype) {
    if (dtype == 0) return ((const float*)p)[idx];
    if (dtype == 1) return f16_to_f32(((const unsigned short*)p)[idx]);
    return bf16_to_f32(((const unsigned short*)p)[idx]);
}
__device__ __forceinline__ void store_elem(void* p, int idx, float v, int dtype) {
    if (dtype == 0) ((float*)p)[idx] = v;
    else if (dtype == 1) ((unsigned short*)p)[idx] = f32_to_f16(v);
    else ((unsigned short*)p)[idx] = f32_to_bf16(v);
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    if (lane == 0) wsum[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? wsum[threadIdx.x] : 0.0f;
    if (wid == 0) {
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) wsum[0] = tot;
    }
    __syncthreads();
    return wsum[0];
}

// 0. Fast 1-pass weight quantizer (given precomputed s = mean(|w|).clamp(1e-4)):
//    out_mode == 0 -> writes target dtype (for W1 cuBLAS bmm)
//    out_mode == 1 -> writes int8 (for W2 DP4A)
//    Also writes uint8 STE mask (|w/s| <= 2.0) and sets sw_out[0] = s / 1.5!
extern "C" __global__ void quant_w_2plane_k(
    const float* __restrict__ W,
    const float* __restrict__ S_in,
    void* __restrict__ Q_out,
    unsigned char* __restrict__ MASK_out,
    float* __restrict__ SW_out,
    int N, int out_mode, int dtype)
{
    float s = fmaxf(S_in[0], 1e-4f);
    float inv_s = 1.0f / s;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) SW_out[0] = s * (1.0f / 1.5f);
    if (idx >= N) return;
    float wn = W[idx] * inv_s;
    float q;
    if (wn >= 0.0f) q = (wn >= 1.0f) ? 3.0f : 1.0f;
    else            q = (wn < -1.0f) ? -3.0f : -1.0f;
    if (out_mode == 1) {
        ((signed char*)Q_out)[idx] = (signed char)((int)q);
    } else {
        store_elem(Q_out, idx, q, dtype);
    }
    MASK_out[idx] = (fabsf(wn) <= 2.0f) ? 1 : 0;
}

// 1. Fused quant_a_4plane_rms + transpose [BT, G*in_b] -> [G, BT, in_b]
extern "C" __global__ void quant_a_rms_trans_k(
    const void* __restrict__ X, void* __restrict__ OUT,
    float* __restrict__ STEP, unsigned char* __restrict__ MASK,
    int BT, int G, int in_b, int dtype)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int D = G * in_b;
    int row_off = m * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = load_elem(X, row_off + c, dtype);
        ss += v * v;
    }
    float rms = sqrtf(block_sum_256(ss) / (float)D + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) STEP[m] = step;

    for (int c = tid; c < D; c += 256) {
        float v = load_elem(X, row_off + c, dtype);
        float xn = v * inv_step;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        idx = idx < 0 ? 0 : (idx > 15 ? 15 : idx);
        float q = (float)(2 * idx - 15) * 0.0625f;
        int g = c / in_b;
        int ib = c - g * in_b;
        store_elem(OUT, (g * BT + m) * in_b + ib, q, dtype);
        MASK[row_off + c] = (fabsf(xn) <= 15.0f) ? 1 : 0;
    }
}

// 2. Un-transpose + scale + exact STE clamp mask for B1 backward
extern "C" __global__ void b1_bwd_untrans_k(
    const void* __restrict__ DX1, const unsigned char* __restrict__ MASK,
    void* __restrict__ DX, const float* __restrict__ STEP,
    int BT, int G, int in_b, int dtype)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int D = G * in_b;
    float inv16s = 0.0625f / STEP[m];
    int row_off = m * D;
    for (int c = tid; c < D; c += 256) {
        float v = 0.0f;
        if (MASK[row_off + c]) {
            int g = c / in_b;
            int ib = c - g * in_b;
            v = load_elem(DX1, (g * BT + m) * in_b + ib, dtype) * inv16s;
        }
        store_elem(DX, row_off + c, v, dtype);
    }
}

// 2b. Scale + mask dW1 in-place on GPU (avoids eager .float() * (1/sw1) * w1_mask!)
extern "C" __global__ void scale_mask_dw_k(
    const void* __restrict__ DW_in, const unsigned char* __restrict__ MASK,
    const float* __restrict__ SW_ptr, float* __restrict__ DW_out,
    int N, int inv_sw, int dtype)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (!MASK[idx]) {
        DW_out[idx] = 0.0f;
        return;
    }
    float v = load_elem(DW_in, idx, dtype);
    DW_out[idx] = inv_sw ? (v / SW_ptr[0]) : v;
}

// 3. Fused Monarch B2 forward for G=4 with SMEM Q2 + coalesced DP4A (device-side sw1/sw2 -> 0 syncs!)
extern "C" __global__ void monarch_b2_fwd_k(
    const void* __restrict__ Y1, const float* __restrict__ STEP1,
    const int* __restrict__ W2_i32,
    void* __restrict__ OUT, int* __restrict__ Q2_i32,
    unsigned char* __restrict__ M2, float* __restrict__ STEP2,
    const float* __restrict__ SW1_ptr, const float* __restrict__ SW2_ptr,
    int BT, int mid_b, int out_b, int dtype)
{
    extern __shared__ int s_q2[];
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float sc1 = 16.0f * SW1_ptr[0] * STEP1[m];
    int D_mid = 4 * mid_b;

    float ss = 0.0f;
    for (int mb = tid; mb < mid_b; mb += 256) {
        float y0 = load_elem(Y1, (0 * BT + m) * mid_b + mb, dtype) * sc1;
        float y1 = load_elem(Y1, (1 * BT + m) * mid_b + mb, dtype) * sc1;
        float y2 = load_elem(Y1, (2 * BT + m) * mid_b + mb, dtype) * sc1;
        float y3 = load_elem(Y1, (3 * BT + m) * mid_b + mb, dtype) * sc1;
        ss += y0*y0 + y1*y1 + y2*y2 + y3*y3;
    }
    float rms = sqrtf(block_sum_256(ss) / (float)D_mid + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step2 = exp2f(exp_f);
    float inv_step2 = exp2f(-exp_f);
    if (tid == 0) STEP2[m] = step2;

    int q_row = m * mid_b;
    for (int mb = tid; mb < mid_b; mb += 256) {
        float y0 = load_elem(Y1, (0 * BT + m) * mid_b + mb, dtype) * sc1 * inv_step2;
        float y1 = load_elem(Y1, (1 * BT + m) * mid_b + mb, dtype) * sc1 * inv_step2;
        float y2 = load_elem(Y1, (2 * BT + m) * mid_b + mb, dtype) * sc1 * inv_step2;
        float y3 = load_elem(Y1, (3 * BT + m) * mid_b + mb, dtype) * sc1 * inv_step2;

        int i0 = (int)floorf((y0 + 16.0f) * 0.5f); i0 = i0<0?0:(i0>15?15:i0); int q0 = 2*i0 - 15;
        int i1 = (int)floorf((y1 + 16.0f) * 0.5f); i1 = i1<0?0:(i1>15?15:i1); int q1 = 2*i1 - 15;
        int i2 = (int)floorf((y2 + 16.0f) * 0.5f); i2 = i2<0?0:(i2>15?15:i2); int q2 = 2*i2 - 15;
        int i3 = (int)floorf((y3 + 16.0f) * 0.5f); i3 = i3<0?0:(i3>15?15:i3); int q3 = 2*i3 - 15;

        int packed = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        s_q2[mb] = packed;
        Q2_i32[q_row + mb] = packed;
        M2[q_row + mb] = ((fabsf(y0) <= 15.0f) ? 1u : 0u)
                       | ((fabsf(y1) <= 15.0f) ? 2u : 0u)
                       | ((fabsf(y2) <= 15.0f) ? 4u : 0u)
                       | ((fabsf(y3) <= 15.0f) ? 8u : 0u);
    }
    __syncthreads();

    float sc2 = step2 * SW2_ptr[0];
    int out_f = mid_b * out_b;
    int out_row = m * out_f;
    for (int col = tid; col < out_f; col += 256) {
        int mb = col / out_b;
        int dot = dp4a_s32(s_q2[mb], W2_i32[col], 0);
        store_elem(OUT, out_row + col, (float)dot * sc2, dtype);
    }
}

// 4. Fused Monarch B2 backward for dY1[0..3, m, mb]
extern "C" __global__ void monarch_b2_bwd_dy1_k(
    const void* __restrict__ DOUT, const int* __restrict__ W2_i32,
    const unsigned char* __restrict__ M2, const float* __restrict__ STEP1,
    void* __restrict__ DY1,
    const float* __restrict__ SW1_ptr, const float* __restrict__ SW2_ptr,
    int BT, int mid_b, int out_b, int dtype)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float sc = 16.0f * SW1_ptr[0] * SW2_ptr[0] * STEP1[m];
    int dout_row = m * (mid_b * out_b);
    int m2_row = m * mid_b;

    for (int mb = tid; mb < mid_b; mb += 256) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        const int* wp = W2_i32 + mb * out_b;
        int ob_base = dout_row + mb * out_b;
        for (int ob = 0; ob < out_b; ++ob) {
            float dy = load_elem(DOUT, ob_base + ob, dtype);
            int w = wp[ob];
            g0 += dy * (float)(signed char)(w & 0xff);
            g1 += dy * (float)(signed char)((w >> 8) & 0xff);
            g2 += dy * (float)(signed char)((w >> 16) & 0xff);
            g3 += dy * (float)(signed char)((w >> 24) & 0xff);
        }
        unsigned char m4 = M2[m2_row + mb];
        store_elem(DY1, (0 * BT + m) * mid_b + mb, (m4 & 1u) ? g0 * sc : 0.0f, dtype);
        store_elem(DY1, (1 * BT + m) * mid_b + mb, (m4 & 2u) ? g1 * sc : 0.0f, dtype);
        store_elem(DY1, (2 * BT + m) * mid_b + mb, (m4 & 4u) ? g2 * sc : 0.0f, dtype);
        store_elem(DY1, (3 * BT + m) * mid_b + mb, (m4 & 8u) ? g3 * sc : 0.0f, dtype);
    }
}

// 5. 100% COALESCED Monarch B2 backward for dW2[col, 0..3] with fused w2_mask!
//    Block = (32, 4) = 128 threads:
//      tx = threadIdx.x (0..31) -> 32 CONSECUTIVE columns col = blockIdx.x*32 + tx (100% coalesced DOUT loads!)
//      ty = threadIdx.y (0..3)  -> splits BT across 4 warps, then reduces in SMEM!
//    Grid: ((out_f + 31) / 32), Block: (32, 4)
extern "C" __global__ void monarch_b2_bwd_dw2_k(
    const void* __restrict__ DOUT, const int* __restrict__ Q2_i32,
    const float* __restrict__ STEP2, const unsigned char* __restrict__ W2_MASK,
    float* __restrict__ DW2,
    int BT, int mid_b, int out_b, int dtype)
{
    __shared__ float s_acc[4][32][4]; // 2 KB SMEM
    int tx = threadIdx.x; // 0..31 (column within tile)
    int ty = threadIdx.y; // 0..3  (M-split)
    int col = blockIdx.x * 32 + tx;
    int out_f = mid_b * out_b;
    int mb = (col < out_f) ? (col / out_b) : 0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (col < out_f) {
        for (int m = ty; m < BT; m += 4) {
            float dys = load_elem(DOUT, m * out_f + col, dtype) * STEP2[m];
            int q = Q2_i32[m * mid_b + mb];
            a0 += dys * (float)(signed char)(q & 0xff);
            a1 += dys * (float)(signed char)((q >> 8) & 0xff);
            a2 += dys * (float)(signed char)((q >> 16) & 0xff);
            a3 += dys * (float)(signed char)((q >> 24) & 0xff);
        }
    }
    s_acc[ty][tx][0] = a0;
    s_acc[ty][tx][1] = a1;
    s_acc[ty][tx][2] = a2;
    s_acc[ty][tx][3] = a3;
    __syncthreads();

    if (ty == 0 && col < out_f) {
        float r0 = s_acc[0][tx][0] + s_acc[1][tx][0] + s_acc[2][tx][0] + s_acc[3][tx][0];
        float r1 = s_acc[0][tx][1] + s_acc[1][tx][1] + s_acc[2][tx][1] + s_acc[3][tx][1];
        float r2 = s_acc[0][tx][2] + s_acc[1][tx][2] + s_acc[2][tx][2] + s_acc[3][tx][2];
        float r3 = s_acc[0][tx][3] + s_acc[1][tx][3] + s_acc[2][tx][3] + s_acc[3][tx][3];
        int base = col * 4;
        DW2[base + 0] = W2_MASK[base + 0] ? r0 : 0.0f;
        DW2[base + 1] = W2_MASK[base + 1] ? r1 : 0.0f;
        DW2[base + 2] = W2_MASK[base + 2] ? r2 : 0.0f;
        DW2[base + 3] = W2_MASK[base + 3] ? r3 : 0.0f;
    }
}

// 6. 1-pass Fused RMSNorm forward (saves rstd[m] for backward!)
// Grid: (BT), Block: (256)
extern "C" __global__ void rmsnorm_fwd_k(
    const void* __restrict__ X, const float* __restrict__ W,
    void* __restrict__ Y, float* __restrict__ RSTD,
    int BT, int D, float eps, int dtype)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int row = m * D;
    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = load_elem(X, row + c, dtype);
        ss += v * v;
    }
    float rstd = rsqrtf(block_sum_256(ss) / (float)D + eps);
    if (tid == 0) RSTD[m] = rstd;
    for (int c = tid; c < D; c += 256) {
        float v = load_elem(X, row + c, dtype);
        store_elem(Y, row + c, v * rstd * W[c], dtype);
    }
}

// 6b. Fused RMSNorm backward for dX (and partial dW atomicAdd!)
// Grid: (BT), Block: (256)
extern "C" __global__ void rmsnorm_bwd_k(
    const void* __restrict__ DY, const void* __restrict__ X,
    const float* __restrict__ W, const float* __restrict__ RSTD,
    void* __restrict__ DX, float* __restrict__ DW,
    int BT, int D, int dtype_dy, int dtype_x)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int row = m * D;
    float rstd = RSTD[m];
    float dot = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float dy = load_elem(DY, row + c, dtype_dy);
        float x  = load_elem(X,  row + c, dtype_x);
        dot += dy * W[c] * x;
    }
    float mean_dot = block_sum_256(dot) * (rstd * rstd / (float)D);
    for (int c = tid; c < D; c += 256) {
        float dy = load_elem(DY, row + c, dtype_dy);
        float x  = load_elem(X,  row + c, dtype_x);
        float dx = (dy * W[c] - x * mean_dot) * rstd;
        store_elem(DX, row + c, dx, dtype_x);
        atomicAdd(&DW[c], dy * x * rstd);
    }
}

// 7. 1-pass Fused SwiGLU forward (2D grid: zero integer division): OUT[m, c] = silu(U[m, c]) * U[m, M + c]
extern "C" __global__ void swiglu_fwd_k(
    const void* __restrict__ U, void* __restrict__ OUT,
    int BT, int M, int dtype)
{
    int m = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= BT || c >= M) return;
    int u_base = m * (2 * M) + c;
    float u1 = load_elem(U, u_base, dtype);
    float u2 = load_elem(U, u_base + M, dtype);
    float sig = 1.0f / (1.0f + expf(-u1));
    store_elem(OUT, m * M + c, (u1 * sig) * u2, dtype);
}

// 7b. 1-pass Fused SwiGLU backward (2D grid: zero integer division)
extern "C" __global__ void swiglu_bwd_k(
    const void* __restrict__ DOUT, const void* __restrict__ U, void* __restrict__ DU,
    int BT, int M, int dtype)
{
    int m = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= BT || c >= M) return;
    int u_base = m * (2 * M) + c;
    float dy = load_elem(DOUT, m * M + c, dtype);
    float u1 = load_elem(U, u_base, dtype);
    float u2 = load_elem(U, u_base + M, dtype);
    float sig = 1.0f / (1.0f + expf(-u1));
    float silu = u1 * sig;
    float dsilu = sig * (1.0f + u1 * (1.0f - sig));
    store_elem(DU, u_base,     dy * u2 * dsilu, dtype);
    store_elem(DU, u_base + M, dy * silu,       dtype);
}

// 8. 1-pass Causal Relative Position Bias forward:
//    pos_bias [H, max_t] (FP32) -> bias [1, H, T, T] (dtype)
//    bias[0, h, i, j] = (j <= i) ? pos_bias[h, i - j] : -inf
extern "C" __global__ void causal_pos_bias_fwd_k(
    const float* __restrict__ POS_BIAS, void* __restrict__ BIAS,
    int H, int T, int max_t, int dtype)
{
    int h = blockIdx.y;
    int i = blockIdx.x;
    int j = threadIdx.x;
    if (h >= H || i >= T) return;
    int base = (h * T + i) * T;
    for (; j < T; j += blockDim.x) {
        float v = (j <= i) ? POS_BIAS[h * max_t + (i - j)] : __int_as_float(0xff800000);
        store_elem(BIAS, base + j, v, dtype);
    }
}

// 8b. Zero-atomic Diagonal Reduction for Causal Position Bias backward:
//     d_bias [B_or_1, H, T, T] (dtype) -> d_pos_bias [H, max_t] (FP32)
//     Grid: (T, H), Block: 128 threads — one block per (h, d) sums over b and i = d..T-1
extern "C" __global__ void causal_pos_bias_bwd_k(
    const void* __restrict__ DBIAS, float* __restrict__ DPOS_BIAS,
    int B_bias, int H, int T, int max_t, int dtype)
{
    int d = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (d >= T || h >= H) return;
    float s = 0.0f;
    int num_i = T - d;
    int total = B_bias * num_i;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int b = idx / num_i;
        int i = d + (idx - b * num_i);
        int j = i - d;
        int off = ((b * H + h) * T + i) * T + j;
        s += load_elem(DBIAS, off, dtype);
    }
    __shared__ float smem[4];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3];
        DPOS_BIAS[h * max_t + d] = tot;
    }
}

// 9. 1-pass Fused QKV Split + Permute: [B, T, 3, H, DH] -> Q, K, V [B, H, T, DH]
//    Grid: (T, B), Block: 256 threads — coalesced DH-stride copies
extern "C" __global__ void qkv_split_fwd_k(
    const void* __restrict__ QKV,
    void* __restrict__ Q, void* __restrict__ K, void* __restrict__ V,
    int B, int T, int H, int DH, int dtype)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    int D = H * DH;
    int tid = threadIdx.x;
    int qkv_base = (b * T + t) * (3 * D);
    for (int c = tid; c < D; c += blockDim.x) {
        int h = c / DH;
        int dh = c - h * DH;
        int dst = ((b * H + h) * T + t) * DH + dh;
        if (dtype == 1) {
            const unsigned short* s = (const unsigned short*)QKV;
            ((unsigned short*)Q)[dst] = s[qkv_base + c];
            ((unsigned short*)K)[dst] = s[qkv_base + D + c];
            ((unsigned short*)V)[dst] = s[qkv_base + 2 * D + c];
        } else if (dtype == 2) {
            const unsigned short* s = (const unsigned short*)QKV;
            ((unsigned short*)Q)[dst] = s[qkv_base + c];
            ((unsigned short*)K)[dst] = s[qkv_base + D + c];
            ((unsigned short*)V)[dst] = s[qkv_base + 2 * D + c];
        } else {
            const float* s = (const float*)QKV;
            ((float*)Q)[dst] = s[qkv_base + c];
            ((float*)K)[dst] = s[qkv_base + D + c];
            ((float*)V)[dst] = s[qkv_base + 2 * D + c];
        }
    }
}

// 9b. 1-pass Fused QKV Merge backward: dQ, dK, dV [B, H, T, DH] -> dQKV [B, T, 3, H, DH]
//     Eliminates 3x SliceBackward0 + zeros + copy + add!
extern "C" __global__ void qkv_merge_bwd_k(
    const void* __restrict__ DQ, const void* __restrict__ DK, const void* __restrict__ DV,
    void* __restrict__ DQKV,
    int B, int T, int H, int DH, int dtype)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    int D = H * DH;
    int tid = threadIdx.x;
    int qkv_base = (b * T + t) * (3 * D);
    for (int c = tid; c < D; c += blockDim.x) {
        int h = c / DH;
        int dh = c - h * DH;
        int src = ((b * H + h) * T + t) * DH + dh;
        if (dtype == 1 || dtype == 2) {
            unsigned short* d = (unsigned short*)DQKV;
            d[qkv_base + c]         = ((const unsigned short*)DQ)[src];
            d[qkv_base + D + c]     = ((const unsigned short*)DK)[src];
            d[qkv_base + 2 * D + c] = ((const unsigned short*)DV)[src];
        } else {
            float* d = (float*)DQKV;
            d[qkv_base + c]         = ((const float*)DQ)[src];
            d[qkv_base + D + c]     = ((const float*)DK)[src];
            d[qkv_base + 2 * D + c] = ((const float*)DV)[src];
        }
    }
}

// 10. 1-pass Attention Context Unpermute: [B, H, T, DH] <-> [B, T, H*DH]
//     dir=0: [B, H, T, DH] -> [B, T, D]; dir=1: [B, T, D] -> [B, H, T, DH]
extern "C" __global__ void ctx_perm_k(
    const void* __restrict__ SRC, void* __restrict__ DST,
    int B, int T, int H, int DH, int dir, int dtype)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    int D = H * DH;
    int tid = threadIdx.x;
    int btd_base = (b * T + t) * D;
    for (int c = tid; c < D; c += blockDim.x) {
        int h = c / DH;
        int dh = c - h * DH;
        int bhtd = ((b * H + h) * T + t) * DH + dh;
        int btd  = btd_base + c;
        if (dtype == 1 || dtype == 2) {
            if (dir == 0) ((unsigned short*)DST)[btd]  = ((const unsigned short*)SRC)[bhtd];
            else          ((unsigned short*)DST)[bhtd] = ((const unsigned short*)SRC)[btd];
        } else {
            if (dir == 0) ((float*)DST)[btd]  = ((const float*)SRC)[bhtd];
            else          ((float*)DST)[bhtd] = ((const float*)SRC)[btd];
        }
    }
}
)CUDA";

static CUmodule g_mod = nullptr;
static CUfunction g_quant_w = nullptr;
static CUfunction g_quant_trans = nullptr;
static CUfunction g_b1_untrans = nullptr;
static CUfunction g_scale_mask = nullptr;
static CUfunction g_b2_fwd = nullptr;
static CUfunction g_b2_bwd_dy1 = nullptr;
static CUfunction g_b2_bwd_dw2 = nullptr;
static CUfunction g_rn_fwd = nullptr;
static CUfunction g_rn_bwd = nullptr;
static CUfunction g_swi_fwd = nullptr;
static CUfunction g_swi_bwd = nullptr;
static CUfunction g_pos_fwd = nullptr;
static CUfunction g_pos_bwd = nullptr;
static CUfunction g_qkv_split = nullptr;
static CUfunction g_qkv_merge = nullptr;
static CUfunction g_ctx_perm = nullptr;

extern "C" int monarch_train_init() {
    if (g_mod) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", prop.major, prop.minor);

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kTrainKernels, "monarch_train.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        return -1;
    const char* opts[] = { arch_opt, "--use_fast_math" };
    nvrtcResult res = nvrtcCompileProgram(prog, 2, opts);
    if (res != NVRTC_SUCCESS) {
        size_t sz = 0;
        nvrtcGetProgramLogSize(prog, &sz);
        std::string log(sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        fprintf(stderr, "NVRTC monarch_train error:\n%s\n", log.c_str());
        nvrtcDestroyProgram(&prog);
        return -2;
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    if (cuModuleLoadData(&g_mod, ptx.c_str()) != CUDA_SUCCESS) return -3;
    cuModuleGetFunction(&g_quant_w,     g_mod, "quant_w_2plane_k");
    cuModuleGetFunction(&g_quant_trans, g_mod, "quant_a_rms_trans_k");
    cuModuleGetFunction(&g_b1_untrans,  g_mod, "b1_bwd_untrans_k");
    cuModuleGetFunction(&g_scale_mask,  g_mod, "scale_mask_dw_k");
    cuModuleGetFunction(&g_b2_fwd,      g_mod, "monarch_b2_fwd_k");
    cuModuleGetFunction(&g_b2_bwd_dy1,  g_mod, "monarch_b2_bwd_dy1_k");
    cuModuleGetFunction(&g_b2_bwd_dw2,  g_mod, "monarch_b2_bwd_dw2_k");
    cuModuleGetFunction(&g_rn_fwd,      g_mod, "rmsnorm_fwd_k");
    cuModuleGetFunction(&g_rn_bwd,      g_mod, "rmsnorm_bwd_k");
    cuModuleGetFunction(&g_swi_fwd,     g_mod, "swiglu_fwd_k");
    cuModuleGetFunction(&g_swi_bwd,     g_mod, "swiglu_bwd_k");
    cuModuleGetFunction(&g_pos_fwd,     g_mod, "causal_pos_bias_fwd_k");
    cuModuleGetFunction(&g_pos_bwd,     g_mod, "causal_pos_bias_bwd_k");
    cuModuleGetFunction(&g_qkv_split,   g_mod, "qkv_split_fwd_k");
    cuModuleGetFunction(&g_qkv_merge,   g_mod, "qkv_merge_bwd_k");
    cuModuleGetFunction(&g_ctx_perm,    g_mod, "ctx_perm_k");
    return 0;
}

extern "C" void monarch_quant_w(
    void* W, void* S_in, void* Q_out, void* MASK_out, void* SW_out,
    int N, int out_mode, int dtype, void* stream)
{
    int blocks = (N + 255) / 256;
    void* args[] = { &W, &S_in, &Q_out, &MASK_out, &SW_out, &N, &out_mode, &dtype };
    cuLaunchKernel(g_quant_w, blocks, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_quant_trans_fwd(
    void* X, void* OUT, void* STEP, void* MASK,
    int BT, int G, int in_b, int dtype, void* stream)
{
    void* args[] = { &X, &OUT, &STEP, &MASK, &BT, &G, &in_b, &dtype };
    cuLaunchKernel(g_quant_trans, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b1_bwd_untrans(
    void* DX1, void* MASK, void* DX, void* STEP,
    int BT, int G, int in_b, int dtype, void* stream)
{
    void* args[] = { &DX1, &MASK, &DX, &STEP, &BT, &G, &in_b, &dtype };
    cuLaunchKernel(g_b1_untrans, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_scale_mask_dw(
    void* DW_in, void* MASK, void* SW_ptr, void* DW_out,
    int N, int inv_sw, int dtype, void* stream)
{
    int blocks = (N + 255) / 256;
    void* args[] = { &DW_in, &MASK, &SW_ptr, &DW_out, &N, &inv_sw, &dtype };
    cuLaunchKernel(g_scale_mask, blocks, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_fwd(
    void* Y1, void* STEP1, void* W2_i32,
    void* OUT, void* Q2_i32, void* M2, void* STEP2,
    void* SW1_ptr, void* SW2_ptr,
    int BT, int mid_b, int out_b, int dtype, void* stream)
{
    void* args[] = { &Y1, &STEP1, &W2_i32, &OUT, &Q2_i32, &M2, &STEP2, &SW1_ptr, &SW2_ptr, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_fwd, BT, 1, 1, 256, 1, 1, (unsigned int)(mid_b * 4), (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_bwd_dy1(
    void* DOUT, void* W2_i32, void* M2, void* STEP1, void* DY1,
    void* SW1_ptr, void* SW2_ptr,
    int BT, int mid_b, int out_b, int dtype, void* stream)
{
    void* args[] = { &DOUT, &W2_i32, &M2, &STEP1, &DY1, &SW1_ptr, &SW2_ptr, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_bwd_dy1, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_bwd_dw2(
    void* DOUT, void* Q2_i32, void* STEP2, void* W2_MASK, void* DW2,
    int BT, int mid_b, int out_b, int dtype, void* stream)
{
    int blocks = (mid_b * out_b + 31) / 32;
    void* args[] = { &DOUT, &Q2_i32, &STEP2, &W2_MASK, &DW2, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_bwd_dw2, blocks, 1, 1, 32, 4, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_rmsnorm_fwd(
    void* X, void* W, void* Y, void* RSTD,
    int BT, int D, float eps, int dtype, void* stream)
{
    void* args[] = { &X, &W, &Y, &RSTD, &BT, &D, &eps, &dtype };
    cuLaunchKernel(g_rn_fwd, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_rmsnorm_bwd(
    void* DY, void* X, void* W, void* RSTD, void* DX, void* DW,
    int BT, int D, int dtype_dy, int dtype_x, void* stream)
{
    void* args[] = { &DY, &X, &W, &RSTD, &DX, &DW, &BT, &D, &dtype_dy, &dtype_x };
    cuLaunchKernel(g_rn_bwd, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_swiglu_fwd(
    void* U, void* OUT, int BT, int M, int dtype, void* stream)
{
    int gx = (M + 255) / 256;
    void* args[] = { &U, &OUT, &BT, &M, &dtype };
    cuLaunchKernel(g_swi_fwd, gx, BT, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_swiglu_bwd(
    void* DOUT, void* U, void* DU, int BT, int M, int dtype, void* stream)
{
    int gx = (M + 255) / 256;
    void* args[] = { &DOUT, &U, &DU, &BT, &M, &dtype };
    cuLaunchKernel(g_swi_bwd, gx, BT, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_causal_pos_bias_fwd(
    void* POS_BIAS, void* BIAS, int H, int T, int max_t, int dtype, void* stream)
{
    void* args[] = { &POS_BIAS, &BIAS, &H, &T, &max_t, &dtype };
    cuLaunchKernel(g_pos_fwd, T, H, 1, 128, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_causal_pos_bias_bwd(
    void* DBIAS, void* DPOS_BIAS, int B_bias, int H, int T, int max_t, int dtype, void* stream)
{
    void* args[] = { &DBIAS, &DPOS_BIAS, &B_bias, &H, &T, &max_t, &dtype };
    cuLaunchKernel(g_pos_bwd, T, H, 1, 128, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_qkv_split_fwd(
    void* QKV, void* Q, void* K, void* V, int B, int T, int H, int DH, int dtype, void* stream)
{
    void* args[] = { &QKV, &Q, &K, &V, &B, &T, &H, &DH, &dtype };
    cuLaunchKernel(g_qkv_split, T, B, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_qkv_merge_bwd(
    void* DQ, void* DK, void* DV, void* DQKV, int B, int T, int H, int DH, int dtype, void* stream)
{
    void* args[] = { &DQ, &DK, &DV, &DQKV, &B, &T, &H, &DH, &dtype };
    cuLaunchKernel(g_qkv_merge, T, B, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_ctx_perm(
    void* SRC, void* DST, int B, int T, int H, int DH, int dir, int dtype, void* stream)
{
    void* args[] = { &SRC, &DST, &B, &T, &H, &DH, &dir, &dtype };
    cuLaunchKernel(g_ctx_perm, T, B, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}
