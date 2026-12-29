// Fused CUDA kernels for BinLM-v7-Monarch W2A4 QAT training (FP16 + BF16 + FP32).
// Compiled via NVRTC at runtime (no nvcc / Python.h / Triton needed; <1s compile).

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

// 1. Fused quant_a_4plane_rms + transpose [BT, G*in_b] -> [G, BT, in_b]
//    Also stores 1-bit clamp mask (|xn| <= 15) in MASK_Q1 for exact STE backward.
// Grid: (BT), Block: (256)
extern "C" __global__ void quant_a_rms_trans_k(
    const void* X, void* OUT, float* STEP, unsigned char* MASK,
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
    float total_ss = block_sum_256(ss);
    float rms = sqrtf(total_ss / (float)D + 1e-6f);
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
    const void* DX1, const unsigned char* MASK, void* DX, const float* STEP,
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

// 3. Fused Monarch B2 forward for G=4 with SMEM Q2 + coalesced DP4A!
//    Saves packed int32 Q2_i32[m, mb] (4 int8s in 1 int) & clamp mask M2[m, mb] (4 bits in 1 uint8).
//    Grid: (BT), Block: (256), Shared: mid_b * 4 bytes (<= 4.6 KB)
extern "C" __global__ void monarch_b2_fwd_k(
    const void* Y1, const float* STEP1, const int* W2_i32,
    void* OUT, int* Q2_i32, unsigned char* M2, float* STEP2,
    float sw1_16, float sw2,
    int BT, int mid_b, int out_b, int dtype)
{
    extern __shared__ int s_q2[]; // [mid_b]
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float sc1 = sw1_16 * STEP1[m];
    int D_mid = 4 * mid_b;

    float ss = 0.0f;
    for (int mb = tid; mb < mid_b; mb += 256) {
        float y0 = load_elem(Y1, (0 * BT + m) * mid_b + mb, dtype) * sc1;
        float y1 = load_elem(Y1, (1 * BT + m) * mid_b + mb, dtype) * sc1;
        float y2 = load_elem(Y1, (2 * BT + m) * mid_b + mb, dtype) * sc1;
        float y3 = load_elem(Y1, (3 * BT + m) * mid_b + mb, dtype) * sc1;
        ss += y0*y0 + y1*y1 + y2*y2 + y3*y3;
    }
    float total_ss = block_sum_256(ss);
    float rms = sqrtf(total_ss / (float)D_mid + 1e-6f);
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

        unsigned char mask4 = ((fabsf(y0) <= 15.0f) ? 1u : 0u)
                            | ((fabsf(y1) <= 15.0f) ? 2u : 0u)
                            | ((fabsf(y2) <= 15.0f) ? 4u : 0u)
                            | ((fabsf(y3) <= 15.0f) ? 8u : 0u);
        M2[q_row + mb] = mask4;
    }
    __syncthreads();

    // Coalesced DP4A across all out_f = mid_b * out_b!
    float sc2 = step2 * sw2;
    int out_f = mid_b * out_b;
    int out_row = m * out_f;
    for (int col = tid; col < out_f; col += 256) {
        int mb = col / out_b;
        int dot = dp4a_s32(s_q2[mb], W2_i32[col], 0);
        store_elem(OUT, out_row + col, (float)dot * sc2, dtype);
    }
}

// 4. Fused Monarch B2 backward for dY1[0..3, m, mb] with exact M2 STE clamp mask!
// Grid: (BT), Block: (256)
extern "C" __global__ void monarch_b2_bwd_dy1_k(
    const void* DOUT, const int* W2_i32, const unsigned char* M2, const float* STEP1, void* DY1,
    float sw1_16_sw2, int BT, int mid_b, int out_b, int dtype)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float sc = sw1_16_sw2 * STEP1[m];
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

// 5. Fast tiled Monarch B2 backward for dW2[mb, ob, 0..3]:
//    Each block handles 1 warp (32 threads) per column? Even better:
//    Block = 128 threads = 4 warps, each warp reduces 1 column (col = blockIdx.x*4 + wid) over BT!
//    Zero shared memory, zero __syncthreads()!
// Grid: ((mid_b*out_b + 3)/4), Block: (128)
extern "C" __global__ void monarch_b2_bwd_dw2_k(
    const void* DOUT, const int* Q2_i32, const float* STEP2, float* DW2,
    int BT, int mid_b, int out_b, int dtype)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = blockIdx.x * 4 + wid;
    int out_f = mid_b * out_b;
    if (col >= out_f) return;
    int mb = col / out_b;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int m = lane; m < BT; m += 32) {
        float dys = load_elem(DOUT, m * out_f + col, dtype) * STEP2[m];
        int q = Q2_i32[m * mid_b + mb];
        a0 += dys * (float)(signed char)(q & 0xff);
        a1 += dys * (float)(signed char)((q >> 8) & 0xff);
        a2 += dys * (float)(signed char)((q >> 16) & 0xff);
        a3 += dys * (float)(signed char)((q >> 24) & 0xff);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, s);
        a1 += __shfl_down_sync(0xffffffffu, a1, s);
        a2 += __shfl_down_sync(0xffffffffu, a2, s);
        a3 += __shfl_down_sync(0xffffffffu, a3, s);
    }
    if (lane == 0) {
        DW2[col * 4 + 0] = a0;
        DW2[col * 4 + 1] = a1;
        DW2[col * 4 + 2] = a2;
        DW2[col * 4 + 3] = a3;
    }
}
)CUDA";

static CUmodule g_mod = nullptr;
static CUfunction g_quant_trans = nullptr;
static CUfunction g_b1_untrans = nullptr;
static CUfunction g_b2_fwd = nullptr;
static CUfunction g_b2_bwd_dy1 = nullptr;
static CUfunction g_b2_bwd_dw2 = nullptr;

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
    cuModuleGetFunction(&g_quant_trans, g_mod, "quant_a_rms_trans_k");
    cuModuleGetFunction(&g_b1_untrans,  g_mod, "b1_bwd_untrans_k");
    cuModuleGetFunction(&g_b2_fwd,      g_mod, "monarch_b2_fwd_k");
    cuModuleGetFunction(&g_b2_bwd_dy1,  g_mod, "monarch_b2_bwd_dy1_k");
    cuModuleGetFunction(&g_b2_bwd_dw2,  g_mod, "monarch_b2_bwd_dw2_k");
    return 0;
}

extern "C" void monarch_quant_trans_fwd(
    void* X, void* OUT, float* STEP, void* MASK,
    int BT, int G, int in_b, int dtype, void* stream)
{
    void* args[] = { &X, &OUT, &STEP, &MASK, &BT, &G, &in_b, &dtype };
    cuLaunchKernel(g_quant_trans, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b1_bwd_untrans(
    void* DX1, void* MASK, void* DX, float* STEP,
    int BT, int G, int in_b, int dtype, void* stream)
{
    void* args[] = { &DX1, &MASK, &DX, &STEP, &BT, &G, &in_b, &dtype };
    cuLaunchKernel(g_b1_untrans, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_fwd(
    void* Y1, float* STEP1, void* W2_i32,
    void* OUT, void* Q2_i32, void* M2, float* STEP2,
    float sw1_16, float sw2,
    int BT, int mid_b, int out_b, int dtype, void* stream)
{
    void* args[] = { &Y1, &STEP1, &W2_i32, &OUT, &Q2_i32, &M2, &STEP2, &sw1_16, &sw2, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_fwd, BT, 1, 1, 256, 1, 1, (unsigned int)(mid_b * 4), (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_bwd_dy1(
    void* DOUT, void* W2_i32, void* M2, float* STEP1, void* DY1,
    float sw1_16_sw2, int BT, int mid_b, int out_b, int dtype, void* stream)
{
    void* args[] = { &DOUT, &W2_i32, &M2, &STEP1, &DY1, &sw1_16_sw2, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_bwd_dy1, BT, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void monarch_b2_bwd_dw2(
    void* DOUT, void* Q2_i32, float* STEP2, float* DW2,
    int BT, int mid_b, int out_b, int dtype, void* stream)
{
    int blocks = (mid_b * out_b + 3) / 4;
    void* args[] = { &DOUT, &Q2_i32, &STEP2, &DW2, &BT, &mid_b, &out_b, &dtype };
    cuLaunchKernel(g_b2_bwd_dw2, blocks, 1, 1, 128, 1, 1, 0, (CUstream)stream, args, nullptr);
}
