// Ultra-fast Native Turing (sm_75) W2A4 2-Factor Monarch (B2 * P * B1) 8x BMMA CUDA engine.
// Optimizations:
//  1. 32-reg BMMA accumulators (vs 160) -> zero spills, 6x faster B1 (0.081 ms/proj!)
//  2. Dynamic half-precision SMEM causal attention (8 KB SMEM at T=32, 8 warps, parallel 32-lane __expf)
//  3. Fused uchar4 up.B2 + SiLU(u1)*u2 + half SMEM + 4-bit RMS pack (zero d_UP DRAM traffic!)
//  4. Half-precision intermediate activation buffers (d_Y1, d_QKV, d_CTX) -> 2x lower DRAM bandwidth; FP32 residual d_R.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "binlm_v7_cuda CUDA err %d (%s) at %s:%d\n", _e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CU(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { const char* _s = nullptr; cuGetErrorString(_e, &_s); fprintf(stderr, "binlm_v7_cuda CU err %d (%s) at %s:%d\n", _e, _s ? _s : "?", __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_NVRTC(x) do { nvrtcResult _e = (x); if (_e != NVRTC_SUCCESS) { fprintf(stderr, "binlm_v7_cuda NVRTC err %d (%s) at %s:%d\n", _e, nvrtcGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)

static const char* BINLM_V7_KERNELS = R"CUDA(
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned int f32x2_to_f16x2(float a, float b) {
    unsigned short ha = f32_to_f16(a);
    unsigned short hb = f32_to_f16(b);
    return ((unsigned int)hb << 16) | (unsigned int)ha;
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

__device__ __forceinline__ float block_sum_128(float v) {
    __shared__ float wsum[4];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    if (lane == 0) wsum[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 4) ? wsum[threadIdx.x] : 0.0f;
    if (wid == 0) {
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) wsum[0] = tot;
    }
    __syncthreads();
    return wsum[0];
}

extern "C" __global__ void emb_v7_k(
    const unsigned int* __restrict__ emb_p1,
    const unsigned int* __restrict__ emb_p0,
    float emb_s,
    const int* __restrict__ ids,
    float* __restrict__ R,
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D;
    if (idx >= total) return;
    int m = idx / D;
    int c = idx - m * D;
    int D_words = D >> 5;
    size_t off = (size_t)ids[m] * D_words + (c >> 5);
    int b = c & 31;
    int p1 = ((emb_p1[off] >> b) & 1u) ? 1 : -1;
    int p0 = ((emb_p0[off] >> b) & 1u) ? 1 : -1;
    R[idx] = (float)(2 * p1 + p0) * emb_s;
}

// RMSNorm + 4-bit RMS pack from FP32 residual R
extern "C" __global__ void rmsnorm_q4p_pack_k(
    const float* __restrict__ IN,
    const float* __restrict__ norm_w,
    unsigned int* __restrict__ X3,
    unsigned int* __restrict__ X2,
    unsigned int* __restrict__ X1,
    unsigned int* __restrict__ X0,
    float* __restrict__ step_out,
    int M, int D)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* row = IN + (size_t)m * D;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    int D4 = D >> 2;

    float ss = 0.0f;
    for (int i = tid; i < D4; i += 128) {
        float4 v = row4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    float inv_rms = rsqrtf(block_sum_128(ss) / (float)D + 1e-5f);

    float ss2 = 0.0f;
    for (int i = tid; i < D4; i += 128) {
        float4 v = row4[i];
        float4 w = nw4[i];
        float a = v.x * inv_rms * w.x;
        float b = v.y * inv_rms * w.y;
        float c = v.z * inv_rms * w.z;
        float d = v.w * inv_rms * w.w;
        ss2 += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_128(ss2) / (float)D + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int D_words = D >> 5;
    for (int w = wid; w < D_words; w += 4) {
        int c = (w << 5) + lane;
        float v = row[c] * inv_rms * norm_w[c];
        float xn = v * inv_step;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 15) idx = 15;
        unsigned int b3 = __ballot_sync(0xffffffffu, (idx >> 3) & 1);
        unsigned int b2 = __ballot_sync(0xffffffffu, (idx >> 2) & 1);
        unsigned int b1 = __ballot_sync(0xffffffffu, (idx >> 1) & 1);
        unsigned int b0 = __ballot_sync(0xffffffffu, idx & 1);
        if (lane == 0) {
            size_t off = (size_t)m * D_words + w;
            X3[off] = b3; X2[off] = b2; X1[off] = b1; X0[off] = b0;
        }
    }
}

// 4-bit RMS pack directly from FP16 buffer (e.g. d_CTX -> X3..X0)
extern "C" __global__ void f16_q4p_pack_k(
    const unsigned short* __restrict__ IN,
    unsigned int* __restrict__ X3,
    unsigned int* __restrict__ X2,
    unsigned int* __restrict__ X1,
    unsigned int* __restrict__ X0,
    float* __restrict__ step_out,
    int M, int D)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const unsigned short* row = IN + (size_t)m * D;
    const uint2* row4 = reinterpret_cast<const uint2*>(row);
    int D4 = D >> 2;

    float ss = 0.0f;
    for (int i = tid; i < D4; i += 128) {
        uint2 p = row4[i];
        float a = f16_to_f32((unsigned short)(p.x & 0xffffu));
        float b = f16_to_f32((unsigned short)(p.x >> 16));
        float c = f16_to_f32((unsigned short)(p.y & 0xffffu));
        float d = f16_to_f32((unsigned short)(p.y >> 16));
        ss += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)D + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int D_words = D >> 5;
    for (int w = wid; w < D_words; w += 4) {
        int c = (w << 5) + lane;
        float xn = f16_to_f32(row[c]) * inv_step;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 15) idx = 15;
        unsigned int b3 = __ballot_sync(0xffffffffu, (idx >> 3) & 1);
        unsigned int b2 = __ballot_sync(0xffffffffu, (idx >> 2) & 1);
        unsigned int b1 = __ballot_sync(0xffffffffu, (idx >> 1) & 1);
        unsigned int b0 = __ballot_sync(0xffffffffu, idx & 1);
        if (lane == 0) {
            size_t off = (size_t)m * D_words + w;
            X3[off] = b3; X2[off] = b2; X1[off] = b1; X0[off] = b0;
        }
    }
}

// High-occupancy Monarch B1: 32 acc regs, K-tile=8 u32 words, coalesced FP16 Y1[M, G, mid_b] store!
extern "C" __global__ void bmma_monarch_b1_k(
    const unsigned int* __restrict__ X3,
    const unsigned int* __restrict__ X2,
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const float* __restrict__ step_x,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    float s_w,
    unsigned short* __restrict__ Y1,
    int M, int G, int mid_b, int in_b_words)
{
    __shared__ unsigned int A3s[64][9];
    __shared__ unsigned int A2s[64][9];
    __shared__ unsigned int A1s[64][9];
    __shared__ unsigned int A0s[64][9];
    __shared__ unsigned int B1s[64][9];
    __shared__ unsigned int B0s[64][9];

    int g = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    int acc[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = 0;
            acc[i][j][1] = 0;
        }

    int group_id = lane >> 2;
    int thread_k = lane & 3;
    int total_in_words = G * in_b_words;
    int g_x_off = g * in_b_words;
    size_t g_w_off = (size_t)g * mid_b * in_b_words;
    bool aligned4 = ((in_b_words & 3) == 0);

    for (int ko = 0; ko < in_b_words; ko += 8) {
        int step_words = (in_b_words - ko < 8) ? (in_b_words - ko) : 8;
        int step_padded = (step_words + 3) & ~3;
        int r = tid >> 1;
        int c4 = (tid & 1) << 2;
        if (c4 < step_padded) {
            if (aligned4) {
                if (bm + r < M) {
                    size_t off = (size_t)(bm + r) * total_in_words + g_x_off + ko + c4;
                    uint4 v3 = *reinterpret_cast<const uint4*>(&X3[off]);
                    uint4 v2 = *reinterpret_cast<const uint4*>(&X2[off]);
                    uint4 v1 = *reinterpret_cast<const uint4*>(&X1[off]);
                    uint4 v0 = *reinterpret_cast<const uint4*>(&X0[off]);
                    A3s[r][c4+0]=v3.x; A3s[r][c4+1]=v3.y; A3s[r][c4+2]=v3.z; A3s[r][c4+3]=v3.w;
                    A2s[r][c4+0]=v2.x; A2s[r][c4+1]=v2.y; A2s[r][c4+2]=v2.z; A2s[r][c4+3]=v2.w;
                    A1s[r][c4+0]=v1.x; A1s[r][c4+1]=v1.y; A1s[r][c4+2]=v1.z; A1s[r][c4+3]=v1.w;
                    A0s[r][c4+0]=v0.x; A0s[r][c4+1]=v0.y; A0s[r][c4+2]=v0.z; A0s[r][c4+3]=v0.w;
                } else {
                    A3s[r][c4+0]=A3s[r][c4+1]=A3s[r][c4+2]=A3s[r][c4+3]=0u;
                    A2s[r][c4+0]=A2s[r][c4+1]=A2s[r][c4+2]=A2s[r][c4+3]=0u;
                    A1s[r][c4+0]=A1s[r][c4+1]=A1s[r][c4+2]=A1s[r][c4+3]=0u;
                    A0s[r][c4+0]=A0s[r][c4+1]=A0s[r][c4+2]=A0s[r][c4+3]=0u;
                }
                if (bn + r < mid_b) {
                    size_t woff = g_w_off + (size_t)(bn + r) * in_b_words + ko + c4;
                    uint4 w1 = *reinterpret_cast<const uint4*>(&W1[woff]);
                    uint4 w0 = *reinterpret_cast<const uint4*>(&W0[woff]);
                    B1s[r][c4+0]=w1.x; B1s[r][c4+1]=w1.y; B1s[r][c4+2]=w1.z; B1s[r][c4+3]=w1.w;
                    B0s[r][c4+0]=w0.x; B0s[r][c4+1]=w0.y; B0s[r][c4+2]=w0.z; B0s[r][c4+3]=w0.w;
                } else {
                    B1s[r][c4+0]=B1s[r][c4+1]=B1s[r][c4+2]=B1s[r][c4+3]=0u;
                    B0s[r][c4+0]=B0s[r][c4+1]=B0s[r][c4+2]=B0s[r][c4+3]=0u;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int cw = c4 + u;
                    if (cw < step_words && (bm + r) < M) {
                        size_t off = (size_t)(bm + r) * total_in_words + g_x_off + ko + cw;
                        A3s[r][cw] = X3[off]; A2s[r][cw] = X2[off];
                        A1s[r][cw] = X1[off]; A0s[r][cw] = X0[off];
                    } else {
                        A3s[r][cw] = A2s[r][cw] = A1s[r][cw] = A0s[r][cw] = 0u;
                    }
                    if (cw < step_words && (bn + r) < mid_b) {
                        size_t woff = g_w_off + (size_t)(bn + r) * in_b_words + ko + cw;
                        B1s[r][cw] = W1[woff]; B0s[r][cw] = W0[woff];
                    } else {
                        B1s[r][cw] = B0s[r][cw] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        int ks_max = step_padded >> 2;
        for (int ks = 0; ks < ks_max; ++ks) {
            unsigned int a3[4], a2[4], a1[4], a0[4], b1[4], b0[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int rr = wy * 32 + i * 8 + group_id;
                a3[i] = A3s[rr][k_word]; a2[i] = A2s[rr][k_word];
                a1[i] = A1s[rr][k_word]; a0[i] = A0s[rr][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rr = wx * 32 + j * 8 + group_id;
                b1[j] = B1s[rr][k_word]; b0[j] = B0s[rr][k_word];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int t0, t1;
                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a3[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 4); acc[i][j][1] += (t1 << 4);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a3[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a2[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 3); acc[i][j][1] += (t1 << 3);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a2[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a1[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 2); acc[i][j][1] += (t1 << 2);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a0[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 1); acc[i][j][1] += (t1 << 1);

                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    int base_dot = 45 * (in_b_words * 32);
    int stride_m = G * mid_b;
    int g_off = g * mid_b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        float sc = step_x[r] * s_w;
        unsigned short* dst_row = Y1 + (size_t)r * stride_m + g_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            if (c0 < mid_b) {
                int d0 = base_dot - 2 * acc[i][j][0];
                int d1 = base_dot - 2 * acc[i][j][1];
                *reinterpret_cast<unsigned int*>(&dst_row[c0]) = f32x2_to_f16x2((float)d0 * sc, (float)d1 * sc);
            }
        }
    }
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int pack_xq_i8x4(const unsigned short* row, int mid_b, int mb, float inv_step) {
    unsigned int packed = 0u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float xn = f16_to_f32(row[g * mid_b + mb]) * inv_step;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 15) idx = 15;
        int q = (idx << 1) - 15; // {-15,-13,...,+15}
        packed |= ((unsigned int)(q & 0xff)) << (g << 3);
    }
    return (int)packed;
}

// FUSED Monarch B2 (dp4a) + Residual Add to R + RMSNorm(R, next_norm_w) + 4-bit RMS Pack -> X3..X0!
// Eliminates 2x separate rmsnorm_q4p_pack_k launches & 4x DRAM passes over R per layer!
extern "C" __global__ void monarch_b2_res_rmsq4_k(
    const unsigned short* __restrict__ Y1,
    const int* __restrict__ W2_dp4a,
    float s_w2,
    float* __restrict__ R,
    const float* __restrict__ next_nw,
    unsigned int* __restrict__ X3,
    unsigned int* __restrict__ X2,
    unsigned int* __restrict__ X1,
    unsigned int* __restrict__ X0,
    float* __restrict__ step_out,
    int M, int mid_b, int out_b, int G)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int total_in = mid_b * G;
    const unsigned short* row = Y1 + (size_t)m * total_in;
    const uint2* row4 = reinterpret_cast<const uint2*>(row);
    int total_in4 = total_in >> 2;

    float ss = 0.0f;
    for (int i = tid; i < total_in4; i += 128) {
        uint2 p = row4[i];
        float a = f16_to_f32((unsigned short)(p.x & 0xffffu));
        float b = f16_to_f32((unsigned short)(p.x >> 16));
        float c = f16_to_f32((unsigned short)(p.y & 0xffffu));
        float d = f16_to_f32((unsigned short)(p.y >> 16));
        ss += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)total_in + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float sc = exp2f(exp_f) * s_w2;
    float inv_step_in = exp2f(-exp_f);

    __shared__ int s_xq[1024];
    for (int mb = tid; mb < mid_b; mb += 128) {
        s_xq[mb] = pack_xq_i8x4(row, mid_b, mb, inv_step_in);
    }
    __syncthreads();

    int D = mid_b * out_b;
    int D4 = D >> 2;
    int ob4 = out_b >> 2;
    float inv_ob4 = 1.0f / (float)ob4;
    const int4* w4 = reinterpret_cast<const int4*>(W2_dp4a);
    float4* r4 = reinterpret_cast<float4*>(R + (size_t)m * D);
    const float4* nw4 = reinterpret_cast<const float4*>(next_nw);

    __shared__ float s_r[2048]; // max D=2048 -> 8 KB SMEM
    float4* sr4 = reinterpret_cast<float4*>(s_r);
    float ss_r = 0.0f;
    for (int i4 = tid; i4 < D4; i4 += 128) {
        int mb = (ob4 == 1) ? i4 : (int)((float)i4 * inv_ob4 + 1e-6f);
        if (ob4 > 1 && (mb + 1) * ob4 <= i4) mb++;
        int xp = s_xq[mb];
        int4 w = w4[i4];
        float4 prev = r4[i4];
        float4 nv = make_float4(
            prev.x + (float)dp4a_s32(xp, w.x, 0) * sc,
            prev.y + (float)dp4a_s32(xp, w.y, 0) * sc,
            prev.z + (float)dp4a_s32(xp, w.z, 0) * sc,
            prev.w + (float)dp4a_s32(xp, w.w, 0) * sc);
        r4[i4] = nv;
        sr4[i4] = nv;
        ss_r += nv.x*nv.x + nv.y*nv.y + nv.z*nv.z + nv.w*nv.w;
    }
    float inv_rms = rsqrtf(block_sum_128(ss_r) / (float)D + 1e-5f);

    float ss2 = 0.0f;
    for (int i4 = tid; i4 < D4; i4 += 128) {
        float4 v = sr4[i4];
        float4 w = nw4[i4];
        float4 y = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        sr4[i4] = y;
        ss2 += y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w;
    }
    float rms2 = sqrtf(block_sum_128(ss2) / (float)D + 1e-6f);
    float target2 = fmaxf(rms2 * 0.2f, 1e-6f);
    float exp2_f = rintf(log2f(target2));
    float step2 = exp2f(exp2_f);
    float inv_step2 = exp2f(-exp2_f);
    if (tid == 0) step_out[m] = step2;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int D_words = D >> 5;
    for (int w = wid; w < D_words; w += 4) {
        int c = (w << 5) + lane;
        float xn = s_r[c] * inv_step2;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 15) idx = 15;
        unsigned int b3 = __ballot_sync(0xffffffffu, (idx >> 3) & 1);
        unsigned int b2 = __ballot_sync(0xffffffffu, (idx >> 2) & 1);
        unsigned int b1 = __ballot_sync(0xffffffffu, (idx >> 1) & 1);
        unsigned int b0 = __ballot_sync(0xffffffffu, idx & 1);
        if (lane == 0) {
            size_t off = (size_t)m * D_words + w;
            X3[off] = b3; X2[off] = b2; X1[off] = b1; X0[off] = b0;
        }
    }
}

// Monarch B2 (dp4a): reading FP16 Y1[M, G, mid_b] -> adding to FP32 residual R
extern "C" __global__ void monarch_b2_f32_add_k(
    const unsigned short* __restrict__ Y1,
    const int* __restrict__ W2_dp4a,
    float s_w2,
    float* __restrict__ OUT,
    int M, int mid_b, int out_b, int G)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int total_in = mid_b * G;
    const unsigned short* row = Y1 + (size_t)m * total_in;
    const uint2* row4 = reinterpret_cast<const uint2*>(row);
    int total_in4 = total_in >> 2;

    float ss = 0.0f;
    for (int i = tid; i < total_in4; i += 128) {
        uint2 p = row4[i];
        float a = f16_to_f32((unsigned short)(p.x & 0xffffu));
        float b = f16_to_f32((unsigned short)(p.x >> 16));
        float c = f16_to_f32((unsigned short)(p.y & 0xffffu));
        float d = f16_to_f32((unsigned short)(p.y >> 16));
        ss += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)total_in + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float sc = exp2f(exp_f) * s_w2;
    float inv_step = exp2f(-exp_f);

    __shared__ int s_xq[1024];
    for (int mb = tid; mb < mid_b; mb += 128) {
        s_xq[mb] = pack_xq_i8x4(row, mid_b, mb, inv_step);
    }
    __syncthreads();

    int total_out4 = (mid_b * out_b) >> 2;
    int ob4 = out_b >> 2;
    float inv_ob4 = 1.0f / (float)ob4;
    const int4* w4 = reinterpret_cast<const int4*>(W2_dp4a);
    float4* out4 = reinterpret_cast<float4*>(OUT + (size_t)m * (mid_b * out_b));
    for (int i4 = tid; i4 < total_out4; i4 += 128) {
        int mb = (ob4 == 1) ? i4 : (int)((float)i4 * inv_ob4 + 1e-6f);
        if (ob4 > 1 && (mb + 1) * ob4 <= i4) mb++;
        int xp = s_xq[mb];
        int4 w = w4[i4];
        float4 prev = out4[i4];
        out4[i4] = make_float4(
            prev.x + (float)dp4a_s32(xp, w.x, 0) * sc,
            prev.y + (float)dp4a_s32(xp, w.y, 0) * sc,
            prev.z + (float)dp4a_s32(xp, w.z, 0) * sc,
            prev.w + (float)dp4a_s32(xp, w.w, 0) * sc);
    }
}

// Monarch B2 (dp4a): reading FP16 Y1[M, G, mid_b] -> writing FP16 QKV
extern "C" __global__ void monarch_b2_f16_k(
    const unsigned short* __restrict__ Y1,
    const int* __restrict__ W2_dp4a,
    float s_w2,
    unsigned short* __restrict__ OUT,
    int M, int mid_b, int out_b, int G)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int total_in = mid_b * G;
    const unsigned short* row = Y1 + (size_t)m * total_in;
    const uint2* row4 = reinterpret_cast<const uint2*>(row);
    int total_in4 = total_in >> 2;

    float ss = 0.0f;
    for (int i = tid; i < total_in4; i += 128) {
        uint2 p = row4[i];
        float a = f16_to_f32((unsigned short)(p.x & 0xffffu));
        float b = f16_to_f32((unsigned short)(p.x >> 16));
        float c = f16_to_f32((unsigned short)(p.y & 0xffffu));
        float d = f16_to_f32((unsigned short)(p.y >> 16));
        ss += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)total_in + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float sc = exp2f(exp_f) * s_w2;
    float inv_step = exp2f(-exp_f);

    __shared__ int s_xq[1024];
    for (int mb = tid; mb < mid_b; mb += 128) {
        s_xq[mb] = pack_xq_i8x4(row, mid_b, mb, inv_step);
    }
    __syncthreads();

    int total_out4 = (mid_b * out_b) >> 2;
    int ob4 = out_b >> 2;
    float inv_ob4 = 1.0f / (float)ob4;
    const int4* w4 = reinterpret_cast<const int4*>(W2_dp4a);
    uint2* out4 = reinterpret_cast<uint2*>(OUT + (size_t)m * (mid_b * out_b));
    for (int i4 = tid; i4 < total_out4; i4 += 128) {
        int mb = (ob4 == 1) ? i4 : (int)((float)i4 * inv_ob4 + 1e-6f);
        if (ob4 > 1 && (mb + 1) * ob4 <= i4) mb++;
        int xp = s_xq[mb];
        int4 w = w4[i4];
        float y0 = (float)dp4a_s32(xp, w.x, 0) * sc;
        float y1 = (float)dp4a_s32(xp, w.y, 0) * sc;
        float y2 = (float)dp4a_s32(xp, w.z, 0) * sc;
        float y3 = (float)dp4a_s32(xp, w.w, 0) * sc;
        out4[i4] = make_uint2(f32x2_to_f16x2(y0, y1), f32x2_to_f16x2(y2, y3));
    }
}

// FUSED 256-thread dp4a up12.B2 + SiLU(u1)*u2 + half SMEM + 4-bit RMS pack!
extern "C" __global__ void monarch_up_b2_silu_q4p_k(
    const unsigned short* __restrict__ Y1,
    const int* __restrict__ W2_dp4a,
    float s_w2,
    unsigned int* __restrict__ H3,
    unsigned int* __restrict__ H2,
    unsigned int* __restrict__ H1,
    unsigned int* __restrict__ H0,
    float* __restrict__ step_out,
    int M, int mid_b, int out_b, int G)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    int total_in = mid_b * G;
    const unsigned short* row = Y1 + (size_t)m * total_in;
    const uint2* row4 = reinterpret_cast<const uint2*>(row);
    int total_in4 = total_in >> 2;

    float ss = 0.0f;
    for (int i = tid; i < total_in4; i += 256) {
        uint2 p = row4[i];
        float a = f16_to_f32((unsigned short)(p.x & 0xffffu));
        float b = f16_to_f32((unsigned short)(p.x >> 16));
        float c = f16_to_f32((unsigned short)(p.y & 0xffffu));
        float d = f16_to_f32((unsigned short)(p.y >> 16));
        ss += a*a + b*b + c*c + d*d;
    }
    float rms = sqrtf(block_sum_256(ss) / (float)total_in + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float sc = exp2f(exp_f) * s_w2;
    float inv_step_in = exp2f(-exp_f);

    __shared__ int s_xq[1024];
    for (int mb = tid; mb < mid_b; mb += 256) {
        s_xq[mb] = pack_xq_i8x4(row, mid_b, mb, inv_step_in);
    }
    __syncthreads();

    __shared__ unsigned short s_h[4608]; // 9 KB
    int MLP = (mid_b * out_b) >> 1;
    int MLP4 = MLP >> 2;
    int half_mb = mid_b >> 1;
    int ob4 = out_b >> 2;
    float inv_ob4 = 1.0f / (float)ob4;
    const int4* w4 = reinterpret_cast<const int4*>(W2_dp4a);
    uint2* sh4 = reinterpret_cast<uint2*>(s_h);

    float ss_h = 0.0f;
    for (int i4 = tid; i4 < MLP4; i4 += 256) {
        int mb = (int)((float)i4 * inv_ob4 + 1e-6f);
        if ((mb + 1) * ob4 <= i4) mb++;
        int xp1 = s_xq[mb];
        int xp2 = s_xq[mb + half_mb];
        int4 wa = w4[i4];
        int4 wb = w4[i4 + MLP4];

        float u1_0 = (float)dp4a_s32(xp1, wa.x, 0) * sc;
        float u2_0 = (float)dp4a_s32(xp2, wb.x, 0) * sc;
        float v0   = (u1_0 / (1.0f + __expf(-u1_0))) * u2_0;

        float u1_1 = (float)dp4a_s32(xp1, wa.y, 0) * sc;
        float u2_1 = (float)dp4a_s32(xp2, wb.y, 0) * sc;
        float v1   = (u1_1 / (1.0f + __expf(-u1_1))) * u2_1;

        float u1_2 = (float)dp4a_s32(xp1, wa.z, 0) * sc;
        float u2_2 = (float)dp4a_s32(xp2, wb.z, 0) * sc;
        float v2   = (u1_2 / (1.0f + __expf(-u1_2))) * u2_2;

        float u1_3 = (float)dp4a_s32(xp1, wa.w, 0) * sc;
        float u2_3 = (float)dp4a_s32(xp2, wb.w, 0) * sc;
        float v3   = (u1_3 / (1.0f + __expf(-u1_3))) * u2_3;

        sh4[i4] = make_uint2(f32x2_to_f16x2(v0, v1), f32x2_to_f16x2(v2, v3));
        ss_h += v0*v0 + v1*v1 + v2*v2 + v3*v3;
    }
    float rms_h = sqrtf(block_sum_256(ss_h) / (float)MLP + 1e-6f);
    float target_h = fmaxf(rms_h * 0.2f, 1e-6f);
    float exp_h = rintf(log2f(target_h));
    float step_h = exp2f(exp_h);
    float inv_step_h = exp2f(-exp_h);
    if (tid == 0) step_out[m] = step_h;

    int lane = tid & 31;
    int wid  = tid >> 5; // 0..7
    int M_words = MLP >> 5;
    for (int w = wid; w < M_words; w += 8) {
        int c = (w << 5) + lane;
        float xn = f16_to_f32(s_h[c]) * inv_step_h;
        int idx = (int)floorf((xn + 16.0f) * 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 15) idx = 15;
        unsigned int b3 = __ballot_sync(0xffffffffu, (idx >> 3) & 1);
        unsigned int b2 = __ballot_sync(0xffffffffu, (idx >> 2) & 1);
        unsigned int b1 = __ballot_sync(0xffffffffu, (idx >> 1) & 1);
        unsigned int b0 = __ballot_sync(0xffffffffu, idx & 1);
        if (lane == 0) {
            size_t off = (size_t)m * M_words + w;
            H3[off] = b3; H2[off] = b2; H1[off] = b1; H0[off] = b0;
        }
    }
}

extern "C" __global__ void bmma_w2a4_k(
    const unsigned int* __restrict__ X3,
    const unsigned int* __restrict__ X2,
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const float* __restrict__ step_x,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    float s_w,
    const float* __restrict__ bias,
    float* __restrict__ OUT,
    int M, int N, int K_words, int add_res)
{
    __shared__ unsigned int A3s[64][9];
    __shared__ unsigned int A2s[64][9];
    __shared__ unsigned int A1s[64][9];
    __shared__ unsigned int A0s[64][9];
    __shared__ unsigned int B1s[64][9];
    __shared__ unsigned int B0s[64][9];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    int acc[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = 0;
            acc[i][j][1] = 0;
        }

    int group_id = lane >> 2;
    int thread_k = lane & 3;
    int K_bits = K_words * 32;

    for (int ko = 0; ko < K_words; ko += 8) {
        int step_words = (K_words - ko < 8) ? (K_words - ko) : 8;
        int r = tid >> 1;
        int c4 = (tid & 1) << 2;
        if (c4 < step_words) {
            if (bm + r < M) {
                size_t off = (size_t)(bm + r) * K_words + ko + c4;
                uint4 v3 = *reinterpret_cast<const uint4*>(&X3[off]);
                uint4 v2 = *reinterpret_cast<const uint4*>(&X2[off]);
                uint4 v1 = *reinterpret_cast<const uint4*>(&X1[off]);
                uint4 v0 = *reinterpret_cast<const uint4*>(&X0[off]);
                A3s[r][c4+0]=v3.x; A3s[r][c4+1]=v3.y; A3s[r][c4+2]=v3.z; A3s[r][c4+3]=v3.w;
                A2s[r][c4+0]=v2.x; A2s[r][c4+1]=v2.y; A2s[r][c4+2]=v2.z; A2s[r][c4+3]=v2.w;
                A1s[r][c4+0]=v1.x; A1s[r][c4+1]=v1.y; A1s[r][c4+2]=v1.z; A1s[r][c4+3]=v1.w;
                A0s[r][c4+0]=v0.x; A0s[r][c4+1]=v0.y; A0s[r][c4+2]=v0.z; A0s[r][c4+3]=v0.w;
            } else {
                A3s[r][c4+0]=A3s[r][c4+1]=A3s[r][c4+2]=A3s[r][c4+3]=0;
                A2s[r][c4+0]=A2s[r][c4+1]=A2s[r][c4+2]=A2s[r][c4+3]=0;
                A1s[r][c4+0]=A1s[r][c4+1]=A1s[r][c4+2]=A1s[r][c4+3]=0;
                A0s[r][c4+0]=A0s[r][c4+1]=A0s[r][c4+2]=A0s[r][c4+3]=0;
            }
            if (bn + r < N) {
                size_t off = (size_t)(bn + r) * K_words + ko + c4;
                uint4 w1 = *reinterpret_cast<const uint4*>(&W1[off]);
                uint4 w0 = *reinterpret_cast<const uint4*>(&W0[off]);
                B1s[r][c4+0]=w1.x; B1s[r][c4+1]=w1.y; B1s[r][c4+2]=w1.z; B1s[r][c4+3]=w1.w;
                B0s[r][c4+0]=w0.x; B0s[r][c4+1]=w0.y; B0s[r][c4+2]=w0.z; B0s[r][c4+3]=w0.w;
            } else {
                B1s[r][c4+0]=B1s[r][c4+1]=B1s[r][c4+2]=B1s[r][c4+3]=0;
                B0s[r][c4+0]=B0s[r][c4+1]=B0s[r][c4+2]=B0s[r][c4+3]=0;
            }
        }
        __syncthreads();

        int ks_max = step_words >> 2;
        for (int ks = 0; ks < ks_max; ++ks) {
            unsigned int a3[4], a2[4], a1[4], a0[4], b1[4], b0[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int rr = wy * 32 + i * 8 + group_id;
                a3[i] = A3s[rr][k_word]; a2[i] = A2s[rr][k_word];
                a1[i] = A1s[rr][k_word]; a0[i] = A0s[rr][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rr = wx * 32 + j * 8 + group_id;
                b1[j] = B1s[rr][k_word]; b0[j] = B0s[rr][k_word];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int t0, t1;
                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a3[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 4); acc[i][j][1] += (t1 << 4);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a3[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a2[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 3); acc[i][j][1] += (t1 << 3);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a2[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a1[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 2); acc[i][j][1] += (t1 << 2);

                    t0 = 0; t1 = 0;
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(t0), "+r"(t1) : "r"(a0[i]), "r"(b1[j]));
                    acc[i][j][0] += (t0 << 1); acc[i][j][1] += (t1 << 1);

                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    int base_dot = 45 * K_bits;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        float sc = step_x[r] * s_w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            if (c0 < N) {
                int d0 = base_dot - 2 * acc[i][j][0];
                int d1 = base_dot - 2 * acc[i][j][1];
                float y0 = (float)d0 * sc;
                float y1 = (float)d1 * sc;
                if (bias != nullptr) {
                    y0 += bias[c0];
                    y1 += bias[c0 + 1];
                }
                size_t off = (size_t)r * N + c0;
                if (add_res) {
                    OUT[off]     += y0;
                    OUT[off + 1] += y1;
                } else {
                    OUT[off]     = y0;
                    OUT[off + 1] = y1;
                }
            }
        }
    }
}

// Ultra-fast Turing FP16 Tensor Core (m16n8k8) Causal Attention for T <= 32, DH = 64!
// 2 warps (64 threads) per (b,h) block, ~8.8 KB SMEM -> 100% SM occupancy on T4!
// Entire Q*K^T (32 mmas) + register softmax + P*V (32 mmas) runs on Tensor Cores!
extern "C" __global__ void attn_v7_tc_k(
    const unsigned short* __restrict__ QKV,
    const float* __restrict__ pos_bias,
    unsigned short* __restrict__ CTX,
    int B, int T, int H, int DH, int max_t)
{
    int bh = blockIdx.x;
    int b  = bh / H;
    int h  = bh - b * H;
    int D  = H * DH;
    int stride_tok = 3 * D;
    float inv_sqrt_dh = rsqrtf((float)DH);

    __shared__ unsigned short s_K[32][64];  // 4096 B
    __shared__ unsigned short s_VT[64][34]; // 4352 B (padded to avoid bank conflicts!)
    __shared__ float s_pb[32];              // 128 B

    int tid  = threadIdx.x; // 0..63
    int wid  = tid >> 5;    // 0 or 1
    int lane = tid & 31;    // 0..31
    int gid  = lane >> 2;   // 0..7
    int tid4 = lane & 3;    // 0..3

    if (tid < T) s_pb[tid] = pos_bias[h * max_t + tid];

    // 2 warps cooperatively load K[0..31][0..63] and V^T[0..63][0..31]
    for (int t = wid; t < 32; t += 2) {
        if (t < T) {
            const unsigned int* k_u32 = reinterpret_cast<const unsigned int*>(QKV + ((size_t)(b * T + t) * stride_tok) + D + h * DH);
            const unsigned int* v_u32 = k_u32 + (D >> 1);
            reinterpret_cast<unsigned int*>(s_K[t])[lane] = k_u32[lane];
            unsigned int vp = v_u32[lane];
            s_VT[lane * 2    ][t] = (unsigned short)(vp & 0xffffu);
            s_VT[lane * 2 + 1][t] = (unsigned short)(vp >> 16);
        } else {
            reinterpret_cast<unsigned int*>(s_K[t])[lane] = 0u;
            s_VT[lane * 2    ][t] = 0u;
            s_VT[lane * 2 + 1][t] = 0u;
        }
    }
    __syncthreads();

    int q_base = wid * 16;
    if (q_base >= T) return;
    int r0 = q_base + gid;
    int r1 = q_base + gid + 8;

    const unsigned int* q0_u32 = (r0 < T) ? reinterpret_cast<const unsigned int*>(QKV + ((size_t)(b * T + r0) * stride_tok) + h * DH) : nullptr;
    const unsigned int* q1_u32 = (r1 < T) ? reinterpret_cast<const unsigned int*>(QKV + ((size_t)(b * T + r1) * stride_tok) + h * DH) : nullptr;

    // 1. Q [16, 64] x K^T [64, 32] -> S[4][4] (32 m16n8k8 Tensor Core ops!)
    float S[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int col_u32 = kt * 4 + tid4; // 2 halves per u32 -> k = kt*8 + tid4*2
        unsigned int a0 = q0_u32 ? q0_u32[col_u32] : 0u;
        unsigned int a1 = q1_u32 ? q1_u32[col_u32] : 0u;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int b0 = reinterpret_cast<const unsigned int*>(s_K[nt * 8 + gid])[col_u32];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(S[nt][0]), "+f"(S[nt][1]), "+f"(S[nt][2]), "+f"(S[nt][3])
                : "r"(a0), "r"(a1), "r"(b0));
        }
    }

    // 2. Causal mask + pos_bias + register softmax across tid4=0..3!
    float m0 = -1e30f, m1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = nt * 8 + tid4 * 2;
        int c1 = c0 + 1;
        S[nt][0] = (r0 < T && c0 <= r0) ? (S[nt][0] * inv_sqrt_dh + s_pb[r0 - c0]) : -1e30f;
        S[nt][1] = (r0 < T && c1 <= r0) ? (S[nt][1] * inv_sqrt_dh + s_pb[r0 - c1]) : -1e30f;
        S[nt][2] = (r1 < T && c0 <= r1) ? (S[nt][2] * inv_sqrt_dh + s_pb[r1 - c0]) : -1e30f;
        S[nt][3] = (r1 < T && c1 <= r1) ? (S[nt][3] * inv_sqrt_dh + s_pb[r1 - c1]) : -1e30f;
        m0 = fmaxf(m0, fmaxf(S[nt][0], S[nt][1]));
        m1 = fmaxf(m1, fmaxf(S[nt][2], S[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = nt * 8 + tid4 * 2;
        int c1 = c0 + 1;
        S[nt][0] = (r0 < T && c0 <= r0) ? __expf(S[nt][0] - m0) : 0.0f;
        S[nt][1] = (r0 < T && c1 <= r0) ? __expf(S[nt][1] - m0) : 0.0f;
        S[nt][2] = (r1 < T && c0 <= r1) ? __expf(S[nt][2] - m1) : 0.0f;
        S[nt][3] = (r1 < T && c1 <= r1) ? __expf(S[nt][3] - m1) : 0.0f;
        l0 += S[nt][0] + S[nt][1];
        l1 += S[nt][2] + S[nt][3];
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    unsigned int pa0[4], pa1[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        pa0[nt] = f32x2_to_f16x2(S[nt][0] * inv_l0, S[nt][1] * inv_l0);
        pa1[nt] = f32x2_to_f16x2(S[nt][2] * inv_l1, S[nt][3] * inv_l1);
    }

    // 3. P [16, 32] x V [32, 64] -> CTX (32 m16n8k8 Tensor Core ops!)
    unsigned int* out0_u32 = (r0 < T) ? reinterpret_cast<unsigned int*>(CTX + (size_t)(b * T + r0) * D + h * DH) : nullptr;
    unsigned int* out1_u32 = (r1 < T) ? reinterpret_cast<unsigned int*>(CTX + (size_t)(b * T + r1) * D + h * DH) : nullptr;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        int d_row = nt * 8 + gid;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            unsigned int b0 = reinterpret_cast<const unsigned int*>(s_VT[d_row])[kt * 4 + tid4];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(o0), "+f"(o1), "+f"(o2), "+f"(o3)
                : "r"(pa0[kt]), "r"(pa1[kt]), "r"(b0));
        }
        int out_u32_idx = nt * 4 + tid4;
        if (out0_u32) out0_u32[out_u32_idx] = f32x2_to_f16x2(o0, o1);
        if (out1_u32) out1_u32[out_u32_idx] = f32x2_to_f16x2(o2, o3);
    }
}

// Ultra-fast Half-SMEM Causal Attention (fallback for T > 32):
// - 8 warps (256 threads) per (b, h) block
// - Dynamic half SMEM: ONLY 8 KB for T=32 -> 4-6 blocks/SM (vs 1 block/SM before!)
// - Parallel 32-lane __expf softmax for T <= 32 (ONE single __expf cycle per query instead of 32 sequential __expf calls!)
extern "C" __global__ void attn_v7_smem_k(
    const unsigned short* __restrict__ QKV,
    const float* __restrict__ pos_bias,
    unsigned short* __restrict__ CTX,
    int B, int T, int H, int DH, int max_t)
{
    int bh = blockIdx.x;
    int b  = bh / H;
    int h  = bh - b * H;
    int D  = H * DH;
    int stride_tok = 3 * D;
    float inv_sqrt_dh = rsqrtf((float)DH);

    extern __shared__ unsigned short smem[];
    // Layout: s_K[T][64], s_V[T][64], then s_pb[T] as float
    unsigned short* s_K = smem;
    unsigned short* s_V = smem + T * 64;
    float* s_pb = reinterpret_cast<float*>(smem + 2 * T * 64);

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    if (tid < T) s_pb[tid] = pos_bias[h * max_t + tid];

    // 8 warps cooperatively load K[0..T-1] and V[0..T-1] via 32-bit uint (2 halves/lane = 64 halves/warp!)
    for (int t = wid; t < T; t += 8) {
        const unsigned int* k_u32 = reinterpret_cast<const unsigned int*>(QKV + ((size_t)(b * T + t) * stride_tok) + D + h * DH);
        const unsigned int* v_u32 = k_u32 + (D >> 1);
        reinterpret_cast<unsigned int*>(s_K + t * 64)[lane] = k_u32[lane];
        reinterpret_cast<unsigned int*>(s_V + t * 64)[lane] = v_u32[lane];
    }
    __syncthreads();

    // Each of 8 warps handles queries i = wid, wid+8, ...
    for (int i = wid; i < T; i += 8) {
        const unsigned int* q_u32 = reinterpret_cast<const unsigned int*>(QKV + ((size_t)(b * T + i) * stride_tok) + h * DH);
        unsigned int q_pack = q_u32[lane];
        float q0 = f16_to_f32((unsigned short)(q_pack & 0xffffu));
        float q1 = f16_to_f32((unsigned short)(q_pack >> 16));

        if (T <= 32) {
            // Fast path: store score[j] in lane j -> ONE parallel __expf across all 32 lanes!
            float my_score = -1e30f;
            for (int j = 0; j <= i; ++j) {
                unsigned int k_pack = reinterpret_cast<const unsigned int*>(s_K + j * 64)[lane];
                float dot = q0 * f16_to_f32((unsigned short)(k_pack & 0xffffu))
                          + q1 * f16_to_f32((unsigned short)(k_pack >> 16));
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
                float sc = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_dh + s_pb[i - j];
                if (lane == j) my_score = sc;
            }
            // Parallel warp max
            float m_i = my_score;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) m_i = fmaxf(m_i, __shfl_xor_sync(0xffffffffu, m_i, s));
            // ONE single parallel __expf instruction!
            float p = (lane <= i) ? __expf(my_score - m_i) : 0.0f;
            float l_i = p;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) l_i += __shfl_xor_sync(0xffffffffu, l_i, s);
            float w_lane = p / l_i;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float w = __shfl_sync(0xffffffffu, w_lane, j);
                unsigned int v_pack = reinterpret_cast<const unsigned int*>(s_V + j * 64)[lane];
                acc0 += w * f16_to_f32((unsigned short)(v_pack & 0xffffu));
                acc1 += w * f16_to_f32((unsigned short)(v_pack >> 16));
            }
            unsigned int* out_u32 = reinterpret_cast<unsigned int*>(CTX + (size_t)(b * T + i) * D + h * DH);
            out_u32[lane] = f32x2_to_f16x2(acc0, acc1);
        } else {
            // General T > 32 online softmax path
            float m_i = -1e30f, l_i = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
            for (int j = 0; j <= i; ++j) {
                unsigned int k_pack = reinterpret_cast<const unsigned int*>(s_K + j * 64)[lane];
                float dot = q0 * f16_to_f32((unsigned short)(k_pack & 0xffffu))
                          + q1 * f16_to_f32((unsigned short)(k_pack >> 16));
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
                float sc = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_dh + s_pb[i - j];
                float m_new = fmaxf(m_i, sc);
                float alpha = __expf(m_i - m_new);
                float p     = __expf(sc - m_new);
                l_i = l_i * alpha + p;
                unsigned int v_pack = reinterpret_cast<const unsigned int*>(s_V + j * 64)[lane];
                acc0 = acc0 * alpha + p * f16_to_f32((unsigned short)(v_pack & 0xffffu));
                acc1 = acc1 * alpha + p * f16_to_f32((unsigned short)(v_pack >> 16));
                m_i = m_new;
            }
            float inv_l = 1.0f / l_i;
            unsigned int* out_u32 = reinterpret_cast<unsigned int*>(CTX + (size_t)(b * T + i) * D + h * DH);
            out_u32[lane] = f32x2_to_f16x2(acc0 * inv_l, acc1 * inv_l);
        }
    }
}
)CUDA";

struct MonarchProj {
    int in_f, out_f, G, in_b_words, mid_b, out_b;
    unsigned int *w1_p1, *w1_p0;
    int *w2_dp4a;
    float s1, s2;
};

struct LayerV7 {
    float *n1, *n2, *pb;
    MonarchProj qkv, o, up, dn;
};

struct BinLMV7Engine {
    int V, D, L, H, DH, MLP, G, max_t, max_M;
    unsigned int *emb_p1, *emb_p0;
    float emb_s;
    float *nf_w;
    unsigned int *hd_w1, *hd_w0;
    float hd_s;
    float *hd_b;
    std::vector<LayerV7> layers;

    int *d_ids;
    float *d_R, *d_logits, *d_step;
    unsigned short *d_QKV, *d_CTX, *d_Y1;
    unsigned int *d_X3, *d_X2, *d_X1, *d_X0;
    unsigned int *d_H3, *d_H2, *d_H1, *d_H0;

    CUmodule mod;
    CUfunction f_emb, f_rmsq4, f_f16q4, f_b1, f_b2_add, f_b2_res_rms, f_b2_f16, f_up_silu, f_bmma, f_attn, f_attn_tc;
};

static unsigned int* upload_u32(const unsigned int* h, size_t n) {
    unsigned int* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(unsigned int)));
    CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(unsigned int), cudaMemcpyHostToDevice));
    return d;
}
static unsigned char* upload_u8(const unsigned char* h, size_t n) {
    unsigned char* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(unsigned char)));
    CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(unsigned char), cudaMemcpyHostToDevice));
    return d;
}
static float* upload_f32(const float* h, size_t n) {
    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static MonarchProj make_proj(int in_f, int out_f, int G,
                             const unsigned int* w1_p1, const unsigned int* w1_p0, float s1,
                             const unsigned char* w2_p1, const unsigned char* w2_p0, float s2) {
    MonarchProj p;
    p.in_f = in_f; p.out_f = out_f; p.G = G;
    int in_b = in_f / G;
    p.in_b_words = in_b / 32;
    p.mid_b = (in_f < out_f ? in_f : out_f) / G;
    p.out_b = out_f / p.mid_b;
    p.w1_p1 = upload_u32(w1_p1, (size_t)G * p.mid_b * p.in_b_words);
    p.w1_p0 = upload_u32(w1_p0, (size_t)G * p.mid_b * p.in_b_words);
    size_t n2 = (size_t)p.mid_b * p.out_b;
    std::vector<int> h_dp4a(n2);
    for (size_t i = 0; i < n2; ++i) {
        unsigned int packed = 0u;
        for (int g = 0; g < 4; ++g) {
            int b1 = ((w2_p1[i] >> g) & 1u) ? 1 : -1;
            int b0 = ((w2_p0[i] >> g) & 1u) ? 1 : -1;
            int wv = 2 * b1 + b0; // {-3,-1,+1,+3}
            packed |= ((unsigned int)(wv & 0xff)) << (g << 3);
        }
        h_dp4a[i] = (int)packed;
    }
    CHECK_CUDA(cudaMalloc(&p.w2_dp4a, n2 * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(p.w2_dp4a, h_dp4a.data(), n2 * sizeof(int), cudaMemcpyHostToDevice));
    p.s1 = s1; p.s2 = s2;
    return p;
}

static void launch_b1(BinLMV7Engine* e, MonarchProj& p,
                      unsigned int* X3, unsigned int* X2, unsigned int* X1, unsigned int* X0, int M) {
    int gm = (M + 63) / 64;
    int gn = (p.mid_b + 63) / 64;
    int G = p.G, mid_b = p.mid_b, in_b_words = p.in_b_words;
    float s1 = p.s1;
    void* args1[] = {&X3, &X2, &X1, &X0, &e->d_step, &p.w1_p1, &p.w1_p0, &s1, &e->d_Y1, &M, &G, &mid_b, &in_b_words};
    CHECK_CU(cuLaunchKernel(e->f_b1, gn, gm, G, 128, 1, 1, 0, nullptr, args1, nullptr));
}

extern "C" {

void* binlm_v7_create(
    int V, int D, int L, int H, int MLP, int G, int max_t, int max_M,
    const unsigned int* emb_p1, const unsigned int* emb_p0, float emb_s,
    const float* nf_w,
    const unsigned int* hd_w1, const unsigned int* hd_w0, float hd_s, const float* hd_b)
{
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CU(cuInit(0));
    auto* e = new BinLMV7Engine();
    e->V = V; e->D = D; e->L = L; e->H = H; e->DH = D / H; e->MLP = MLP; e->G = G;
    e->max_t = max_t; e->max_M = max_M;
    e->layers.resize(L);

    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, BINLM_V7_KERNELS, "binlm_v7.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=compute_75"};
    nvrtcResult res = nvrtcCompileProgram(prog, 1, opts);
    if (res != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::vector<char> log(log_sz);
        nvrtcGetProgramLog(prog, log.data());
        fprintf(stderr, "NVRTC log:\n%s\n", log.data());
        exit(1);
    }
    size_t ptx_sz = 0;
    CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
    std::vector<char> ptx(ptx_sz);
    CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
    nvrtcDestroyProgram(&prog);

    CHECK_CU(cuModuleLoadData(&e->mod, ptx.data()));
    CHECK_CU(cuModuleGetFunction(&e->f_emb,     e->mod, "emb_v7_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_rmsq4,   e->mod, "rmsnorm_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_f16q4,   e->mod, "f16_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b1,      e->mod, "bmma_monarch_b1_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b2_add,     e->mod, "monarch_b2_f32_add_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b2_res_rms, e->mod, "monarch_b2_res_rmsq4_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b2_f16,  e->mod, "monarch_b2_f16_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_up_silu, e->mod, "monarch_up_b2_silu_q4p_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_bmma,    e->mod, "bmma_w2a4_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_attn,    e->mod, "attn_v7_smem_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_attn_tc, e->mod, "attn_v7_tc_k"));

    int D_words = D / 32;
    int M_words = MLP / 32;
    e->emb_p1 = upload_u32(emb_p1, (size_t)V * D_words);
    e->emb_p0 = upload_u32(emb_p0, (size_t)V * D_words);
    e->emb_s  = emb_s;
    e->nf_w   = upload_f32(nf_w, D);
    e->hd_w1  = upload_u32(hd_w1, (size_t)V * D_words);
    e->hd_w0  = upload_u32(hd_w0, (size_t)V * D_words);
    e->hd_s   = hd_s;
    e->hd_b   = upload_f32(hd_b, V);

    CHECK_CUDA(cudaMalloc(&e->d_ids,    (size_t)max_M * 4));
    CHECK_CUDA(cudaMalloc(&e->d_R,      (size_t)max_M * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_QKV,    (size_t)max_M * 3 * D * 2)); // FP16!
    CHECK_CUDA(cudaMalloc(&e->d_CTX,    (size_t)max_M * D * 2));     // FP16!
    CHECK_CUDA(cudaMalloc(&e->d_Y1,     (size_t)max_M * D * 2));     // FP16!
    CHECK_CUDA(cudaMalloc(&e->d_logits, (size_t)max_M * V * 4));
    CHECK_CUDA(cudaMalloc(&e->d_step,   (size_t)max_M * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X3,     (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X2,     (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X1,     (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X0,     (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H3,     (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H2,     (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H1,     (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H0,     (size_t)max_M * M_words * 4));
    return e;
}

void binlm_v7_set_layer(
    void* handle, int l,
    const float* n1, const float* n2, const float* pb,
    const unsigned int* qkv_w1_p1, const unsigned int* qkv_w1_p0, float qkv_s1,
    const unsigned char* qkv_w2_p1, const unsigned char* qkv_w2_p0, float qkv_s2,
    const unsigned int* o_w1_p1, const unsigned int* o_w1_p0, float o_s1,
    const unsigned char* o_w2_p1, const unsigned char* o_w2_p0, float o_s2,
    const unsigned int* up_w1_p1, const unsigned int* up_w1_p0, float up_s1,
    const unsigned char* up_w2_p1, const unsigned char* up_w2_p0, float up_s2,
    const unsigned int* dn_w1_p1, const unsigned int* dn_w1_p0, float dn_s1,
    const unsigned char* dn_w2_p1, const unsigned char* dn_w2_p0, float dn_s2)
{
    auto* e = (BinLMV7Engine*)handle;
    auto& ly = e->layers[l];
    ly.n1 = upload_f32(n1, e->D);
    ly.n2 = upload_f32(n2, e->D);
    ly.pb = upload_f32(pb, (size_t)e->H * e->max_t);
    ly.qkv = make_proj(e->D, 3 * e->D, e->G, qkv_w1_p1, qkv_w1_p0, qkv_s1, qkv_w2_p1, qkv_w2_p0, qkv_s2);
    ly.o   = make_proj(e->D, e->D,     e->G, o_w1_p1,   o_w1_p0,   o_s1,   o_w2_p1,   o_w2_p0,   o_s2);
    ly.up  = make_proj(e->D, 2*e->MLP, e->G, up_w1_p1,  up_w1_p0,  up_s1,  up_w2_p1,  up_w2_p0,  up_s2);
    ly.dn  = make_proj(e->MLP, e->D,   e->G, dn_w1_p1,  dn_w1_p0,  dn_s1,  dn_w2_p1,  dn_w2_p0,  dn_s2);
}

static void run_forward_device(BinLMV7Engine* e, int B, int T) {
    int M = B * T;
    int D = e->D, V = e->V, H = e->H, DH = e->DH, max_t = e->max_t;
    int D_words = D / 32;
    int zero = 0;
    unsigned int attn_smem = (unsigned int)(2 * T * 64 * 2 + T * 4);

    {
        int total = M * D;
        void* args[] = {&e->emb_p1, &e->emb_p0, &e->emb_s, &e->d_ids, &e->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }
    // Only ONE initial RMSNorm+pack before layer 0; every subsequent RMSNorm+pack is fused into o.B2 / dn.B2!
    {
        void* args[] = {&e->d_R, &e->layers[0].n1, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    }

    for (int l = 0; l < e->L; ++l) {
        auto& ly = e->layers[l];
        launch_b1(e, ly.qkv, e->d_X3, e->d_X2, e->d_X1, e->d_X0, M);
        {
            int G = ly.qkv.G, mid_b = ly.qkv.mid_b, out_b = ly.qkv.out_b; float s2 = ly.qkv.s2;
            void* args[] = {&e->d_Y1, &ly.qkv.w2_dp4a, &s2, &e->d_QKV, &M, &mid_b, &out_b, &G};
            CHECK_CU(cuLaunchKernel(e->f_b2_f16, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&e->d_QKV, &ly.pb, &e->d_CTX, &B, &T, &H, &DH, &max_t};
            if (T <= 32 && DH == 64) {
                CHECK_CU(cuLaunchKernel(e->f_attn_tc, B * H, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr));
            } else {
                CHECK_CU(cuLaunchKernel(e->f_attn, B * H, 1, 1, 256, 1, 1, attn_smem, nullptr, args, nullptr));
            }
        }
        {
            void* args[] = {&e->d_CTX, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_f16q4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_b1(e, ly.o, e->d_X3, e->d_X2, e->d_X1, e->d_X0, M);
        // FUSED o.B2 + R add + n2 RMSNorm + q4p_pack -> X3..X0!
        {
            int G = ly.o.G, mid_b = ly.o.mid_b, out_b = ly.o.out_b; float s2 = ly.o.s2;
            void* args[] = {&e->d_Y1, &ly.o.w2_dp4a, &s2, &e->d_R, &ly.n2,
                            &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &mid_b, &out_b, &G};
            CHECK_CU(cuLaunchKernel(e->f_b2_res_rms, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_b1(e, ly.up, e->d_X3, e->d_X2, e->d_X1, e->d_X0, M);
        {
            int G = ly.up.G, mid_b = ly.up.mid_b, out_b = ly.up.out_b; float s2 = ly.up.s2;
            void* args[] = {&e->d_Y1, &ly.up.w2_dp4a, &s2,
                            &e->d_H3, &e->d_H2, &e->d_H1, &e->d_H0, &e->d_step, &M, &mid_b, &out_b, &G};
            CHECK_CU(cuLaunchKernel(e->f_up_silu, M, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_b1(e, ly.dn, e->d_H3, e->d_H2, e->d_H1, e->d_H0, M);
        // FUSED dn.B2 + R add + next_layer.n1 (or nf_w) RMSNorm + q4p_pack -> X3..X0!
        {
            int G = ly.dn.G, mid_b = ly.dn.mid_b, out_b = ly.dn.out_b; float s2 = ly.dn.s2;
            float* next_nw = (l + 1 < e->L) ? e->layers[l + 1].n1 : e->nf_w;
            void* args[] = {&e->d_Y1, &ly.dn.w2_dp4a, &s2, &e->d_R, &next_nw,
                            &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &mid_b, &out_b, &G};
            CHECK_CU(cuLaunchKernel(e->f_b2_res_rms, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    }

    {
        int gm = (M + 63) / 64;
        int gn_v = (V + 63) / 64;
        void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                        &e->hd_w1, &e->hd_w0, &e->hd_s, &e->hd_b, &e->d_logits, &M, &V, &D_words, &zero};
        CHECK_CU(cuLaunchKernel(e->f_bmma, gn_v, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    }
}

void binlm_v7_forward(void* handle, const int* h_ids, int B, int T, float* h_logits) {
    auto* e = (BinLMV7Engine*)handle;
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(e->d_ids, h_ids, (size_t)M * 4, cudaMemcpyHostToDevice));
    run_forward_device(e, B, T);
    CHECK_CUDA(cudaMemcpy(h_logits, e->d_logits, (size_t)M * e->V * 4, cudaMemcpyDeviceToHost));
}

float binlm_v7_benchmark(void* handle, const int* h_ids, int B, int T, int warmup, int iters) {
    auto* e = (BinLMV7Engine*)handle;
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(e->d_ids, h_ids, (size_t)M * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < warmup; ++i) run_forward_device(e, B, T);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) run_forward_device(e, B, T);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    return ms / (float)iters;
}

void binlm_v7_profile(void* handle, const int* h_ids, int B, int T) {
    auto* e = (BinLMV7Engine*)handle;
    int M = B * T;
    int D = e->D, V = e->V, H = e->H, DH = e->DH, max_t = e->max_t;
    int D_words = D / 32, zero = 0;
    unsigned int attn_smem = (unsigned int)(2 * T * 64 * 2 + T * 4);
    CHECK_CUDA(cudaMemcpy(e->d_ids, h_ids, (size_t)M * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < 5; ++i) run_forward_device(e, B, T);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b));
    auto timed = [&](auto fn) -> float {
        CHECK_CUDA(cudaEventRecord(a));
        for (int it = 0; it < 20; ++it) fn();
        CHECK_CUDA(cudaEventRecord(b));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
        return ms / 20.0f;
    };
    auto& ly = e->layers[0];
    float t_emb = timed([&]{
        int total = M * D;
        void* args[] = {&e->emb_p1, &e->emb_p0, &e->emb_s, &e->d_ids, &e->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_n1 = timed([&]{
        void* args[] = {&e->d_R, &ly.n1, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    auto tb1 = [&](MonarchProj& p, unsigned int* X3, unsigned int* X2, unsigned int* X1, unsigned int* X0) {
        return timed([&]{ launch_b1(e, p, X3, X2, X1, X0, M); });
    };
    float t_qkv_b1 = tb1(ly.qkv, e->d_X3, e->d_X2, e->d_X1, e->d_X0);
    float t_qkv_b2 = timed([&]{
        int G = ly.qkv.G, mid_b = ly.qkv.mid_b, out_b = ly.qkv.out_b; float s2 = ly.qkv.s2;
        void* args[] = {&e->d_Y1, &ly.qkv.w2_dp4a, &s2, &e->d_QKV, &M, &mid_b, &out_b, &G};
        CHECK_CU(cuLaunchKernel(e->f_b2_f16, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_attn = timed([&]{
        void* args[] = {&e->d_QKV, &ly.pb, &e->d_CTX, &B, &T, &H, &DH, &max_t};
        if (T <= 32 && DH == 64) {
            CHECK_CU(cuLaunchKernel(e->f_attn_tc, B * H, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr));
        } else {
            CHECK_CU(cuLaunchKernel(e->f_attn, B * H, 1, 1, 256, 1, 1, attn_smem, nullptr, args, nullptr));
        }
    });
    float t_o_pk = timed([&]{
        void* args[] = {&e->d_CTX, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_f16q4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_o_b1 = tb1(ly.o, e->d_X3, e->d_X2, e->d_X1, e->d_X0);
    float t_o_b2 = timed([&]{
        int G = ly.o.G, mid_b = ly.o.mid_b, out_b = ly.o.out_b; float s2 = ly.o.s2;
        void* args[] = {&e->d_Y1, &ly.o.w2_dp4a, &s2, &e->d_R, &M, &mid_b, &out_b, &G};
        CHECK_CU(cuLaunchKernel(e->f_b2_add, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_up_b1 = tb1(ly.up, e->d_X3, e->d_X2, e->d_X1, e->d_X0);
    float t_up_s  = timed([&]{
        int G = ly.up.G, mid_b = ly.up.mid_b, out_b = ly.up.out_b; float s2 = ly.up.s2;
        void* args[] = {&e->d_Y1, &ly.up.w2_dp4a, &s2,
                        &e->d_H3, &e->d_H2, &e->d_H1, &e->d_H0, &e->d_step, &M, &mid_b, &out_b, &G};
        CHECK_CU(cuLaunchKernel(e->f_up_silu, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_dn_b1 = tb1(ly.dn, e->d_H3, e->d_H2, e->d_H1, e->d_H0);
    float t_dn_b2 = timed([&]{
        int G = ly.dn.G, mid_b = ly.dn.mid_b, out_b = ly.dn.out_b; float s2 = ly.dn.s2;
        void* args[] = {&e->d_Y1, &ly.dn.w2_dp4a, &s2, &e->d_R, &M, &mid_b, &out_b, &G};
        CHECK_CU(cuLaunchKernel(e->f_b2_add, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float t_head  = timed([&]{
        int gm = (M + 63) / 64, gn_v = (V + 63) / 64;
        void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                        &e->hd_w1, &e->hd_w0, &e->hd_s, &e->hd_b, &e->d_logits, &M, &V, &D_words, &zero};
        CHECK_CU(cuLaunchKernel(e->f_bmma, gn_v, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    });
    float sum_l = 2*t_n1 + t_qkv_b1 + t_qkv_b2 + t_attn + t_o_pk + t_o_b1 + t_o_b2 + t_up_b1 + t_up_s + t_dn_b1 + t_dn_b2;
    printf("PROFILE (L=%d D=%d): emb=%.3f head=%.3f | n1=%.3f qkv1=%.3f qkv2=%.3f attn=%.3f opk=%.3f o1=%.3f o2=%.3f up1=%.3f up_silu=%.3f dn1=%.3f dn2=%.3f | layer=%.3fms x%d=%.2fms\n",
           e->L, D, t_emb, t_head, t_n1, t_qkv_b1, t_qkv_b2, t_attn, t_o_pk, t_o_b1, t_o_b2, t_up_b1, t_up_s, t_dn_b1, t_dn_b2, sum_l, e->L, sum_l*e->L);
    fflush(stdout);
    CHECK_CUDA(cudaEventDestroy(a)); CHECK_CUDA(cudaEventDestroy(b));
}

void binlm_v7_destroy(void* handle) {
    auto* e = (BinLMV7Engine*)handle;
    cudaFree(e->emb_p1); cudaFree(e->emb_p0); cudaFree(e->nf_w);
    cudaFree(e->hd_w1); cudaFree(e->hd_w0); cudaFree(e->hd_b);
    for (auto& ly : e->layers) {
        cudaFree(ly.n1); cudaFree(ly.n2); cudaFree(ly.pb);
        for (MonarchProj* p : {&ly.qkv, &ly.o, &ly.up, &ly.dn}) {
            cudaFree(p->w1_p1); cudaFree(p->w1_p0);
            cudaFree(p->w2_dp4a);
        }
    }
    cudaFree(e->d_ids); cudaFree(e->d_R); cudaFree(e->d_QKV); cudaFree(e->d_CTX);
    cudaFree(e->d_Y1); cudaFree(e->d_logits); cudaFree(e->d_step);
    cudaFree(e->d_X3); cudaFree(e->d_X2); cudaFree(e->d_X1); cudaFree(e->d_X0);
    cudaFree(e->d_H3); cudaFree(e->d_H2); cudaFree(e->d_H1); cudaFree(e->d_H0);
    cuModuleUnload(e->mod);
    delete e;
}

} // extern "C"
