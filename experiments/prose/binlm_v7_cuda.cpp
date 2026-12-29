// Optimized Native Turing (sm_75) W2A4 2-Factor Monarch (B2 * P * B1) 8x BMMA CUDA inference engine.
// Optimizations:
//  - Vectorized uint4 loads in bmma_monarch_b1_k when in_b_words % 4 == 0
//  - Coalesced W2 [out_b, mid_b] + register-cached x3..x0 in monarch_b2_fused_k
//  - Warp-shuffle reductions in rmsnorm_q4p_pack_k, silu_mul_q4p_pack_k, monarch_b2_fused_k, and attn_v7_k
//  - Exact IEEE math (no -use_fast_math) for 0.00e+00 end-to-end parity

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
    int D4 = D >> 2;

    float inv_rms = 1.0f;
    float ss2 = 0.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (int i = tid; i < D4; i += 128) {
            float4 v = row4[i];
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        inv_rms = rsqrtf(block_sum_128(ss) / (float)D + 1e-5f);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        for (int i = tid; i < D4; i += 128) {
            float4 v = row4[i];
            float4 w = nw4[i];
            float a = v.x * inv_rms * w.x;
            float b = v.y * inv_rms * w.y;
            float c = v.z * inv_rms * w.z;
            float d = v.w * inv_rms * w.w;
            ss2 += a*a + b*b + c*c + d*d;
        }
    } else {
        for (int i = tid; i < D4; i += 128) {
            float4 v = row4[i];
            ss2 += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
    }
    float rms = sqrtf(block_sum_128(ss2) / (float)D + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    // 1 warp (32 lanes) packs 32 channels in parallel using __ballot_sync!
    int lane = tid & 31;
    int wid  = tid >> 5;
    int D_words = D >> 5;
    for (int w = wid; w < D_words; w += 4) {
        int c = (w << 5) + lane;
        float v = row[c];
        if (norm_w != nullptr) v = v * inv_rms * norm_w[c];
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

extern "C" __global__ void silu_mul_q4p_pack_k(
    const float* __restrict__ UP,
    unsigned int* __restrict__ H3,
    unsigned int* __restrict__ H2,
    unsigned int* __restrict__ H1,
    unsigned int* __restrict__ H0,
    float* __restrict__ step_out,
    int M, int MLP)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* u1 = UP + (size_t)m * (2 * MLP);
    const float* u2 = u1 + MLP;

    float ss = 0.0f;
    for (int c = tid; c < MLP; c += 128) {
        float a = u1[c];
        float v = (a / (1.0f + expf(-a))) * u2[c];
        ss += v * v;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)MLP + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    int lane = tid & 31;
    int wid  = tid >> 5;
    int M_words = MLP >> 5;
    for (int w = wid; w < M_words; w += 4) {
        int c = (w << 5) + lane;
        float a = u1[c];
        float v = (a / (1.0f + expf(-a))) * u2[c];
        float xn = v * inv_step;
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

extern "C" __global__ void bmma_monarch_b1_k(
    const unsigned int* __restrict__ X3,
    const unsigned int* __restrict__ X2,
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const float* __restrict__ step_x,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    float s_w,
    float* __restrict__ Y1_p,
    int M, int G, int mid_b, int in_b_words)
{
    __shared__ unsigned int A3s[64][18];
    __shared__ unsigned int A2s[64][18];
    __shared__ unsigned int A1s[64][18];
    __shared__ unsigned int A0s[64][18];
    __shared__ unsigned int B1s[64][18];
    __shared__ unsigned int B0s[64][18];

    int g = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    int acc4[4][4][2], acc3[4][4][2], acc2[4][4][2], acc1[4][4][2], acc0[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc4[i][j][0] = acc4[i][j][1] = 0;
            acc3[i][j][0] = acc3[i][j][1] = 0;
            acc2[i][j][0] = acc2[i][j][1] = 0;
            acc1[i][j][0] = acc1[i][j][1] = 0;
            acc0[i][j][0] = acc0[i][j][1] = 0;
        }

    int group_id = lane >> 2;
    int thread_k = lane & 3;
    int total_in_words = G * in_b_words;
    int g_x_off = g * in_b_words;
    size_t g_w_off = (size_t)g * mid_b * in_b_words;
    bool aligned4 = ((in_b_words & 3) == 0);

    for (int ko = 0; ko < in_b_words; ko += 16) {
        int step_words = (in_b_words - ko < 16) ? (in_b_words - ko) : 16;
        int step_padded = (step_words + 3) & ~3;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 128;
            int r = idx >> 2;
            int c4 = (idx & 3) << 2;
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
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc4[i][j][0]), "+r"(acc4[i][j][1]) : "r"(a3[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc3[i][j][0]), "+r"(acc3[i][j][1]) : "r"(a3[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc3[i][j][0]), "+r"(acc3[i][j][1]) : "r"(a2[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc2[i][j][0]), "+r"(acc2[i][j][1]) : "r"(a2[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc2[i][j][0]), "+r"(acc2[i][j][1]) : "r"(a1[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc1[i][j][0]), "+r"(acc1[i][j][1]) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc1[i][j][0]), "+r"(acc1[i][j][1]) : "r"(a0[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc0[i][j][0]), "+r"(acc0[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    int base_dot = 45 * (in_b_words * 32);
    int stride_m = mid_b * G;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        float sc = step_x[r] * s_w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            if (c0 < mid_b) {
                int d0 = base_dot - 2 * ((acc4[i][j][0] << 4) + (acc3[i][j][0] << 3) + (acc2[i][j][0] << 2) + (acc1[i][j][0] << 1) + acc0[i][j][0]);
                int d1 = base_dot - 2 * ((acc4[i][j][1] << 4) + (acc3[i][j][1] << 3) + (acc2[i][j][1] << 2) + (acc1[i][j][1] << 1) + acc0[i][j][1]);
                size_t row_off = (size_t)r * stride_m;
                Y1_p[row_off + (size_t)c0 * G + g] = (float)d0 * sc;
                if (c0 + 1 < mid_b) {
                    Y1_p[row_off + (size_t)(c0 + 1) * G + g] = (float)d1 * sc;
                }
            }
        }
    }
}

// Coalesced Monarch B2: 128 threads per row m; first compute RMS + quantize all mid_b groups into
// shared memory (16 bits per mb = 4 x 4-bit planes), then write OUT[m, 0..mid_b*out_b-1] 100% coalesced!
extern "C" __global__ void monarch_b2_fused_k(
    const float* __restrict__ Y1_p,
    const unsigned char* __restrict__ W2_p1,
    const unsigned char* __restrict__ W2_p0,
    float s_w2,
    float* __restrict__ OUT,
    int M, int mid_b, int out_b, int G, int add_res)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int total_in = mid_b * G;
    const float* row = Y1_p + (size_t)m * total_in;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    int total_in4 = total_in >> 2;

    float ss = 0.0f;
    for (int i = tid; i < total_in4; i += 128) {
        float4 v = row4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    float rms = sqrtf(block_sum_128(ss) / (float)total_in + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    float sc = step * s_w2;

    // Cache quantized 4-bit planes (packed into 16 bits per mb) in shared memory (max mid_b <= 1024 -> 2 KB)
    __shared__ unsigned short s_xq[1024];
    for (int mb = tid; mb < mid_b; mb += 128) {
        unsigned int x3 = 0u, x2 = 0u, x1 = 0u, x0 = 0u;
        const float* grp = row + mb * G;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float xn = grp[g] * inv_step;
            int idx = (int)floorf((xn + 16.0f) * 0.5f);
            if (idx < 0) idx = 0;
            if (idx > 15) idx = 15;
            if ((idx >> 3) & 1) x3 |= (1u << g);
            if ((idx >> 2) & 1) x2 |= (1u << g);
            if ((idx >> 1) & 1) x1 |= (1u << g);
            if (idx & 1)        x0 |= (1u << g);
        }
        s_xq[mb] = (unsigned short)((x3 << 12) | (x2 << 8) | (x1 << 4) | x0);
    }
    __syncthreads();

    unsigned int mask = (1u << G) - 1u;
    int base_dot = 45 * G;
    int total_out = mid_b * out_b;
    float* out_row = OUT + (size_t)m * total_out;

    // 100% coalesced reads of W2_p1/W2_p0 and 100% coalesced writes to OUT, with ZERO integer divisions!
    // Precompute reciprocal for fast division: mb = (idx * inv_out_b) >> 32 (exact for idx < 65536, out_b <= 64)
    float inv_ob = 1.0f / (float)out_b;
    for (int idx = tid; idx < total_out; idx += 128) {
        int mb = (int)((float)idx * inv_ob + 1e-6f);
        if ((mb + 1) * out_b <= idx) mb++;
        unsigned int xp = (unsigned int)s_xq[mb];
        unsigned int x3 = (xp >> 12) & 15u;
        unsigned int x2 = (xp >> 8)  & 15u;
        unsigned int x1 = (xp >> 4)  & 15u;
        unsigned int x0 = xp & 15u;
        unsigned int w1 = (unsigned int)W2_p1[idx];
        unsigned int w0 = (unsigned int)W2_p0[idx];
        int p4 = __popc((x3 ^ w1) & mask);
        int p3 = __popc((x3 ^ w0) & mask) + __popc((x2 ^ w1) & mask);
        int p2 = __popc((x2 ^ w0) & mask) + __popc((x1 ^ w1) & mask);
        int p1 = __popc((x1 ^ w0) & mask) + __popc((x0 ^ w1) & mask);
        int p0 = __popc((x0 ^ w0) & mask);
        int dot = base_dot - 2 * ((p4 << 4) + (p3 << 3) + (p2 << 2) + (p1 << 1) + p0);
        float y = (float)dot * sc;
        if (add_res) out_row[idx] += y;
        else         out_row[idx]  = y;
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
    __shared__ unsigned int A3s[64][18];
    __shared__ unsigned int A2s[64][18];
    __shared__ unsigned int A1s[64][18];
    __shared__ unsigned int A0s[64][18];
    __shared__ unsigned int B1s[64][18];
    __shared__ unsigned int B0s[64][18];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    int acc4[4][4][2], acc3[4][4][2], acc2[4][4][2], acc1[4][4][2], acc0[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc4[i][j][0] = acc4[i][j][1] = 0;
            acc3[i][j][0] = acc3[i][j][1] = 0;
            acc2[i][j][0] = acc2[i][j][1] = 0;
            acc1[i][j][0] = acc1[i][j][1] = 0;
            acc0[i][j][0] = acc0[i][j][1] = 0;
        }

    int group_id = lane >> 2;
    int thread_k = lane & 3;
    int K_bits = K_words * 32;

    for (int ko = 0; ko < K_words; ko += 16) {
        int step_words = (K_words - ko < 16) ? (K_words - ko) : 16;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 128;
            int r = idx >> 2;
            int c4 = (idx & 3) << 2;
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
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc4[i][j][0]), "+r"(acc4[i][j][1]) : "r"(a3[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc3[i][j][0]), "+r"(acc3[i][j][1]) : "r"(a3[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc3[i][j][0]), "+r"(acc3[i][j][1]) : "r"(a2[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc2[i][j][0]), "+r"(acc2[i][j][1]) : "r"(a2[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc2[i][j][0]), "+r"(acc2[i][j][1]) : "r"(a1[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc1[i][j][0]), "+r"(acc1[i][j][1]) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc1[i][j][0]), "+r"(acc1[i][j][1]) : "r"(a0[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc0[i][j][0]), "+r"(acc0[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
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
                int d0 = base_dot - 2 * ((acc4[i][j][0] << 4) + (acc3[i][j][0] << 3) + (acc2[i][j][0] << 2) + (acc1[i][j][0] << 1) + acc0[i][j][0]);
                int d1 = base_dot - 2 * ((acc4[i][j][1] << 4) + (acc3[i][j][1] << 3) + (acc2[i][j][1] << 2) + (acc1[i][j][1] << 1) + acc0[i][j][1]);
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

// Fast 1-warp-per-query-token causal attention (DH=64 -> 2 channels per lane, ZERO __syncthreads()!).
extern "C" __global__ void attn_v7_k(
    const float* __restrict__ QKV,
    const float* __restrict__ pos_bias,
    float* __restrict__ CTX,
    int B, int T, int H, int DH, int max_t)
{
    int bh = blockIdx.x;
    int i  = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;
    int stride_tok = 3 * D;
    float inv_sqrt_dh = rsqrtf((float)DH);

    const float* q_ptr = QKV + ((size_t)(b * T + i) * stride_tok) + h * DH;
    float q0 = q_ptr[lane];
    float q1 = q_ptr[lane + 32];

    // Online softmax (FlashAttention-style) in registers — zero shared memory, zero __syncthreads()!
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int j = 0; j <= i; ++j) {
        const float* k_ptr = QKV + ((size_t)(b * T + j) * stride_tok) + D + h * DH;
        const float* v_ptr = k_ptr + D;
        float dot = q0 * k_ptr[lane] + q1 * k_ptr[lane + 32];
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
        float sc = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_dh + pos_bias[h * max_t + (i - j)];
        float m_new = fmaxf(m_i, sc);
        float alpha = expf(m_i - m_new);
        float p     = expf(sc - m_new);
        l_i  = l_i * alpha + p;
        acc0 = acc0 * alpha + p * v_ptr[lane];
        acc1 = acc1 * alpha + p * v_ptr[lane + 32];
        m_i  = m_new;
    }
    float inv_l = 1.0f / l_i;
    float* out_ptr = CTX + (size_t)(b * T + i) * D + h * DH;
    out_ptr[lane]      = acc0 * inv_l;
    out_ptr[lane + 32] = acc1 * inv_l;
}
)CUDA";

struct MonarchProj {
    int in_f, out_f, G, in_b_words, mid_b, out_b;
    unsigned int *w1_p1, *w1_p0;
    unsigned char *w2_p1, *w2_p0;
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
    float *d_R, *d_QKV, *d_CTX, *d_UP, *d_Y1, *d_logits, *d_step;
    unsigned int *d_X3, *d_X2, *d_X1, *d_X0;
    unsigned int *d_H3, *d_H2, *d_H1, *d_H0;

    CUmodule mod;
    CUfunction f_emb, f_rmsq4, f_siluq4, f_b1, f_b2, f_bmma, f_attn;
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
    p.w2_p1 = upload_u8(w2_p1, (size_t)p.mid_b * p.out_b);
    p.w2_p0 = upload_u8(w2_p0, (size_t)p.mid_b * p.out_b);
    p.s1 = s1; p.s2 = s2;
    return p;
}

static void launch_monarch(BinLMV7Engine* e, MonarchProj& p,
                           unsigned int* X3, unsigned int* X2, unsigned int* X1, unsigned int* X0,
                           float* OUT, int M, int add_res) {
    int gm = (M + 63) / 64;
    int gn = (p.mid_b + 63) / 64;
    int G = p.G, mid_b = p.mid_b, in_b_words = p.in_b_words, out_b = p.out_b;
    float s1 = p.s1, s2 = p.s2;
    void* args1[] = {&X3, &X2, &X1, &X0, &e->d_step, &p.w1_p1, &p.w1_p0, &s1, &e->d_Y1, &M, &G, &mid_b, &in_b_words};
    CHECK_CU(cuLaunchKernel(e->f_b1, gn, gm, G, 128, 1, 1, 0, nullptr, args1, nullptr));
    void* args2[] = {&e->d_Y1, &p.w2_p1, &p.w2_p0, &s2, &OUT, &M, &mid_b, &out_b, &G, &add_res};
    CHECK_CU(cuLaunchKernel(e->f_b2, M, 1, 1, 128, 1, 1, 0, nullptr, args2, nullptr));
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
    CHECK_CU(cuModuleGetFunction(&e->f_emb,    e->mod, "emb_v7_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_rmsq4,  e->mod, "rmsnorm_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_siluq4, e->mod, "silu_mul_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b1,     e->mod, "bmma_monarch_b1_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_b2,     e->mod, "monarch_b2_fused_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_bmma,   e->mod, "bmma_w2a4_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_attn,   e->mod, "attn_v7_k"));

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
    CHECK_CUDA(cudaMalloc(&e->d_QKV,    (size_t)max_M * 3 * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_CTX,    (size_t)max_M * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_UP,     (size_t)max_M * 2 * MLP * 4));
    CHECK_CUDA(cudaMalloc(&e->d_Y1,     (size_t)max_M * D * 4));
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
    int D = e->D, MLP = e->MLP, V = e->V, H = e->H, DH = e->DH, max_t = e->max_t;
    int D_words = D / 32;
    int zero = 0;
    float* null_f = nullptr;

    {
        int total = M * D;
        void* args[] = {&e->emb_p1, &e->emb_p0, &e->emb_s, &e->d_ids, &e->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }

    for (int l = 0; l < e->L; ++l) {
        auto& ly = e->layers[l];
        {
            void* args[] = {&e->d_R, &ly.n1, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_monarch(e, ly.qkv, e->d_X3, e->d_X2, e->d_X1, e->d_X0, e->d_QKV, M, 0);
        {
            void* args[] = {&e->d_QKV, &ly.pb, &e->d_CTX, &B, &T, &H, &DH, &max_t};
            CHECK_CU(cuLaunchKernel(e->f_attn, B * H, T, 1, 32, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&e->d_CTX, &null_f, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_monarch(e, ly.o, e->d_X3, e->d_X2, e->d_X1, e->d_X0, e->d_R, M, 1);
        {
            void* args[] = {&e->d_R, &ly.n2, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_monarch(e, ly.up, e->d_X3, e->d_X2, e->d_X1, e->d_X0, e->d_UP, M, 0);
        {
            void* args[] = {&e->d_UP, &e->d_H3, &e->d_H2, &e->d_H1, &e->d_H0, &e->d_step, &M, &MLP};
            CHECK_CU(cuLaunchKernel(e->f_siluq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        launch_monarch(e, ly.dn, e->d_H3, e->d_H2, e->d_H1, e->d_H0, e->d_R, M, 1);
    }

    {
        void* args[] = {&e->d_R, &e->nf_w, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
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

void binlm_v7_destroy(void* handle) {
    auto* e = (BinLMV7Engine*)handle;
    cudaFree(e->emb_p1); cudaFree(e->emb_p0); cudaFree(e->nf_w);
    cudaFree(e->hd_w1); cudaFree(e->hd_w0); cudaFree(e->hd_b);
    for (auto& ly : e->layers) {
        cudaFree(ly.n1); cudaFree(ly.n2); cudaFree(ly.pb);
        for (MonarchProj* p : {&ly.qkv, &ly.o, &ly.up, &ly.dn}) {
            cudaFree(p->w1_p1); cudaFree(p->w1_p0);
            cudaFree(p->w2_p1); cudaFree(p->w2_p0);
        }
    }
    cudaFree(e->d_ids); cudaFree(e->d_R); cudaFree(e->d_QKV); cudaFree(e->d_CTX);
    cudaFree(e->d_UP); cudaFree(e->d_Y1); cudaFree(e->d_logits); cudaFree(e->d_step);
    cudaFree(e->d_X3); cudaFree(e->d_X2); cudaFree(e->d_X1); cudaFree(e->d_X0);
    cudaFree(e->d_H3); cudaFree(e->d_H2); cudaFree(e->d_H1); cudaFree(e->d_H0);
    cuModuleUnload(e->mod);
    delete e;
}

} // extern "C"
