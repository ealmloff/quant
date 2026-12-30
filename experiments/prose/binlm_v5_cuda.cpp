// Native Turing (sm_75) 2-bit-plane BMMA CUDA inference engine for BinLM-v5.
// Every projection (QKV, O, Up12, Down, Head) uses Turing 1-bit BMMA:
//   mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc
// over 2 packed 1-bit weight planes (W = 2*W1 + W0 in {-3,-1,+1,+3}) and
// 2 packed 1-bit activation planes (bipolar {-3,-1,+1,+3} or sparse {0,1,2,3}).
// ZERO floating-point operations in the transformer body; 100% bit-exact.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "binlm_v5_cuda CUDA err %d (%s) at %s:%d\n", _e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CU(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { const char* _s = nullptr; cuGetErrorString(_e, &_s); fprintf(stderr, "binlm_v5_cuda CU err %d (%s) at %s:%d\n", _e, _s ? _s : "?", __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_NVRTC(x) do { nvrtcResult _e = (x); if (_e != NVRTC_SUCCESS) { fprintf(stderr, "binlm_v5_cuda NVRTC err %d (%s) at %s:%d\n", _e, nvrtcGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)

static const char* BINLM_V5_KERNELS = R"CUDA(
extern "C" __global__ void emb_init_2p_k(
    const unsigned int* __restrict__ emb_p1,
    const unsigned int* __restrict__ emb_p0,
    const int* __restrict__ ids,
    int* __restrict__ R,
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
    R[idx] = (2 * p1 + p0) << 4;
}

extern "C" __global__ void res_q2p_pack_k(
    const int* __restrict__ R,
    const int* __restrict__ th0,
    const int* __restrict__ th1,
    const int* __restrict__ th2,
    unsigned int* __restrict__ X_p1,
    unsigned int* __restrict__ X_p0,
    int M, int D)
{
    int D_words = D >> 5;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D_words;
    if (idx >= total) return;
    int m = idx / D_words;
    int w = idx - m * D_words;
    int base = w << 5;
    const int* r_row = R + (size_t)m * D + base;
    unsigned int b1 = 0u, b0 = 0u;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        int v = r_row[b];
        int g1 = (v >= th1[base + b]);
        int g0 = (v >= th2[base + b]) || (!g1 && (v >= th0[base + b]));
        if (g1) b1 |= (1u << b);
        if (g0) b0 |= (1u << b);
    }
    X_p1[idx] = b1;
    X_p0[idx] = b0;
}

// Turing 2-bit-plane BMMA -> 3-threshold 2-plane packed output (used for QKV and Up12)
// For QKV (is_up12=0): all N cols use 3 thresholds (th0, th1, th2) -> Y_p1, Y_p0.
// For Up12 (is_up12=1, N=2*MLP): first MLP cols use (th0,th1,th2)->Y_p1,Y_p0; second MLP cols use th0->Y_p1 (gate bit).
extern "C" __global__ void bmma_2p_out_k(
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    const int* __restrict__ th0,
    const int* __restrict__ th1,
    const int* __restrict__ th2,
    unsigned int* __restrict__ Y1,
    unsigned int* __restrict__ Y0,
    int M, int N, int K_words, int half_gate)
{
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

    int acc11[4][4][2], acc10[4][4][2], acc00[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc11[i][j][0] = acc11[i][j][1] = 0;
            acc10[i][j][0] = acc10[i][j][1] = 0;
            acc00[i][j][0] = acc00[i][j][1] = 0;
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
                    uint4 v1 = *reinterpret_cast<const uint4*>(&X1[(size_t)(bm + r) * K_words + ko + c4]);
                    uint4 v0 = *reinterpret_cast<const uint4*>(&X0[(size_t)(bm + r) * K_words + ko + c4]);
                    A1s[r][c4+0]=v1.x; A1s[r][c4+1]=v1.y; A1s[r][c4+2]=v1.z; A1s[r][c4+3]=v1.w;
                    A0s[r][c4+0]=v0.x; A0s[r][c4+1]=v0.y; A0s[r][c4+2]=v0.z; A0s[r][c4+3]=v0.w;
                } else {
                    A1s[r][c4+0]=A1s[r][c4+1]=A1s[r][c4+2]=A1s[r][c4+3]=0;
                    A0s[r][c4+0]=A0s[r][c4+1]=A0s[r][c4+2]=A0s[r][c4+3]=0;
                }
                if (bn + r < N) {
                    uint4 w1 = *reinterpret_cast<const uint4*>(&W1[(size_t)(bn + r) * K_words + ko + c4]);
                    uint4 w0 = *reinterpret_cast<const uint4*>(&W0[(size_t)(bn + r) * K_words + ko + c4]);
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
            unsigned int a1[4], a0[4], b1[4], b0[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1[i] = A1s[wy * 32 + i * 8 + group_id][k_word];
                a0[i] = A0s[wy * 32 + i * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b1[j] = B1s[wx * 32 + j * 8 + group_id][k_word];
                b0[j] = B0s[wx * 32 + j * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc11[i][j][0]), "+r"(acc11[i][j][1]) : "r"(a1[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc10[i][j][0]), "+r"(acc10[i][j][1]) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc10[i][j][0]), "+r"(acc10[i][j][1]) : "r"(a0[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc00[i][j][0]), "+r"(acc00[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    int N_words = N >> 5;
    int word_col = (bn + wx * 32) >> 5;
    int half_N = N >> 1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        unsigned int o1 = 0u, o0 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int d0 = 9 * K_bits - 2 * ((acc11[i][j][0] << 2) + (acc10[i][j][0] << 1) + acc00[i][j][0]);
            int d1 = 9 * K_bits - 2 * ((acc11[i][j][1] << 2) + (acc10[i][j][1] << 1) + acc00[i][j][1]);
            int b0 = j * 8 + thread_k * 2;
            if (half_gate && c0 >= half_N) {
                if (d0 >= th0[c0]) o1 |= (1u << b0);
                if (d1 >= th0[c0 + 1]) o1 |= (1u << (b0 + 1));
            } else {
                int g1_0 = (d0 >= th1[c0]);
                int g0_0 = (d0 >= th2[c0]) || (!g1_0 && (d0 >= th0[c0]));
                int g1_1 = (d1 >= th1[c0 + 1]);
                int g0_1 = (d1 >= th2[c0 + 1]) || (!g1_1 && (d1 >= th0[c0 + 1]));
                if (g1_0) o1 |= (1u << b0);
                if (g0_0) o0 |= (1u << b0);
                if (g1_1) o1 |= (1u << (b0 + 1));
                if (g0_1) o0 |= (1u << (b0 + 1));
            }
        }
        o1 |= __shfl_xor_sync(0xffffffffu, o1, 1);
        o1 |= __shfl_xor_sync(0xffffffffu, o1, 2);
        o0 |= __shfl_xor_sync(0xffffffffu, o0, 1);
        o0 |= __shfl_xor_sync(0xffffffffu, o0, 2);
        if (thread_k == 0 && r < M) {
            Y1[(size_t)r * N_words + word_col] = o1;
            Y0[(size_t)r * N_words + word_col] = o0;
        }
    }
}

extern "C" __global__ void glu_2p_pack_k(
    const unsigned int* __restrict__ UP1,
    const unsigned int* __restrict__ UP0,
    unsigned int* __restrict__ H1,
    unsigned int* __restrict__ H0,
    int M, int M_words)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * M_words;
    if (idx >= total) return;
    int m = idx / M_words;
    int w = idx - m * M_words;
    unsigned int u1 = UP1[(size_t)m * (2 * M_words) + w];
    unsigned int u0 = UP0[(size_t)m * (2 * M_words) + w];
    unsigned int g  = UP1[(size_t)m * (2 * M_words) + M_words + w];
    H1[idx] = u1 & g;
    H0[idx] = u0 & g;
}

// Turing 2-bit-plane BMMA residual add:
// mode=0 (bipolar X in {-3,-1,+1,+3}): dot = 9*K_bits - 2*((p11<<2)+(p10<<1)+p00)
// mode=1 (u0123 H in {0,1,2,3}): dot1 = (3*K_bits - 2*((p11<<1)+p10) + rowsum) >> 1,
//                                dot0 = (3*K_bits - 2*((p01<<1)+p00) + rowsum) >> 1,
//                                dot  = (dot1 << 1) + dot0
extern "C" __global__ void bmma_2p_res_add_k(
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    const int* __restrict__ w_rowsum,
    int* __restrict__ R,
    int M, int N, int K_words, int shift_bits, int is_u0123)
{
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

    int acc11[4][4][2], acc10[4][4][2], acc01[4][4][2], acc00[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc11[i][j][0] = acc11[i][j][1] = 0;
            acc10[i][j][0] = acc10[i][j][1] = 0;
            acc01[i][j][0] = acc01[i][j][1] = 0;
            acc00[i][j][0] = acc00[i][j][1] = 0;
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
                    uint4 v1 = *reinterpret_cast<const uint4*>(&X1[(size_t)(bm + r) * K_words + ko + c4]);
                    uint4 v0 = *reinterpret_cast<const uint4*>(&X0[(size_t)(bm + r) * K_words + ko + c4]);
                    A1s[r][c4+0]=v1.x; A1s[r][c4+1]=v1.y; A1s[r][c4+2]=v1.z; A1s[r][c4+3]=v1.w;
                    A0s[r][c4+0]=v0.x; A0s[r][c4+1]=v0.y; A0s[r][c4+2]=v0.z; A0s[r][c4+3]=v0.w;
                } else {
                    A1s[r][c4+0]=A1s[r][c4+1]=A1s[r][c4+2]=A1s[r][c4+3]=0;
                    A0s[r][c4+0]=A0s[r][c4+1]=A0s[r][c4+2]=A0s[r][c4+3]=0;
                }
                if (bn + r < N) {
                    uint4 w1 = *reinterpret_cast<const uint4*>(&W1[(size_t)(bn + r) * K_words + ko + c4]);
                    uint4 w0 = *reinterpret_cast<const uint4*>(&W0[(size_t)(bn + r) * K_words + ko + c4]);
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
            unsigned int a1[4], a0[4], b1[4], b0[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1[i] = A1s[wy * 32 + i * 8 + group_id][k_word];
                a0[i] = A0s[wy * 32 + i * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b1[j] = B1s[wx * 32 + j * 8 + group_id][k_word];
                b0[j] = B0s[wx * 32 + j * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc11[i][j][0]), "+r"(acc11[i][j][1]) : "r"(a1[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc10[i][j][0]), "+r"(acc10[i][j][1]) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc01[i][j][0]), "+r"(acc01[i][j][1]) : "r"(a0[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc00[i][j][0]), "+r"(acc00[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int d0, d1;
            if (is_u0123) {
                int rs0 = w_rowsum[c0], rs1 = w_rowsum[c0 + 1];
                int h1_0 = (3 * K_bits - 2 * ((acc11[i][j][0] << 1) + acc10[i][j][0]) + rs0) >> 1;
                int h0_0 = (3 * K_bits - 2 * ((acc01[i][j][0] << 1) + acc00[i][j][0]) + rs0) >> 1;
                int h1_1 = (3 * K_bits - 2 * ((acc11[i][j][1] << 1) + acc10[i][j][1]) + rs1) >> 1;
                int h0_1 = (3 * K_bits - 2 * ((acc01[i][j][1] << 1) + acc00[i][j][1]) + rs1) >> 1;
                d0 = (h1_0 << 1) + h0_0;
                d1 = (h1_1 << 1) + h0_1;
            } else {
                d0 = 9 * K_bits - 2 * ((acc11[i][j][0] << 2) + ((acc10[i][j][0] + acc01[i][j][0]) << 1) + acc00[i][j][0]);
                d1 = 9 * K_bits - 2 * ((acc11[i][j][1] << 2) + ((acc10[i][j][1] + acc01[i][j][1]) << 1) + acc00[i][j][1]);
            }
            R[(size_t)r * N + c0]     += (d0 >> shift_bits);
            R[(size_t)r * N + c0 + 1] += (d1 >> shift_bits);
        }
    }
}

extern "C" __global__ void bmma_2p_head_k(
    const unsigned int* __restrict__ X1,
    const unsigned int* __restrict__ X0,
    const unsigned int* __restrict__ W1,
    const unsigned int* __restrict__ W0,
    const float* __restrict__ head_b,
    float* __restrict__ out,
    float scale,
    int M, int N, int K_words)
{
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

    int acc11[4][4][2], acc10[4][4][2], acc00[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc11[i][j][0] = acc11[i][j][1] = 0;
            acc10[i][j][0] = acc10[i][j][1] = 0;
            acc00[i][j][0] = acc00[i][j][1] = 0;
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
                    uint4 v1 = *reinterpret_cast<const uint4*>(&X1[(size_t)(bm + r) * K_words + ko + c4]);
                    uint4 v0 = *reinterpret_cast<const uint4*>(&X0[(size_t)(bm + r) * K_words + ko + c4]);
                    A1s[r][c4+0]=v1.x; A1s[r][c4+1]=v1.y; A1s[r][c4+2]=v1.z; A1s[r][c4+3]=v1.w;
                    A0s[r][c4+0]=v0.x; A0s[r][c4+1]=v0.y; A0s[r][c4+2]=v0.z; A0s[r][c4+3]=v0.w;
                } else {
                    A1s[r][c4+0]=A1s[r][c4+1]=A1s[r][c4+2]=A1s[r][c4+3]=0;
                    A0s[r][c4+0]=A0s[r][c4+1]=A0s[r][c4+2]=A0s[r][c4+3]=0;
                }
                if (bn + r < N) {
                    uint4 w1 = *reinterpret_cast<const uint4*>(&W1[(size_t)(bn + r) * K_words + ko + c4]);
                    uint4 w0 = *reinterpret_cast<const uint4*>(&W0[(size_t)(bn + r) * K_words + ko + c4]);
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
            unsigned int a1[4], a0[4], b1[4], b0[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1[i] = A1s[wy * 32 + i * 8 + group_id][k_word];
                a0[i] = A0s[wy * 32 + i * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                b1[j] = B1s[wx * 32 + j * 8 + group_id][k_word];
                b0[j] = B0s[wx * 32 + j * 8 + group_id][k_word];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc11[i][j][0]), "+r"(acc11[i][j][1]) : "r"(a1[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc10[i][j][0]), "+r"(acc10[i][j][1]) : "r"(a1[i]), "r"(b0[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc10[i][j][0]), "+r"(acc10[i][j][1]) : "r"(a0[i]), "r"(b1[j]));
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};\n"
                        : "+r"(acc00[i][j][0]), "+r"(acc00[i][j][1]) : "r"(a0[i]), "r"(b0[j]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int d0 = 9 * K_bits - 2 * ((acc11[i][j][0] << 2) + (acc10[i][j][0] << 1) + acc00[i][j][0]);
            int d1 = 9 * K_bits - 2 * ((acc11[i][j][1] << 2) + (acc10[i][j][1] << 1) + acc00[i][j][1]);
            out[(size_t)r * N + c0]     = (float)d0 * scale + head_b[c0];
            out[(size_t)r * N + c0 + 1] = (float)d1 * scale + head_b[c0 + 1];
        }
    }
}

// Warp-parallel 2-bit-plane power-of-2 causal attention (1 warp per (b, h, i), DH=64 -> 2 words/head)
extern "C" __global__ void bin_attn_2p_pow2_k(
    const unsigned int* __restrict__ QKV1,
    const unsigned int* __restrict__ QKV0,
    const int* __restrict__ pos_bias,
    const int* __restrict__ ctx_th0,
    const int* __restrict__ ctx_th1,
    const int* __restrict__ ctx_th2,
    unsigned int* __restrict__ CTX1,
    unsigned int* __restrict__ CTX0,
    int B, int T, int H, int DH, int max_t, int gap_div, int max_shift, int max_gap)
{
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = B * T * H;
    if (warp_global >= total_warps) return;

    int h = warp_global % H;
    int tmp = warp_global / H;
    int i = tmp % T;
    int b = tmp / T;

    int D = H * DH;
    int D_words = D >> 5;
    int hw = DH >> 5; // 2 for DH=64
    int qkv_stride = 3 * D_words;
    const unsigned int* b1 = QKV1 + (size_t)b * T * qkv_stride;
    const unsigned int* b0 = QKV0 + (size_t)b * T * qkv_stride;
    const int* pb_h = pos_bias + (size_t)h * max_t;

    unsigned int q1_0 = b1[(size_t)i * qkv_stride + h * hw];
    unsigned int q0_0 = b0[(size_t)i * qkv_stride + h * hw];
    unsigned int q1_1 = (hw == 2) ? b1[(size_t)i * qkv_stride + h * hw + 1] : 0u;
    unsigned int q0_1 = (hw == 2) ? b0[(size_t)i * qkv_stride + h * hw + 1] : 0u;

    int local_max = -1000000;
    for (int j = lane; j <= i; j += 32) {
        size_t koff = (size_t)j * qkv_stride + D_words + h * hw;
        unsigned int k1_0 = b1[koff], k0_0 = b0[koff];
        int p11 = __popc(q1_0 ^ k1_0);
        int p10 = __popc(q1_0 ^ k0_0) + __popc(q0_0 ^ k1_0);
        int p00 = __popc(q0_0 ^ k0_0);
        if (hw == 2) {
            unsigned int k1_1 = b1[koff + 1], k0_1 = b0[koff + 1];
            p11 += __popc(q1_1 ^ k1_1);
            p10 += __popc(q1_1 ^ k0_1) + __popc(q0_1 ^ k1_1);
            p00 += __popc(q0_1 ^ k0_1);
        }
        int sc = 9 * DH - 2 * ((p11 << 2) + (p10 << 1) + p00) + pb_h[i - j];
        if (sc > local_max) local_max = sc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_xor_sync(0xffffffffu, local_max, off);
        if (other > local_max) local_max = other;
    }
    int m_i = local_max;

    int acc0 = 0, acc1 = 0;
    for (int j = 0; j <= i; ++j) {
        size_t koff = (size_t)j * qkv_stride + D_words + h * hw;
        unsigned int k1_0 = b1[koff], k0_0 = b0[koff];
        int p11 = __popc(q1_0 ^ k1_0);
        int p10 = __popc(q1_0 ^ k0_0) + __popc(q0_0 ^ k1_0);
        int p00 = __popc(q0_0 ^ k0_0);
        if (hw == 2) {
            unsigned int k1_1 = b1[koff + 1], k0_1 = b0[koff + 1];
            p11 += __popc(q1_1 ^ k1_1);
            p10 += __popc(q1_1 ^ k0_1) + __popc(q0_1 ^ k1_1);
            p00 += __popc(q0_1 ^ k0_1);
        }
        int sc = 9 * DH - 2 * ((p11 << 2) + (p10 << 1) + p00) + pb_h[i - j];
        int d_gap = m_i - sc;
        if (d_gap <= max_gap) {
            int sh = max_shift - (d_gap / gap_div);
            if (sh < 0) sh = 0;
            if (sh > max_shift) sh = max_shift;
            int w = 1 << sh;
            size_t voff = (size_t)j * qkv_stride + 2 * D_words + h * hw;
            int v1_0 = ((b1[voff] >> lane) & 1u) ? 1 : -1;
            int v0_0 = ((b0[voff] >> lane) & 1u) ? 1 : -1;
            acc0 += w * (2 * v1_0 + v0_0);
            if (hw == 2) {
                int v1_1 = ((b1[voff + 1] >> lane) & 1u) ? 1 : -1;
                int v0_1 = ((b0[voff + 1] >> lane) & 1u) ? 1 : -1;
                acc1 += w * (2 * v1_1 + v0_1);
            }
        }
    }

    int c_base = h * DH + lane;
    int g1_0 = (acc0 >= ctx_th1[c_base]);
    int g0_0 = (acc0 >= ctx_th2[c_base]) || (!g1_0 && (acc0 >= ctx_th0[c_base]));
    unsigned int o1_0 = __ballot_sync(0xffffffffu, g1_0);
    unsigned int o0_0 = __ballot_sync(0xffffffffu, g0_0);

    unsigned int o1_1 = 0u, o0_1 = 0u;
    if (hw == 2) {
        int c2 = c_base + 32;
        int g1_1 = (acc1 >= ctx_th1[c2]);
        int g0_1 = (acc1 >= ctx_th2[c2]) || (!g1_1 && (acc1 >= ctx_th0[c2]));
        o1_1 = __ballot_sync(0xffffffffu, g1_1);
        o0_1 = __ballot_sync(0xffffffffu, g0_1);
    }

    if (lane == 0) {
        size_t ooff = ((size_t)b * T + i) * D_words + h * hw;
        CTX1[ooff] = o1_0;
        CTX0[ooff] = o0_0;
        if (hw == 2) {
            CTX1[ooff + 1] = o1_1;
            CTX0[ooff + 1] = o0_1;
        }
    }
}
)CUDA";

struct LayerV5Dev {
    int *pre_a_th0, *pre_a_th1, *pre_a_th2;
    unsigned int *qkv_w1, *qkv_w0;
    int *qkv_th0, *qkv_th1, *qkv_th2;
    int *pos_bias;
    int *ctx_th0, *ctx_th1, *ctx_th2;
    unsigned int *o_w1, *o_w0;
    int *pre_m_th0, *pre_m_th1, *pre_m_th2;
    unsigned int *up_w1, *up_w0;
    int *up_th0, *up_th1, *up_th2;
    unsigned int *dn_w1, *dn_w0;
    int *dn_rowsum;
    int o_shift, dn_shift;
};

struct BinLMV5Context {
    int V, D, L, H, DH, MLP, max_t, gap_div, max_shift, max_gap;
    float head_scale;

    CUmodule mod;
    CUfunction f_emb, f_q2p, f_bmma_out, f_glu, f_bmma_res, f_bmma_head, f_attn;

    unsigned int *emb_p1, *emb_p0;
    int *final_th0, *final_th1, *final_th2;
    unsigned int *head_w1, *head_w0;
    float *head_b;
    std::vector<LayerV5Dev> layers;

    int max_M;
    int *d_ids, *d_R;
    unsigned int *d_X1, *d_X0;
    unsigned int *d_QKV1, *d_QKV0;
    unsigned int *d_CTX1, *d_CTX0;
    unsigned int *d_UP1, *d_UP0;
    unsigned int *d_H1, *d_H0;
    float *d_logits;
};

static CUmodule compile_v5_kernels() {
    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, BINLM_V5_KERNELS, "binlm_v5_kernels.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=compute_75", "-use_fast_math"};
    nvrtcResult res = nvrtcCompileProgram(prog, 2, opts);
    if (res != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::vector<char> log(log_sz + 1, 0);
        nvrtcGetProgramLog(prog, log.data());
        fprintf(stderr, "NVRTC compile error:\n%s\n", log.data());
        exit(1);
    }
    size_t ptx_sz = 0;
    CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
    std::vector<char> ptx(ptx_sz);
    CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
    CHECK_NVRTC(nvrtcDestroyProgram(&prog));
    CUmodule mod;
    CHECK_CU(cuModuleLoadData(&mod, ptx.data()));
    return mod;
}

template <typename T>
static T* upload(const T* host, size_t n) {
    T* dev = nullptr;
    CHECK_CUDA(cudaMalloc(&dev, n * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(dev, host, n * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

extern "C" {

void* binlm_v5_create(
    int V, int D, int L, int H, int MLP, int max_t, int gap_div, int max_shift,
    float head_scale, int max_M,
    const unsigned int* emb_p1, const unsigned int* emb_p0,
    const int* final_th0, const int* final_th1, const int* final_th2,
    const unsigned int* head_w1, const unsigned int* head_w0, const float* head_b)
{
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CU(cuInit(0));
    auto* ctx = new BinLMV5Context();
    ctx->V = V; ctx->D = D; ctx->L = L; ctx->H = H; ctx->DH = D / H;
    ctx->MLP = MLP; ctx->max_t = max_t; ctx->gap_div = gap_div;
    ctx->max_shift = max_shift; ctx->max_gap = max_shift * gap_div;
    ctx->head_scale = head_scale; ctx->max_M = max_M;

    ctx->mod = compile_v5_kernels();
    CHECK_CU(cuModuleGetFunction(&ctx->f_emb, ctx->mod, "emb_init_2p_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_q2p, ctx->mod, "res_q2p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_bmma_out, ctx->mod, "bmma_2p_out_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_glu, ctx->mod, "glu_2p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_bmma_res, ctx->mod, "bmma_2p_res_add_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_bmma_head, ctx->mod, "bmma_2p_head_k"));
    CHECK_CU(cuModuleGetFunction(&ctx->f_attn, ctx->mod, "bin_attn_2p_pow2_k"));

    size_t D_w = D >> 5;
    ctx->emb_p1 = upload(emb_p1, (size_t)V * D_w);
    ctx->emb_p0 = upload(emb_p0, (size_t)V * D_w);
    ctx->final_th0 = upload(final_th0, D);
    ctx->final_th1 = upload(final_th1, D);
    ctx->final_th2 = upload(final_th2, D);
    ctx->head_w1 = upload(head_w1, (size_t)V * D_w);
    ctx->head_w0 = upload(head_w0, (size_t)V * D_w);
    ctx->head_b = upload(head_b, V);
    ctx->layers.resize(L);

    size_t M_w = MLP >> 5;
    CHECK_CUDA(cudaMalloc(&ctx->d_ids, (size_t)max_M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_R, (size_t)max_M * D * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_X1, (size_t)max_M * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_X0, (size_t)max_M * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_QKV1, (size_t)max_M * 3 * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_QKV0, (size_t)max_M * 3 * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_CTX1, (size_t)max_M * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_CTX0, (size_t)max_M * D_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_UP1, (size_t)max_M * 2 * M_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_UP0, (size_t)max_M * 2 * M_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_H1, (size_t)max_M * M_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_H0, (size_t)max_M * M_w * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&ctx->d_logits, (size_t)max_M * V * sizeof(float)));
    return ctx;
}

void binlm_v5_set_layer(
    void* handle, int l,
    const int* pre_a_th0, const int* pre_a_th1, const int* pre_a_th2,
    const unsigned int* qkv_w1, const unsigned int* qkv_w0,
    const int* qkv_th0, const int* qkv_th1, const int* qkv_th2,
    const int* pos_bias,
    const int* ctx_th0, const int* ctx_th1, const int* ctx_th2,
    const unsigned int* o_w1, const unsigned int* o_w0, int o_shift,
    const int* pre_m_th0, const int* pre_m_th1, const int* pre_m_th2,
    const unsigned int* up_w1, const unsigned int* up_w0,
    const int* up_th0, const int* up_th1, const int* up_th2,
    const unsigned int* dn_w1, const unsigned int* dn_w0,
    const int* dn_rowsum, int dn_shift)
{
    auto* ctx = static_cast<BinLMV5Context*>(handle);
    auto& ly = ctx->layers[l];
    size_t D = ctx->D, D_w = D >> 5, MLP = ctx->MLP, M_w = MLP >> 5;
    ly.pre_a_th0 = upload(pre_a_th0, D); ly.pre_a_th1 = upload(pre_a_th1, D); ly.pre_a_th2 = upload(pre_a_th2, D);
    ly.qkv_w1 = upload(qkv_w1, 3 * D * D_w); ly.qkv_w0 = upload(qkv_w0, 3 * D * D_w);
    ly.qkv_th0 = upload(qkv_th0, 3 * D); ly.qkv_th1 = upload(qkv_th1, 3 * D); ly.qkv_th2 = upload(qkv_th2, 3 * D);
    ly.pos_bias = upload(pos_bias, (size_t)ctx->H * ctx->max_t);
    ly.ctx_th0 = upload(ctx_th0, D); ly.ctx_th1 = upload(ctx_th1, D); ly.ctx_th2 = upload(ctx_th2, D);
    ly.o_w1 = upload(o_w1, D * D_w); ly.o_w0 = upload(o_w0, D * D_w); ly.o_shift = o_shift;
    ly.pre_m_th0 = upload(pre_m_th0, D); ly.pre_m_th1 = upload(pre_m_th1, D); ly.pre_m_th2 = upload(pre_m_th2, D);
    ly.up_w1 = upload(up_w1, 2 * MLP * D_w); ly.up_w0 = upload(up_w0, 2 * MLP * D_w);
    ly.up_th0 = upload(up_th0, 2 * MLP); ly.up_th1 = upload(up_th1, 2 * MLP); ly.up_th2 = upload(up_th2, 2 * MLP);
    ly.dn_w1 = upload(dn_w1, D * M_w); ly.dn_w0 = upload(dn_w0, D * M_w);
    ly.dn_rowsum = upload(dn_rowsum, D); ly.dn_shift = dn_shift;
}

static void launch_v5_forward(BinLMV5Context* ctx, int B, int T, int include_head) {
    int M = B * T;
    int D = ctx->D, D_w = D >> 5, MLP = ctx->MLP, M_w = MLP >> 5, V = ctx->V;
    int N3D = 3 * D, N2M = 2 * MLP;
    int zero = 0, one = 1;

    {
        int total = M * D;
        void* args[] = {&ctx->emb_p1, &ctx->emb_p0, &ctx->d_ids, &ctx->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(ctx->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }

    for (int l = 0; l < ctx->L; ++l) {
        auto& ly = ctx->layers[l];
        {
            int total = M * D_w;
            void* args[] = {&ctx->d_R, &ly.pre_a_th0, &ly.pre_a_th1, &ly.pre_a_th2, &ctx->d_X1, &ctx->d_X0, &M, &D};
            CHECK_CU(cuLaunchKernel(ctx->f_q2p, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&ctx->d_X1, &ctx->d_X0, &ly.qkv_w1, &ly.qkv_w0, &ly.qkv_th0, &ly.qkv_th1, &ly.qkv_th2, &ctx->d_QKV1, &ctx->d_QKV0, &M, &N3D, &D_w, &zero};
            CHECK_CU(cuLaunchKernel(ctx->f_bmma_out, (N3D + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            int total_warps = B * T * ctx->H;
            void* args[] = {&ctx->d_QKV1, &ctx->d_QKV0, &ly.pos_bias, &ly.ctx_th0, &ly.ctx_th1, &ly.ctx_th2, &ctx->d_CTX1, &ctx->d_CTX0,
                            &B, &T, &ctx->H, &ctx->DH, &ctx->max_t, &ctx->gap_div, &ctx->max_shift, &ctx->max_gap};
            CHECK_CU(cuLaunchKernel(ctx->f_attn, (total_warps + 3) / 4, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            int* null_rs = nullptr;
            void* args[] = {&ctx->d_CTX1, &ctx->d_CTX0, &ly.o_w1, &ly.o_w0, &null_rs, &ctx->d_R, &M, &D, &D_w, &ly.o_shift, &zero};
            CHECK_CU(cuLaunchKernel(ctx->f_bmma_res, (D + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            int total = M * D_w;
            void* args[] = {&ctx->d_R, &ly.pre_m_th0, &ly.pre_m_th1, &ly.pre_m_th2, &ctx->d_X1, &ctx->d_X0, &M, &D};
            CHECK_CU(cuLaunchKernel(ctx->f_q2p, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&ctx->d_X1, &ctx->d_X0, &ly.up_w1, &ly.up_w0, &ly.up_th0, &ly.up_th1, &ly.up_th2, &ctx->d_UP1, &ctx->d_UP0, &M, &N2M, &D_w, &one};
            CHECK_CU(cuLaunchKernel(ctx->f_bmma_out, (N2M + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            int total = M * M_w;
            void* args[] = {&ctx->d_UP1, &ctx->d_UP0, &ctx->d_H1, &ctx->d_H0, &M, &M_w};
            CHECK_CU(cuLaunchKernel(ctx->f_glu, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&ctx->d_H1, &ctx->d_H0, &ly.dn_w1, &ly.dn_w0, &ly.dn_rowsum, &ctx->d_R, &M, &D, &M_w, &ly.dn_shift, &one};
            CHECK_CU(cuLaunchKernel(ctx->f_bmma_res, (D + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    }

    if (include_head) {
        {
            int total = M * D_w;
            void* args[] = {&ctx->d_R, &ctx->final_th0, &ctx->final_th1, &ctx->final_th2, &ctx->d_X1, &ctx->d_X0, &M, &D};
            CHECK_CU(cuLaunchKernel(ctx->f_q2p, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        {
            void* args[] = {&ctx->d_X1, &ctx->d_X0, &ctx->head_w1, &ctx->head_w0, &ctx->head_b, &ctx->d_logits, &ctx->head_scale, &M, &V, &D_w};
            CHECK_CU(cuLaunchKernel(ctx->f_bmma_head, (V + 63) / 64, (M + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    }
}

void binlm_v5_forward(void* handle, const int* h_ids, int B, int T, float* h_logits) {
    auto* ctx = static_cast<BinLMV5Context*>(handle);
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(ctx->d_ids, h_ids, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
    launch_v5_forward(ctx, B, T, 1);
    CHECK_CUDA(cudaMemcpy(h_logits, ctx->d_logits, (size_t)M * ctx->V * sizeof(float), cudaMemcpyDeviceToHost));
}

float binlm_v5_benchmark(void* handle, const int* h_ids, int B, int T, int iters, int include_head) {
    auto* ctx = static_cast<BinLMV5Context*>(handle);
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(ctx->d_ids, h_ids, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
    for (int i = 0; i < 5; ++i) launch_v5_forward(ctx, B, T, include_head);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) launch_v5_forward(ctx, B, T, include_head);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    return ms / iters;
}

void binlm_v5_destroy(void* handle) {
    auto* ctx = static_cast<BinLMV5Context*>(handle);
    if (!ctx) return;
    cudaFree(ctx->emb_p1); cudaFree(ctx->emb_p0);
    cudaFree(ctx->final_th0); cudaFree(ctx->final_th1); cudaFree(ctx->final_th2);
    cudaFree(ctx->head_w1); cudaFree(ctx->head_w0); cudaFree(ctx->head_b);
    for (auto& ly : ctx->layers) {
        cudaFree(ly.pre_a_th0); cudaFree(ly.pre_a_th1); cudaFree(ly.pre_a_th2);
        cudaFree(ly.qkv_w1); cudaFree(ly.qkv_w0);
        cudaFree(ly.qkv_th0); cudaFree(ly.qkv_th1); cudaFree(ly.qkv_th2);
        cudaFree(ly.pos_bias);
        cudaFree(ly.ctx_th0); cudaFree(ly.ctx_th1); cudaFree(ly.ctx_th2);
        cudaFree(ly.o_w1); cudaFree(ly.o_w0);
        cudaFree(ly.pre_m_th0); cudaFree(ly.pre_m_th1); cudaFree(ly.pre_m_th2);
        cudaFree(ly.up_w1); cudaFree(ly.up_w0);
        cudaFree(ly.up_th0); cudaFree(ly.up_th1); cudaFree(ly.up_th2);
        cudaFree(ly.dn_w1); cudaFree(ly.dn_w0); cudaFree(ly.dn_rowsum);
    }
    cudaFree(ctx->d_ids); cudaFree(ctx->d_R);
    cudaFree(ctx->d_X1); cudaFree(ctx->d_X0);
    cudaFree(ctx->d_QKV1); cudaFree(ctx->d_QKV0);
    cudaFree(ctx->d_CTX1); cudaFree(ctx->d_CTX0);
    cudaFree(ctx->d_UP1); cudaFree(ctx->d_UP0);
    cudaFree(ctx->d_H1); cudaFree(ctx->d_H0);
    cudaFree(ctx->d_logits);
    cuModuleUnload(ctx->mod);
    delete ctx;
}

} // extern "C"
