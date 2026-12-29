// Native Turing (sm_75) W2A4 (2-bit-plane W x 4-bit-plane RMS X) 8x BMMA CUDA inference engine for BinLM-v6.
// Every projection (QKV, O, Up12, Down, Head) runs 8 native 1-bit Turing Tensor Core ops:
//   mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc
// accumulated into 5 integer shift buckets:
//   dot = 45*K_bits - 2*((acc4<<4) + (acc3<<3) + (acc2<<2) + (acc1<<1) + acc0)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "binlm_v6_cuda CUDA err %d (%s) at %s:%d\n", _e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CU(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { const char* _s = nullptr; cuGetErrorString(_e, &_s); fprintf(stderr, "binlm_v6_cuda CU err %d (%s) at %s:%d\n", _e, _s ? _s : "?", __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_NVRTC(x) do { nvrtcResult _e = (x); if (_e != NVRTC_SUCCESS) { fprintf(stderr, "binlm_v6_cuda NVRTC err %d (%s) at %s:%d\n", _e, nvrtcGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)

static const char* BINLM_V6_KERNELS = R"CUDA(
extern "C" __global__ void emb_v6_k(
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

// Fused RMSNorm (optional when norm_w != nullptr) + 4-bit-plane RMS power-of-2 bit-packing.
// One block of 128 threads per row m in [0..M-1].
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
    __shared__ float smem[128];

    // Pass 1: if norm_w != nullptr, compute RMSNorm inv_rms
    float inv_rms = 1.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (int c = tid; c < D; c += 128) {
            float v = row[c];
            ss += v * v;
        }
        smem[tid] = ss;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        inv_rms = rsqrtf(smem[0] / (float)D + 1e-5f);
    }

    // Pass 2: compute post-norm RMS for 4-bit power-of-2 step
    float ss2 = 0.0f;
    for (int c = tid; c < D; c += 128) {
        float v = row[c];
        if (norm_w != nullptr) v = v * inv_rms * norm_w[c];
        ss2 += v * v;
    }
    smem[tid] = ss2;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float rms = sqrtf(smem[0] / (float)D + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f); // rms * 3.0 / 15.0
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    // Pass 3: quantize and pack 32 channels per thread into 4 bit-planes
    int D_words = D >> 5;
    for (int w = tid; w < D_words; w += 128) {
        int base = w << 5;
        unsigned int b3 = 0u, b2 = 0u, b1 = 0u, b0 = 0u;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            int c = base + b;
            float v = row[c];
            if (norm_w != nullptr) v = v * inv_rms * norm_w[c];
            float xn = v * inv_step;
            int idx = (int)floorf((xn + 16.0f) * 0.5f);
            if (idx < 0) idx = 0;
            if (idx > 15) idx = 15;
            if ((idx >> 3) & 1) b3 |= (1u << b);
            if ((idx >> 2) & 1) b2 |= (1u << b);
            if ((idx >> 1) & 1) b1 |= (1u << b);
            if (idx & 1)        b0 |= (1u << b);
        }
        size_t off = (size_t)m * D_words + w;
        X3[off] = b3;
        X2[off] = b2;
        X1[off] = b1;
        X0[off] = b0;
    }
}

// Fused SiLU(u1) * u2 + 4-bit-plane RMS power-of-2 bit-packing.
// UP has shape [M, 2*MLP], output H planes have shape [M, MLP/32].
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
    __shared__ float smem[128];

    float ss = 0.0f;
    for (int c = tid; c < MLP; c += 128) {
        float a = u1[c];
        float v = (a / (1.0f + expf(-a))) * u2[c];
        ss += v * v;
    }
    smem[tid] = ss;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float rms = sqrtf(smem[0] / (float)MLP + 1e-6f);
    float target = fmaxf(rms * 0.2f, 1e-6f);
    float exp_f = rintf(log2f(target));
    float step = exp2f(exp_f);
    float inv_step = exp2f(-exp_f);
    if (tid == 0) step_out[m] = step;

    int M_words = MLP >> 5;
    for (int w = tid; w < M_words; w += 128) {
        int base = w << 5;
        unsigned int b3 = 0u, b2 = 0u, b1 = 0u, b0 = 0u;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            int c = base + b;
            float a = u1[c];
            float v = (a / (1.0f + expf(-a))) * u2[c];
            float xn = v * inv_step;
            int idx = (int)floorf((xn + 16.0f) * 0.5f);
            if (idx < 0) idx = 0;
            if (idx > 15) idx = 15;
            if ((idx >> 3) & 1) b3 |= (1u << b);
            if ((idx >> 2) & 1) b2 |= (1u << b);
            if ((idx >> 1) & 1) b1 |= (1u << b);
            if (idx & 1)        b0 |= (1u << b);
        }
        size_t off = (size_t)m * M_words + w;
        H3[off] = b3;
        H2[off] = b2;
        H1[off] = b1;
        H0[off] = b0;
    }
}

// Native Turing 8x 1-bit BMMA for W2A4 (4 activation planes x 2 weight planes).
// Tile: 64x64 output per block, 4 warps (128 threads), K-tile = 16 u32 words (512 bits).
// Uses 5 integer shift-bucket accumulators (acc4..acc0) -> exact int32 dot -> scalar rescale.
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
                a3[i] = A3s[rr][k_word];
                a2[i] = A2s[rr][k_word];
                a1[i] = A1s[rr][k_word];
                a0[i] = A0s[rr][k_word];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rr = wx * 32 + j * 8 + group_id;
                b1[j] = B1s[rr][k_word];
                b0[j] = B0s[rr][k_word];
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

// Causal multi-head attention with learned pos_bias.
// Grid: (B * H, T), Block: 64 threads (DH=64, 1 thread per head channel).
extern "C" __global__ void attn_v6_k(
    const float* __restrict__ QKV,
    const float* __restrict__ pos_bias,
    float* __restrict__ CTX,
    int B, int T, int H, int DH, int max_t)
{
    int bh = blockIdx.x;
    int i = blockIdx.y;
    int c = threadIdx.x;
    if (c >= DH) return;
    int b = bh / H;
    int h = bh - b * H;
    int D = H * DH;
    int stride_tok = 3 * D;
    float inv_sqrt_dh = rsqrtf((float)DH);

    const float* q_ptr = QKV + ((size_t)(b * T + i) * stride_tok) + h * DH;
    float q_val = q_ptr[c];

    __shared__ float s_scores[256];
    __shared__ float s_red[64];

    float max_sc = -1e30f;
    for (int j = 0; j <= i; ++j) {
        const float* k_ptr = QKV + ((size_t)(b * T + j) * stride_tok) + D + h * DH;
        s_red[c] = q_val * k_ptr[c];
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (c < s) s_red[c] += s_red[c + s];
            __syncthreads();
        }
        if (c == 0) {
            float sc = s_red[0] * inv_sqrt_dh + pos_bias[h * max_t + (i - j)];
            s_scores[j] = sc;
            if (sc > max_sc) max_sc = sc;
        }
        __syncthreads();
    }
    if (c == 0) {
        float sum_e = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float e = expf(s_scores[j] - max_sc);
            s_scores[j] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (int j = 0; j <= i; ++j) s_scores[j] *= inv_sum;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float* v_ptr = QKV + ((size_t)(b * T + j) * stride_tok) + 2 * D + h * DH;
        acc += s_scores[j] * v_ptr[c];
    }
    CTX[(size_t)(b * T + i) * D + h * DH + c] = acc;
}
)CUDA";

struct LayerV6 {
    float *n1, *n2, *pb;
    unsigned int *qkv_w1, *qkv_w0;
    unsigned int *o_w1, *o_w0;
    unsigned int *up_w1, *up_w0;
    unsigned int *dn_w1, *dn_w0;
    float qkv_s, o_s, up_s, dn_s;
};

struct BinLMV6Engine {
    int V, D, L, H, DH, MLP, max_t, max_M;
    unsigned int *emb_p1, *emb_p0;
    float emb_s;
    float *nf_w;
    unsigned int *hd_w1, *hd_w0;
    float hd_s;
    float *hd_b;
    std::vector<LayerV6> layers;

    // Scratch buffers
    int *d_ids;
    float *d_R, *d_QKV, *d_CTX, *d_UP, *d_logits, *d_step;
    unsigned int *d_X3, *d_X2, *d_X1, *d_X0;
    unsigned int *d_H3, *d_H2, *d_H1, *d_H0;

    CUmodule mod;
    CUfunction f_emb, f_rmsq4, f_siluq4, f_bmma, f_attn;
};

static void* gpu_upload(const void* src, size_t nbytes) {
    void* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, nbytes));
    CHECK_CUDA(cudaMemcpy(p, src, nbytes, cudaMemcpyHostToDevice));
    return p;
}

extern "C" {

void* binlm_v6_create(
    int V, int D, int L, int H, int MLP, int max_t, int max_M,
    const void* emb_p1, const void* emb_p0, float emb_s,
    const void* nf_w,
    const void* hd_w1, const void* hd_w0, float hd_s, const void* hd_b)
{
    CHECK_CUDA(cudaFree(0));
    auto* e = new BinLMV6Engine();
    e->V = V; e->D = D; e->L = L; e->H = H; e->DH = D / H; e->MLP = MLP; e->max_t = max_t; e->max_M = max_M;
    e->emb_s = emb_s;
    e->hd_s = hd_s;
    e->layers.resize(L);

    int D_words = D / 32;
    int M_words = MLP / 32;

    e->emb_p1 = (unsigned int*)gpu_upload(emb_p1, (size_t)V * D_words * 4);
    e->emb_p0 = (unsigned int*)gpu_upload(emb_p0, (size_t)V * D_words * 4);
    e->nf_w   = (float*)gpu_upload(nf_w, (size_t)D * 4);
    e->hd_w1  = (unsigned int*)gpu_upload(hd_w1, (size_t)V * D_words * 4);
    e->hd_w0  = (unsigned int*)gpu_upload(hd_w0, (size_t)V * D_words * 4);
    e->hd_b   = (float*)gpu_upload(hd_b, (size_t)V * 4);

    CHECK_CUDA(cudaMalloc(&e->d_ids, (size_t)max_M * 4));
    CHECK_CUDA(cudaMalloc(&e->d_R, (size_t)max_M * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_QKV, (size_t)max_M * 3 * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_CTX, (size_t)max_M * D * 4));
    CHECK_CUDA(cudaMalloc(&e->d_UP, (size_t)max_M * 2 * MLP * 4));
    CHECK_CUDA(cudaMalloc(&e->d_logits, (size_t)max_M * V * 4));
    CHECK_CUDA(cudaMalloc(&e->d_step, (size_t)max_M * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X3, (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X2, (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X1, (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_X0, (size_t)max_M * D_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H3, (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H2, (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H1, (size_t)max_M * M_words * 4));
    CHECK_CUDA(cudaMalloc(&e->d_H0, (size_t)max_M * M_words * 4));

    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, BINLM_V6_KERNELS, "binlm_v6.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=compute_75", "--use_fast_math"};
    nvrtcResult r = nvrtcCompileProgram(prog, 2, opts);
    if (r != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::vector<char> log(log_sz + 1, 0);
        nvrtcGetProgramLog(prog, log.data());
        fprintf(stderr, "NVRTC log:\n%s\n", log.data());
        exit(1);
    }
    size_t ptx_sz = 0;
    CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
    std::vector<char> ptx(ptx_sz);
    CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
    CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    CHECK_CU(cuModuleLoadDataEx(&e->mod, ptx.data(), 0, nullptr, nullptr));
    CHECK_CU(cuModuleGetFunction(&e->f_emb,    e->mod, "emb_v6_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_rmsq4,  e->mod, "rmsnorm_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_siluq4, e->mod, "silu_mul_q4p_pack_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_bmma,   e->mod, "bmma_w2a4_k"));
    CHECK_CU(cuModuleGetFunction(&e->f_attn,   e->mod, "attn_v6_k"));
    return e;
}

void binlm_v6_set_layer(
    void* handle, int l,
    const void* n1, const void* n2, const void* pb,
    const void* qkv_w1, const void* qkv_w0, float qkv_s,
    const void* o_w1, const void* o_w0, float o_s,
    const void* up_w1, const void* up_w0, float up_s,
    const void* dn_w1, const void* dn_w0, float dn_s)
{
    auto* e = (BinLMV6Engine*)handle;
    int D = e->D, MLP = e->MLP, H = e->H, max_t = e->max_t;
    int D_words = D / 32, M_words = MLP / 32;
    auto& ly = e->layers[l];
    ly.n1     = (float*)gpu_upload(n1, (size_t)D * 4);
    ly.n2     = (float*)gpu_upload(n2, (size_t)D * 4);
    ly.pb     = (float*)gpu_upload(pb, (size_t)H * max_t * 4);
    ly.qkv_w1 = (unsigned int*)gpu_upload(qkv_w1, (size_t)(3 * D) * D_words * 4);
    ly.qkv_w0 = (unsigned int*)gpu_upload(qkv_w0, (size_t)(3 * D) * D_words * 4);
    ly.qkv_s  = qkv_s;
    ly.o_w1   = (unsigned int*)gpu_upload(o_w1, (size_t)D * D_words * 4);
    ly.o_w0   = (unsigned int*)gpu_upload(o_w0, (size_t)D * D_words * 4);
    ly.o_s    = o_s;
    ly.up_w1  = (unsigned int*)gpu_upload(up_w1, (size_t)(2 * MLP) * D_words * 4);
    ly.up_w0  = (unsigned int*)gpu_upload(up_w0, (size_t)(2 * MLP) * D_words * 4);
    ly.up_s   = up_s;
    ly.dn_w1  = (unsigned int*)gpu_upload(dn_w1, (size_t)D * M_words * 4);
    ly.dn_w0  = (unsigned int*)gpu_upload(dn_w0, (size_t)D * M_words * 4);
    ly.dn_s   = dn_s;
}

static void run_forward_device(BinLMV6Engine* e, int B, int T) {
    int M = B * T;
    int D = e->D, MLP = e->MLP, V = e->V, H = e->H, DH = e->DH, max_t = e->max_t;
    int D_words = D / 32, M_words = MLP / 32;
    float* null_f = nullptr;
    int zero = 0, one = 1;

    // Embedding
    {
        int total = M * D;
        void* args[] = {&e->emb_p1, &e->emb_p0, &e->emb_s, &e->d_ids, &e->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }

    int gm = (M + 63) / 64;
    int gn_qkv = (3 * D + 63) / 64;
    int gn_d   = (D + 63) / 64;
    int gn_up  = (2 * MLP + 63) / 64;
    int gn_v   = (V + 63) / 64;
    int n_qkv = 3 * D, n_up = 2 * MLP;

    for (int l = 0; l < e->L; ++l) {
        auto& ly = e->layers[l];
        // n1 + q4p pack
        {
            void* args[] = {&e->d_R, &ly.n1, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // QKV 8x BMMA
        {
            void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                            &ly.qkv_w1, &ly.qkv_w0, &ly.qkv_s, &null_f, &e->d_QKV, &M, &n_qkv, &D_words, &zero};
            CHECK_CU(cuLaunchKernel(e->f_bmma, gn_qkv, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Causal attention
        {
            void* args[] = {&e->d_QKV, &ly.pb, &e->d_CTX, &B, &T, &H, &DH, &max_t};
            CHECK_CU(cuLaunchKernel(e->f_attn, B * H, T, 1, DH, 1, 1, 0, nullptr, args, nullptr));
        }
        // CTX q4p pack (no norm)
        {
            void* args[] = {&e->d_CTX, &null_f, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // O 8x BMMA + residual add
        {
            void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                            &ly.o_w1, &ly.o_w0, &ly.o_s, &null_f, &e->d_R, &M, &D, &D_words, &one};
            CHECK_CU(cuLaunchKernel(e->f_bmma, gn_d, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // n2 + q4p pack
        {
            void* args[] = {&e->d_R, &ly.n2, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
            CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Up12 8x BMMA
        {
            void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                            &ly.up_w1, &ly.up_w0, &ly.up_s, &null_f, &e->d_UP, &M, &n_up, &D_words, &zero};
            CHECK_CU(cuLaunchKernel(e->f_bmma, gn_up, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Fused SiLU(u1)*u2 + q4p pack
        {
            void* args[] = {&e->d_UP, &e->d_H3, &e->d_H2, &e->d_H1, &e->d_H0, &e->d_step, &M, &MLP};
            CHECK_CU(cuLaunchKernel(e->f_siluq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Down 8x BMMA + residual add
        {
            void* args[] = {&e->d_H3, &e->d_H2, &e->d_H1, &e->d_H0, &e->d_step,
                            &ly.dn_w1, &ly.dn_w0, &ly.dn_s, &null_f, &e->d_R, &M, &D, &M_words, &one};
            CHECK_CU(cuLaunchKernel(e->f_bmma, gn_d, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    }

    // Final norm + q4p pack + Head 8x BMMA + bias
    {
        void* args[] = {&e->d_R, &e->nf_w, &e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step, &M, &D};
        CHECK_CU(cuLaunchKernel(e->f_rmsq4, M, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    }
    {
        void* args[] = {&e->d_X3, &e->d_X2, &e->d_X1, &e->d_X0, &e->d_step,
                        &e->hd_w1, &e->hd_w0, &e->hd_s, &e->hd_b, &e->d_logits, &M, &V, &D_words, &zero};
        CHECK_CU(cuLaunchKernel(e->f_bmma, gn_v, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    }
}

void binlm_v6_forward(void* handle, const int* h_ids, int B, int T, float* h_logits) {
    auto* e = (BinLMV6Engine*)handle;
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(e->d_ids, h_ids, (size_t)M * 4, cudaMemcpyHostToDevice));
    run_forward_device(e, B, T);
    CHECK_CUDA(cudaMemcpy(h_logits, e->d_logits, (size_t)M * e->V * 4, cudaMemcpyDeviceToHost));
}

float binlm_v6_benchmark(void* handle, const int* h_ids, int B, int T, int warmup, int iters) {
    auto* e = (BinLMV6Engine*)handle;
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

void binlm_v6_destroy(void* handle) {
    auto* e = (BinLMV6Engine*)handle;
    cudaFree(e->emb_p1); cudaFree(e->emb_p0); cudaFree(e->nf_w);
    cudaFree(e->hd_w1); cudaFree(e->hd_w0); cudaFree(e->hd_b);
    for (auto& ly : e->layers) {
        cudaFree(ly.n1); cudaFree(ly.n2); cudaFree(ly.pb);
        cudaFree(ly.qkv_w1); cudaFree(ly.qkv_w0);
        cudaFree(ly.o_w1); cudaFree(ly.o_w0);
        cudaFree(ly.up_w1); cudaFree(ly.up_w0);
        cudaFree(ly.dn_w1); cudaFree(ly.dn_w0);
    }
    cudaFree(e->d_ids); cudaFree(e->d_R); cudaFree(e->d_QKV); cudaFree(e->d_CTX);
    cudaFree(e->d_UP); cudaFree(e->d_logits); cudaFree(e->d_step);
    cudaFree(e->d_X3); cudaFree(e->d_X2); cudaFree(e->d_X1); cudaFree(e->d_X0);
    cudaFree(e->d_H3); cudaFree(e->d_H2); cudaFree(e->d_H1); cudaFree(e->d_H0);
    cuModuleUnload(e->mod);
    delete e;
}

} // extern "C"
