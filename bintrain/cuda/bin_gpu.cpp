#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <nvrtc.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "bintrain-gpu CUDA err %d (%s) at %s:%d\n", _e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CU(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { const char* _s = nullptr; cuGetErrorString(_e, &_s); fprintf(stderr, "bintrain-gpu CU err %d (%s) at %s:%d\n", _e, _s ? _s : "?", __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_NVRTC(x) do { nvrtcResult _e = (x); if (_e != NVRTC_SUCCESS) { fprintf(stderr, "bintrain-gpu NVRTC err %d (%s) at %s:%d\n", _e, nvrtcGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t _e = (x); if (_e != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "bintrain-gpu cuBLAS err %d at %s:%d\n", _e, __FILE__, __LINE__); exit(1); } } while(0)

static const char* KERNEL_SRC = R"CUDA(
#include <cuda_fp16.h>

static __device__ __forceinline__ int rsh_i32(int x, unsigned int sh) {
    return sh == 0 ? x : ((x + (1 << (sh - 1))) >> sh);
}
static __device__ __forceinline__ int clamp_gc(int x) {
    const int GC = 16384;
    return x > GC ? GC : (x < -GC ? -GC : x);
}

// 1. Gather packed embeddings: X0[m, w] = emb[emb_ids[m], w]
extern "C" __global__ void gather_emb_k(
    const unsigned int* __restrict__ emb,
    const unsigned int* __restrict__ ids,
    unsigned int* __restrict__ out,
    int M, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * W;
    if (idx >= total) return;
    int m = idx / W;
    int w = idx - m * W;
    out[idx] = emb[(size_t)ids[m] * W + w];
}

// 2. Turing sm_75 1-bit XOR+POPC BMMA forward with fused threshold + bitpack epilogue!
// X: [M, K_words] uint32, W: [N, K_words] uint32, th: [N] int32
// Y: [M, N_words] uint32, Win: [M, N_words] uint32
// Requires K_words % 4 == 0 (K % 128 == 0) and N % 64 == 0.
extern "C" __global__ void bmma_linear_fwd_k(
    const unsigned int* __restrict__ X,
    const unsigned int* __restrict__ W,
    const int* __restrict__ th,
    unsigned int* __restrict__ Y,
    unsigned int* __restrict__ Win,
    int M, int N, int K_words, int wnd)
{
    // 64x64 output tile, 4 warps (2x2), each warp computes 32x32 (4x4 m8n8k128 tiles)
    __shared__ unsigned int As[64][18];
    __shared__ unsigned int Bs[64][18];

    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wy = warp_id >> 1; // 0..1
    int wx = warp_id & 1;  // 0..1
    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;

    int acc[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = 0;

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
                    uint4 va = *reinterpret_cast<const uint4*>(&X[(size_t)(bm + r) * K_words + ko + c4]);
                    As[r][c4 + 0] = va.x; As[r][c4 + 1] = va.y; As[r][c4 + 2] = va.z; As[r][c4 + 3] = va.w;
                } else {
                    As[r][c4 + 0] = As[r][c4 + 1] = As[r][c4 + 2] = As[r][c4 + 3] = 0;
                }
                if (bn + r < N) {
                    uint4 vb = *reinterpret_cast<const uint4*>(&W[(size_t)(bn + r) * K_words + ko + c4]);
                    Bs[r][c4 + 0] = vb.x; Bs[r][c4 + 1] = vb.y; Bs[r][c4 + 2] = vb.z; Bs[r][c4 + 3] = vb.w;
                } else {
                    Bs[r][c4 + 0] = Bs[r][c4 + 1] = Bs[r][c4 + 2] = Bs[r][c4 + 3] = 0;
                }
            }
        }
        __syncthreads();

        int ks_max = step_words >> 2;
        for (int ks = 0; ks < ks_max; ++ks) {
            unsigned int a_frag[4];
            unsigned int b_frag[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                a_frag[i] = As[wy * 32 + i * 8 + group_id][k_word];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                b_frag[j] = Bs[wx * 32 + j * 8 + group_id][k_word];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
                        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1])
                        : "r"(a_frag[i]), "r"(b_frag[j])
                    );
                }
            }
        }
        __syncthreads();
    }

    int N_words = N >> 5;
    int word_col = (bn + wx * 32) >> 5;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        unsigned int ob = 0u, wb = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int pre0 = K_bits - 2 * acc[i][j][0] + th[c0];
            int pre1 = K_bits - 2 * acc[i][j][1] + th[c0 + 1];
            int b0 = j * 8 + thread_k * 2;
            if (pre0 >= 0) ob |= (1u << b0);
            if ((pre0 >= 0 ? pre0 : -pre0) <= wnd) wb |= (1u << b0);
            if (pre1 >= 0) ob |= (1u << (b0 + 1));
            if ((pre1 >= 0 ? pre1 : -pre1) <= wnd) wb |= (1u << (b0 + 1));
        }
        ob |= __shfl_xor_sync(0xffffffffu, ob, 1);
        ob |= __shfl_xor_sync(0xffffffffu, ob, 2);
        wb |= __shfl_xor_sync(0xffffffffu, wb, 1);
        wb |= __shfl_xor_sync(0xffffffffu, wb, 2);
        if (thread_k == 0 && r < M) {
            Y[(size_t)r * N_words + word_col] = ob;
            Win[(size_t)r * N_words + word_col] = wb;
        }
    }
}

// 3. Hard causal binary attention forward (T <= 32, DH <= 64, 64 % DH == 0)
static __device__ __forceinline__ unsigned long long get_part(
    const unsigned long long* q_row, int which, int h, int D, int DH)
{
    int o = which * D + h * DH;
    unsigned long long mask = (DH == 64) ? ~0ULL : ((1ULL << DH) - 1ULL);
    return (q_row[o >> 6] >> (o & 63)) & mask;
}

extern "C" __global__ void attend_fwd_k(
    const unsigned long long* __restrict__ QKV, // [B, T, 3 * (D/64)]
    const int* __restrict__ att,                // [H + H*T]
    unsigned long long* __restrict__ Y,         // [B, T, D/64]
    unsigned long long* __restrict__ sel_out,   // [B, T, H, 2]
    unsigned long long* __restrict__ near_out,  // [B, T, H, 2]
    unsigned long long* __restrict__ runner_out,// [B, T, H, 2]
    int B, int T, int D, int H,
    int previous_keys, int att_fallback, int rank_fallback, int self_only, int wa)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;
    int h = idx % H;
    int tmp = idx / H;
    int p = tmp % T;
    int b = tmp / T;

    int w64 = D >> 6;
    int DH = D / H;
    const unsigned long long* q_base = QKV + (size_t)b * T * 3 * w64;
    const unsigned long long* qp = q_base + (size_t)p * 3 * w64;
    unsigned long long qh = get_part(qp, 0, h, D, DH);
    int th = att[h];

    unsigned long long pl[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned int cnt = 0;
    unsigned long long sel0 = 0ULL, sel1 = 0ULL, near0 = 0ULL, near1 = 0ULL;
    int best_s = -2147483647 - 1, best_j = 0;
    int sec_s = -2147483647 - 1, sec_j = 0;

    int first = self_only ? p : 0;
    int last = (previous_keys && !self_only) ? (p > 0 ? p - 1 : 0) : p;

    for (int j = first; j <= last; ++j) {
        const unsigned long long* kj_row = q_base + (size_t)j * 3 * w64;
        unsigned long long kj = get_part(kj_row, 1, h, D, DH);
        int hd = __popcll(qh ^ kj);
        int score = DH - 2 * hd + att[H + h * T + (p - j)] - th;
        if (att_fallback && score >= best_s) {
            sec_s = best_s; sec_j = best_j;
            best_s = score; best_j = j;
        } else if (rank_fallback && score >= sec_s) {
            sec_s = score; sec_j = j;
        }
        int as = score >= 0 ? score : -score;
        if (as <= wa) {
            if (j < 64) near0 |= (1ULL << j); else near1 |= (1ULL << (j - 64));
        }
        if (score > 0) {
            if (j < 64) sel0 |= (1ULL << j); else sel1 |= (1ULL << (j - 64));
            cnt += 1;
            unsigned long long c = get_part(kj_row, 2, h, D, DH);
            #pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                unsigned long long nc = pl[bit] & c;
                pl[bit] ^= c;
                c = nc;
                if (c == 0) break;
            }
        }
    }
    unsigned long long run0 = 0ULL, run1 = 0ULL;
    if (rank_fallback) {
        if (cnt == 0 && sec_s != (-2147483647 - 1) && best_s - sec_s <= 2 * wa) {
            if (sec_j < 64) run0 = 1ULL << sec_j; else run1 = 1ULL << (sec_j - 64);
        }
    }
    if (att_fallback && cnt == 0) {
        int j = best_j;
        sel0 = (j < 64) ? (1ULL << j) : 0ULL;
        sel1 = (j >= 64) ? (1ULL << (j - 64)) : 0ULL;
        pl[0] = get_part(q_base + (size_t)j * 3 * w64, 2, h, D, DH);
        cnt = 1;
    }
    sel_out[(size_t)idx * 2] = sel0;
    sel_out[(size_t)idx * 2 + 1] = sel1;
    near_out[(size_t)idx * 2] = near0;
    near_out[(size_t)idx * 2 + 1] = near1;
    if (rank_fallback) {
        runner_out[(size_t)idx * 2] = run0;
        runner_out[(size_t)idx * 2 + 1] = run1;
    }

    unsigned int need = (cnt + 1) >> 1;
    unsigned long long gt = 0ULL, eq = ~0ULL;
    #pragma unroll
    for (int bit = 7; bit >= 0; --bit) {
        if (((need >> bit) & 1u) == 0u) {
            gt |= eq & pl[bit];
            eq &= ~pl[bit];
        } else {
            eq &= pl[bit];
        }
    }
    unsigned long long mask = (DH == 64) ? ~0ULL : ((1ULL << DH) - 1ULL);
    unsigned long long val = (gt | eq) & mask;
    int o = h * DH;
    unsigned long long* yp = Y + ((size_t)b * T + p) * w64;
    if (DH == 64) {
        yp[o >> 6] = val;
    } else {
        atomicOr(&yp[o >> 6], val << (o & 63));
    }
}

// 4. Boolean residual gate forward (Rule::Gate): out = (b & a) | (~b & s)
extern "C" __global__ void gate_fwd_k(
    const unsigned int* __restrict__ S,
    unsigned int* __restrict__ Raw,
    unsigned int* __restrict__ Win,
    unsigned int* __restrict__ Out,
    int M, int W, unsigned long long att_channels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * W;
    if (idx >= total) return;
    int m = idx / W;
    int w = idx - m * W;
    unsigned int s = S[idx];
    unsigned int a = Raw[(size_t)m * 2 * W + w];
    unsigned int b = Raw[(size_t)m * 2 * W + W + w];
    if (att_channels != 0ULL) {
        unsigned int ac = (w & 1) ? (unsigned int)(att_channels >> 32) : (unsigned int)(att_channels & 0xffffffffULL);
        b |= ac;
        Raw[(size_t)m * 2 * W + W + w] = b;
        Win[(size_t)m * 2 * W + W + w] &= ~ac;
    }
    Out[idx] = (b & a) | (~b & s);
}

// 5. Terminal head forward + softmax cross-entropy + integer error signal
extern "C" __global__ void head_fwd_bwd_k(
    const unsigned int* __restrict__ X_top, // [M, W]
    const unsigned int* __restrict__ W_head,// [V, W]
    const int* __restrict__ hb,             // [V]
    const unsigned short* __restrict__ tgts,// [M]
    const unsigned int* __restrict__ soft_rows, // optional [M]
    const short* __restrict__ soft_pseudo,      // optional [n_ctx * V]
    int soft_mass,
    __half* __restrict__ err_fp16,          // [M, V] (optional if !backward)
    int* __restrict__ g_hb,                 // [V] (optional if !train_head)
    double* __restrict__ losses,            // [M]
    int M, int W, int D, int V, double scale, int backward, int train_head)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;

    extern __shared__ unsigned char smem[];
    unsigned int* sx = reinterpret_cast<unsigned int*>(smem);
    double* slog = reinterpret_cast<double*>(sx + W); // [V]
    double* sred = slog + V;                          // [256]

    for (int w = tid; w < W; w += blockDim.x) sx[w] = X_top[(size_t)m * W + w];
    __syncthreads();

    double local_max = -1e300;
    for (int c = tid; c < V; c += blockDim.x) {
        int hd = 0;
        const unsigned int* wr = W_head + (size_t)c * W;
        for (int w = 0; w < W; ++w) hd += __popc(sx[w] ^ wr[w]);
        double lg = (double)(D - 2 * hd + hb[c]) * scale;
        slog[c] = lg;
        if (lg > local_max) local_max = lg;
    }
    sred[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && sred[tid + s] > sred[tid]) sred[tid] = sred[tid + s];
        __syncthreads();
    }
    double mx = sred[0];

    double local_sum = 0.0;
    for (int c = tid; c < V; c += blockDim.x) {
        double e = exp(slog[c] - mx);
        slog[c] = e;
        local_sum += e;
    }
    sred[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sred[tid] += sred[tid + s];
        __syncthreads();
    }
    double z = sred[0];

    int tgt = (int)tgts[m];
    if (tid == 0) {
        // Compute target logit cleanly: log(slog[tgt]) + mx = target_logit, so NLL = log(z) - log(slog[tgt])
        losses[m] = log(z / slog[tgt]);
    }
    if (!backward) return;

    unsigned int srow = soft_rows ? soft_rows[m] : 0u;
    for (int c = tid; c < V; c += blockDim.x) {
        double p = slog[c] / z;
        int e = (int)llround((p - (c == tgt ? 1.0 : 0.0)) * 1024.0);
        if (soft_rows) {
            if (c == tgt) e += soft_mass;
            e -= (int)soft_pseudo[(size_t)srow * V + c];
        }
        err_fp16[(size_t)m * V + c] = __float2half((float)e);
        if (train_head && e != 0) atomicAdd(&g_hb[c], e);
    }
}

// 6. Scale/rsh head backward output: g[i] = rsh(lrintf(gin_f32[i]), 2)
extern "C" __global__ void head_gin_to_i32_k(
    const float* __restrict__ gin_f32,
    int* __restrict__ g,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) g[i] = rsh_i32((int)lrintf(gin_f32[i]), 2u);
}

// 7. Boolean residual gate backward (Rule::Gate)
// Produces gs [M, D] int32, z_ab [M, 2*D] half, and accumulates th_votes [2*D] int32!
extern "C" __global__ void gate_bwd_k(
    const unsigned int* __restrict__ S,   // [M, W]
    const unsigned int* __restrict__ Raw, // [M, 2*W]
    const unsigned int* __restrict__ Win, // [M, 2*W]
    const int* __restrict__ g,            // [M, D]
    int* __restrict__ gs,                 // [M, D]
    __half* __restrict__ z_ab,            // [M, 2*D]
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D;
    if (idx >= total) return;
    int m = idx / D;
    int d = idx - m * D;
    int W = D >> 5;
    int w = d >> 5;
    int bit = d & 31;

    int sb = (S[(size_t)m * W + w] >> bit) & 1;
    int ab = (Raw[(size_t)m * 2 * W + w] >> bit) & 1;
    int bb = (Raw[(size_t)m * 2 * W + W + w] >> bit) & 1;
    int wa = (Win[(size_t)m * 2 * W + w] >> bit) & 1;
    int wb = (Win[(size_t)m * 2 * W + W + w] >> bit) & 1;

    int gv = g[idx];
    gs[idx] = bb ? 0 : gv;
    int za = (bb && wa) ? gv : 0;
    int zb = ((ab != sb) && wb) ? (ab ? gv : -gv) : 0;
    z_ab[(size_t)m * 2 * D + d] = __float2half((float)za);
    z_ab[(size_t)m * 2 * D + D + d] = __float2half((float)zb);
}

// 8. Apply rsh + clamp after cuBLAS backward GEMM, optionally mask by win -> half, OR add into residual g!
extern "C" __global__ void lin_bwd_post_k(
    const float* __restrict__ gin_f32,
    const unsigned int* __restrict__ win_bits, // optional: if non-null, write masked half to z_out
    __half* __restrict__ z_out,                // optional
    int* __restrict__ g_out,                   // optional: if non-null, write or add int32
    int add_to_g, int M, int K, unsigned int sh)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * K;
    if (idx >= total) return;
    int v = clamp_gc(rsh_i32((int)lrintf(gin_f32[idx]), sh));
    if (win_bits) {
        int m = idx / K;
        int k = idx - m * K;
        int W = K >> 5;
        int wb = (win_bits[(size_t)m * W + (k >> 5)] >> (k & 31)) & 1;
        z_out[idx] = __float2half((float)(wb ? v : 0));
    }
    if (g_out) {
        if (add_to_g) g_out[idx] = clamp_gc(g_out[idx] + v);
        else g_out[idx] = v;
    }
}

// 9. Attention backward (1 warp = 32 threads per (b, h); supports DH <= 64, T <= 128)
extern "C" __global__ void attend_bwd_k(
    const unsigned long long* __restrict__ QKV, // [B, T, 3 * (D/64)]
    const unsigned long long* __restrict__ sel_arr,   // [B, T, H, 2]
    const unsigned long long* __restrict__ near_arr,  // [B, T, H, 2]
    const unsigned long long* __restrict__ runner_arr,// [B, T, H, 2]
    const unsigned int* __restrict__ qwin,      // [B, T, 3 * (D/32)]
    const int* __restrict__ gy,                 // [B, T, D]
    __half* __restrict__ zq_fp16,               // [B, T, 3 * D]
    int* __restrict__ ga,                       // [H + H * T]
    int B, int T, int D, int H, int rank_fallback)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh - b * H;
    int lane = threadIdx.x; // 0..31

    int DH = D / H;
    int w64 = D >> 6;
    int w32 = D >> 5;
    const unsigned long long* q_base = QKV + (size_t)b * T * 3 * w64;

    // Each lane owns up to 2 channels: c0 = lane, c1 = lane + 32 (if < DH)
    int gq_q0[128], gq_q1[128], gq_k0[128], gq_k1[128], gq_v0[128], gq_v1[128];
    for (int t = 0; t < T; ++t) {
        gq_q0[t] = gq_q1[t] = gq_k0[t] = gq_k1[t] = gq_v0[t] = gq_v1[t] = 0;
    }

    int c0 = lane;
    int c1 = lane + 32;
    bool has0 = c0 < DH;
    bool has1 = c1 < DH;

    for (int p = 0; p < T; ++p) {
        size_t ph_idx = (size_t)((b * T + p) * H + h) * 2;
        unsigned long long sel0 = sel_arr[ph_idx], sel1 = sel_arr[ph_idx + 1];
        unsigned long long near0 = near_arr[ph_idx], near1 = near_arr[ph_idx + 1];
        unsigned long long run0 = rank_fallback ? runner_arr[ph_idx] : 0ULL;
        unsigned long long run1 = rank_fallback ? runner_arr[ph_idx + 1] : 0ULL;
        bool has_runner = (run0 | run1) != 0ULL;
        const int* gyh = gy + ((size_t)b * T + p) * D + h * DH;
        int gy0 = has0 ? gyh[c0] : 0;
        int gy1 = has1 ? gyh[c1] : 0;
        unsigned long long qh = get_part(q_base + (size_t)p * 3 * w64, 0, h, D, DH);

        int rank_vote = 0;
        if (has_runner) {
            int win_j = sel0 ? (__ffsll((long long)sel0) - 1) : (64 + __ffsll((long long)sel1) - 1);
            int run_j = run0 ? (__ffsll((long long)run0) - 1) : (64 + __ffsll((long long)run1) - 1);
            unsigned long long vw = get_part(q_base + (size_t)win_j * 3 * w64, 2, h, D, DH);
            unsigned long long vr = get_part(q_base + (size_t)run_j * 3 * w64, 2, h, D, DH);
            int d_local = 0;
            if (has0) d_local += gy0 * ((int)((vw >> c0) & 1ULL) - (int)((vr >> c0) & 1ULL));
            if (has1) d_local += gy1 * ((int)((vw >> c1) & 1ULL) - (int)((vr >> c1) & 1ULL));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) d_local += __shfl_xor_sync(0xffffffffu, d_local, off);
            rank_vote = rsh_i32(d_local, 2u);
        }

        for (int j = 0; j <= p; ++j) {
            bool s = (j < 64) ? (((sel0 >> j) & 1ULL) != 0ULL) : (((sel1 >> (j - 64)) & 1ULL) != 0ULL);
            bool nr = (j < 64) ? (((near0 >> j) & 1ULL) != 0ULL) : (((near1 >> (j - 64)) & 1ULL) != 0ULL);
            bool rk = (j < 64) ? (((run0 >> j) & 1ULL) != 0ULL) : (((run1 >> (j - 64)) & 1ULL) != 0ULL);
            if (!s && !nr && !rk) continue;
            const unsigned long long* qj = q_base + (size_t)j * 3 * w64;
            unsigned long long vj = get_part(qj, 2, h, D, DH);
            if (s) {
                if (has0) gq_v0[j] += gy0;
                if (has1) gq_v1[j] += gy1;
            }
            if (nr || (has_runner && (s || rk))) {
                unsigned long long kj = get_part(qj, 1, h, D, DH);
                int ds_local = 0;
                if (has0) ds_local += ((vj >> c0) & 1ULL) ? gy0 : -gy0;
                if (has1) ds_local += ((vj >> c1) & 1ULL) ? gy1 : -gy1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) ds_local += __shfl_xor_sync(0xffffffffu, ds_local, off);
                int ds = (nr ? rsh_i32(ds_local, 3u) : 0) + (rk ? -rank_vote : (s ? rank_vote : 0));
                if (ds != 0) {
                    if (has0) {
                        gq_q0[p] += ((kj >> c0) & 1ULL) ? ds : -ds;
                        gq_k0[j] += ((qh >> c0) & 1ULL) ? ds : -ds;
                    }
                    if (has1) {
                        gq_q1[p] += ((kj >> c1) & 1ULL) ? ds : -ds;
                        gq_k1[j] += ((qh >> c1) & 1ULL) ? ds : -ds;
                    }
                    if (lane == 0) {
                        atomicAdd(&ga[H + h * T + (p - j)], ds);
                        atomicAdd(&ga[h], -ds);
                    }
                }
            }
        }
    }

    // Mask by qwin and write to zq_fp16 [B*T, 3*D]
    for (int p = 0; p < T; ++p) {
        size_t row = (size_t)b * T + p;
        const unsigned int* qw = qwin + row * 3 * w32;
        __half* zo = zq_fp16 + row * 3 * D;
        if (has0) {
            int r0 = h * DH + c0;
            int wq = (qw[r0 >> 5] >> (r0 & 31)) & 1;
            int wk = (qw[(D + r0) >> 5] >> ((D + r0) & 31)) & 1;
            int wv = (qw[(2 * D + r0) >> 5] >> ((2 * D + r0) & 31)) & 1;
            zo[r0] = __float2half((float)(wq ? clamp_gc(gq_q0[p]) : 0));
            zo[D + r0] = __float2half((float)(wk ? clamp_gc(gq_k0[p]) : 0));
            zo[2 * D + r0] = __float2half((float)(wv ? clamp_gc(gq_v0[p]) : 0));
        }
        if (has1) {
            int r1 = h * DH + c1;
            int wq = (qw[r1 >> 5] >> (r1 & 31)) & 1;
            int wk = (qw[(D + r1) >> 5] >> ((D + r1) & 31)) & 1;
            int wv = (qw[(2 * D + r1) >> 5] >> ((2 * D + r1) & 31)) & 1;
            zo[r1] = __float2half((float)(wq ? clamp_gc(gq_q1[p]) : 0));
            zo[D + r1] = __float2half((float)(wk ? clamp_gc(gq_k1[p]) : 0));
            zo[2 * D + r1] = __float2half((float)(wv ? clamp_gc(gq_v1[p]) : 0));
        }
    }
}

// 10. Unpack packed uint32 bits -> half (+1.0 / -1.0)
extern "C" __global__ void unpack_bits_fp16_k(
    const unsigned int* __restrict__ bits,
    __half* __restrict__ out,
    size_t n_words)
{
    size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n_words) return;
    unsigned int wd = bits[w];
    __half* dst = out + w * 32;
    __half pos = __float2half(1.0f);
    __half neg = __float2half(-1.0f);
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        dst[b] = ((wd >> b) & 1u) ? pos : neg;
    }
}

// 11. Accumulate weight votes with decay: acc[i] = (acc[i] - (acc[i] >> dec)) + lrintf(dgw[i])
extern "C" __global__ void acc_votes_k(
    int* __restrict__ acc,
    const float* __restrict__ dgw,
    size_t n, unsigned int dec)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = acc[i];
    a -= (a >> dec);
    a += (int)lrintf(dgw[i]);
    acc[i] = a;
}

// 12. Threshold votes: th_acc[r] = (th_acc[r] - (th_acc[r] >> dec)) + sum_m Z_fp16[m, r]
extern "C" __global__ void acc_th_votes_k(
    const __half* __restrict__ Z, // [M, N]
    int* __restrict__ th_acc,     // [N]
    int M, int N, unsigned int dec)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int sum = 0;
    for (int m = 0; m < M; ++m) sum += (int)lrintf(__half2float(Z[(size_t)m * N + r]));
    int a = th_acc[r];
    a -= (a >> dec);
    a += sum;
    th_acc[r] = a;
}

// 13. Subsample signed flip scores for threshold selection: sc[j] = (w_bit ? acc : -acc)
extern "C" __global__ void sample_scores_k(
    const unsigned int* __restrict__ W,
    const int* __restrict__ acc,
    int* __restrict__ out,
    size_t offset, size_t n_samples, size_t stride)
{
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_samples) return;
    size_t i = offset + j * stride;
    int bit = (W[i >> 5] >> (i & 31)) & 1;
    int a = acc[i];
    int s = bit ? a : (a == (-2147483647 - 1) ? 2147483647 : -a);
    out[j] = s;
}

// 14. Apply weight flips (1 thread per uint32 word = 32 weights, capped at quota even under ties!)
extern "C" __global__ void apply_flips_k(
    unsigned int* __restrict__ W,
    __half* __restrict__ W_fp16,
    int* __restrict__ acc,
    unsigned long long* __restrict__ flip_count,
    size_t word_offset, size_t n_words, int tau, unsigned long long quota)
{
    size_t lw = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (lw >= n_words) return;
    size_t w = word_offset + lw;
    unsigned int wd = W[w];
    unsigned int flip_mask = 0u;
    size_t base = w * 32;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        int bit = (wd >> b) & 1;
        int a = acc[base + b];
        int s = bit ? a : (a == (-2147483647 - 1) ? 2147483647 : -a);
        if (s > tau || (s == tau && atomicAdd(flip_count, 1ULL) < quota)) {
            if (s > tau) atomicAdd(flip_count, 1ULL);
            flip_mask |= (1u << b);
            acc[base + b] = 0;
            W_fp16[base + b] = __float2half(bit ? -1.0f : 1.0f);
        }
    }
    if (flip_mask) {
        W[w] = wd ^ flip_mask;
    }
}

// 15. Scatter-add embedding votes: acc_emb[ids[m], d] += g[m, d]
extern "C" __global__ void scatter_emb_votes_k(
    const unsigned int* __restrict__ ids,
    const int* __restrict__ g,
    int* __restrict__ acc_emb,
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D;
    if (idx >= total) return;
    int m = idx / D;
    int d = idx - m * D;
    int v = g[idx];
    if (v != 0) atomicAdd(&acc_emb[(size_t)ids[m] * D + d], v);
}

// 16. Decay an int32 array in-place
extern "C" __global__ void decay_i32_k(int* __restrict__ acc, size_t n, unsigned int dec)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { int a = acc[i]; acc[i] = a - (a >> dec); }
}

// 17. Pure-GPU per-row RMS + 1024-bin histogram of normalized positive flip scores (ZERO host sync!)
// Grid: rows blocks, Block: 256 threads. row_offset in rows.
extern "C" __global__ void row_rms_hist_k(
    const unsigned int* __restrict__ W,
    const int* __restrict__ acc,
    float* __restrict__ row_rms,
    unsigned int* __restrict__ hist,
    int row_offset, int cols, int use_rownorm)
{
    int lr = blockIdx.x;
    int r = row_offset + lr;
    int tid = threadIdx.x;
    __shared__ float ssum[256];
    __shared__ unsigned int shist[1024];
    for (int i = tid; i < 1024; i += 256) shist[i] = 0u;

    size_t base = (size_t)r * cols;
    float sum2 = 0.0f;
    if (use_rownorm) {
        for (int c = tid; c < cols; c += 256) {
            float a = (float)acc[base + c];
            sum2 += a * a;
        }
    }
    ssum[tid] = sum2;
    __syncthreads();
    if (use_rownorm) {
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
    }
    float inv_scale = use_rownorm ? (128.0f / (sqrtf(ssum[0] / (float)cols) + 1.0f)) : 1.0f;
    if (tid == 0) row_rms[lr] = inv_scale;
    __syncthreads();

    int w_cols = cols >> 5;
    size_t w_base = (size_t)r * w_cols;
    for (int c = tid; c < cols; c += 256) {
        int bit = (W[w_base + (c >> 5)] >> (c & 31)) & 1;
        int a = acc[base + c];
        int s = bit ? a : (a == (-2147483647 - 1) ? 2147483647 : -a);
        if (s > 0) {
            int bin;
            if (use_rownorm) {
                bin = (int)((float)s * inv_scale);
                if (bin < 1) bin = 1;
                if (bin > 1023) bin = 1023;
            } else {
                // Log-linear binning for unnormalized int32 scores
                bin = (int)(log2f((float)s + 1.0f) * 32.0f);
                if (bin < 1) bin = 1;
                if (bin > 1023) bin = 1023;
            }
            atomicAdd(&shist[bin], 1u);
        }
    }
    __syncthreads();
    for (int i = tid; i < 1024; i += 256) {
        if (shist[i]) atomicAdd(&hist[i], shist[i]);
    }
}

// 18. Find threshold bin on GPU (1 block, 1 thread): writes tau_info[0]=tau_bin, tau_info[1]=tie_quota
extern "C" __global__ void find_tau_bin_k(
    const unsigned int* __restrict__ hist,
    unsigned int* __restrict__ tau_info,
    unsigned int quota)
{
    if (threadIdx.x != 0) return;
    unsigned int cum = 0;
    unsigned int tau_bin = 1024;
    unsigned int tie_quota = 0;
    for (int b = 1023; b >= 1; --b) {
        unsigned int c = hist[b];
        if (cum + c >= quota) {
            tau_bin = (unsigned int)b;
            tie_quota = quota - cum;
            break;
        }
        cum += c;
    }
    if (tau_bin == 1024 && cum > 0) {
        tau_bin = 1;
        tie_quota = quota;
    }
    tau_info[0] = tau_bin;
    tau_info[1] = tie_quota;
    tau_info[2] = 0u; // tie_used counter
}

// 19. Pure-GPU normalized flip apply (1 thread per uint32 word = 32 weights, optional W_fp16 update)
extern "C" __global__ void apply_flips_norm_k(
    unsigned int* __restrict__ W,
    __half* __restrict__ W_fp16,
    int* __restrict__ acc,
    const float* __restrict__ row_rms,
    unsigned int* __restrict__ tau_info,
    unsigned long long* __restrict__ flip_count,
    int row_offset, int rows, int cols, int use_rownorm)
{
    int w_cols = cols >> 5;
    size_t lw = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_w = (size_t)rows * w_cols;
    if (lw >= total_w) return;
    unsigned int tau_bin = tau_info[0];
    if (tau_bin >= 1024u) return;
    unsigned int tie_quota = tau_info[1];

    int lr = (int)(lw / w_cols);
    int wc = (int)(lw - (size_t)lr * w_cols);
    int r = row_offset + lr;
    size_t w = (size_t)r * w_cols + wc;
    unsigned int wd = W[w];
    float inv_scale = row_rms[lr];
    unsigned int flip_mask = 0u;
    size_t base = (size_t)r * cols + (size_t)wc * 32;
    int local_flips = 0;

    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        int bit = (wd >> b) & 1;
        int a = acc[base + b];
        int s = bit ? a : (a == (-2147483647 - 1) ? 2147483647 : -a);
        if (s > 0) {
            unsigned int bin;
            if (use_rownorm) {
                int bi = (int)((float)s * inv_scale);
                bin = (unsigned int)(bi < 1 ? 1 : (bi > 1023 ? 1023 : bi));
            } else {
                int bi = (int)(log2f((float)s + 1.0f) * 32.0f);
                bin = (unsigned int)(bi < 1 ? 1 : (bi > 1023 ? 1023 : bi));
            }
            if (bin > tau_bin || (bin == tau_bin && atomicAdd(&tau_info[2], 1u) < tie_quota)) {
                flip_mask |= (1u << b);
                acc[base + b] = 0;
                if (W_fp16) W_fp16[base + b] = __float2half(bit ? -1.0f : 1.0f);
                local_flips++;
            }
        }
    }
    if (flip_mask) {
        W[w] = wd ^ flip_mask;
        atomicAdd(flip_count, (unsigned long long)local_flips);
    }
}

// 20. Initialize latent FP32 weights u from packed 1-bit W: u = bit ? +u_init : -u_init
extern "C" __global__ void init_latent_k(
    const unsigned int* __restrict__ W,
    float* __restrict__ u,
    float* __restrict__ m,
    size_t n_words, float u_init)
{
    size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n_words) return;
    unsigned int wd = W[w];
    size_t base = w * 32;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        u[base + b] = ((wd >> b) & 1u) ? u_init : -u_init;
        m[base + b] = 0.0f;
    }
}

// 21. Pure-GPU Binary Latent AdamW (STE) with per-row RMS preconditioning (1 block per row, 256 threads)
// Reads gradient from int32 acc[rows, cols], updates momentum m and latent u in [-1, 1],
// flips packed 1-bit W and W_fp16 whenever sign(u) crosses 0, and resets acc = 0.
extern "C" __global__ void latent_adam_step_k(
    unsigned int* __restrict__ W,
    __half* __restrict__ W_fp16,
    int* __restrict__ acc,
    float* __restrict__ u,
    float* __restrict__ m_buf,
    float* __restrict__ v_row,
    unsigned long long* __restrict__ flip_count,
    int rows, int cols, float lr, float beta1, float beta2)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float ssum[256];
    size_t base = (size_t)r * cols;
    float sum2 = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float g = (float)acc[base + c];
        sum2 += g * g;
    }
    ssum[tid] = sum2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    __shared__ float s_inv_rms;
    if (tid == 0) {
        float rms2 = ssum[0] / (float)cols;
        float vr = v_row[r];
        float v_new = (vr == 0.0f) ? rms2 : (beta2 * vr + (1.0f - beta2) * rms2);
        v_row[r] = v_new;
        s_inv_rms = (v_new > 1e-8f) ? rsqrtf(v_new + 1e-6f) : 0.0f;
    }
    __syncthreads();
    float inv_rms = s_inv_rms;
    int w_cols = cols >> 5;
    size_t w_base = (size_t)r * w_cols;
    unsigned long long local_flips = 0;

    for (int wc = tid; wc < w_cols; wc += 256) {
        unsigned int wd = W[w_base + wc];
        unsigned int flip_mask = 0u;
        size_t cbase = base + (size_t)wc * 32;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            size_t idx = cbase + b;
            float g = (float)acc[idx];
            acc[idx] = 0;
            float g_hat = g * inv_rms;
            float m_new = beta1 * m_buf[idx] + (1.0f - beta1) * g_hat;
            m_buf[idx] = m_new;
            float u_new = u[idx] - lr * m_new;
            if (u_new > 1.0f) u_new = 1.0f;
            if (u_new < -1.0f) u_new = -1.0f;
            u[idx] = u_new;
            int old_bit = (wd >> b) & 1;
            int new_bit = (u_new >= 0.0f) ? 1 : 0;
            if (new_bit != old_bit) {
                flip_mask |= (1u << b);
                if (W_fp16) W_fp16[idx] = __float2half(new_bit ? 1.0f : -1.0f);
                local_flips++;
            }
        }
        if (flip_mask) W[w_base + wc] = wd ^ flip_mask;
    }
    if (local_flips) atomicAdd(flip_count, local_flips);
}
)CUDA";

struct GpuLin {
    int rows, cols; // cols = K, rows = N
    int wnd;
    unsigned int sh;
    unsigned int* d_w = nullptr;     // [rows, cols/32]
    __half* d_w16 = nullptr;         // [rows, cols]
    int* d_th = nullptr;             // [rows]
    int* d_acc = nullptr;            // [rows * cols]
    int* d_th_acc = nullptr;         // [rows]
    float* d_u = nullptr;            // lazy FP32 latent weights for rown=2
    float* d_m = nullptr;            // lazy FP32 momentum for rown=2
    float* d_v_row = nullptr;        // [rows] per-row second moment for rown=2
};

struct GpuLayer {
    GpuLin qkv, ao, m1, m2;
    int* d_att = nullptr;            // [H + H*T]
    int* d_att_acc = nullptr;        // [H + H*T]
    int* d_att_g = nullptr;          // [H + H*T] scratch per step
    // Activations saved for backward:
    unsigned int* d_q = nullptr;     // [M, 3*W]
    unsigned int* d_qwin = nullptr;  // [M, 3*W]
    unsigned int* d_y = nullptr;     // [M, W]
    unsigned int* d_raw1 = nullptr;  // [M, 2*W]
    unsigned int* d_win1 = nullptr;  // [M, 2*W]
    unsigned int* d_mid = nullptr;   // [M, W]
    unsigned int* d_h = nullptr;     // [M, MH*W]
    unsigned int* d_hwin = nullptr;  // [M, MH*W]
    unsigned int* d_raw2 = nullptr;  // [M, 2*W]
    unsigned int* d_win2 = nullptr;  // [M, 2*W]
    unsigned long long* d_sel = nullptr;   // [M, H, 2]
    unsigned long long* d_near = nullptr;  // [M, H, 2]
    unsigned long long* d_runner = nullptr;// [M, H, 2]
};

struct BinGpu {
    int L, H, MH, T, D, V, B_max, M_max, W, emb_rows;
    int previous_keys, att_fallback, rank_fallback, self_only, wa;
    unsigned long long att_channels;

    CUmodule mod = nullptr;
    CUfunction fn_gather_emb = nullptr;
    CUfunction fn_bmma_fwd = nullptr;
    CUfunction fn_attend_fwd = nullptr;
    CUfunction fn_gate_fwd = nullptr;
    CUfunction fn_head_fb = nullptr;
    CUfunction fn_head_gin = nullptr;
    CUfunction fn_gate_bwd = nullptr;
    CUfunction fn_lin_bwd_post = nullptr;
    CUfunction fn_attend_bwd = nullptr;
    CUfunction fn_unpack_fp16 = nullptr;
    CUfunction fn_acc_votes = nullptr;
    CUfunction fn_acc_th_votes = nullptr;
    CUfunction fn_sample_scores = nullptr;
    CUfunction fn_apply_flips = nullptr;
    CUfunction fn_scatter_emb = nullptr;
    CUfunction fn_decay_i32 = nullptr;
    CUfunction fn_row_rms_hist = nullptr;
    CUfunction fn_find_tau_bin = nullptr;
    CUfunction fn_apply_flips_norm = nullptr;
    CUfunction fn_init_latent = nullptr;
    CUfunction fn_latent_adam = nullptr;

    cublasHandle_t cublas = nullptr;

    // Embeddings & Head
    unsigned int* d_emb_w = nullptr;
    __half* d_emb_w16 = nullptr;     // only if emb trained
    int* d_emb_acc = nullptr;
    float* d_emb_u = nullptr;
    float* d_emb_m = nullptr;
    float* d_emb_v = nullptr;
    unsigned int* d_head_w = nullptr;
    __half* d_head_w16 = nullptr;
    int* d_hb = nullptr;
    int* d_head_acc = nullptr;
    float* d_head_u = nullptr;
    float* d_head_m = nullptr;
    float* d_head_v = nullptr;
    int* d_hb_acc = nullptr;
    int* d_hb_g = nullptr;

    // Soft targets (optional, uploaded once)
    short* d_soft_pseudo = nullptr;
    int soft_n_ctx = 0;

    // Layers
    std::vector<GpuLayer> layers;

    // Streams xs[0..=L]: [(L+1) * M_max * W]
    unsigned int* d_xs = nullptr;

    // Scratch buffers
    unsigned int* d_emb_ids = nullptr; // [M_max]
    unsigned short* d_tgts = nullptr;  // [M_max]
    unsigned int* d_soft_rows = nullptr; // [M_max]
    double* d_losses = nullptr;        // [M_max]
    __half* d_err16 = nullptr;         // [M_max * V]
    int* d_g = nullptr;                // [M_max * D]
    int* d_gmid = nullptr;             // [M_max * D]
    int* d_gy = nullptr;               // [M_max * D]
    __half* d_z16 = nullptr;           // [M_max * max(3, MH) * D]
    __half* d_x16 = nullptr;           // [M_max * max(1, MH) * D]
    float* d_gin32 = nullptr;          // [M_max * max(3, MH) * D]
    float* d_dgw32 = nullptr;          // [max_lin_weights] (e.g. 3*D*D)
    int* d_scores = nullptr;           // subsample buffer for flip threshold
    size_t scores_cap = 0;
    unsigned long long* d_flip_count = nullptr;
    float* d_row_rms = nullptr;        // [max_rows] for pure-GPU row-normalized flip
    unsigned int* d_hist = nullptr;    // [1024]
    unsigned int* d_tau_info = nullptr;// [4]
    // Snapshot buffers for 1-layer GPU trust-region verify (device-to-device ~0.04ms)
    unsigned int* d_snap_qkv_w = nullptr;
    int* d_snap_qkv_th = nullptr;
    unsigned int* d_snap_ao_w = nullptr;
    int* d_snap_ao_th = nullptr;
    unsigned int* d_snap_m1_w = nullptr;
    int* d_snap_m1_th = nullptr;
    unsigned int* d_snap_m2_w = nullptr;
    int* d_snap_m2_th = nullptr;
    int* d_snap_att = nullptr;
    std::vector<int> h_scores;
    std::vector<double> h_losses;
};

static void alloc_lin(GpuLin& l, int rows, int cols, int wnd, unsigned int sh) {
    l.rows = rows; l.cols = cols; l.wnd = wnd; l.sh = sh;
    size_t nw = (size_t)rows * (cols / 32);
    size_t ne = (size_t)rows * cols;
    CHECK_CUDA(cudaMalloc(&l.d_w, nw * 4));
    CHECK_CUDA(cudaMalloc(&l.d_w16, ne * 2));
    CHECK_CUDA(cudaMalloc(&l.d_th, (size_t)rows * 4));
    CHECK_CUDA(cudaMalloc(&l.d_acc, ne * 4));
    CHECK_CUDA(cudaMalloc(&l.d_th_acc, (size_t)rows * 4));
    CHECK_CUDA(cudaMemset(l.d_acc, 0, ne * 4));
    CHECK_CUDA(cudaMemset(l.d_th_acc, 0, (size_t)rows * 4));
}

static void free_lin(GpuLin& l) {
    cudaFree(l.d_w); cudaFree(l.d_w16); cudaFree(l.d_th); cudaFree(l.d_acc); cudaFree(l.d_th_acc);
    cudaFree(l.d_u); cudaFree(l.d_m); cudaFree(l.d_v_row);
}

static void ensure_latent_buf(BinGpu* g, const unsigned int* d_w, float*& d_u, float*& d_m, float*& d_v, int rows, int cols, float u_init) {
    if (d_u) return;
    size_t ne = (size_t)rows * cols;
    CHECK_CUDA(cudaMalloc(&d_u, ne * 4));
    CHECK_CUDA(cudaMalloc(&d_m, ne * 4));
    CHECK_CUDA(cudaMalloc(&d_v, (size_t)rows * 4));
    CHECK_CUDA(cudaMemset(d_v, 0, (size_t)rows * 4));
    size_t nw = ne / 32;
    unsigned int gr = (unsigned int)((nw + 255) / 256);
    void* args[] = {(void*)&d_w, (void*)&d_u, (void*)&d_m, &nw, &u_init};
    CHECK_CU(cuLaunchKernel(g->fn_init_latent, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
}

static void gpu_latent_adam_step(
    BinGpu* g, unsigned int* d_w, __half* d_w16, int* d_acc,
    float*& d_u, float*& d_m, float*& d_v, int rows, int cols, double lr_d)
{
    if (lr_d <= 0.0 || rows == 0 || cols == 0) return;
    ensure_latent_buf(g, d_w, d_u, d_m, d_v, rows, cols, 0.08f);
    float lr = (float)lr_d;
    float beta1 = 0.9f, beta2 = 0.99f;
    void* args[] = {(void*)&d_w, (void*)&d_w16, (void*)&d_acc, (void*)&d_u, (void*)&d_m, (void*)&d_v, (void*)&g->d_flip_count, &rows, &cols, &lr, &beta1, &beta2};
    CHECK_CU(cuLaunchKernel(g->fn_latent_adam, (unsigned int)rows, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
}

static void launch_unpack(BinGpu* g, const unsigned int* bits, __half* out, size_t n_words) {
    unsigned int b = 256;
    unsigned int gr = (unsigned int)((n_words + b - 1) / b);
    void* args[] = {&bits, &out, &n_words};
    CHECK_CU(cuLaunchKernel(g->fn_unpack_fp16, gr, 1, 1, b, 1, 1, 0, 0, args, nullptr));
}

static void launch_bmma_fwd(BinGpu* g, const GpuLin& l, const unsigned int* dX, unsigned int* dY, unsigned int* dWin, int M) {
    int K_words = l.cols / 32;
    int N = l.rows;
    int wnd = l.wnd;
    void* args[] = {(void*)&dX, (void*)&l.d_w, (void*)&l.d_th, (void*)&dY, (void*)&dWin, &M, &N, &K_words, &wnd};
    unsigned int gx = (unsigned int)((N + 63) / 64);
    unsigned int gy = (unsigned int)((M + 63) / 64);
    CHECK_CU(cuLaunchKernel(g->fn_bmma_fwd, gx, gy, 1, 128, 1, 1, 0, 0, args, nullptr));
}

static void launch_gemm_bwd(BinGpu* g, const GpuLin& l, const __half* dZ16, int M) {
    // gin [M, K] = Z [M, N] @ W [N, K]  =>  col-major: gin^T [K, M] = W^T [K, N] @ Z^T [N, M]
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        g->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        l.cols, M, l.rows,
        &alpha,
        l.d_w16, CUDA_R_16F, l.cols,
        dZ16, CUDA_R_16F, l.rows,
        &beta,
        g->d_gin32, CUDA_R_32F, l.cols,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static void launch_gemm_votes(BinGpu* g, const GpuLin& l, const unsigned int* dX_bits, const __half* dZ16, int M, unsigned int dec) {
    // Unpack X [M, K] -> d_x16
    launch_unpack(g, dX_bits, g->d_x16, (size_t)M * (l.cols / 32));
    // dGW [N, K] = Z^T [N, M] @ X [M, K] => col-major: dGW^T [K, N] = X^T [K, M] @ Z [M, N]
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        g->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        l.cols, l.rows, M,
        &alpha,
        g->d_x16, CUDA_R_16F, l.cols,
        dZ16, CUDA_R_16F, l.rows,
        &beta,
        g->d_dgw32, CUDA_R_32F, l.cols,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    // Accumulate votes with decay
    size_t ne = (size_t)l.rows * l.cols;
    unsigned int b = 256, gr = (unsigned int)((ne + b - 1) / b);
    void* args[] = {(void*)&l.d_acc, (void*)&g->d_dgw32, &ne, &dec};
    CHECK_CU(cuLaunchKernel(g->fn_acc_votes, gr, 1, 1, b, 1, 1, 0, 0, args, nullptr));
    // Threshold votes
    unsigned int gr_th = (unsigned int)((l.rows + 255) / 256);
    int N = l.rows;
    void* targs[] = {(void*)&dZ16, (void*)&l.d_th_acc, &M, &N, &dec};
    CHECK_CU(cuLaunchKernel(g->fn_acc_th_votes, gr_th, 1, 1, 256, 1, 1, 0, 0, targs, nullptr));
}

static unsigned long long update_bits_slice(
    BinGpu* g, unsigned int* d_w, __half* d_w16, int* d_acc,
    size_t bit_offset, size_t len, size_t quota)
{
    if (quota == 0 || len == 0) return 0;
    size_t sub = (len > 16384) ? 8 : 1;
    size_t n_samples = (len + sub - 1) / sub;
    size_t k_sub = std::max<size_t>(1, quota / sub);
    if (n_samples > g->scores_cap) {
        if (g->d_scores) cudaFree(g->d_scores);
        g->scores_cap = n_samples;
        CHECK_CUDA(cudaMalloc(&g->d_scores, n_samples * 4));
        g->h_scores.resize(n_samples);
    }
    unsigned int b = 256, gr = (unsigned int)((n_samples + b - 1) / b);
    void* sargs[] = {(void*)&d_w, (void*)&d_acc, (void*)&g->d_scores, &bit_offset, &n_samples, &sub};
    CHECK_CU(cuLaunchKernel(g->fn_sample_scores, gr, 1, 1, b, 1, 1, 0, 0, sargs, nullptr));
    CHECK_CUDA(cudaMemcpy(g->h_scores.data(), g->d_scores, n_samples * 4, cudaMemcpyDeviceToHost));

    // Filter positive scores and select k_sub-th largest
    size_t n_pos = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        if (g->h_scores[i] > 0) g->h_scores[n_pos++] = g->h_scores[i];
    }
    if (n_pos == 0) return 0;
    int tau = 1;
    if (n_pos > k_sub) {
        size_t idx = n_pos - k_sub;
        std::nth_element(g->h_scores.begin(), g->h_scores.begin() + idx, g->h_scores.begin() + n_pos);
        tau = g->h_scores[idx];
    }

    CHECK_CUDA(cudaMemset(g->d_flip_count, 0, 8));
    size_t word_offset = bit_offset / 32;
    size_t n_words = len / 32;
    unsigned long long quota_u64 = (unsigned long long)quota;
    unsigned int gr_f = (unsigned int)((n_words + 255) / 256);
    void* fargs[] = {(void*)&d_w, (void*)&d_w16, (void*)&d_acc, (void*)&g->d_flip_count, &word_offset, &n_words, &tau, &quota_u64};
    CHECK_CU(cuLaunchKernel(g->fn_apply_flips, gr_f, 1, 1, 256, 1, 1, 0, 0, fargs, nullptr));
    unsigned long long flips = 0;
    CHECK_CUDA(cudaMemcpy(&flips, g->d_flip_count, 8, cudaMemcpyDeviceToHost));
    return std::min(flips, quota_u64);
}

static void update_ints_host(int* d_vals, int* d_acc, int len, double rb_sched) {
    std::vector<int> vals(len), acc(len), sc;
    CHECK_CUDA(cudaMemcpy(vals.data(), d_vals, len * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(acc.data(), d_acc, len * 4, cudaMemcpyDeviceToHost));
    sc.reserve(len);
    for (int a : acc) {
        int s = (a == (-2147483647 - 1)) ? 2147483647 : std::abs(a);
        if (s > 0) sc.push_back(s);
    }
    if (sc.empty()) return;
    size_t k = std::max<size_t>(1, (size_t)std::ceil((double)len * rb_sched));
    int tau = 1;
    if (sc.size() > k) {
        size_t idx = sc.size() - k;
        std::nth_element(sc.begin(), sc.begin() + idx, sc.end());
        tau = sc[idx];
    }
    for (int i = 0; i < len; ++i) {
        int a = acc[i];
        int s = (a == (-2147483647 - 1)) ? 2147483647 : std::abs(a);
        if (s >= tau) {
            vals[i] -= (a > 0 ? 1 : -1);
            acc[i] = 0;
        }
    }
    CHECK_CUDA(cudaMemcpy(d_vals, vals.data(), len * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_acc, acc.data(), len * 4, cudaMemcpyHostToDevice));
}

extern "C" {

BinGpu* bingpu_create(
    int L, int H, int MH, int T, int D, int V, int B_max, int emb_rows,
    int previous_keys, int att_fallback, int rank_fallback, int self_only, int wa,
    unsigned long long att_channels,
    int wnd_qkv, int wnd_ao, int wnd_m1, int wnd_m2,
    unsigned int sh_qkv, unsigned int sh_ao, unsigned int sh_m1, unsigned int sh_m2)
{
    CHECK_CUDA(cudaSetDevice(0));
    auto* g = new BinGpu();
    g->L = L; g->H = H; g->MH = MH; g->T = T; g->D = D; g->V = V;
    g->B_max = B_max; g->M_max = B_max * T; g->W = D / 32; g->emb_rows = emb_rows;
    g->previous_keys = previous_keys; g->att_fallback = att_fallback;
    g->rank_fallback = rank_fallback; g->self_only = self_only; g->wa = wa;
    g->att_channels = att_channels;

    // Compile CUDA kernels via NVRTC for sm_75
    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, KERNEL_SRC, "bin_gpu.cu", 0, nullptr, nullptr));
    const char* inc_env = getenv("BINTRAIN_CUDA_INC");
    std::string inc_opt = inc_env ? (std::string("-I") + inc_env) : "-I/home/ubuntu/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/include";
    const char* cccl_env = getenv("BINTRAIN_CCCL_INC");
    std::string cccl_opt = cccl_env ? (std::string("-I") + cccl_env) : "-I/home/ubuntu/.local/lib/python3.10/site-packages/nvidia/cuda_cccl/include";
    const char* opts[] = {"--gpu-architecture=compute_75", inc_opt.c_str(), cccl_opt.c_str()};
    nvrtcResult res = nvrtcCompileProgram(prog, 3, opts);
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1 && res != NVRTC_SUCCESS) {
        std::vector<char> log(log_sz);
        nvrtcGetProgramLog(prog, log.data());
        fprintf(stderr, "bintrain-gpu NVRTC log:\n%s\n", log.data());
    }
    CHECK_NVRTC(res);
    size_t ptx_sz = 0;
    CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_sz));
    std::vector<char> ptx(ptx_sz);
    CHECK_NVRTC(nvrtcGetPTX(prog, ptx.data()));
    nvrtcDestroyProgram(&prog);

    CHECK_CU(cuModuleLoadData(&g->mod, ptx.data()));
    CHECK_CU(cuModuleGetFunction(&g->fn_gather_emb, g->mod, "gather_emb_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_bmma_fwd, g->mod, "bmma_linear_fwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_attend_fwd, g->mod, "attend_fwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_gate_fwd, g->mod, "gate_fwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_head_fb, g->mod, "head_fwd_bwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_head_gin, g->mod, "head_gin_to_i32_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_gate_bwd, g->mod, "gate_bwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_lin_bwd_post, g->mod, "lin_bwd_post_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_attend_bwd, g->mod, "attend_bwd_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_unpack_fp16, g->mod, "unpack_bits_fp16_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_acc_votes, g->mod, "acc_votes_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_acc_th_votes, g->mod, "acc_th_votes_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_sample_scores, g->mod, "sample_scores_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_apply_flips, g->mod, "apply_flips_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_scatter_emb, g->mod, "scatter_emb_votes_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_decay_i32, g->mod, "decay_i32_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_row_rms_hist, g->mod, "row_rms_hist_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_find_tau_bin, g->mod, "find_tau_bin_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_apply_flips_norm, g->mod, "apply_flips_norm_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_init_latent, g->mod, "init_latent_k"));
    CHECK_CU(cuModuleGetFunction(&g->fn_latent_adam, g->mod, "latent_adam_step_k"));

    CHECK_CUBLAS(cublasCreate(&g->cublas));
    CHECK_CUBLAS(cublasSetMathMode(g->cublas, CUBLAS_TENSOR_OP_MATH));

    // Embeddings & head
    CHECK_CUDA(cudaMalloc(&g->d_emb_w, (size_t)emb_rows * g->W * 4));
    CHECK_CUDA(cudaMalloc(&g->d_emb_acc, (size_t)emb_rows * D * 4));
    CHECK_CUDA(cudaMemset(g->d_emb_acc, 0, (size_t)emb_rows * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_head_w, (size_t)V * g->W * 4));
    CHECK_CUDA(cudaMalloc(&g->d_head_w16, (size_t)V * D * 2));
    CHECK_CUDA(cudaMalloc(&g->d_hb, (size_t)V * 4));
    CHECK_CUDA(cudaMalloc(&g->d_head_acc, (size_t)V * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_hb_acc, (size_t)V * 4));
    CHECK_CUDA(cudaMalloc(&g->d_hb_g, (size_t)V * 4));
    CHECK_CUDA(cudaMemset(g->d_head_acc, 0, (size_t)V * D * 4));
    CHECK_CUDA(cudaMemset(g->d_hb_acc, 0, (size_t)V * 4));

    // Layers
    g->layers.resize(L);
    int M = g->M_max, W = g->W;
    for (int li = 0; li < L; ++li) {
        auto& ly = g->layers[li];
        alloc_lin(ly.qkv, 3 * D, D, wnd_qkv, sh_qkv);
        alloc_lin(ly.ao, 2 * D, D, wnd_ao, sh_ao);
        alloc_lin(ly.m1, MH * D, D, wnd_m1, sh_m1);
        alloc_lin(ly.m2, 2 * D, MH * D, wnd_m2, sh_m2);
        int att_n = H + H * T;
        CHECK_CUDA(cudaMalloc(&ly.d_att, att_n * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_att_acc, att_n * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_att_g, att_n * 4));
        CHECK_CUDA(cudaMemset(ly.d_att_acc, 0, att_n * 4));

        CHECK_CUDA(cudaMalloc(&ly.d_q, (size_t)M * 3 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_qwin, (size_t)M * 3 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_y, (size_t)M * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_raw1, (size_t)M * 2 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_win1, (size_t)M * 2 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_mid, (size_t)M * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_h, (size_t)M * MH * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_hwin, (size_t)M * MH * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_raw2, (size_t)M * 2 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_win2, (size_t)M * 2 * W * 4));
        CHECK_CUDA(cudaMalloc(&ly.d_sel, (size_t)M * H * 16));
        CHECK_CUDA(cudaMalloc(&ly.d_near, (size_t)M * H * 16));
        CHECK_CUDA(cudaMalloc(&ly.d_runner, (size_t)M * H * 16));
    }

    CHECK_CUDA(cudaMalloc(&g->d_xs, (size_t)(L + 1) * M * W * 4));
    CHECK_CUDA(cudaMalloc(&g->d_emb_ids, (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&g->d_tgts, (size_t)M * 2));
    CHECK_CUDA(cudaMalloc(&g->d_soft_rows, (size_t)M * 4));
    CHECK_CUDA(cudaMalloc(&g->d_losses, (size_t)M * 8));
    CHECK_CUDA(cudaMalloc(&g->d_err16, (size_t)M * V * 2));
    CHECK_CUDA(cudaMalloc(&g->d_g, (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_gmid, (size_t)M * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_gy, (size_t)M * D * 4));
    int mx = std::max(3, MH);
    CHECK_CUDA(cudaMalloc(&g->d_z16, (size_t)M * mx * D * 2));
    CHECK_CUDA(cudaMalloc(&g->d_x16, (size_t)M * std::max(1, MH) * D * 2));
    CHECK_CUDA(cudaMalloc(&g->d_gin32, (size_t)M * mx * D * 4));
    size_t max_w = std::max({(size_t)3 * D * D, (size_t)2 * D * MH * D, (size_t)V * D});
    CHECK_CUDA(cudaMalloc(&g->d_dgw32, max_w * 4));
    CHECK_CUDA(cudaMalloc(&g->d_flip_count, 8));
    int max_rows = std::max({3 * D, MH * D, V, emb_rows});
    CHECK_CUDA(cudaMalloc(&g->d_row_rms, (size_t)max_rows * 4));
    CHECK_CUDA(cudaMalloc(&g->d_hist, 1024 * 4));
    CHECK_CUDA(cudaMalloc(&g->d_tau_info, 16));
    CHECK_CUDA(cudaMalloc(&g->d_snap_qkv_w, (size_t)3 * D * (D / 32) * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_qkv_th, (size_t)3 * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_ao_w, (size_t)2 * D * (D / 32) * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_ao_th, (size_t)2 * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_m1_w, (size_t)MH * D * (D / 32) * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_m1_th, (size_t)MH * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_m2_w, (size_t)2 * D * (MH * D / 32) * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_m2_th, (size_t)2 * D * 4));
    CHECK_CUDA(cudaMalloc(&g->d_snap_att, (size_t)(H + H * T) * 4));
    g->h_losses.resize(M);
    return g;
}

void bingpu_destroy(BinGpu* g) {
    if (!g) return;
    for (auto& ly : g->layers) {
        free_lin(ly.qkv); free_lin(ly.ao); free_lin(ly.m1); free_lin(ly.m2);
        cudaFree(ly.d_att); cudaFree(ly.d_att_acc); cudaFree(ly.d_att_g);
        cudaFree(ly.d_q); cudaFree(ly.d_qwin); cudaFree(ly.d_y);
        cudaFree(ly.d_raw1); cudaFree(ly.d_win1); cudaFree(ly.d_mid);
        cudaFree(ly.d_h); cudaFree(ly.d_hwin); cudaFree(ly.d_raw2); cudaFree(ly.d_win2);
        cudaFree(ly.d_sel); cudaFree(ly.d_near); cudaFree(ly.d_runner);
    }
    cudaFree(g->d_emb_w); cudaFree(g->d_emb_w16); cudaFree(g->d_emb_acc);
    cudaFree(g->d_emb_u); cudaFree(g->d_emb_m); cudaFree(g->d_emb_v);
    cudaFree(g->d_head_w); cudaFree(g->d_head_w16); cudaFree(g->d_hb);
    cudaFree(g->d_head_acc); cudaFree(g->d_hb_acc); cudaFree(g->d_hb_g);
    cudaFree(g->d_head_u); cudaFree(g->d_head_m); cudaFree(g->d_head_v);
    cudaFree(g->d_soft_pseudo);
    cudaFree(g->d_xs); cudaFree(g->d_emb_ids); cudaFree(g->d_tgts); cudaFree(g->d_soft_rows);
    cudaFree(g->d_losses); cudaFree(g->d_err16);
    cudaFree(g->d_g); cudaFree(g->d_gmid); cudaFree(g->d_gy);
    cudaFree(g->d_z16); cudaFree(g->d_x16); cudaFree(g->d_gin32); cudaFree(g->d_dgw32);
    cudaFree(g->d_scores); cudaFree(g->d_flip_count);
    cudaFree(g->d_row_rms); cudaFree(g->d_hist); cudaFree(g->d_tau_info);
    cudaFree(g->d_snap_qkv_w); cudaFree(g->d_snap_qkv_th);
    cudaFree(g->d_snap_ao_w); cudaFree(g->d_snap_ao_th);
    cudaFree(g->d_snap_m1_w); cudaFree(g->d_snap_m1_th);
    cudaFree(g->d_snap_m2_w); cudaFree(g->d_snap_m2_th);
    cudaFree(g->d_snap_att);
    cublasDestroy(g->cublas);
    cuModuleUnload(g->mod);
    delete g;
}

void bingpu_upload_emb(BinGpu* g, const unsigned int* emb_u32) {
    CHECK_CUDA(cudaMemcpy(g->d_emb_w, emb_u32, (size_t)g->emb_rows * g->W * 4, cudaMemcpyHostToDevice));
}

void bingpu_upload_head(BinGpu* g, const unsigned int* head_u32, const int* hb) {
    size_t nw = (size_t)g->V * g->W;
    CHECK_CUDA(cudaMemcpy(g->d_head_w, head_u32, nw * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_hb, hb, (size_t)g->V * 4, cudaMemcpyHostToDevice));
    launch_unpack(g, g->d_head_w, g->d_head_w16, nw);
}

void bingpu_upload_soft_targets(BinGpu* g, const short* pseudo_counts, int n_ctx) {
    if (g->d_soft_pseudo) cudaFree(g->d_soft_pseudo);
    g->soft_n_ctx = n_ctx;
    size_t sz = (size_t)n_ctx * g->V * 2;
    CHECK_CUDA(cudaMalloc(&g->d_soft_pseudo, sz));
    CHECK_CUDA(cudaMemcpy(g->d_soft_pseudo, pseudo_counts, sz, cudaMemcpyHostToDevice));
}

static void upload_lin(BinGpu* g, GpuLin& l, const unsigned int* w, const int* th) {
    size_t nw = (size_t)l.rows * (l.cols / 32);
    CHECK_CUDA(cudaMemcpy(l.d_w, w, nw * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(l.d_th, th, (size_t)l.rows * 4, cudaMemcpyHostToDevice));
    launch_unpack(g, l.d_w, l.d_w16, nw);
}

static void download_lin(const GpuLin& l, unsigned int* w, int* th) {
    size_t nw = (size_t)l.rows * (l.cols / 32);
    CHECK_CUDA(cudaMemcpy(w, l.d_w, nw * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(th, l.d_th, (size_t)l.rows * 4, cudaMemcpyDeviceToHost));
}

void bingpu_upload_layer(
    BinGpu* g, int li,
    const unsigned int* qkv_w, const int* qkv_th,
    const unsigned int* ao_w, const int* ao_th,
    const unsigned int* m1_w, const int* m1_th,
    const unsigned int* m2_w, const int* m2_th,
    const int* att)
{
    auto& ly = g->layers[li];
    upload_lin(g, ly.qkv, qkv_w, qkv_th);
    upload_lin(g, ly.ao, ao_w, ao_th);
    upload_lin(g, ly.m1, m1_w, m1_th);
    upload_lin(g, ly.m2, m2_w, m2_th);
    CHECK_CUDA(cudaMemcpy(ly.d_att, att, (size_t)(g->H + g->H * g->T) * 4, cudaMemcpyHostToDevice));
}

void bingpu_download_layer(
    BinGpu* g, int li,
    unsigned int* qkv_w, int* qkv_th,
    unsigned int* ao_w, int* ao_th,
    unsigned int* m1_w, int* m1_th,
    unsigned int* m2_w, int* m2_th,
    int* att)
{
    const auto& ly = g->layers[li];
    download_lin(ly.qkv, qkv_w, qkv_th);
    download_lin(ly.ao, ao_w, ao_th);
    download_lin(ly.m1, m1_w, m1_th);
    download_lin(ly.m2, m2_w, m2_th);
    CHECK_CUDA(cudaMemcpy(att, ly.d_att, (size_t)(g->H + g->H * g->T) * 4, cudaMemcpyDeviceToHost));
}

void bingpu_download_head(BinGpu* g, unsigned int* head_u32, int* hb) {
    CHECK_CUDA(cudaMemcpy(head_u32, g->d_head_w, (size_t)g->V * g->W * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb, g->d_hb, (size_t)g->V * 4, cudaMemcpyDeviceToHost));
}

void bingpu_download_emb(BinGpu* g, unsigned int* emb_u32) {
    CHECK_CUDA(cudaMemcpy(emb_u32, g->d_emb_w, (size_t)g->emb_rows * g->W * 4, cudaMemcpyDeviceToHost));
}

static void gpu_flip_topk_norm(
    BinGpu* g, unsigned int* d_w, __half* d_w16, int* d_acc,
    int row_offset, int rows, int cols, size_t quota, int use_rownorm)
{
    if (quota == 0 || rows == 0 || cols == 0) return;
    CHECK_CUDA(cudaMemset(g->d_hist, 0, 1024 * 4));
    void* hargs[] = {(void*)&d_w, (void*)&d_acc, (void*)&g->d_row_rms, (void*)&g->d_hist, &row_offset, &cols, &use_rownorm};
    CHECK_CU(cuLaunchKernel(g->fn_row_rms_hist, (unsigned int)rows, 1, 1, 256, 1, 1, 0, 0, hargs, nullptr));

    unsigned int q32 = (unsigned int)std::min<size_t>(quota, 0xffffffffu);
    void* targs[] = {(void*)&g->d_hist, (void*)&g->d_tau_info, &q32};
    CHECK_CU(cuLaunchKernel(g->fn_find_tau_bin, 1, 1, 1, 1, 1, 1, 0, 0, targs, nullptr));

    size_t total_w = (size_t)rows * (cols / 32);
    unsigned int gr = (unsigned int)((total_w + 255) / 256);
    void* aargs[] = {(void*)&d_w, (void*)&d_w16, (void*)&d_acc, (void*)&g->d_row_rms, (void*)&g->d_tau_info, (void*)&g->d_flip_count, &row_offset, &rows, &cols, &use_rownorm};
    CHECK_CU(cuLaunchKernel(g->fn_apply_flips_norm, gr, 1, 1, 256, 1, 1, 0, 0, aargs, nullptr));
}

void bingpu_snapshot_layer(BinGpu* g, int li) {
    const auto& ly = g->layers[li];
    CHECK_CUDA(cudaMemcpy(g->d_snap_qkv_w, ly.qkv.d_w, (size_t)ly.qkv.rows * (ly.qkv.cols / 32) * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_qkv_th, ly.qkv.d_th, (size_t)ly.qkv.rows * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_ao_w, ly.ao.d_w, (size_t)ly.ao.rows * (ly.ao.cols / 32) * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_ao_th, ly.ao.d_th, (size_t)ly.ao.rows * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_m1_w, ly.m1.d_w, (size_t)ly.m1.rows * (ly.m1.cols / 32) * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_m1_th, ly.m1.d_th, (size_t)ly.m1.rows * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_m2_w, ly.m2.d_w, (size_t)ly.m2.rows * (ly.m2.cols / 32) * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_m2_th, ly.m2.d_th, (size_t)ly.m2.rows * 4, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(g->d_snap_att, ly.d_att, (size_t)(g->H + g->H * g->T) * 4, cudaMemcpyDeviceToDevice));
}

void bingpu_restore_layer(BinGpu* g, int li) {
    auto& ly = g->layers[li];
    auto restore_lin = [&](GpuLin& l, const unsigned int* sw, const int* sth) {
        size_t nw = (size_t)l.rows * (l.cols / 32);
        CHECK_CUDA(cudaMemcpy(l.d_w, sw, nw * 4, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(l.d_th, sth, (size_t)l.rows * 4, cudaMemcpyDeviceToDevice));
        launch_unpack(g, l.d_w, l.d_w16, nw);
    };
    restore_lin(ly.qkv, g->d_snap_qkv_w, g->d_snap_qkv_th);
    restore_lin(ly.ao, g->d_snap_ao_w, g->d_snap_ao_th);
    restore_lin(ly.m1, g->d_snap_m1_w, g->d_snap_m1_th);
    restore_lin(ly.m2, g->d_snap_m2_w, g->d_snap_m2_th);
    CHECK_CUDA(cudaMemcpy(ly.d_att, g->d_snap_att, (size_t)(g->H + g->H * g->T) * 4, cudaMemcpyDeviceToDevice));
}

static void forward_all(BinGpu* g, int B, const unsigned int* emb_ids) {
    int M = B * g->T;
    int W = g->W;
    CHECK_CUDA(cudaMemcpy(g->d_emb_ids, emb_ids, (size_t)M * 4, cudaMemcpyHostToDevice));
    {
        int total = M * W;
        unsigned int gr = (unsigned int)((total + 255) / 256);
        void* args[] = {(void*)&g->d_emb_w, (void*)&g->d_emb_ids, (void*)&g->d_xs, &M, &W};
        CHECK_CU(cuLaunchKernel(g->fn_gather_emb, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
    }
    for (int li = 0; li < g->L; ++li) {
        auto& ly = g->layers[li];
        unsigned int* inp = g->d_xs + (size_t)li * M * W;
        unsigned int* out = g->d_xs + (size_t)(li + 1) * M * W;

        // QKV
        launch_bmma_fwd(g, ly.qkv, inp, ly.d_q, ly.d_qwin, M);

        // Attention
        if (g->D / g->H < 64) CHECK_CUDA(cudaMemset(ly.d_y, 0, (size_t)M * W * 4));
        {
            int total = B * g->T * g->H;
            unsigned int gr = (unsigned int)((total + 255) / 256);
            void* args[] = {
                (void*)&ly.d_q, (void*)&ly.d_att, (void*)&ly.d_y,
                (void*)&ly.d_sel, (void*)&ly.d_near, (void*)&ly.d_runner,
                &B, &g->T, &g->D, &g->H,
                &g->previous_keys, &g->att_fallback, &g->rank_fallback, &g->self_only, &g->wa
            };
            CHECK_CU(cuLaunchKernel(g->fn_attend_fwd, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
        }

        // AO + Gate 1
        launch_bmma_fwd(g, ly.ao, ly.d_y, ly.d_raw1, ly.d_win1, M);
        {
            int total = M * W;
            unsigned int gr = (unsigned int)((total + 255) / 256);
            void* args[] = {(void*)&inp, (void*)&ly.d_raw1, (void*)&ly.d_win1, (void*)&ly.d_mid, &M, &W, &g->att_channels};
            CHECK_CU(cuLaunchKernel(g->fn_gate_fwd, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
        }

        // M1 + M2 + Gate 2
        launch_bmma_fwd(g, ly.m1, ly.d_mid, ly.d_h, ly.d_hwin, M);
        launch_bmma_fwd(g, ly.m2, ly.d_h, ly.d_raw2, ly.d_win2, M);
        {
            int total = M * W;
            unsigned int gr = (unsigned int)((total + 255) / 256);
            unsigned long long zero_ch = 0ULL;
            void* args[] = {(void*)&ly.d_mid, (void*)&ly.d_raw2, (void*)&ly.d_win2, (void*)&out, &M, &W, &zero_ch};
            CHECK_CU(cuLaunchKernel(g->fn_gate_fwd, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
        }
    }
}

double bingpu_eval_batch(BinGpu* g, int B, const unsigned int* emb_ids, const unsigned short* tgts, double scale) {
    int M = B * g->T;
    forward_all(g, B, emb_ids);
    CHECK_CUDA(cudaMemcpy(g->d_tgts, tgts, (size_t)M * 2, cudaMemcpyHostToDevice));
    unsigned int* x_top = g->d_xs + (size_t)g->L * M * g->W;
    unsigned int* null_sr = nullptr;
    short* null_sp = nullptr;
    int soft_mass = 0, bwd = 0, th = 0;
    size_t smem = (size_t)g->W * 4 + (size_t)(g->V + 256) * 8;
    void* args[] = {
        (void*)&x_top, (void*)&g->d_head_w, (void*)&g->d_hb, (void*)&g->d_tgts,
        (void*)&null_sr, (void*)&null_sp, &soft_mass,
        (void*)&g->d_err16, (void*)&g->d_hb_g, (void*)&g->d_losses,
        &M, &g->W, &g->D, &g->V, &scale, &bwd, &th
    };
    CHECK_CU(cuLaunchKernel(g->fn_head_fb, M, 1, 1, 256, 1, 1, (unsigned int)smem, 0, args, nullptr));
    CHECK_CUDA(cudaMemcpy(g->h_losses.data(), g->d_losses, (size_t)M * 8, cudaMemcpyDeviceToHost));
    double tot = 0.0;
    for (int i = 0; i < M; ++i) tot += g->h_losses[i];
    return tot;
}

double bingpu_train_step(
    BinGpu* g, int B,
    const unsigned int* emb_ids, const unsigned short* tgts,
    const unsigned int* soft_rows, int soft_mass,
    double scale, unsigned int dec,
    double r0_sched, double rb_sched, double head_rate_sched,
    int qkv_budget, int freeze_emb, int freeze_head, int freeze_body,
    int active_layer, int use_rownorm, int do_update,
    unsigned long long* out_flips)
{
    int M = B * g->T;
    int W = g->W, D = g->D;
    forward_all(g, B, emb_ids);
    CHECK_CUDA(cudaMemcpy(g->d_tgts, tgts, (size_t)M * 2, cudaMemcpyHostToDevice));
    unsigned int* d_sr = nullptr;
    if (soft_rows && g->d_soft_pseudo) {
        CHECK_CUDA(cudaMemcpy(g->d_soft_rows, soft_rows, (size_t)M * 4, cudaMemcpyHostToDevice));
        d_sr = g->d_soft_rows;
    }

    // Terminal head forward + backward
    unsigned int* x_top = g->d_xs + (size_t)g->L * M * W;
    int train_head = freeze_head ? 0 : 1;
    if (train_head) CHECK_CUDA(cudaMemset(g->d_hb_g, 0, (size_t)g->V * 4));
    int bwd = 1;
    size_t smem = (size_t)W * 4 + (size_t)(g->V + 256) * 8;
    void* hargs[] = {
        (void*)&x_top, (void*)&g->d_head_w, (void*)&g->d_hb, (void*)&g->d_tgts,
        (void*)&d_sr, (void*)&g->d_soft_pseudo, &soft_mass,
        (void*)&g->d_err16, (void*)&g->d_hb_g, (void*)&g->d_losses,
        &M, &W, &D, &g->V, &scale, &bwd, &train_head
    };
    CHECK_CU(cuLaunchKernel(g->fn_head_fb, M, 1, 1, 256, 1, 1, (unsigned int)smem, 0, hargs, nullptr));

    // gin_top [M, D] = err16 [M, V] @ head_w16 [V, D]
    {
        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            g->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, M, g->V,
            &alpha,
            g->d_head_w16, CUDA_R_16F, D,
            g->d_err16, CUDA_R_16F, g->V,
            &beta,
            g->d_gin32, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        int N = M * D;
        unsigned int gr = (unsigned int)((N + 255) / 256);
        void* pargs[] = {(void*)&g->d_gin32, (void*)&g->d_g, &N};
        CHECK_CU(cuLaunchKernel(g->fn_head_gin, gr, 1, 1, 256, 1, 1, 0, 0, pargs, nullptr));
    }

    // Head votes if not frozen
    if (train_head) {
        launch_unpack(g, x_top, g->d_x16, (size_t)M * W);
        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            g->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            D, g->V, M,
            &alpha,
            g->d_x16, CUDA_R_16F, D,
            g->d_err16, CUDA_R_16F, g->V,
            &beta,
            g->d_dgw32, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        size_t ne = (size_t)g->V * D;
        unsigned int gr = (unsigned int)((ne + 255) / 256);
        void* vargs[] = {(void*)&g->d_head_acc, (void*)&g->d_dgw32, &ne, &dec};
        CHECK_CU(cuLaunchKernel(g->fn_acc_votes, gr, 1, 1, 256, 1, 1, 0, 0, vargs, nullptr));

        // Update head bias votes on host (tiny: V ints)
        std::vector<int> hb_acc(g->V), hb_g(g->V);
        CHECK_CUDA(cudaMemcpy(hb_acc.data(), g->d_hb_acc, g->V * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hb_g.data(), g->d_hb_g, g->V * 4, cudaMemcpyDeviceToHost));
        for (int c = 0; c < g->V; ++c) hb_acc[c] = (hb_acc[c] - (hb_acc[c] >> dec)) + hb_g[c];
        CHECK_CUDA(cudaMemcpy(g->d_hb_acc, hb_acc.data(), g->V * 4, cudaMemcpyHostToDevice));
    }

    // Backward through layers L-1 .. 0
    if (!freeze_body || !freeze_emb) {
        int min_l = (!freeze_emb) ? 0 : ((active_layer >= 0) ? active_layer : 0);
        for (int li = g->L - 1; li >= min_l; --li) {
            auto& ly = g->layers[li];
            unsigned int* inp = g->d_xs + (size_t)li * M * W;
            bool do_votes = !freeze_body && (active_layer < 0 || active_layer == li);

            // Gate 2 backward -> gmid, z2 (in d_z16)
            {
                int total = M * D;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                void* args[] = {(void*)&ly.d_mid, (void*)&ly.d_raw2, (void*)&ly.d_win2, (void*)&g->d_g, (void*)&g->d_gmid, (void*)&g->d_z16, &M, &D};
                CHECK_CU(cuLaunchKernel(g->fn_gate_bwd, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
            // M2 votes + M2 backward -> z1
            if (do_votes) launch_gemm_votes(g, ly.m2, ly.d_h, g->d_z16, M, dec);
            launch_gemm_bwd(g, ly.m2, g->d_z16, M);
            {
                int K = g->MH * D;
                int total = M * K;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                int* null_g = nullptr;
                int add_g = 0;
                void* args[] = {(void*)&g->d_gin32, (void*)&ly.d_hwin, (void*)&g->d_z16, (void*)&null_g, &add_g, &M, &K, &ly.m2.sh};
                CHECK_CU(cuLaunchKernel(g->fn_lin_bwd_post, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
            // M1 votes + M1 backward -> gmid += gb
            if (do_votes) launch_gemm_votes(g, ly.m1, ly.d_mid, g->d_z16, M, dec);
            launch_gemm_bwd(g, ly.m1, g->d_z16, M);
            {
                int total = M * D;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                unsigned int* null_w = nullptr;
                __half* null_z = nullptr;
                int add_g = 1;
                void* args[] = {(void*)&g->d_gin32, (void*)&null_w, (void*)&null_z, (void*)&g->d_gmid, &add_g, &M, &D, &ly.m1.sh};
                CHECK_CU(cuLaunchKernel(g->fn_lin_bwd_post, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
            // Gate 1 backward -> g (stream), za (in d_z16)
            {
                int total = M * D;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                void* args[] = {(void*)&inp, (void*)&ly.d_raw1, (void*)&ly.d_win1, (void*)&g->d_gmid, (void*)&g->d_g, (void*)&g->d_z16, &M, &D};
                CHECK_CU(cuLaunchKernel(g->fn_gate_bwd, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
            // AO votes + AO backward -> gy
            if (do_votes) launch_gemm_votes(g, ly.ao, ly.d_y, g->d_z16, M, dec);
            launch_gemm_bwd(g, ly.ao, g->d_z16, M);
            {
                int total = M * D;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                unsigned int* null_w = nullptr;
                __half* null_z = nullptr;
                int add_g = 0;
                void* args[] = {(void*)&g->d_gin32, (void*)&null_w, (void*)&null_z, (void*)&g->d_gy, &add_g, &M, &D, &ly.ao.sh};
                CHECK_CU(cuLaunchKernel(g->fn_lin_bwd_post, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
            // Attention backward -> zq (in d_z16) & ly.d_att_g
            int att_n = g->H + g->H * g->T;
            CHECK_CUDA(cudaMemset(ly.d_att_g, 0, (size_t)att_n * 4));
            {
                void* args[] = {
                    (void*)&ly.d_q, (void*)&ly.d_sel, (void*)&ly.d_near, (void*)&ly.d_runner,
                    (void*)&ly.d_qwin, (void*)&g->d_gy, (void*)&g->d_z16, (void*)&ly.d_att_g,
                    &B, &g->T, &D, &g->H, &g->rank_fallback
                };
                CHECK_CU(cuLaunchKernel(g->fn_attend_bwd, B * g->H, 1, 1, 32, 1, 1, 0, 0, args, nullptr));
            }
            // QKV votes
            if (do_votes) {
                launch_gemm_votes(g, ly.qkv, inp, g->d_z16, M, dec);
                // Att votes (tiny: H + H*T ints)
                std::vector<int> aa(att_n), ag(att_n);
                CHECK_CUDA(cudaMemcpy(aa.data(), ly.d_att_acc, att_n * 4, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ag.data(), ly.d_att_g, att_n * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < att_n; ++i) aa[i] = (aa[i] - (aa[i] >> dec)) + ag[i];
                CHECK_CUDA(cudaMemcpy(ly.d_att_acc, aa.data(), att_n * 4, cudaMemcpyHostToDevice));
            }
            // QKV backward -> g += gb (unless this is the lowest layer needed and emb is frozen)
            if (li > min_l || !freeze_emb) {
                launch_gemm_bwd(g, ly.qkv, g->d_z16, M);
                int total = M * D;
                unsigned int gr = (unsigned int)((total + 255) / 256);
                unsigned int* null_w = nullptr;
                __half* null_z = nullptr;
                int add_g = 1;
                void* args[] = {(void*)&g->d_gin32, (void*)&null_w, (void*)&null_z, (void*)&g->d_g, &add_g, &M, &D, &ly.qkv.sh};
                CHECK_CU(cuLaunchKernel(g->fn_lin_bwd_post, gr, 1, 1, 256, 1, 1, 0, 0, args, nullptr));
            }
        }
        if (!freeze_emb) {
            size_t emb_ne = (size_t)g->emb_rows * D;
            unsigned int gr_d = (unsigned int)((emb_ne + 255) / 256);
            void* dargs[] = {(void*)&g->d_emb_acc, &emb_ne, &dec};
            CHECK_CU(cuLaunchKernel(g->fn_decay_i32, gr_d, 1, 1, 256, 1, 1, 0, 0, dargs, nullptr));
            int total = M * D;
            unsigned int gr_s = (unsigned int)((total + 255) / 256);
            void* sargs[] = {(void*)&g->d_emb_ids, (void*)&g->d_g, (void*)&g->d_emb_acc, &M, &D};
            CHECK_CU(cuLaunchKernel(g->fn_scatter_emb, gr_s, 1, 1, 256, 1, 1, 0, 0, sargs, nullptr));
        }
    }

    // Apply weight & threshold flips (pure GPU, zero host nth_element!)
    unsigned long long flips = 0;
    if (do_update) {
        CHECK_CUDA(cudaMemset(g->d_flip_count, 0, 8));
        if (use_rownorm == 2) {
            if (!freeze_emb && r0_sched > 0.0) {
                gpu_latent_adam_step(g, g->d_emb_w, nullptr, g->d_emb_acc, g->d_emb_u, g->d_emb_m, g->d_emb_v, g->emb_rows, D, r0_sched);
            }
            if (train_head && head_rate_sched > 0.0) {
                gpu_latent_adam_step(g, g->d_head_w, g->d_head_w16, g->d_head_acc, g->d_head_u, g->d_head_m, g->d_head_v, g->V, D, head_rate_sched);
                if (rb_sched > 0.0) update_ints_host(g->d_hb, g->d_hb_acc, g->V, rb_sched);
            }
            if (!freeze_body && r0_sched > 0.0) {
                int l0 = (active_layer >= 0) ? active_layer : 0;
                int l1 = (active_layer >= 0) ? active_layer : (g->L - 1);
                for (int li = l0; li <= l1; ++li) {
                    auto& ly = g->layers[li];
                    GpuLin* lins[4] = {&ly.qkv, &ly.ao, &ly.m1, &ly.m2};
                    for (int j = 0; j < 4; ++j) {
                        GpuLin& l = *lins[j];
                        gpu_latent_adam_step(g, l.d_w, l.d_w16, l.d_acc, l.d_u, l.d_m, l.d_v_row, l.rows, l.cols, r0_sched);
                        if (rb_sched > 0.0) update_ints_host(l.d_th, l.d_th_acc, l.rows, rb_sched);
                    }
                    if (rb_sched > 0.0) update_ints_host(ly.d_att, ly.d_att_acc, g->H + g->H * g->T, rb_sched);
                }
            }
        } else {
            if (!freeze_emb && r0_sched > 0.0) {
                size_t len = (size_t)g->emb_rows * D;
                size_t k = std::max<size_t>(1, (size_t)std::ceil((double)len * r0_sched));
                gpu_flip_topk_norm(g, g->d_emb_w, nullptr, g->d_emb_acc, 0, g->emb_rows, D, k, use_rownorm);
            }
            if (train_head && head_rate_sched > 0.0) {
                size_t len = (size_t)g->V * D;
                size_t k = std::max<size_t>(1, (size_t)std::ceil((double)len * head_rate_sched));
                gpu_flip_topk_norm(g, g->d_head_w, g->d_head_w16, g->d_head_acc, 0, g->V, D, k, use_rownorm);
                if (rb_sched > 0.0) update_ints_host(g->d_hb, g->d_hb_acc, g->V, rb_sched);
            }
            if (!freeze_body && r0_sched > 0.0) {
                int l0 = (active_layer >= 0) ? active_layer : 0;
                int l1 = (active_layer >= 0) ? active_layer : (g->L - 1);
                for (int li = l0; li <= l1; ++li) {
                    auto& ly = g->layers[li];
                    GpuLin* lins[4] = {&ly.qkv, &ly.ao, &ly.m1, &ly.m2};
                    for (int j = 0; j < 4; ++j) {
                        GpuLin& l = *lins[j];
                        size_t len = (size_t)l.rows * l.cols;
                        size_t k = std::max<size_t>(1, (size_t)std::ceil((double)len * r0_sched));
                        if (j == 0 && qkv_budget) {
                            int part_rows = l.rows / 3;
                            for (int q = 0; q < 3; ++q) {
                                size_t qk = k / 3 + (q < (int)(k % 3) ? 1 : 0);
                                gpu_flip_topk_norm(g, l.d_w, l.d_w16, l.d_acc, q * part_rows, part_rows, l.cols, qk, use_rownorm);
                            }
                        } else {
                            gpu_flip_topk_norm(g, l.d_w, l.d_w16, l.d_acc, 0, l.rows, l.cols, k, use_rownorm);
                        }
                        if (rb_sched > 0.0) update_ints_host(l.d_th, l.d_th_acc, l.rows, rb_sched);
                    }
                    if (rb_sched > 0.0) update_ints_host(ly.d_att, ly.d_att_acc, g->H + g->H * g->T, rb_sched);
                }
            }
        }
        CHECK_CUDA(cudaMemcpy(&flips, g->d_flip_count, 8, cudaMemcpyDeviceToHost));
    }
    if (out_flips) *out_flips = flips;

    CHECK_CUDA(cudaMemcpy(g->h_losses.data(), g->d_losses, (size_t)M * 8, cudaMemcpyDeviceToHost));
    double tot = 0.0;
    for (int i = 0; i < M; ++i) tot += g->h_losses[i];
    return tot;
}

} // extern "C"
