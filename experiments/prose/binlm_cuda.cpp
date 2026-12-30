// Native Turing (sm_75) 1-bit BMMA CUDA inference engine for BinLM-v3 / BinLM-v4.
// Uses mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc for ALL projections
// (QKV, O, Up12, Down, Head), zero floats in the transformer body, 100% bit-exact.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "binlm_cuda CUDA err %d (%s) at %s:%d\n", _e, cudaGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_CU(x) do { CUresult _e = (x); if (_e != CUDA_SUCCESS) { const char* _s = nullptr; cuGetErrorString(_e, &_s); fprintf(stderr, "binlm_cuda CU err %d (%s) at %s:%d\n", _e, _s ? _s : "?", __FILE__, __LINE__); exit(1); } } while(0)
#define CHECK_NVRTC(x) do { nvrtcResult _e = (x); if (_e != NVRTC_SUCCESS) { fprintf(stderr, "binlm_cuda NVRTC err %d (%s) at %s:%d\n", _e, nvrtcGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while(0)

static const char* BINLM_KERNELS = R"CUDA(
static __device__ __forceinline__ int floor_rsh(int x, int sh) {
    // Two's complement arithmetic right shift == floor(x / 2^sh)
    return x >> sh;
}

extern "C" __global__ void emb_init_k(
    const unsigned int* __restrict__ emb_pk,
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
    unsigned int word = emb_pk[(size_t)ids[m] * D_words + (c >> 5)];
    R[idx] = ((word >> (c & 31)) & 1u) ? 16 : -16;
}

extern "C" __global__ void res_bin_pack_k(
    const int* __restrict__ R,
    const int* __restrict__ th,
    unsigned int* __restrict__ X_pk,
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
    const int* t_row = th + base;
    unsigned int bits = 0u;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        if (r_row[b] >= t_row[b]) bits |= (1u << b);
    }
    X_pk[idx] = bits;
}

extern "C" __global__ void glu_pack_k(
    const unsigned int* __restrict__ UP_pk,
    unsigned int* __restrict__ H_pk,
    int M, int M_words, int mlp_type)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * M_words;
    if (idx >= total) return;
    int m = idx / M_words;
    int w = idx - m * M_words;
    unsigned int u1 = UP_pk[(size_t)m * (2 * M_words) + w];
    unsigned int u2 = UP_pk[(size_t)m * (2 * M_words) + M_words + w];
    H_pk[idx] = (mlp_type == 0) ? (u1 & u2) : (~(u1 ^ u2));
}

// Turing 1-bit BMMA: Y_pk[m, c] = ((K_bits - 2*popc(X^W)) >= th[c])
extern "C" __global__ void bmma_bin_out_k(
    const unsigned int* __restrict__ X,
    const unsigned int* __restrict__ W,
    const int* __restrict__ th,
    unsigned int* __restrict__ Y,
    int M, int N, int K_words)
{
    __shared__ unsigned int As[64][18];
    __shared__ unsigned int Bs[64][18];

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
            unsigned int a_frag[4], b_frag[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_frag[i] = As[wy * 32 + i * 8 + group_id][k_word];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_frag[j] = Bs[wx * 32 + j * 8 + group_id][k_word];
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
        unsigned int ob = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int dot0 = K_bits - 2 * acc[i][j][0];
            int dot1 = K_bits - 2 * acc[i][j][1];
            int b0 = j * 8 + thread_k * 2;
            if (dot0 >= th[c0]) ob |= (1u << b0);
            if (dot1 >= th[c0 + 1]) ob |= (1u << (b0 + 1));
        }
        ob |= __shfl_xor_sync(0xffffffffu, ob, 1);
        ob |= __shfl_xor_sync(0xffffffffu, ob, 2);
        if (thread_k == 0 && r < M) {
            Y[(size_t)r * N_words + word_col] = ob;
        }
    }
}

// Turing 1-bit BMMA residual add: R[m, c] += (((dot + row_bias[c]) >> pre_rsh) >> shift_bits)
extern "C" __global__ void bmma_res_add_k(
    const unsigned int* __restrict__ X,
    const unsigned int* __restrict__ W,
    const int* __restrict__ row_bias,
    int* __restrict__ R,
    int M, int N, int K_words, int pre_rsh, int shift_bits)
{
    __shared__ unsigned int As[64][18];
    __shared__ unsigned int Bs[64][18];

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
            unsigned int a_frag[4], b_frag[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_frag[i] = As[wy * 32 + i * 8 + group_id][k_word];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_frag[j] = Bs[wx * 32 + j * 8 + group_id][k_word];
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

    int total_sh = pre_rsh + shift_bits;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int d0 = K_bits - 2 * acc[i][j][0];
            int d1 = K_bits - 2 * acc[i][j][1];
            if (row_bias != nullptr) {
                d0 += row_bias[c0];
                d1 += row_bias[c0 + 1];
            }
            R[(size_t)r * N + c0]     += floor_rsh(d0, total_sh);
            R[(size_t)r * N + c0 + 1] += floor_rsh(d1, total_sh);
        }
    }
}

// Turing 1-bit BMMA head: logits[m, c] = (K_bits - 2*popc) * scale + head_b[c]
extern "C" __global__ void bmma_head_logits_k(
    const unsigned int* __restrict__ X,
    const unsigned int* __restrict__ W,
    const float* __restrict__ head_b,
    float* __restrict__ out,
    float scale,
    int M, int N, int K_words)
{
    __shared__ unsigned int As[64][18];
    __shared__ unsigned int Bs[64][18];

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
            unsigned int a_frag[4], b_frag[4];
            int k_word = ks * 4 + thread_k;
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_frag[i] = As[wy * 32 + i * 8 + group_id][k_word];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_frag[j] = Bs[wx * 32 + j * 8 + group_id][k_word];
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = bm + wy * 32 + i * 8 + group_id;
        if (r >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = bn + wx * 32 + j * 8 + thread_k * 2;
            int d0 = K_bits - 2 * acc[i][j][0];
            int d1 = K_bits - 2 * acc[i][j][1];
            out[(size_t)r * N + c0]     = (float)d0 * scale + head_b[c0];
            out[(size_t)r * N + c0 + 1] = (float)d1 * scale + head_b[c0 + 1];
        }
    }
}

// Warp-parallel exact binary power-of-2 causal attention (1 warp per (b, h, i)).
// Supports DH = 32 (1 word/head) or DH = 64 (2 words/head), any T <= max_t.
extern "C" __global__ void bin_attn_pow2_k(
    const unsigned int* __restrict__ QKV_pk,
    const int* __restrict__ pos_bias,
    unsigned int* __restrict__ CTX_pk,
    int B, int T, int H, int DH, int max_t, int gap_div, int max_gap)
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
    int hw = DH >> 5; // 1 for DH=32, 2 for DH=64
    int qkv_stride = 3 * D_words;
    const unsigned int* base_b = QKV_pk + (size_t)b * T * qkv_stride;
    const int* pb_h = pos_bias + (size_t)h * max_t;

    unsigned int q0 = base_b[(size_t)i * qkv_stride + h * hw];
    unsigned int q1 = (hw == 2) ? base_b[(size_t)i * qkv_stride + h * hw + 1] : 0u;

    // Pass 1: find max score across j = 0..i using warp reduction
    int local_max = -1000000;
    for (int j = lane; j <= i; j += 32) {
        const unsigned int* kj = base_b + (size_t)j * qkv_stride + D_words + h * hw;
        int pop = __popc(q0 ^ kj[0]);
        if (hw == 2) pop += __popc(q1 ^ kj[1]);
        int sc = DH - 2 * pop + pb_h[i - j];
        if (sc > local_max) local_max = sc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_xor_sync(0xffffffffu, local_max, off);
        if (other > local_max) local_max = other;
    }
    int m_i = local_max;

    // Pass 2: accumulate w_pow2 * v for lane's 1 or 2 value channels
    int acc0 = 0, acc1 = 0;
    for (int j = 0; j <= i; ++j) {
        const unsigned int* kj = base_b + (size_t)j * qkv_stride + D_words + h * hw;
        int pop = __popc(q0 ^ kj[0]);
        if (hw == 2) pop += __popc(q1 ^ kj[1]);
        int sc = DH - 2 * pop + pb_h[i - j];
        int d_gap = m_i - sc;
        if (d_gap <= max_gap) {
            int sh = 4 - (d_gap / gap_div);
            if (sh < 0) sh = 0;
            if (sh > 4) sh = 4;
            int w = 1 << sh;
            const unsigned int* vj = base_b + (size_t)j * qkv_stride + 2 * D_words + h * hw;
            acc0 += ((vj[0] >> lane) & 1u) ? w : -w;
            if (hw == 2) {
                acc1 += ((vj[1] >> lane) & 1u) ? w : -w;
            }
        }
    }

    unsigned int c0 = __ballot_sync(0xffffffffu, acc0 >= 0);
    unsigned int c1 = (hw == 2) ? __ballot_sync(0xffffffffu, acc1 >= 0) : 0u;
    if (lane == 0) {
        unsigned int* out = CTX_pk + ((size_t)b * T + i) * D_words + h * hw;
        out[0] = c0;
        if (hw == 2) out[1] = c1;
    }
}
)CUDA";

struct LayerDev {
    unsigned int* qkv_w;
    int* pre_a_th;
    int* qkv_th;
    int* pos_bias;
    unsigned int* o_w;
    int* pre_m_th;
    unsigned int* up_w;
    int* up_th;
    unsigned int* dn_w;
    int* dn_rowbias; // nullptr for XNOR, int[D] for AND-GLU
    int o_shift;
    int dn_shift;
    int dn_pre_rsh;
};

struct BinLMContext {
    int V, D, L, H, DH, MLP, max_t, mlp_type, gap_div, max_gap;
    float head_scale;

    CUmodule mod;
    CUfunction f_emb, f_rbin, f_glu, f_bmma_bin, f_bmma_res, f_bmma_head, f_attn;

    unsigned int* emb_pk;
    int* final_th;
    unsigned int* head_w;
    float* head_b;
    std::vector<LayerDev> layers;

    // Scratch buffers (allocated for max_M)
    int max_M;
    int* d_ids;
    int* d_R;
    unsigned int* d_X;
    unsigned int* d_QKV;
    unsigned int* d_CTX;
    unsigned int* d_UP;
    unsigned int* d_H;
    float* d_logits;
};

static CUmodule compile_kernels() {
    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, BINLM_KERNELS, "binlm_kernels.cu", 0, nullptr, nullptr));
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

void* binlm_create(
    int V, int D, int L, int H, int MLP, int max_t, int mlp_type,
    float head_scale,
    const unsigned int* emb_pk,
    const int* final_th,
    const unsigned int* head_w,
    const float* head_b,
    int max_M)
{
    CHECK_CUDA(cudaSetDevice(0));
    CUcontext cu_ctx = nullptr;
    cuCtxGetCurrent(&cu_ctx);
    if (!cu_ctx) {
        CUdevice dev;
        CHECK_CU(cuInit(0));
        CHECK_CU(cuDeviceGet(&dev, 0));
        CHECK_CU(cuDevicePrimaryCtxRetain(&cu_ctx, dev));
        CHECK_CU(cuCtxSetCurrent(cu_ctx));
    }

    auto* c = new BinLMContext();
    c->V = V; c->D = D; c->L = L; c->H = H; c->DH = D / H;
    c->MLP = MLP; c->max_t = max_t; c->mlp_type = mlp_type;
    c->gap_div = (c->DH >= 64) ? 4 : 2;
    c->max_gap = 4 * c->gap_div;
    c->head_scale = head_scale;
    c->max_M = max_M;

    c->mod = compile_kernels();
    CHECK_CU(cuModuleGetFunction(&c->f_emb, c->mod, "emb_init_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_rbin, c->mod, "res_bin_pack_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_glu, c->mod, "glu_pack_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_bmma_bin, c->mod, "bmma_bin_out_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_bmma_res, c->mod, "bmma_res_add_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_bmma_head, c->mod, "bmma_head_logits_k"));
    CHECK_CU(cuModuleGetFunction(&c->f_attn, c->mod, "bin_attn_pow2_k"));

    int D_words = D / 32;
    int M_words = MLP / 32;
    c->emb_pk = upload(emb_pk, (size_t)V * D_words);
    c->final_th = upload(final_th, D);
    c->head_w = upload(head_w, (size_t)V * D_words);
    c->head_b = upload(head_b, V);
    c->layers.resize(L);

    CHECK_CUDA(cudaMalloc(&c->d_ids, (size_t)max_M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&c->d_R, (size_t)max_M * D * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&c->d_X, (size_t)max_M * D_words * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&c->d_QKV, (size_t)max_M * 3 * D_words * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&c->d_CTX, (size_t)max_M * D_words * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&c->d_UP, (size_t)max_M * 2 * M_words * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&c->d_H, (size_t)max_M * M_words * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&c->d_logits, (size_t)max_M * V * sizeof(float)));
    return c;
}

void binlm_set_layer(
    void* handle, int l,
    const int* pre_a_th,
    const unsigned int* qkv_w, const int* qkv_th,
    const int* pos_bias,
    const unsigned int* o_w, int o_shift,
    const int* pre_m_th,
    const unsigned int* up_w, const int* up_th,
    const unsigned int* dn_w, const int* dn_rowbias, int dn_pre_rsh, int dn_shift)
{
    auto* c = reinterpret_cast<BinLMContext*>(handle);
    int D_words = c->D / 32;
    int M_words = c->MLP / 32;
    LayerDev& ld = c->layers[l];
    ld.pre_a_th = upload(pre_a_th, c->D);
    ld.qkv_w = upload(qkv_w, (size_t)3 * c->D * D_words);
    ld.qkv_th = upload(qkv_th, 3 * c->D);
    ld.pos_bias = upload(pos_bias, (size_t)c->H * c->max_t);
    ld.o_w = upload(o_w, (size_t)c->D * D_words);
    ld.o_shift = o_shift;
    ld.pre_m_th = upload(pre_m_th, c->D);
    ld.up_w = upload(up_w, (size_t)2 * c->MLP * D_words);
    ld.up_th = upload(up_th, 2 * c->MLP);
    ld.dn_w = upload(dn_w, (size_t)c->D * M_words);
    ld.dn_rowbias = dn_rowbias ? upload(dn_rowbias, c->D) : nullptr;
    ld.dn_pre_rsh = dn_pre_rsh;
    ld.dn_shift = dn_shift;
}

void binlm_forward_device(void* handle, int B, int T, int include_head) {
    auto* c = reinterpret_cast<BinLMContext*>(handle);
    int M = B * T;
    int D = c->D, D_words = D / 32;
    int MLP = c->MLP, M_words = MLP / 32;
    int V = c->V;
    int zero = 0;
    int* null_ptr = nullptr;

    // 1. Embed init
    {
        int total = M * D;
        void* args[] = {&c->emb_pk, &c->d_ids, &c->d_R, &M, &D};
        CHECK_CU(cuLaunchKernel(c->f_emb, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }

    int gm = (M + 63) / 64;
    int gD = (D + 63) / 64;
    int g3D = (3 * D + 63) / 64;
    int g2M = (2 * MLP + 63) / 64;
    int gV = (V + 63) / 64;

    for (int l = 0; l < c->L; ++l) {
        LayerDev& ld = c->layers[l];
        // Pre-attn binarize + pack
        {
            int total = M * D_words;
            void* args[] = {&c->d_R, &ld.pre_a_th, &c->d_X, &M, &D};
            CHECK_CU(cuLaunchKernel(c->f_rbin, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        // QKV BMMA
        {
            int N = 3 * D;
            void* args[] = {&c->d_X, &ld.qkv_w, &ld.qkv_th, &c->d_QKV, &M, &N, &D_words};
            CHECK_CU(cuLaunchKernel(c->f_bmma_bin, g3D, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Binary power-of-2 causal attention
        {
            int total_warps = B * T * c->H;
            int blocks = (total_warps + 3) / 4; // 4 warps = 128 threads/block
            void* args[] = {&c->d_QKV, &ld.pos_bias, &c->d_CTX, &B, &T, &c->H, &c->DH, &c->max_t, &c->gap_div, &c->max_gap};
            CHECK_CU(cuLaunchKernel(c->f_attn, blocks, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // O BMMA + residual add
        {
            void* args[] = {&c->d_CTX, &ld.o_w, &null_ptr, &c->d_R, &M, &D, &D_words, &zero, &ld.o_shift};
            CHECK_CU(cuLaunchKernel(c->f_bmma_res, gD, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Pre-MLP binarize + pack
        {
            int total = M * D_words;
            void* args[] = {&c->d_R, &ld.pre_m_th, &c->d_X, &M, &D};
            CHECK_CU(cuLaunchKernel(c->f_rbin, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        // Up12 BMMA
        {
            int N = 2 * MLP;
            void* args[] = {&c->d_X, &ld.up_w, &ld.up_th, &c->d_UP, &M, &N, &D_words};
            CHECK_CU(cuLaunchKernel(c->f_bmma_bin, g2M, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
        // Bitwise AND-GLU or XNOR-GLU
        {
            int total = M * M_words;
            void* args[] = {&c->d_UP, &c->d_H, &M, &M_words, &c->mlp_type};
            CHECK_CU(cuLaunchKernel(c->f_glu, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        }
        // Down BMMA + residual add
        {
            void* args[] = {&c->d_H, &ld.dn_w, &ld.dn_rowbias, &c->d_R, &M, &D, &M_words, &ld.dn_pre_rsh, &ld.dn_shift};
            CHECK_CU(cuLaunchKernel(c->f_bmma_res, gD, gm, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    }

    if (include_head) {
        int total = M * D_words;
        void* args1[] = {&c->d_R, &c->final_th, &c->d_X, &M, &D};
        CHECK_CU(cuLaunchKernel(c->f_rbin, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args1, nullptr));
        void* args2[] = {&c->d_X, &c->head_w, &c->head_b, &c->d_logits, &c->head_scale, &M, &V, &D_words};
        CHECK_CU(cuLaunchKernel(c->f_bmma_head, gV, gm, 1, 128, 1, 1, 0, nullptr, args2, nullptr));
    }
}

void binlm_forward(void* handle, const int* host_ids, int B, int T, float* host_logits) {
    auto* c = reinterpret_cast<BinLMContext*>(handle);
    int M = B * T;
    CHECK_CUDA(cudaMemcpy(c->d_ids, host_ids, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
    binlm_forward_device(handle, B, T, 1);
    CHECK_CUDA(cudaMemcpy(host_logits, c->d_logits, (size_t)M * c->V * sizeof(float), cudaMemcpyDeviceToHost));
}

void binlm_sync() {
    CHECK_CUDA(cudaDeviceSynchronize());
}

void binlm_set_ids(void* handle, const int* host_ids, int M) {
    auto* c = reinterpret_cast<BinLMContext*>(handle);
    CHECK_CUDA(cudaMemcpy(c->d_ids, host_ids, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
}

} // extern "C"
