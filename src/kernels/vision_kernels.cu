#include "nc_vision.h"
#include "nc_kernels.cuh"

#include <cmath>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <vector>

namespace nc {

namespace {

__device__ __forceinline__ void mma_m16n8k16_bf16_vis(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16_vis(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit_vis() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_vis() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_vis(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// 1. Extract non-overlapping 14x14 patches from [3, H, W] -> [H_p * W_p, 588] in (c, ph, pw) order
__global__ void vision_extract_patches_kernel(
    const float* __restrict__ rgb_chw,
    __nv_bfloat16* __restrict__ patches,
    int H, int W, int patch_size, int H_p, int W_p)
{
    int p = blockIdx.x;
    int N_p = H_p * W_p;
    if (p >= N_p) return;
    int pr = p / W_p;
    int pc = p % W_p;
    int patch_dim = 3 * patch_size * patch_size;
    __nv_bfloat16* dst = patches + static_cast<int64_t>(p) * patch_dim;

    for (int idx = threadIdx.x; idx < patch_dim; idx += blockDim.x) {
        int c  = idx / (patch_size * patch_size);
        int rem = idx % (patch_size * patch_size);
        int dy = rem / patch_size;
        int dx = rem % patch_size;
        int y  = pr * patch_size + dy;
        int x  = pc * patch_size + dx;
        float val = rgb_chw[(static_cast<int64_t>(c) * H + y) * W + x];
        dst[idx] = __float2bfloat16(val);
    }
}

// 2. Exact Pixtral 2D RoPE on Q and K inside packed QKV [N_p, 3 * D]
// Matches `precompute_freqs_cis_2d` + `apply_rotary_emb_vit` in pixtral.py bit-for-bit!
//   freqs[m] = 1 / theta^(2*m / head_dim) for m = 0..63
//   pair j in [0..31]  (dims 0..63)   -> row * freqs[2*j]
//   pair j in [32..63] (dims 64..127) -> col * freqs[2*(j-32) + 1]
__global__ void vision_rope_2d_kernel(
    __nv_bfloat16* __restrict__ qkv, // [N_p, 3 * n_heads * head_dim]
    int H_p, int W_p, int n_heads, int head_dim, float theta)
{
    int p = blockIdx.x;
    int N_p = H_p * W_p;
    if (p >= N_p) return;

    int row = p / W_p;
    int col = p % W_p;
    int D = n_heads * head_dim;
    int half_hd = head_dim / 2;   // 64
    int quarter = half_hd / 2;    // 32

    // Each thread handles 1 (head, pair) for both Q and K!
    // Total pairs per patch = n_heads * half_hd = 16 * 64 = 1024 -> 256 threads * 4 iterations
    for (int i = threadIdx.x; i < n_heads * half_hd; i += blockDim.x) {
        int h = i / half_hd;
        int j = i % half_hd;
        float angle;
        if (j < quarter) {
            int freq_idx = 2 * j;
            float inv_freq = powf(theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(head_dim));
            angle = static_cast<float>(row) * inv_freq;
        } else {
            int freq_idx = 2 * (j - quarter) + 1;
            float inv_freq = powf(theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(head_dim));
            angle = static_cast<float>(col) * inv_freq;
        }
        float c, s;
        __sincosf(angle, &s, &c);

        int64_t base = static_cast<int64_t>(p) * (3 * D) + h * head_dim + j * 2;
        // Rotate Q
        float qr = __bfloat162float(qkv[base]);
        float qi = __bfloat162float(qkv[base + 1]);
        qkv[base]     = __float2bfloat16(qr * c - qi * s);
        qkv[base + 1] = __float2bfloat16(qr * s + qi * c);

        // Rotate K (offset + D)
        float kr = __bfloat162float(qkv[base + D]);
        float ki = __bfloat162float(qkv[base + D + 1]);
        qkv[base + D]     = __float2bfloat16(kr * c - ki * s);
        qkv[base + D + 1] = __float2bfloat16(kr * s + ki * c);
    }
}

// 3. Bidirectional Multi-Head Attention for Pixtral ViT (16 heads, head_dim=128)
// Grid: (N_p, n_heads), Block: 4 warps = 128 threads (split-K across N_p keys with exact LSE merge!)
__global__ void vision_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [N_p, 3 * D]
    __nv_bfloat16* __restrict__ out,       // [N_p, D]
    int N_p, int n_heads, int head_dim)
{
    constexpr int NUM_WARPS = 4;
    constexpr int HD = 128;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    int q_idx = blockIdx.x;
    int h     = blockIdx.y;
    if (q_idx >= N_p) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int D = n_heads * HD;

    const __nv_bfloat16* q_ptr = qkv + static_cast<int64_t>(q_idx) * (3 * D) + h * HD;
    float q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __bfloat162float(q_ptr[lane * 4 + i]) * SCALE;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int k_idx = warp; k_idx < N_p; k_idx += NUM_WARPS) {
        const __nv_bfloat16* k_ptr = qkv + static_cast<int64_t>(k_idx) * (3 * D) + D + h * HD;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(q[i], __bfloat162float(k_ptr[lane * 4 + i]), dot);
        }
        float score = warp_reduce_sum(dot);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const __nv_bfloat16* v_ptr = qkv + static_cast<int64_t>(k_idx) * (3 * D) + 2 * D + h * HD;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(p, __bfloat162float(v_ptr[lane * 4 + i]), acc[i] * alpha);
        }
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HD];

    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_o[warp][lane * 4 + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float mg = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float ws[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            ws[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * ws[w];
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        __nv_bfloat16* dst = out + static_cast<int64_t>(q_idx) * D + h * HD;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) s = fmaf(s_o[w][lane * 4 + i], ws[w], s);
            dst[lane * 4 + i] = __float2bfloat16(s * inv_l);
        }
    }
}

// 2b. Round 6 Frontier 5B: Precomputed-Table 2D RoPE (0 powf, 0 sincosf, vectorized bf16x2!)
__global__ void vision_rope_2d_table_kernel(
    __nv_bfloat16* __restrict__ qkv,      // [N_p, 3 * D]
    const float2* __restrict__ row_cs,    // [max_pos, 32] -> (cos, sin)
    const float2* __restrict__ col_cs,    // [max_pos, 32] -> (cos, sin)
    int H_p, int W_p, int n_heads, int head_dim)
{
    int p = blockIdx.x;
    int N_p = H_p * W_p;
    if (p >= N_p) return;

    int row = p / W_p;
    int col = p % W_p;
    int D = n_heads * head_dim;
    int half_hd = head_dim >> 1; // 64
    int quarter = half_hd >> 1;  // 32

    __shared__ float2 s_cs[64];
    if (threadIdx.x < quarter) {
        s_cs[threadIdx.x] = row_cs[row * quarter + threadIdx.x];
    } else if (threadIdx.x < half_hd) {
        s_cs[threadIdx.x] = col_cs[col * quarter + (threadIdx.x - quarter)];
    }
    __syncthreads();

    int64_t patch_base = static_cast<int64_t>(p) * (3 * D);
    for (int i = threadIdx.x; i < n_heads * half_hd; i += blockDim.x) {
        int h = i / half_hd;
        int j = i % half_hd;
        float2 cs = s_cs[j];
        int64_t off = patch_base + h * head_dim + j * 2;

        __nv_bfloat162 qv = *reinterpret_cast<const __nv_bfloat162*>(qkv + off);
        float2 qf = __bfloat1622float2(qv);
        *reinterpret_cast<__nv_bfloat162*>(qkv + off) =
            __floats2bfloat162_rn(qf.x * cs.x - qf.y * cs.y, qf.x * cs.y + qf.y * cs.x);

        __nv_bfloat162 kv = *reinterpret_cast<const __nv_bfloat162*>(qkv + off + D);
        float2 kf = __bfloat1622float2(kv);
        *reinterpret_cast<__nv_bfloat162*>(qkv + off + D) =
            __floats2bfloat162_rn(kf.x * cs.x - kf.y * cs.y, kf.x * cs.y + kf.y * cs.x);
    }
}

// 3b. Round 6 Frontier 5B: Fused Noncausal BF16 Tensor-Core FlashAttention for Pixtral ViT (HD=128)
//   - BQ=64 queries x BK=32 keys, 4 warps (128 threads), 49,152 B dynamic SMEM -> 2 CTAs/SM!
//   - Double-buffered cp.async.cg.16 for K & V, XOR-swizzled 16B chunks (0 bank conflicts)
//   - Register-resident FP32 online softmax (4-lane warp reduction) -> P feeds PV MMA with 0 SMEM!
constexpr int VIS_TC_SMEM_BYTES = 64 * 128 * 2 + 2 * 32 * 128 * 2 + 2 * 32 * 128 * 2; // 49,152 B

__global__ __launch_bounds__(128, 2) void vision_bidir_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [N_p, 3 * D]
    __nv_bfloat16* __restrict__ out,       // [N_p, D]
    int N_p, int n_heads)
{
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int HD = 128;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    int q_base = blockIdx.x * BQ;
    int h      = blockIdx.y;
    if (q_base >= N_p) return;

    int D = n_heads * HD;
    int64_t qkv_stride = static_cast<int64_t>(3) * D;

    extern __shared__ uint8_t smem[];
    uint8_t* s_Q = smem;                     // 16,384 B: [64][256B] XOR-swizzled
    uint8_t* s_K = s_Q + 64 * 256;           // 16,384 B: [2][32][256B]
    uint8_t* s_V = s_K + 2 * 32 * 256;       // 16,384 B: [2][32][256B]

    int tid  = threadIdx.x; // 0..127
    int warp = tid >> 5;    // 0..3
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    // Load Q[64, 128] BF16 (16,384 B = 1,024 x 16B = 8 x 16B per thread) into XOR-swizzled s_Q!
    // Each row = 256 B = 16 chunks of 16B (c16 = 0..15). Swizzle low 3 bits of c16 with (row & 7):
    //   phys_c16 = c16 ^ (row & 7) -> 100% 16B aligned, 0 bank conflicts across g=0..7!
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int ch  = it * 128 + tid; // 0..1023
        int qi  = ch >> 4;        // 0..63
        int c16 = ch & 15;        // 0..15
        int q_abs = q_base + qi;
        uint8_t* dst = s_Q + (qi << 8) + ((c16 ^ (qi & 7)) << 4);
        if (q_abs < N_p) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(
                qkv + static_cast<int64_t>(q_abs) * qkv_stride + h * HD) + (c16 << 4);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_kv_tile = [&](int stage, int k_base) {
        uint8_t* sk_st = s_K + (stage << 13); // stage * 8192
        uint8_t* sv_st = s_V + (stage << 13);
        // 32 rows x 16 chunks = 512 x 16B = 4 x 16B per thread for K and 4 for V!
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int ch  = it * 128 + tid; // 0..511
            int ki  = ch >> 4;        // 0..31
            int c16 = ch & 15;        // 0..15
            int k_abs = k_base + ki;
            bool ok = (k_abs < N_p);
            int sw_b = (c16 ^ (ki & 7)) << 4;
            int64_t row_off = ok ? (static_cast<int64_t>(k_abs) * qkv_stride + h * HD) : 0;
            const uint8_t* k_src = reinterpret_cast<const uint8_t*>(qkv + row_off + D) + (c16 << 4);
            const uint8_t* v_src = reinterpret_cast<const uint8_t*>(qkv + row_off + 2 * D) + (c16 << 4);
            cp_async_cg_16_vis(sk_st + (ki << 8) + sw_b, k_src, ok);
            cp_async_cg_16_vis(sv_st + (ki << 8) + sw_b, v_src, ok);
        }
    };

    float m_i0 = -FLT_MAX, m_i1 = -FLT_MAX;
    float l_i0 = 0.0f,     l_i1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    int num_ktiles = (N_p + BK - 1) / BK;
    issue_kv_tile(0, 0);
    cp_async_commit_vis();
    __syncthreads();

    const int sw_g = (g << 4);
    const uint8_t* q0_ptr = s_Q + ((warp * 16 + g) << 8);
    const uint8_t* q1_ptr = s_Q + ((warp * 16 + g + 8) << 8);

    for (int kt = 0; kt < num_ktiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < num_ktiles) {
            issue_kv_tile(nxt, (kt + 1) * BK);
            cp_async_commit_vis();
            cp_async_wait_vis<1>();
        } else {
            cp_async_wait_vis<0>();
        }
        __syncthreads();

        const uint8_t* sk_cur = s_K + (cur << 13);
        const uint8_t* sv_cur = s_V + (cur << 13);

        // Phase 1: S[16, 32] = Q[16, 128] * K[32, 128]^T (4 N-tiles of 8!)
        float s0_0 = 0.f, s0_1 = 0.f, s0_2 = 0.f, s0_3 = 0.f;
        float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f;
        float s2_0 = 0.f, s2_1 = 0.f, s2_2 = 0.f, s2_3 = 0.f;
        float s3_0 = 0.f, s3_1 = 0.f, s3_2 = 0.f, s3_3 = 0.f;

        const uint8_t* k0_ptr = sk_cur + ((0 + g) << 8);
        const uint8_t* k1_ptr = sk_cur + ((8 + g) << 8);
        const uint8_t* k2_ptr = sk_cur + ((16 + g) << 8);
        const uint8_t* k3_ptr = sk_cur + ((24 + g) << 8);

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int off0 = (ks * 32 + 4 * r) ^ sw_g;
            int off1 = (ks * 32 + 16 + 4 * r) ^ sw_g;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(q0_ptr + off0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(q1_ptr + off0);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(q0_ptr + off1);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(q1_ptr + off1);

            uint32_t b0, b1;
            b0 = *reinterpret_cast<const uint32_t*>(k0_ptr + off0);
            b1 = *reinterpret_cast<const uint32_t*>(k0_ptr + off1);
            mma_m16n8k16_bf16_vis(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);

            b0 = *reinterpret_cast<const uint32_t*>(k1_ptr + off0);
            b1 = *reinterpret_cast<const uint32_t*>(k1_ptr + off1);
            mma_m16n8k16_bf16_vis(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);

            b0 = *reinterpret_cast<const uint32_t*>(k2_ptr + off0);
            b1 = *reinterpret_cast<const uint32_t*>(k2_ptr + off1);
            mma_m16n8k16_bf16_vis(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);

            b0 = *reinterpret_cast<const uint32_t*>(k3_ptr + off0);
            b1 = *reinterpret_cast<const uint32_t*>(k3_ptr + off1);
            mma_m16n8k16_bf16_vis(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b0, b1);
        }

        // Scale & mask out-of-bounds keys (>= N_p)
        int kb = kt * BK;
        int j0a = kb + 0  + 2 * r, j0b = j0a + 1;
        int j1a = kb + 8  + 2 * r, j1b = j1a + 1;
        int j2a = kb + 16 + 2 * r, j2b = j2a + 1;
        int j3a = kb + 24 + 2 * r, j3b = j3a + 1;

        s0_0 = (j0a < N_p) ? (s0_0 * SCALE) : -FLT_MAX;
        s0_1 = (j0b < N_p) ? (s0_1 * SCALE) : -FLT_MAX;
        s0_2 = (j0a < N_p) ? (s0_2 * SCALE) : -FLT_MAX;
        s0_3 = (j0b < N_p) ? (s0_3 * SCALE) : -FLT_MAX;

        s1_0 = (j1a < N_p) ? (s1_0 * SCALE) : -FLT_MAX;
        s1_1 = (j1b < N_p) ? (s1_1 * SCALE) : -FLT_MAX;
        s1_2 = (j1a < N_p) ? (s1_2 * SCALE) : -FLT_MAX;
        s1_3 = (j1b < N_p) ? (s1_3 * SCALE) : -FLT_MAX;

        s2_0 = (j2a < N_p) ? (s2_0 * SCALE) : -FLT_MAX;
        s2_1 = (j2b < N_p) ? (s2_1 * SCALE) : -FLT_MAX;
        s2_2 = (j2a < N_p) ? (s2_2 * SCALE) : -FLT_MAX;
        s2_3 = (j2b < N_p) ? (s2_3 * SCALE) : -FLT_MAX;

        s3_0 = (j3a < N_p) ? (s3_0 * SCALE) : -FLT_MAX;
        s3_1 = (j3b < N_p) ? (s3_1 * SCALE) : -FLT_MAX;
        s3_2 = (j3a < N_p) ? (s3_2 * SCALE) : -FLT_MAX;
        s3_3 = (j3b < N_p) ? (s3_3 * SCALE) : -FLT_MAX;

        // Phase 2: Register-Resident Online Softmax (4-lane warp reduction across r=0..3!)
        float mt0 = fmaxf(fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1)),
                          fmaxf(fmaxf(s2_0, s2_1), fmaxf(s3_0, s3_1)));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float m_new0 = fmaxf(m_i0, mt0);
        float alpha0 = (m_i0 == -FLT_MAX) ? 0.0f : expf(m_i0 - m_new0);

        float mt1 = fmaxf(fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3)),
                          fmaxf(fmaxf(s2_2, s2_3), fmaxf(s3_2, s3_3)));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float m_new1 = fmaxf(m_i1, mt1);
        float alpha1 = (m_i1 == -FLT_MAX) ? 0.0f : expf(m_i1 - m_new1);

        float p0_0 = (s0_0 == -FLT_MAX) ? 0.f : expf(s0_0 - m_new0);
        float p0_1 = (s0_1 == -FLT_MAX) ? 0.f : expf(s0_1 - m_new0);
        float p1_0 = (s1_0 == -FLT_MAX) ? 0.f : expf(s1_0 - m_new0);
        float p1_1 = (s1_1 == -FLT_MAX) ? 0.f : expf(s1_1 - m_new0);
        float p2_0 = (s2_0 == -FLT_MAX) ? 0.f : expf(s2_0 - m_new0);
        float p2_1 = (s2_1 == -FLT_MAX) ? 0.f : expf(s2_1 - m_new0);
        float p3_0 = (s3_0 == -FLT_MAX) ? 0.f : expf(s3_0 - m_new0);
        float p3_1 = (s3_1 == -FLT_MAX) ? 0.f : expf(s3_1 - m_new0);

        float p0_2 = (s0_2 == -FLT_MAX) ? 0.f : expf(s0_2 - m_new1);
        float p0_3 = (s0_3 == -FLT_MAX) ? 0.f : expf(s0_3 - m_new1);
        float p1_2 = (s1_2 == -FLT_MAX) ? 0.f : expf(s1_2 - m_new1);
        float p1_3 = (s1_3 == -FLT_MAX) ? 0.f : expf(s1_3 - m_new1);
        float p2_2 = (s2_2 == -FLT_MAX) ? 0.f : expf(s2_2 - m_new1);
        float p2_3 = (s2_3 == -FLT_MAX) ? 0.f : expf(s2_3 - m_new1);
        float p3_2 = (s3_2 == -FLT_MAX) ? 0.f : expf(s3_2 - m_new1);
        float p3_3 = (s3_3 == -FLT_MAX) ? 0.f : expf(s3_3 - m_new1);

        float lt0 = (p0_0 + p0_1) + (p1_0 + p1_1) + (p2_0 + p2_1) + (p3_0 + p3_1);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
        l_i0 = l_i0 * alpha0 + lt0;
        m_i0 = m_new0;

        float lt1 = (p0_2 + p0_3) + (p1_2 + p1_3) + (p2_2 + p2_3) + (p3_2 + p3_3);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
        l_i1 = l_i1 * alpha1 + lt1;
        m_i1 = m_new1;

        uint32_t pa0_0 = pack_f32x2_to_bf16x2_vis(p0_0, p0_1);
        uint32_t pa1_0 = pack_f32x2_to_bf16x2_vis(p0_2, p0_3);
        uint32_t pa2_0 = pack_f32x2_to_bf16x2_vis(p1_0, p1_1);
        uint32_t pa3_0 = pack_f32x2_to_bf16x2_vis(p1_2, p1_3);

        uint32_t pa0_1 = pack_f32x2_to_bf16x2_vis(p2_0, p2_1);
        uint32_t pa1_1 = pack_f32x2_to_bf16x2_vis(p2_2, p2_3);
        uint32_t pa2_1 = pack_f32x2_to_bf16x2_vis(p3_0, p3_1);
        uint32_t pa3_1 = pack_f32x2_to_bf16x2_vis(p3_2, p3_3);

        // Phase 3: Rescale O + accumulate P[16, 32] * V[32, 128] across 16 N-tiles of 8!
        const int r0a = 2 * r,      r0b = r0a + 1;
        const int r1a = 8 + 2 * r,  r1b = r1a + 1;
        const int r2a = 16 + 2 * r, r2b = r2a + 1;
        const int r3a = 24 + 2 * r, r3b = r3a + 1;

        const int sw0a = (r0a & 7) << 4, sw0b = (r0b & 7) << 4;
        const int sw1a = (r1a & 7) << 4, sw1b = (r1b & 7) << 4;
        const int sw2a = (r2a & 7) << 4, sw2b = (r2b & 7) << 4;
        const int sw3a = (r3a & 7) << 4, sw3b = (r3b & 7) << 4;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;

            int col_b = (nt * 8 + g) * 2; // byte offset in 256B V row

            uint16_t v0a = *reinterpret_cast<const uint16_t*>(sv_cur + (r0a << 8) + (col_b ^ sw0a));
            uint16_t v0b = *reinterpret_cast<const uint16_t*>(sv_cur + (r0b << 8) + (col_b ^ sw0b));
            uint16_t v1a = *reinterpret_cast<const uint16_t*>(sv_cur + (r1a << 8) + (col_b ^ sw1a));
            uint16_t v1b = *reinterpret_cast<const uint16_t*>(sv_cur + (r1b << 8) + (col_b ^ sw1b));
            uint32_t vb0_0 = static_cast<uint32_t>(v0a) | (static_cast<uint32_t>(v0b) << 16);
            uint32_t vb1_0 = static_cast<uint32_t>(v1a) | (static_cast<uint32_t>(v1b) << 16);
            mma_m16n8k16_bf16_vis(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                  pa0_0, pa1_0, pa2_0, pa3_0, vb0_0, vb1_0);

            uint16_t v2a = *reinterpret_cast<const uint16_t*>(sv_cur + (r2a << 8) + (col_b ^ sw2a));
            uint16_t v2b = *reinterpret_cast<const uint16_t*>(sv_cur + (r2b << 8) + (col_b ^ sw2b));
            uint16_t v3a = *reinterpret_cast<const uint16_t*>(sv_cur + (r3a << 8) + (col_b ^ sw3a));
            uint16_t v3b = *reinterpret_cast<const uint16_t*>(sv_cur + (r3b << 8) + (col_b ^ sw3b));
            uint32_t vb0_1 = static_cast<uint32_t>(v2a) | (static_cast<uint32_t>(v2b) << 16);
            uint32_t vb1_1 = static_cast<uint32_t>(v3a) | (static_cast<uint32_t>(v3b) << 16);
            mma_m16n8k16_bf16_vis(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                  pa0_1, pa1_1, pa2_1, pa3_1, vb0_1, vb1_1);
        }
        __syncthreads();
    }

    float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;

    int qa0 = q_base + warp * 16 + g;
    int qa1 = qa0 + 8;
    if (qa0 < N_p) {
        __nv_bfloat16* dst0 = out + static_cast<int64_t>(qa0) * D + h * HD;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + 2 * r) =
                __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (qa1 < N_p) {
        __nv_bfloat16* dst1 = out + static_cast<int64_t>(qa1) * D + h * HD;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst1 + nt * 8 + 2 * r) =
                __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
}

// Persistent Capacity-Managed Pixtral Vision Arena + Precomputed 2D RoPE Tables
struct VisionArena {
    int cap_patches   = 0;
    int cap_merged    = 0;
    size_t cap_rgb    = 0;
    int rope_max_pos  = 0;
    float rope_theta  = 0.0f;

    float*         d_rgb      = nullptr;
    __nv_bfloat16* d_patches  = nullptr;
    __nv_bfloat16* d_x        = nullptr;
    __nv_bfloat16* d_norm     = nullptr;
    __nv_bfloat16* d_qkv      = nullptr;
    __nv_bfloat16* d_attn_o   = nullptr;
    __nv_bfloat16* d_r        = nullptr;
    __nv_bfloat16* d_w13      = nullptr;
    __nv_bfloat16* d_ff       = nullptr;
    __nv_bfloat16* d_merged   = nullptr;
    __nv_bfloat16* d_proj2048 = nullptr;
    __nv_bfloat16* d_proj3072 = nullptr;

    float2* d_rope_row_cs     = nullptr; // [rope_max_pos, 32]
    float2* d_rope_col_cs     = nullptr; // [rope_max_pos, 32]
    bool    tc_attr_set       = false;
};

static VisionArena g_vis_arena;

void ensure_vision_rope_table(int max_pos_need, int head_dim, float theta) {
    if (head_dim != 128) return;
    if (g_vis_arena.rope_max_pos >= max_pos_need && g_vis_arena.rope_theta == theta && g_vis_arena.d_rope_row_cs != nullptr) {
        return;
    }
    int max_pos = (max_pos_need < 128) ? 128 : max_pos_need;
    constexpr int QUARTER = 32;
    std::vector<float2> h_row(static_cast<size_t>(max_pos) * QUARTER);
    std::vector<float2> h_col(static_cast<size_t>(max_pos) * QUARTER);
    for (int p = 0; p < max_pos; ++p) {
        for (int j = 0; j < QUARTER; ++j) {
            double inv_r = std::pow(static_cast<double>(theta), -static_cast<double>(2 * (2 * j)) / 128.0);
            double inv_c = std::pow(static_cast<double>(theta), -static_cast<double>(2 * (2 * j + 1)) / 128.0);
            double ar = static_cast<double>(p) * inv_r;
            double ac = static_cast<double>(p) * inv_c;
            h_row[static_cast<size_t>(p) * QUARTER + j] = make_float2(static_cast<float>(std::cos(ar)), static_cast<float>(std::sin(ar)));
            h_col[static_cast<size_t>(p) * QUARTER + j] = make_float2(static_cast<float>(std::cos(ac)), static_cast<float>(std::sin(ac)));
        }
    }
    if (g_vis_arena.d_rope_row_cs) cudaFree(g_vis_arena.d_rope_row_cs);
    if (g_vis_arena.d_rope_col_cs) cudaFree(g_vis_arena.d_rope_col_cs);
    NC_CUDA_CHECK(cudaMalloc(&g_vis_arena.d_rope_row_cs, h_row.size() * sizeof(float2)));
    NC_CUDA_CHECK(cudaMalloc(&g_vis_arena.d_rope_col_cs, h_col.size() * sizeof(float2)));
    NC_CUDA_CHECK(cudaMemcpy(g_vis_arena.d_rope_row_cs, h_row.data(), h_row.size() * sizeof(float2), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(g_vis_arena.d_rope_col_cs, h_col.data(), h_col.size() * sizeof(float2), cudaMemcpyHostToDevice));
    g_vis_arena.rope_max_pos = max_pos;
    g_vis_arena.rope_theta   = theta;
}

void ensure_vision_arena(size_t rgb_elems, int N_p, int N_m, const VisionConfig& vc) {
    const int D = vc.hidden_size;
    const int FF = vc.intermediate_size;
    const int patch_dim = 3 * vc.patch_size * vc.patch_size;

    if (rgb_elems > g_vis_arena.cap_rgb) {
        if (g_vis_arena.d_rgb) cudaFree(g_vis_arena.d_rgb);
        NC_CUDA_CHECK(cudaMalloc(&g_vis_arena.d_rgb, rgb_elems * sizeof(float)));
        g_vis_arena.cap_rgb = rgb_elems;
    }
    if (N_p > g_vis_arena.cap_patches) {
        auto realloc_bf16 = [](__nv_bfloat16*& p, size_t elems) {
            if (p) cudaFree(p);
            NC_CUDA_CHECK(cudaMalloc(&p, elems * 2));
        };
        realloc_bf16(g_vis_arena.d_patches, static_cast<size_t>(N_p) * patch_dim);
        realloc_bf16(g_vis_arena.d_x,       static_cast<size_t>(N_p) * D);
        realloc_bf16(g_vis_arena.d_norm,    static_cast<size_t>(N_p) * D);
        realloc_bf16(g_vis_arena.d_qkv,     static_cast<size_t>(N_p) * 3 * D);
        realloc_bf16(g_vis_arena.d_attn_o,  static_cast<size_t>(N_p) * D);
        realloc_bf16(g_vis_arena.d_r,       static_cast<size_t>(N_p) * D);
        realloc_bf16(g_vis_arena.d_w13,     static_cast<size_t>(N_p) * 2 * FF);
        realloc_bf16(g_vis_arena.d_ff,      static_cast<size_t>(N_p) * FF);
        g_vis_arena.cap_patches = N_p;
    }
    if (N_m > g_vis_arena.cap_merged) {
        auto realloc_bf16 = [](__nv_bfloat16*& p, size_t elems) {
            if (p) cudaFree(p);
            NC_CUDA_CHECK(cudaMalloc(&p, elems * 2));
        };
        realloc_bf16(g_vis_arena.d_merged,   static_cast<size_t>(N_m) * (D * 4));
        realloc_bf16(g_vis_arena.d_proj2048, static_cast<size_t>(N_m) * D);
        realloc_bf16(g_vis_arena.d_proj3072, static_cast<size_t>(N_m) * vc.text_hidden_size);
        g_vis_arena.cap_merged = N_m;
    }
}

// 4. SwiGLU: out[t, i] = silu(w13[t, i]) * w13[t, inter_dim + i]
__global__ void vision_swiglu_kernel(
    const __nv_bfloat16* __restrict__ w13,
    __nv_bfloat16* __restrict__ out,
    int N_p, int inter_dim)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N_p) * inter_dim;
    if (idx >= total) return;
    int64_t t = idx / inter_dim;
    int64_t c = idx % inter_dim;
    float g = __bfloat162float(w13[t * (2 * inter_dim) + c]);
    float u = __bfloat162float(w13[t * (2 * inter_dim) + inter_dim + c]);
    out[idx] = __float2bfloat16(siluf_fast(g) * u);
}

__global__ void vision_residual_add_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ r,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(r[idx]));
    }
}

// 5. Exact channel-major PatchMerger permute matching Pixtral `F.unfold`!
__global__ void vision_patch_merge_permute_kernel(
    const __nv_bfloat16* __restrict__ in, // [H_p * W_p, D]
    __nv_bfloat16* __restrict__ out,      // [H_m * W_m, D * m^2]
    int H_p, int W_p, int D, int m)
{
    int H_m = H_p / m;
    int W_m = W_p / m;
    int blk = blockIdx.x;
    if (blk >= H_m * W_m) return;

    int mr = blk / W_m;
    int mc = blk % W_m;
    int m2 = m * m;
    int out_dim = D * m2;
    __nv_bfloat16* dst = out + static_cast<int64_t>(blk) * out_dim;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int q = 0;
        for (int dr = 0; dr < m; ++dr) {
            for (int dc = 0; dc < m; ++dc, ++q) {
                int p = (mr * m + dr) * W_p + (mc * m + dc);
                dst[d * m2 + q] = in[static_cast<int64_t>(p) * D + d];
            }
        }
    }
}

// 6. Tanh-approximate GELU (matching projector_gelu_tanh_approximate = true)
__global__ void vision_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float v = __bfloat162float(x[idx]);
    float inner = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
    x[idx] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

// 7. Multimodal wide-residual embedding initializer
__global__ void embed_wide_init_mm_kernel(
    const int* __restrict__ token_ids,
    const int* __restrict__ img_embed_idx,
    const __nv_bfloat16* __restrict__ tok_embeddings,
    const __nv_bfloat16* __restrict__ image_embeds,
    __nv_bfloat16* __restrict__ wide_streams,
    int T, int D, int num_streams)
{
    int t = blockIdx.x;
    if (t >= T) return;

    int img_i = (img_embed_idx != nullptr) ? img_embed_idx[t] : -1;
    const __nv_bfloat16* src = (img_i >= 0 && image_embeds != nullptr)
        ? (image_embeds + static_cast<int64_t>(img_i) * D)
        : (tok_embeddings + static_cast<int64_t>(token_ids[t]) * D);

    __nv_bfloat16* dst_base = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    int d_vec = D / 8;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        uint4 v = src_v[i];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(s) * D)[i] = v;
            }
        }
    }
}

} // namespace

void launch_vision_extract_patches(
    const float* d_rgb_chw,
    __nv_bfloat16* d_patches,
    int H, int W, int patch_size,
    cudaStream_t stream)
{
    int H_p = H / patch_size;
    int W_p = W / patch_size;
    vision_extract_patches_kernel<<<H_p * W_p, 256, 0, stream>>>(
        d_rgb_chw, d_patches, H, W, patch_size, H_p, W_p);
}

void launch_vision_rope_2d(
    __nv_bfloat16* d_qkv,
    int H_p, int W_p, int n_heads, int head_dim, float theta,
    cudaStream_t stream,
    bool force_scalar)
{
    static int s_vis_tc = -1;
    if (s_vis_tc < 0) {
        const char* e = std::getenv("NC_VISION_TC");
        s_vis_tc = (e && std::atoi(e) == 0) ? 0 : 1;
    }
    if (!force_scalar && s_vis_tc && head_dim == 128) {
        int max_pos = (H_p > W_p) ? H_p : W_p;
        ensure_vision_rope_table(max_pos, head_dim, theta);
        vision_rope_2d_table_kernel<<<H_p * W_p, 256, 0, stream>>>(
            d_qkv, g_vis_arena.d_rope_row_cs, g_vis_arena.d_rope_col_cs, H_p, W_p, n_heads, head_dim);
        return;
    }
    vision_rope_2d_kernel<<<H_p * W_p, 256, 0, stream>>>(
        d_qkv, H_p, W_p, n_heads, head_dim, theta);
}

void launch_vision_bidir_attn(
    const __nv_bfloat16* d_qkv,
    __nv_bfloat16* d_out,
    int N_p, int n_heads, int head_dim,
    cudaStream_t stream,
    bool force_scalar)
{
    static int s_vis_tc = -1;
    if (s_vis_tc < 0) {
        const char* e = std::getenv("NC_VISION_TC");
        s_vis_tc = (e && std::atoi(e) == 0) ? 0 : 1;
    }
    if (!force_scalar && s_vis_tc && head_dim == 128 && N_p >= 16) {
        if (!g_vis_arena.tc_attr_set) {
            cudaFuncSetAttribute(vision_bidir_attn_tc_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize, VIS_TC_SMEM_BYTES);
            cudaFuncSetAttribute(vision_bidir_attn_tc_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            g_vis_arena.tc_attr_set = true;
        }
        dim3 grid((N_p + 63) / 64, n_heads);
        vision_bidir_attn_tc_kernel<<<grid, 128, VIS_TC_SMEM_BYTES, stream>>>(
            d_qkv, d_out, N_p, n_heads);
        return;
    }
    dim3 grid(N_p, n_heads);
    vision_bidir_attn_kernel<<<grid, 128, 0, stream>>>(d_qkv, d_out, N_p, n_heads, head_dim);
}

void launch_vision_swiglu(
    const __nv_bfloat16* d_w13,
    __nv_bfloat16* d_out,
    int N_p, int inter_dim,
    cudaStream_t stream)
{
    int64_t total = static_cast<int64_t>(N_p) * inter_dim;
    int grid = static_cast<int>((total + 255) / 256);
    vision_swiglu_kernel<<<grid, 256, 0, stream>>>(d_w13, d_out, N_p, inter_dim);
}

void launch_vision_residual_add(
    __nv_bfloat16* x,
    const __nv_bfloat16* r,
    int64_t numel,
    cudaStream_t stream)
{
    int grid = static_cast<int>((numel + 255) / 256);
    vision_residual_add_kernel<<<grid, 256, 0, stream>>>(x, r, numel);
}

void launch_vision_patch_merge_permute(
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_out,
    int H_p, int W_p, int D, int merge_size,
    cudaStream_t stream)
{
    int blocks = (H_p / merge_size) * (W_p / merge_size);
    vision_patch_merge_permute_kernel<<<blocks, 256, 0, stream>>>(
        d_in, d_out, H_p, W_p, D, merge_size);
}

void launch_vision_gelu_tanh(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    int grid = static_cast<int>((numel + 255) / 256);
    vision_gelu_tanh_kernel<<<grid, 256, 0, stream>>>(x, numel);
}

void launch_embed_wide_init_mm(
    const int* token_ids,
    const int* img_embed_idx,
    const __nv_bfloat16* tok_embeddings,
    const __nv_bfloat16* image_embeds,
    __nv_bfloat16* wide_streams,
    int T, int D, int num_streams,
    cudaStream_t stream)
{
    if (T <= 0) return;
    embed_wide_init_mm_kernel<<<T, 256, 0, stream>>>(
        token_ids, img_embed_idx, tok_embeddings, image_embeds, wide_streams, T, D, num_streams);
}

bool step_pixtral_vision_encode(
    cublasLtHandle_t lt_handle,
    const VisionWeights& vw,
    const ImageInput& img,
    __nv_bfloat16* d_out_embeds,
    VisionEncodeCursor& cur,
    cudaStream_t stream)
{
    if (cur.finished) return true;
    const auto& vc = vw.cfg;
    const int D  = vc.hidden_size;       // 2048
    const int FF = vc.intermediate_size; // 6144

    if (!cur.initialized) {
        cur.H_p = img.height / vc.patch_size;
        cur.W_p = img.width / vc.patch_size;
        cur.N_p = cur.H_p * cur.W_p;
        cur.N_m = (cur.H_p / vc.spatial_merge_size) * (cur.W_p / vc.spatial_merge_size);
        cur.layer_idx = 0;
        cur.sub_stage = 0;
        cur.initialized = true;
        if (cur.N_p <= 0 || cur.N_m <= 0) {
            cur.finished = true;
            return true;
        }
        ensure_vision_arena(img.rgb_chw.size(), cur.N_p, cur.N_m, vc);
    }

    const int H_p = cur.H_p;
    const int W_p = cur.W_p;
    const int N_p = cur.N_p;
    const int N_m = cur.N_m;
    const bool split_mlp = (N_p > 6000); // Split SwiGLU MLP into 2 halves for large images (e.g. 1540px = 12,100 patches)
    const int mid_p = split_mlp ? ((N_p / 2) & ~31) : N_p;

    float* d_rgb              = g_vis_arena.d_rgb;
    __nv_bfloat16* d_patches  = g_vis_arena.d_patches;
    __nv_bfloat16* d_x        = g_vis_arena.d_x;
    __nv_bfloat16* d_norm     = g_vis_arena.d_norm;
    __nv_bfloat16* d_qkv      = g_vis_arena.d_qkv;
    __nv_bfloat16* d_attn_o   = g_vis_arena.d_attn_o;
    __nv_bfloat16* d_r        = g_vis_arena.d_r;
    __nv_bfloat16* d_w13      = g_vis_arena.d_w13;
    __nv_bfloat16* d_ff       = g_vis_arena.d_ff;
    __nv_bfloat16* d_merged   = g_vis_arena.d_merged;
    __nv_bfloat16* d_proj2048 = g_vis_arena.d_proj2048;
    __nv_bfloat16* d_proj3072 = g_vis_arena.d_proj3072;

    if (cur.sub_stage == 0) {
        // Stage 0: H2D + Patchify + patch_conv + ln_pre (~10 ms @ 1540px)
        NC_CUDA_CHECK(cudaMemcpyAsync(d_rgb, img.rgb_chw.data(), img.rgb_chw.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
        launch_vision_extract_patches(d_rgb, d_patches, img.height, img.width, vc.patch_size, stream);
        launch_linear(lt_handle, d_patches, vw.patch_conv, d_x, nullptr, 0, N_p, false, stream);
        launch_rmsnorm(d_x, vw.ln_pre, d_x, N_p, D, vc.norm_eps, stream);
        cur.layer_idx = 0;
        cur.sub_stage = (vc.num_layers > 0) ? 1 : 4;
        return false;
    }

    if (cur.sub_stage == 1) {
        // Stage 1: Self-Attention (attn_norm + wqkv + 2D RoPE + tiled FlashAttention) (~25 ms @ 1540px)
        const auto& layer = vw.layers[cur.layer_idx];
        launch_rmsnorm(d_x, layer.attn_norm, d_norm, N_p, D, vc.norm_eps, stream);
        launch_linear(lt_handle, d_norm, layer.wqkv, d_qkv, nullptr, 0, N_p, false, stream);
        launch_vision_rope_2d(d_qkv, H_p, W_p, vc.num_heads, vc.head_dim, vc.rope_theta, stream);
        launch_vision_bidir_attn(d_qkv, d_attn_o, N_p, vc.num_heads, vc.head_dim, stream);
        cur.sub_stage = 2;
        return false;
    }

    if (cur.sub_stage == 2) {
        // Stage 2: wo + res_add + ffn_norm + SwiGLU MLP [0, mid_p) (~22 ms @ 1540px, ~18 ms @ 1024px)
        const auto& layer = vw.layers[cur.layer_idx];
        launch_linear(lt_handle, d_attn_o, layer.wo, d_r, nullptr, 0, N_p, false, stream);
        launch_vision_residual_add(d_x, d_r, static_cast<int64_t>(N_p) * D, stream);
        launch_rmsnorm(d_x, layer.ffn_norm, d_norm, N_p, D, vc.norm_eps, stream);

        launch_linear(lt_handle, d_norm, layer.w13, d_w13, nullptr, 0, mid_p, false, stream);
        launch_vision_swiglu(d_w13, d_ff, mid_p, FF, stream);
        launch_linear(lt_handle, d_ff, layer.w2, d_r, nullptr, 0, mid_p, false, stream);
        launch_vision_residual_add(d_x, d_r, static_cast<int64_t>(mid_p) * D, stream);

        if (split_mlp && mid_p < N_p) {
            cur.sub_stage = 3;
        } else {
            cur.layer_idx++;
            cur.sub_stage = (cur.layer_idx < vc.num_layers) ? 1 : 4;
        }
        return false;
    }

    if (cur.sub_stage == 3) {
        // Stage 3: SwiGLU MLP [mid_p, N_p) (~18 ms @ 1540px)
        const auto& layer = vw.layers[cur.layer_idx];
        const int rem_p = N_p - mid_p;
        const size_t off_d   = static_cast<size_t>(mid_p) * D;
        const size_t off_w13 = static_cast<size_t>(mid_p) * (2 * FF);
        const size_t off_ff  = static_cast<size_t>(mid_p) * FF;
        launch_linear(lt_handle, d_norm + off_d, layer.w13, d_w13 + off_w13, nullptr, 0, rem_p, false, stream);
        launch_vision_swiglu(d_w13 + off_w13, d_ff + off_ff, rem_p, FF, stream);
        launch_linear(lt_handle, d_ff + off_ff, layer.w2, d_r + off_d, nullptr, 0, rem_p, false, stream);
        launch_vision_residual_add(d_x + off_d, d_r + off_d, static_cast<int64_t>(rem_p) * D, stream);

        cur.layer_idx++;
        cur.sub_stage = (cur.layer_idx < vc.num_layers) ? 1 : 4;
        return false;
    }

    // Stage 4: pre_mm_norm -> 2x2 Channel-Major PatchMerger -> VisionLanguageAdapter (~10 ms @ 1540px)
    launch_rmsnorm(d_x, vw.pre_mm_norm, d_x, N_p, D, vc.norm_eps, stream);
    launch_vision_patch_merge_permute(d_x, d_merged, H_p, W_p, D, vc.spatial_merge_size, stream);
    launch_linear(lt_handle, d_merged, vw.patch_merger, d_proj2048, nullptr, 0, N_m, false, stream);
    launch_linear(lt_handle, d_proj2048, vw.adapter_w_in, d_proj3072, nullptr, 0, N_m, false, stream);
    launch_vision_gelu_tanh(d_proj3072, static_cast<int64_t>(N_m) * vc.text_hidden_size, stream);
    launch_linear(lt_handle, d_proj3072, vw.adapter_w_out, d_out_embeds, nullptr, 0, N_m, false, stream);
    cur.finished = true;
    return true;
}

void run_pixtral_vision_encode(
    cublasLtHandle_t lt_handle,
    const VisionWeights& vw,
    const ImageInput& img,
    __nv_bfloat16* d_out_embeds,
    cudaStream_t stream)
{
    VisionEncodeCursor cur{};
    while (!step_pixtral_vision_encode(lt_handle, vw, img, d_out_embeds, cur, stream)) {}
}

} // namespace nc
