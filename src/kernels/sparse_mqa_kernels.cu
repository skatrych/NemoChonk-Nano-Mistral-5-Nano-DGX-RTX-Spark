#include "nc_kernels.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>

namespace nc {

namespace {

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_u32(uint16_t raw2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw2));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Round 6 Frontier 2 + Round 7 Frontier 1: Aligned Planar IndexPage & Bundled 9-Layer Paged KV Helpers!
//   When page_table == nullptr (flat contiguous mode), phys_page == (pos >> 8), 100% bitwise identical!
//   When page_table != nullptr (paged pool mode), phys_page == page_table[pos >> 8] with widened 64-bit offsets!
__device__ __forceinline__ uint32_t resolve_phys_page(const uint32_t* page_table, int logical_page) {
    return page_table ? page_table[logical_page] : static_cast<uint32_t>(logical_page);
}
__device__ __forceinline__ uint8_t* idx_page_k_ptr(uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return base + static_cast<size_t>(page) * INDEXER_PAGE_BYTES + static_cast<size_t>(off) * 128;
}
__device__ __forceinline__ const uint8_t* idx_page_k_ptr(const uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return base + static_cast<size_t>(page) * INDEXER_PAGE_BYTES + static_cast<size_t>(off) * 128;
}
__device__ __forceinline__ float* idx_page_scale_ptr(uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return reinterpret_cast<float*>(base + static_cast<size_t>(page) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES) + off;
}
__device__ __forceinline__ const float* idx_page_scale_ptr(const uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return reinterpret_cast<const float*>(base + static_cast<size_t>(page) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES) + off;
}
__device__ __forceinline__ uint8_t* kv_page_row_ptr(uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return base + static_cast<size_t>(page) * KV_PAGE_BYTES + static_cast<size_t>(off) * SPARSE_MQA_FP8_ROW_BYTES;
}
__device__ __forceinline__ const uint8_t* kv_page_row_ptr(const uint8_t* base, const uint32_t* page_table, int pos) {
    uint32_t page = resolve_phys_page(page_table, pos >> 8);
    int off  = pos & 255;
    return base + static_cast<size_t>(page) * KV_PAGE_BYTES + static_cast<size_t>(off) * SPARSE_MQA_FP8_ROW_BYTES;
}
__device__ __forceinline__ size_t idx_aligned_layer_bytes(int layer_stride_rows) {
    size_t aligned = static_cast<size_t>((layer_stride_rows + INDEXER_PAGE_TOKENS - 1) & ~(INDEXER_PAGE_TOKENS - 1));
    return aligned * INDEXER_FP8_ROW_BYTES;
}

// Single-launch 9-layer COW physical page copy (9 * (135,168 + 33,792) = 1.45 MiB in ~6 us!)
__global__ void kv_idx_copy_page_kernel(
    uint8_t* __restrict__ kv_base,
    uint8_t* __restrict__ idx_base,
    int page_capacity,
    uint32_t src_phys,
    uint32_t dst_phys)
{
    constexpr size_t KV_U4_PER_LAYER  = KV_PAGE_BYTES / 16;      // 8,448 uint4s
    constexpr size_t IDX_U4_PER_LAYER = INDEXER_PAGE_BYTES / 16; // 2,112 uint4s
    constexpr size_t TOT_U4_PER_LAYER = KV_U4_PER_LAYER + IDX_U4_PER_LAYER; // 10,560 uint4s
    constexpr size_t TOT_U4_ALL       = 9ULL * TOT_U4_PER_LAYER; // 95,040 uint4s

    size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < TOT_U4_ALL; i += stride) {
        size_t layer = i / TOT_U4_PER_LAYER;
        size_t loc   = i - layer * TOT_U4_PER_LAYER;
        size_t s_pg  = layer * static_cast<size_t>(page_capacity) + static_cast<size_t>(src_phys);
        size_t d_pg  = layer * static_cast<size_t>(page_capacity) + static_cast<size_t>(dst_phys);
        if (loc < KV_U4_PER_LAYER) {
            const uint4* src = reinterpret_cast<const uint4*>(kv_base + s_pg * KV_PAGE_BYTES);
            uint4*       dst = reinterpret_cast<uint4*>(kv_base + d_pg * KV_PAGE_BYTES);
            dst[loc] = src[loc];
        } else {
            size_t iloc = loc - KV_U4_PER_LAYER;
            const uint4* src = reinterpret_cast<const uint4*>(idx_base + s_pg * INDEXER_PAGE_BYTES);
            uint4*       dst = reinterpret_cast<uint4*>(idx_base + d_pg * INDEXER_PAGE_BYTES);
            dst[iloc] = src[iloc];
        }
    }
}

template <int L2_BYTES = 128>
__device__ __forceinline__ void cp_async_cg_16_mqa_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    if constexpr (L2_BYTES == 256) {
        asm volatile(
            "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
            :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
    } else if constexpr (L2_BYTES == 128) {
        asm volatile(
            "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
            :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
    } else {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
            :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
    }
}

__device__ __forceinline__ void cp_async_cg_16_mqa(void* smem_ptr, const void* gmem_ptr, bool pred) {
    cp_async_cg_16_mqa_l2<128>(smem_ptr, gmem_ptr, pred);
}

__device__ __forceinline__ void cp_async_commit_mqa() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_mqa() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Upward power-of-two FP32 scale matching Mistral5 `_ue8m0_scale_from_amax` bit-for-bit!
__device__ __forceinline__ float ue8m0_scale_f32(float amax, float floor_val) {
    amax = fmaxf(amax, floor_val);
    float sc = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// 1. DSA Indexer prep: quantize Q [T, 4, 128] -> FP8 + scaled weights, and K [T, 128] -> FP8 cache (132 B/tok)
__global__ void dsa_indexer_prep_and_cache_kernel(
    const __nv_bfloat16* __restrict__ q_raw,       // [T, 4 * 128]
    const __nv_bfloat16* __restrict__ k_normed,    // [T, 128]
    const __nv_bfloat16* __restrict__ weights_raw, // [T, 4] (strided)
    int weights_stride,
    uint8_t* __restrict__ q_fp8_out,               // [T, 4, 128]
    float* __restrict__ weights_out,               // [T, 4]
    uint8_t* __restrict__ idx_k_cache,             // [max_seq_len, 132]
    int T, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    // Grid: T blocks, 5 warps per block (warps 0..3 = Q heads 0..3, warp 4 = K)
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    constexpr float AMAX_FLOOR = 1e-10f;
    // weights_scale = head_dim^-0.5 * n_heads^-0.5 = 1 / sqrt(128 * 4) = 1 / sqrt(512)
    constexpr float WEIGHTS_SCALE = 0.04419417382415922f;

    if (warp < 4) {
        int h = warp;
        const __nv_bfloat16* q_src = q_raw + (static_cast<int64_t>(t) * 4 + h) * 128;
        float v0 = __bfloat162float(q_src[lane]);
        float v1 = __bfloat162float(q_src[lane + 32]);
        float v2 = __bfloat162float(q_src[lane + 64]);
        float v3 = __bfloat162float(q_src[lane + 96]);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_reduce_max(amax);
        float q_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);

        uint8_t* q_dst = q_fp8_out + (static_cast<int64_t>(t) * 4 + h) * 128;
        q_dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

        if (lane == 0) {
            float w = __bfloat162float(weights_raw[static_cast<int64_t>(t) * weights_stride + h]);
            weights_out[t * 4 + h] = w * q_sc * WEIGHTS_SCALE;
        }
    } else if (warp == 4) {
        const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(t) * 128;
        float v0 = __bfloat162float(k_src[lane]);
        float v1 = __bfloat162float(k_src[lane + 32]);
        float v2 = __bfloat162float(k_src[lane + 64]);
        float v3 = __bfloat162float(k_src[lane + 96]);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_reduce_max(amax);
        float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

        int pos = start_pos + t;
        uint8_t* row = idx_page_k_ptr(idx_k_cache, page_table, pos);
        row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
        if (lane == 0) {
            *idx_page_scale_ptr(idx_k_cache, page_table, pos) = k_sc;
        }
    }
}

// Fast path when total_len <= topk: every causal token 0..pos is selected (no scan needed!)
__global__ void fill_causal_indices_kernel(
    int32_t* __restrict__ topk_indices,
    int T, int start_pos, int topk)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int valid_len = start_pos + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(t) * topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        dst[i] = (i < valid_len) ? i : -1;
    }
}

// Full causal DSA Lightning Indexer scoring when total_len > topk:
//   score(t, j) = k_scale[j] * sum_{h=0..3} weights[t, h] * ReLU(dot(q_fp8[t, h], k_fp8[j]))
__global__ void dsa_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128]
    const float* __restrict__ weights,       // [T, 4]
    const uint8_t* __restrict__ idx_k_cache, // [max_seq_len, 132]
    float* __restrict__ scores,              // [T, max_seq_len]
    int T, int start_pos, int max_seq_len,
    const uint32_t* __restrict__ page_table)
{
    int t = blockIdx.y;
    if (t >= T) return;
    int valid_len = start_pos + t + 1;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * (blockDim.x >> 5) + warp;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        int h = i >> 7;
        int d = i & 127;
        __nv_fp8_e4m3 qv;
        qv.__x = q_fp8[(static_cast<int64_t>(t) * 4 + h) * 128 + d];
        s_q[h][d] = static_cast<float>(qv);
    }
    if (threadIdx.x < 4) {
        s_w[threadIdx.x] = weights[t * 4 + threadIdx.x];
    }
    __syncthreads();
    if (j >= valid_len) return;

    const uint8_t* k_row = idx_page_k_ptr(idx_k_cache, page_table, j);
    // Load 4 FP8 elements per lane -> 128 elements per warp!
    uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_pack);
    float k0 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[0]));
    float k1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[1]));
    float k2 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[2]));
    float k3 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[3]));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int d = lane * 4;
        float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1], k1, fmaf(s_q[h][d + 2], k2, s_q[h][d + 3] * k3)));
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        float k_sc = *idx_page_scale_ptr(idx_k_cache, page_table, j);
        scores[static_cast<int64_t>(t) * max_seq_len + j] = total * k_sc;
    }
}

// P1.2: Macro-Tiled Hardware FP8->FP16 Tensor Core DSA Indexer Scoring Kernel (T >= 16)!
//   Tile: BQ=16 queries x BK=64 keys, 4 warps (128 threads), 17.9 KiB SMEM -> 5 CTAs/SM!
//   Computes exact: score(t, j) = k_scale[j] * sum_{h=0..3} w[t,h] * ReLU(dot(q_fp8[t,h], k_fp8[j]))
__global__ void dsa_indexer_score_tc_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T, 4, 128]
    const float* __restrict__ weights,       // [T, 4]
    const uint8_t* __restrict__ idx_k_cache, // [max_seq_len, 132]
    float* __restrict__ scores,              // [T, score_stride]
    int T, int start_pos, int topk, int score_stride,
    const uint32_t* __restrict__ page_table)
{
    constexpr int BQ = 16;
    constexpr int BK = 64;

    int j_base = blockIdx.x * BK;
    int t_base = blockIdx.y * BQ;
    if (t_base >= T) return;

    int t_last = (t_base + BQ - 1 < T) ? (t_base + BQ - 1) : (T - 1);
    int max_valid_tile = start_pos + t_last + 1;
    // Skip query tiles where every token has valid_len <= topk (select_topk fills 0..valid_len-1)
    if (max_valid_tile <= topk) return;
    // Skip strictly non-causal upper-right tiles
    if (j_base >= max_valid_tile) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;    // 0..3
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    // Pad 128 -> 136 bytes (34 banks) to eliminate 8-way SMEM bank conflicts across g=0..7!
    __align__(16) __shared__ uint8_t s_Q[BQ][4][136]; // 8,704 B
    __align__(16) __shared__ uint8_t s_K[BK][136];    // 8,704 B
    __shared__ float s_W[BQ][4];                      //   256 B
    __shared__ float s_ksc[BK];                       //   256 B

    // Load Q[16, 4, 128] + W[16, 4]: 4 warps x 16 vectors = 64 vectors, 100% coalesced!
    #pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        int v = warp * 16 + vi;
        int tq = v >> 2;
        int h  = v & 3;
        int t_abs = t_base + tq;
        if (t_abs < T) {
            *reinterpret_cast<uint32_t*>(&s_Q[tq][h][lane * 4]) =
                *reinterpret_cast<const uint32_t*>(
                    q_fp8 + (static_cast<int64_t>(t_abs) * 4 + h) * 128 + lane * 4);
            if (lane == 0) s_W[tq][h] = weights[static_cast<int64_t>(t_abs) * 4 + h];
        } else {
            *reinterpret_cast<uint32_t*>(&s_Q[tq][h][lane * 4]) = 0u;
            if (lane == 0) s_W[tq][h] = 0.0f;
        }
    }

    // Load K[64, 128] + k_scale[64]: 4 warps x 16 rows = 64 rows, 100% 128B coalesced!
    #pragma unroll
    for (int ri = 0; ri < 16; ++ri) {
        int ki = warp * 16 + ri;
        int j_abs = j_base + ki;
        if (j_abs < max_valid_tile) {
            const uint8_t* k_row = idx_page_k_ptr(idx_k_cache, page_table, j_abs);
            *reinterpret_cast<uint32_t*>(&s_K[ki][lane * 4]) =
                *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
            if (lane == 0) s_ksc[ki] = *idx_page_scale_ptr(idx_k_cache, page_table, j_abs);
        } else {
            *reinterpret_cast<uint32_t*>(&s_K[ki][lane * 4]) = 0u;
            if (lane == 0) s_ksc[ki] = 0.0f;
        }
    }
    __syncthreads();

    // Each warp owns 16 keys (2 N-tiles of 8): j_off = warp * 16
    const int j_off = warp * 16;
    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d = ks * 16;
            uint32_t a0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_Q[g    ][h][d + 2 * r    ]));
            uint32_t a1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_Q[g + 8][h][d + 2 * r    ]));
            uint32_t a2 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_Q[g    ][h][d + 2 * r + 8]));
            uint32_t a3 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_Q[g + 8][h][d + 2 * r + 8]));

            uint32_t b0_0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_K[j_off + g    ][d + 2 * r    ]));
            uint32_t b1_0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_K[j_off + g    ][d + 2 * r + 8]));
            uint32_t b0_1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_K[j_off + 8 + g][d + 2 * r    ]));
            uint32_t b1_1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_K[j_off + 8 + g][d + 2 * r + 8]));

            mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
        }

        // Exact ReLU BEFORE 4-head weighted sum!
        float w0 = s_W[g    ][h];
        float w1 = s_W[g + 8][h];
        tot0[0] = fmaf(w0, fmaxf(0.0f, d0[0]), tot0[0]);
        tot0[1] = fmaf(w0, fmaxf(0.0f, d0[1]), tot0[1]);
        tot0[2] = fmaf(w1, fmaxf(0.0f, d0[2]), tot0[2]);
        tot0[3] = fmaf(w1, fmaxf(0.0f, d0[3]), tot0[3]);
        tot1[0] = fmaf(w0, fmaxf(0.0f, d1[0]), tot1[0]);
        tot1[1] = fmaf(w0, fmaxf(0.0f, d1[1]), tot1[1]);
        tot1[2] = fmaf(w1, fmaxf(0.0f, d1[2]), tot1[2]);
        tot1[3] = fmaf(w1, fmaxf(0.0f, d1[3]), tot1[3]);
    }

    const int tr0 = t_base + g;
    const int tr1 = t_base + g + 8;

    // N-tile 0
    {
        int jc0 = j_off + 2 * r;
        int jc1 = jc0 + 1;
        float ks0 = s_ksc[jc0], ks1 = s_ksc[jc1];
        int j0 = j_base + jc0, j1 = j_base + jc1;
        if (tr0 < T) {
            float* dst = scores + static_cast<int64_t>(tr0) * score_stride;
            if (j0 <= start_pos + tr0) dst[j0] = tot0[0] * ks0;
            if (j1 <= start_pos + tr0) dst[j1] = tot0[1] * ks1;
        }
        if (tr1 < T) {
            float* dst = scores + static_cast<int64_t>(tr1) * score_stride;
            if (j0 <= start_pos + tr1) dst[j0] = tot0[2] * ks0;
            if (j1 <= start_pos + tr1) dst[j1] = tot0[3] * ks1;
        }
    }
    // N-tile 1
    {
        int jc0 = j_off + 8 + 2 * r;
        int jc1 = jc0 + 1;
        float ks0 = s_ksc[jc0], ks1 = s_ksc[jc1];
        int j0 = j_base + jc0, j1 = j_base + jc1;
        if (tr0 < T) {
            float* dst = scores + static_cast<int64_t>(tr0) * score_stride;
            if (j0 <= start_pos + tr0) dst[j0] = tot1[0] * ks0;
            if (j1 <= start_pos + tr0) dst[j1] = tot1[1] * ks1;
        }
        if (tr1 < T) {
            float* dst = scores + static_cast<int64_t>(tr1) * score_stride;
            if (j0 <= start_pos + tr1) dst[j0] = tot1[2] * ks0;
            if (j1 <= start_pos + tr1) dst[j1] = tot1[3] * ks1;
        }
    }
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

// Fast radix-threshold Top-K selection kernel (selects exact Top-2048 out of up to 1M float scores per token!)
// Uses 2-pass 256-bin IEEE-754 order-preserving float radix histogram to find exact K-th threshold in O(L) time!
__global__ void select_topk_radix_kernel(
    const float* __restrict__ scores, // [T, stride]
    int stride,
    int32_t* __restrict__ topk_indices, // [T, topk]
    int T, int start_pos, int topk)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int valid_len = start_pos + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(t) * topk;

    if (valid_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<int64_t>(t) * stride;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(topk);
    }
    __syncthreads();

    // 4-pass 8-bit MSB-first radix selection finds exact 32-bit threshold in 4 linear passes!
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();

        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));

        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord & pfx_mask) == pfx) {
                uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();

    // Pass A: collect strictly greater than threshold
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();

    // Pass B: fill ties == threshold up to topk
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

// 2. Write K [T, 256] and V [T, 256] into exact 528-byte FP8 Sparse MQA cache rows!
// Layout: [K_fp8(256) | V_fp8(256) | k_scale0, k_scale1, v_scale0, v_scale1 (4x fp32)]
__global__ void sparse_mqa_write_fp8_kv_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [T, 4608] -> K at +4096, V at +4352
    uint8_t* __restrict__ kv_cache,        // [max_seq_len, 528]
    int T, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    int t = blockIdx.x;
    if (t >= T) return;
    // 4 warps = 128 threads: warp 0 = K[0..127], warp 1 = K[128..255], warp 2 = V[0..127], warp 3 = V[128..255]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int part  = warp >> 1; // 0=K, 1=V
    int group = warp & 1;  // 0=[0..127], 1=[128..255]

    const __nv_bfloat16* src = qkv + static_cast<int64_t>(t) * 4608 + 4096 + part * 256 + group * 128;
    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float sc = ue8m0_scale_f32(amax, 0.0f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

    uint8_t* row = kv_page_row_ptr(kv_cache, page_table, start_pos + t);
    uint8_t* dst = row + part * 256 + group * 128;
    dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

    if (lane == 0) {
        reinterpret_cast<float*>(row + 512)[warp] = sc;
    }
}

// 3. Online-Softmax FP8 Sparse MQA Attention Kernel!
// Geometry: 16 Q heads, 1 KV head, head_dim = 256, NoPE, scale = 1 / sqrt(256) = 0.0625.
// Grid: (T, 16 Q heads) -> Each block (1 warp = 32 threads, or 4 warps split-K) processes 1 (token, Q-head)!
// Here we use 4 warps (128 threads) per (token, head) with split-K across the Top-2048 keys, then exact LSE merge!
__global__ void sparse_mqa_fp8_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [T, 4608] -> Q at +0 [T, 16, 256]
    const uint8_t* __restrict__ kv_cache,        // [max_seq_len, 528]
    const int32_t* __restrict__ topk_indices,    // [T, topk]
    __nv_bfloat16* __restrict__ out,             // [T, 16, 256]
    int T, int start_pos, int topk,
    const uint32_t* __restrict__ page_table)
{
    constexpr int HEAD_DIM = 256;
    constexpr int NUM_WARPS = 4;
    constexpr float SCALE = 0.0625f; // 1 / sqrt(256)

    int t = blockIdx.x;
    int h = blockIdx.y; // 0..15
    if (t >= T) return;

    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31

    // Each lane owns 8 elements of head_dim=256:
    //   d0..d3 in group 0 [0..127]  (lane*4 + 0..3)
    //   d4..d7 in group 1 [128..255] (128 + lane*4 + 0..3)
    const __nv_bfloat16* q_ptr = qkv + static_cast<int64_t>(t) * 4608 + h * HEAD_DIM;
    float q0[4], q1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = __bfloat162float(q_ptr[lane * 4 + i]) * SCALE;
        q1[i] = __bfloat162float(q_ptr[128 + lane * 4 + i]) * SCALE;
    }

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(t) * topk;
    int max_valid_pos = start_pos + t;
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;

    for (int ki = warp; ki < eff_topk; ki += NUM_WARPS) {
        int pos = (max_valid_pos < topk) ? ki : idx_row[ki];
        if (pos < 0 || pos > max_valid_pos) continue;

        const uint8_t* row = kv_page_row_ptr(kv_cache, page_table, pos);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float ks0 = scales[0], ks1 = scales[1];
        float vs0 = scales[2], vs1 = scales[3];

        // Load 4 FP8 bytes of K group 0 & group 1
        uint32_t k0_p = *reinterpret_cast<const uint32_t*>(row + lane * 4);
        uint32_t k1_p = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
        const uint8_t* k0b = reinterpret_cast<const uint8_t*>(&k0_p);
        const uint8_t* k1b = reinterpret_cast<const uint8_t*>(&k1_p);

        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = k0b[i];
            f1.__x = k1b[i];
            dot0 = fmaf(q0[i], static_cast<float>(f0), dot0);
            dot1 = fmaf(q1[i], static_cast<float>(f1), dot1);
        }
        float score = warp_reduce_sum(dot0 * ks0 + dot1 * ks1);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        // Load V group 0 & group 1
        uint32_t v0_p = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
        uint32_t v1_p = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
        const uint8_t* v0b = reinterpret_cast<const uint8_t*>(&v0_p);
        const uint8_t* v1b = reinterpret_cast<const uint8_t*>(&v1_p);

        float p_vs0 = p * vs0;
        float p_vs1 = p * vs1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = v0b[i];
            f1.__x = v1b[i];
            acc0[i] = fmaf(p_vs0, static_cast<float>(f0), acc0[i] * alpha);
            acc1[i] = fmaf(p_vs1, static_cast<float>(f1), acc1[i] * alpha);
        }
    }

    // Exact LSE merge across the 4 warps in shared memory
    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HEAD_DIM];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp][lane * 4 + i]       = acc0[i];
        s_o[warp][128 + lane * 4 + i] = acc1[i];
    }
    __syncthreads();

    // Warp 0 combines all 4 partial warps and writes final output!
    if (warp == 0) {
        float m_global = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_global = fmaxf(m_global, s_m[w]);
        }
        float l_global = 0.0f;
        float w_scale[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_global) : 0.0f;
            l_global += s_l[w] * w_scale[w];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        __nv_bfloat16* o_dst = out + static_cast<int64_t>(t) * (16 * HEAD_DIM) + h * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum0 = fmaf(s_o[w][lane * 4 + i], w_scale[w], sum0);
                sum1 = fmaf(s_o[w][128 + lane * 4 + i], w_scale[w], sum1);
            }
            o_dst[lane * 4 + i]       = __float2bfloat16(sum0 * inv_l);
            o_dst[128 + lane * 4 + i] = __float2bfloat16(sum1 * inv_l);
        }
    }
}

// 3b. P0.5: Pipelined cp.async + Hardware FP8->FP16 Tensor Core Sparse MQA Prefill Kernel (T > 8)!
// Exploits MQA (16 Q heads = 1 MMA M-tile!) sharing 1 FP8 KV head:
//   - 2-stage cp.async.cg double-buffering of 32 x 528B FP8 KV rows (100% 16B aligned, 0 divisions!)
//   - Hardware cvt.rn.f16x2.e4m3x2 (exact FP8->FP16!) + mma.sync.aligned.m16n8k16.f32.f16
//   - Per-tile scale normalization (q_scale for Q*K^T; vs0_max/vs1_max for P*V) -> 100% overflow/underflow-proof!
//   - Online FP32 softmax across BK=32 keys (1 lane = 1 key, 4 heads/warp)
__global__ void sparse_mqa_fp8_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [T, 4608] -> Q at +0 [T, 16, 256]
    const uint8_t* __restrict__ kv_cache,        // [max_seq_len, 528]
    const int32_t* __restrict__ topk_indices,    // [T, topk]
    __nv_bfloat16* __restrict__ out,             // [T, 16, 256]
    int T, int start_pos, int topk,
    const uint32_t* __restrict__ page_table)
{
    constexpr int HEAD_DIM = 256;
    constexpr int BK       = 32;
    constexpr float SCALE_LOG2  = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)

    int t = blockIdx.x;
    if (t >= T) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;    // 0..3
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    __align__(16) __shared__ uint8_t s_KV[2][BK][SPARSE_MQA_FP8_ROW_BYTES]; // 33,792 B
    __align__(16) __shared__ __half  s_Q[16][264];                          //  8,448 B (stride 264 -> bank-conflict-free)
    __align__(16) __shared__ __half  s_P0[16][40];                          //  1,280 B
    __align__(16) __shared__ __half  s_P1[16][40];                          //  1,280 B
    __shared__ float   s_S[16][BK];                                         //  2,048 B
    __shared__ uint8_t s_valid[2][BK];                                      //     64 B
    __shared__ float   s_vs0_rel[BK];                                       //    128 B
    __shared__ float   s_vs1_rel[BK];                                       //    128 B
    __shared__ float   s_alpha[16];                                         //     64 B
    __shared__ float   s_l[16];                                             //     64 B
    __shared__ float   s_qmax[4];                                           //     16 B
    __shared__ float   s_vs_max[2];                                         //      8 B

    // 1. Load Q[16, 256] -> s_Q[16][264] in FP16 with overflow/underflow-proof per-token scaling!
    const __nv_bfloat16* q_base = qkv + static_cast<int64_t>(t) * 4608;
    float local_amax = 0.0f;
    for (int idx = tid; idx < 16 * HEAD_DIM; idx += 128) {
        local_amax = fmaxf(local_amax, fabsf(__bfloat162float(q_base[idx])));
    }
    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) s_qmax[warp] = local_amax;
    __syncthreads();

    float q_amax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    float inv_q_scale = 1.0f / q_scale;
    float qk_scale = q_scale * SCALE_LOG2;

    for (int idx = tid; idx < 16 * HEAD_DIM; idx += 128) {
        int h = idx >> 8;
        int d = idx & 255;
        s_Q[h][d] = __float2half(__bfloat162float(q_base[idx]) * inv_q_scale);
    }

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(t) * topk;
    int max_valid_pos = start_pos + t;
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;

    auto issue_kv = [&](int st, int kb) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int k_local = warp * 8 + ri;
            int k_abs   = kb + k_local;
            int pos     = (k_abs < eff_topk) ? ((max_valid_pos < topk) ? k_abs : idx_row[k_abs]) : -1;
            bool ok     = (pos >= 0 && pos <= max_valid_pos);
            if (lane == 0) s_valid[st][k_local] = ok ? 1 : 0;
            const uint8_t* src_row = ok
                ? kv_page_row_ptr(kv_cache, page_table, pos)
                : kv_cache;
            cp_async_cg_16_mqa_l2<256>(&s_KV[st][k_local][lane * 16], src_row + lane * 16, ok);
            if (lane == 0) {
                cp_async_cg_16_mqa(&s_KV[st][k_local][512], src_row + 512, ok);
            }
        }
    };

    // Per-warp online softmax state for its 4 assigned Q heads (h = warp*4 + 0..3)
    float m_i[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Per-warp O accumulators: 8 N-tiles x 4 floats = 32 registers (64 columns of D=256!)
    // Warps 0..1 own d=0..127 (group 0, s_P0/vs0_max); Warps 2..3 own d=128..255 (group 1, s_P1/vs1_max)!
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    // Prime stage 0 cp.async!
    if (eff_topk > 0) {
        issue_kv(0, 0);
        cp_async_commit_mqa();
    }
    __syncthreads();

    for (int k_base = 0; k_base < eff_topk; k_base += BK) {
        int cur = (k_base >> 5) & 1;
        int nxt = cur ^ 1;
        bool has_nxt = (k_base + BK) < eff_topk;

        if (has_nxt) {
            issue_kv(nxt, k_base + BK);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        // ── Phase 1: S[16, 32] = Q[16, 256] x K[32, 256]^T via FP16 Tensor Cores ──
        // Each warp computes 16 x 8 scores for keys [warp*8 .. warp*8+7]
        int k_off = warp * 8;
        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const uint8_t* k_row_ptr = s_KV[cur][k_off + g];

        // Group 0: d = 0..127 (8 steps of k=16)
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);

            uint16_t kp0 = *reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r);
            uint16_t kp1 = *reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r + 8);
            uint32_t b0  = cvt_e4m3x2_to_f16x2_u32(kp0);
            uint32_t b1  = cvt_e4m3x2_to_f16x2_u32(kp1);

            mma_m16n8k16_f16(acc_g0[0], acc_g0[1], acc_g0[2], acc_g0[3], a0, a1, a2, a3, b0, b1);
        }

        // Group 1: d = 128..255 (8 steps of k=16)
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = 128 + ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);

            uint16_t kp0 = *reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r);
            uint16_t kp1 = *reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r + 8);
            uint32_t b0  = cvt_e4m3x2_to_f16x2_u32(kp0);
            uint32_t b1  = cvt_e4m3x2_to_f16x2_u32(kp1);

            mma_m16n8k16_f16(acc_g1[0], acc_g1[1], acc_g1[2], acc_g1[3], a0, a1, a2, a3, b0, b1);
        }

        int kc0 = k_off + 2 * r;
        int kc1 = kc0 + 1;
        const float* sc_c0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512);
        const float* sc_c1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512);
        float ks0_0 = sc_c0[0] * qk_scale, ks1_0 = sc_c0[1] * qk_scale;
        float ks0_1 = sc_c1[0] * qk_scale, ks1_1 = sc_c1[1] * qk_scale;
        bool v0 = (s_valid[cur][kc0] != 0);
        bool v1 = (s_valid[cur][kc1] != 0);

        s_S[g    ][kc0] = v0 ? fmaf(acc_g0[0], ks0_0, acc_g1[0] * ks1_0) : -FLT_MAX;
        s_S[g    ][kc1] = v1 ? fmaf(acc_g0[1], ks0_1, acc_g1[1] * ks1_1) : -FLT_MAX;
        s_S[g + 8][kc0] = v0 ? fmaf(acc_g0[2], ks0_0, acc_g1[2] * ks1_0) : -FLT_MAX;
        s_S[g + 8][kc1] = v1 ? fmaf(acc_g0[3], ks0_1, acc_g1[3] * ks1_1) : -FLT_MAX;

        // Warp 0 & 1 simultaneously compute tile-normalized V scales (vs0_rel, vs1_rel in [0, 1])!
        if (warp == 0) {
            float vs0 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520) : 0.0f;
            float vmax0 = warp_reduce_max(vs0);
            float inv0 = (vmax0 > 0.0f) ? (1.0f / vmax0) : 0.0f;
            s_vs0_rel[lane] = vs0 * inv0;
            if (lane == 0) s_vs_max[0] = vmax0;
        } else if (warp == 1) {
            float vs1 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 524) : 0.0f;
            float vmax1 = warp_reduce_max(vs1);
            float inv1 = (vmax1 > 0.0f) ? (1.0f / vmax1) : 0.0f;
            s_vs1_rel[lane] = vs1 * inv1;
            if (lane == 0) s_vs_max[1] = vmax1;
        }
        __syncthreads();

        // ── Phase 2: Online FP32 Softmax (4 warps x 4 heads/warp, 32 lanes = 32 keys!) ──
        float rel0 = s_vs0_rel[lane];
        float rel1 = s_vs1_rel[lane];
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            int h = warp * 4 + hi;
            float score = s_S[h][lane];
            float tile_max = warp_reduce_max(score);
            float m_new = fmaxf(m_i[hi], tile_max);
            float alpha = (m_i[hi] == -FLT_MAX) ? 0.0f : exp2f(m_i[hi] - m_new);
            float p     = (score == -FLT_MAX) ? 0.0f : exp2f(score - m_new);
            float tile_l = warp_reduce_sum(p);
            l_i[hi] = l_i[hi] * alpha + tile_l;
            m_i[hi] = m_new;
            if (lane == 0) s_alpha[h] = alpha;
            s_P0[h][lane] = __float2half(p * rel0);
            s_P1[h][lane] = __float2half(p * rel1);
        }
        __syncthreads();

        // ── Phase 3: O[16, 256] = alpha * O + vs_max * (P_rel[16, 32] x V[32, 256]) via FP16 TC ──
        const int v_group = warp >> 1; // 0 for warps 0..1 (d=0..127), 1 for warps 2..3 (d=128..255)
        const __half (*s_P)[40] = (v_group == 0) ? s_P0 : s_P1;
        const float vs_max = s_vs_max[v_group];
        const float alpha0 = s_alpha[g];
        const float alpha1 = s_alpha[g + 8];

        // Load P[16, 32] fragments ONCE into registers (reused across all 8 N-tiles!)
        uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][2 * r     ]);
        uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][2 * r     ]);
        uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][2 * r +  8]);
        uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][2 * r +  8]);

        uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][16 + 2 * r    ]);
        uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][16 + 2 * r    ]);
        uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][16 + 2 * r + 8]);
        uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][16 + 2 * r + 8]);

        const int v_col_base = 256 + warp * 64 + g;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int vc = v_col_base + nt * 8;
            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;

            // k_step = 0 (keys 0..15)
            {
                uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][2 * r    ][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][2 * r + 1][vc]) << 8);
                uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][2 * r + 8][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][2 * r + 9][vc]) << 8);
                uint32_t b0  = cvt_e4m3x2_to_f16x2_u32(vp0);
                uint32_t b1  = cvt_e4m3x2_to_f16x2_u32(vp1);
                mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
            }
            // k_step = 1 (keys 16..31)
            {
                uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][16 + 2 * r    ][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 1][vc]) << 8);
                uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 8][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 9][vc]) << 8);
                uint32_t b0  = cvt_e4m3x2_to_f16x2_u32(vp0);
                uint32_t b1  = cvt_e4m3x2_to_f16x2_u32(vp1);
                mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_1, pa1_1, pa2_1, pa3_1, b0, b1);
            }

            o_acc[nt][0] = fmaf(pv0, vs_max, o_acc[nt][0] * alpha0);
            o_acc[nt][1] = fmaf(pv1, vs_max, o_acc[nt][1] * alpha0);
            o_acc[nt][2] = fmaf(pv2, vs_max, o_acc[nt][2] * alpha1);
            o_acc[nt][3] = fmaf(pv3, vs_max, o_acc[nt][3] * alpha1);
        }
        __syncthreads();
    }

    // Epilogue: normalize by final softmax denominator l_i and store vectorized BF16x2!
    if (lane == 0) {
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            s_l[warp * 4 + hi] = l_i[hi];
        }
    }
    __syncthreads();

    float inv_l0 = (s_l[g    ] > 0.0f) ? (1.0f / s_l[g    ]) : 0.0f;
    float inv_l1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;

    __nv_bfloat16* o_row0 = out + static_cast<int64_t>(t) * (16 * HEAD_DIM) + g * HEAD_DIM;
    __nv_bfloat16* o_row1 = o_row0 + 8 * HEAD_DIM;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col = warp * 64 + nt * 8 + 2 * r;
        *reinterpret_cast<__nv_bfloat162*>(o_row0 + col) =
            __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        *reinterpret_cast<__nv_bfloat162*>(o_row1 + col) =
            __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
    }
}

// ============================================================================
// Round 2: Cache-Only MTP Writers & Batched Multi-Lane Sparse MQA / DSA Kernels
// ============================================================================

__global__ void dsa_indexer_cache_k_only_kernel(
    const __nv_bfloat16* __restrict__ k_normed, // [T, 128]
    uint8_t* __restrict__ idx_k_cache,          // [max_seq_len, 132]
    int T, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x & 31;
    constexpr float AMAX_FLOOR = 1e-10f;

    const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(t) * 128;
    float v0 = __bfloat162float(k_src[lane]);
    float v1 = __bfloat162float(k_src[lane + 32]);
    float v2 = __bfloat162float(k_src[lane + 64]);
    float v3 = __bfloat162float(k_src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
    float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

    int pos = start_pos + t;
    uint8_t* row = idx_page_k_ptr(idx_k_cache, page_table, pos);
    row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) {
        *idx_page_scale_ptr(idx_k_cache, page_table, pos) = k_sc;
    }
}

__global__ void sparse_mqa_write_fp8_kv_strided_kernel(
    const __nv_bfloat16* __restrict__ kv_buf,
    int row_stride,
    int kv_col_offset,
    uint8_t* __restrict__ kv_cache,
    int T, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int part  = warp >> 1; // 0=K, 1=V
    int group = warp & 1;  // 0=[0..127], 1=[128..255]

    const __nv_bfloat16* src = kv_buf + static_cast<int64_t>(t) * row_stride + kv_col_offset + part * 256 + group * 128;
    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float sc = ue8m0_scale_f32(amax, 0.0f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

    uint8_t* row = kv_page_row_ptr(kv_cache, page_table, start_pos + t);
    uint8_t* dst = row + part * 256 + group * 128;
    dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

    if (lane == 0) {
        reinterpret_cast<float*>(row + 512)[warp] = sc;
    }
}

__global__ void dsa_indexer_cache_k_only_lanes_kernel(
    const __nv_bfloat16* __restrict__ k_normed,
    SmqaLaneBatch batch)
{
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int lane = threadIdx.x & 31;
    constexpr float AMAX_FLOOR = 1e-10f;

    const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(g_row) * 128;
    float v0 = __bfloat162float(k_src[lane]);
    float v1 = __bfloat162float(k_src[lane + 32]);
    float v2 = __bfloat162float(k_src[lane + 64]);
    float v3 = __bfloat162float(k_src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
    float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

    int pos = batch.start_pos[l] + t;
    const uint32_t* pt = batch.page_table[l];
    uint8_t* row = idx_page_k_ptr(batch.idx_cache[l], pt, pos);
    row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) {
        *idx_page_scale_ptr(batch.idx_cache[l], pt, pos) = k_sc;
    }
}

__global__ void dsa_indexer_cache_k_only_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ k_normed,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int lane = threadIdx.x & 31;
    constexpr float AMAX_FLOOR = 1e-10f;

    const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(g_row) * 128;
    float v0 = __bfloat162float(k_src[lane]);
    float v1 = __bfloat162float(k_src[lane + 32]);
    float v2 = __bfloat162float(k_src[lane + 64]);
    float v3 = __bfloat162float(k_src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
    float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

    int pos = batch.start_pos[l] + t;
    const uint32_t* pt = batch.page_table[l];
    uint8_t* idx_layer = batch.idx_cache[l] +
        static_cast<size_t>(cache_layer_idx) * idx_aligned_layer_bytes(batch.kv_layer_stride_rows);
    uint8_t* row = idx_page_k_ptr(idx_layer, pt, pos);
    row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) {
        *idx_page_scale_ptr(idx_layer, pt, pos) = k_sc;
    }
}

__global__ void sparse_mqa_write_fp8_kv_strided_lanes_kernel(
    const __nv_bfloat16* __restrict__ kv_buf,
    int row_stride,
    int kv_col_offset,
    SmqaLaneBatch batch)
{
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int part  = warp >> 1;
    int group = warp & 1;

    const __nv_bfloat16* src = kv_buf + static_cast<int64_t>(g_row) * row_stride + kv_col_offset + part * 256 + group * 128;
    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float sc = ue8m0_scale_f32(amax, 0.0f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

    uint8_t* row = kv_page_row_ptr(batch.kv_cache[l], batch.page_table[l], batch.start_pos[l] + t);
    uint8_t* dst = row + part * 256 + group * 128;
    dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

    if (lane == 0) {
        reinterpret_cast<float*>(row + 512)[warp] = sc;
    }
}

__global__ void dsa_indexer_prep_and_cache_lanes_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_normed,
    const __nv_bfloat16* __restrict__ weights_raw,
    int weights_stride,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ weights_out,
    SmqaLaneBatch batch)
{
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    constexpr float AMAX_FLOOR = 1e-10f;
    constexpr float WEIGHTS_SCALE = 0.04419417382415922f;

    if (warp < 4) {
        int h = warp;
        const __nv_bfloat16* q_src = q_raw + (static_cast<int64_t>(g_row) * 4 + h) * 128;
        float v0 = __bfloat162float(q_src[lane]);
        float v1 = __bfloat162float(q_src[lane + 32]);
        float v2 = __bfloat162float(q_src[lane + 64]);
        float v3 = __bfloat162float(q_src[lane + 96]);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_reduce_max(amax);
        float q_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);

        uint8_t* q_dst = q_fp8_out + (static_cast<int64_t>(g_row) * 4 + h) * 128;
        q_dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

        if (lane == 0) {
            float w = __bfloat162float(weights_raw[static_cast<int64_t>(g_row) * weights_stride + h]);
            weights_out[g_row * 4 + h] = w * q_sc * WEIGHTS_SCALE;
        }
    } else if (warp == 4) {
        const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(g_row) * 128;
        float v0 = __bfloat162float(k_src[lane]);
        float v1 = __bfloat162float(k_src[lane + 32]);
        float v2 = __bfloat162float(k_src[lane + 64]);
        float v3 = __bfloat162float(k_src[lane + 96]);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = warp_reduce_max(amax);
        float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

        int pos = batch.start_pos[l] + t;
        const uint32_t* pt = batch.page_table[l];
        uint8_t* row = idx_page_k_ptr(batch.idx_cache[l], pt, pos);
        row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
        if (lane == 0) {
            *idx_page_scale_ptr(batch.idx_cache[l], pt, pos) = k_sc;
        }
    }
}

__global__ void fill_causal_indices_lanes_kernel(
    int32_t* __restrict__ topk_indices,
    SmqaLaneBatch batch,
    int topk)
{
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        dst[i] = (i < valid_len) ? i : -1;
    }
}

__global__ void dsa_indexer_score_lanes_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    SmqaLaneBatch batch,
    float* __restrict__ scores,
    int topk,
    int score_stride)
{
    int t = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int valid_len = batch.start_pos[l] + t + 1;
    if (valid_len <= topk) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (blockIdx.x * (blockDim.x >> 5) >= valid_len) return;

    int g_row = batch.row0[l] + t;
    __shared__ float s_q[4][128];
    __shared__ float s_w[4];

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        int h = i >> 7;
        int d = i & 127;
        __nv_fp8_e4m3 qv;
        qv.__x = q_fp8[(static_cast<int64_t>(g_row) * 4 + h) * 128 + d];
        s_q[h][d] = static_cast<float>(qv);
    }
    if (threadIdx.x < 4) {
        s_w[threadIdx.x] = weights[g_row * 4 + threadIdx.x];
    }
    __syncthreads();
    if (j >= valid_len) return;

    const uint32_t* pt = batch.page_table[l];
    const uint8_t* k_row = idx_page_k_ptr(batch.idx_cache[l], pt, j);
    uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_pack);
    float k0 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[0]));
    float k1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[1]));
    float k2 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[2]));
    float k3 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[3]));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int d = lane * 4;
        float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1], k1, fmaf(s_q[h][d + 2], k2, s_q[h][d + 3] * k3)));
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        float k_sc = *idx_page_scale_ptr(batch.idx_cache[l], pt, j);
        scores[static_cast<int64_t>(g_row) * score_stride + j] = total * k_sc;
    }
}

__global__ void select_topk_radix_lanes_kernel(
    const float* __restrict__ scores,
    int score_stride,
    int32_t* __restrict__ topk_indices,
    SmqaLaneBatch batch,
    int topk)
{
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;

    if (valid_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<int64_t>(g_row) * score_stride;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(topk);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();

        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));

        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord & pfx_mask) == pfx) {
                uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();

    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();

    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

__global__ void sparse_mqa_fp8_attn_lanes_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    SmqaLaneBatch batch,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk)
{
    constexpr int HEAD_DIM = 256;
    constexpr int NUM_WARPS = 4;
    constexpr float SCALE = 0.0625f;

    int t = blockIdx.x;
    int h = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;

    int g_row = batch.row0[l] + t;
    int start_pos = batch.start_pos[l];
    const uint8_t* kv_cache = batch.kv_cache[l];
    const uint32_t* pt = batch.page_table[l];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* q_ptr = qkv + static_cast<int64_t>(g_row) * 4608 + h * HEAD_DIM;
    float q0[4], q1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = __bfloat162float(q_ptr[lane * 4 + i]) * SCALE;
        q1[i] = __bfloat162float(q_ptr[128 + lane * 4 + i]) * SCALE;
    }

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(g_row) * topk;
    int max_valid_pos = start_pos + t;
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;

    for (int ki = warp; ki < eff_topk; ki += NUM_WARPS) {
        int pos = (max_valid_pos < topk) ? ki : idx_row[ki];
        if (pos < 0 || pos > max_valid_pos) continue;

        const uint8_t* row = kv_page_row_ptr(kv_cache, pt, pos);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float ks0 = scales[0], ks1 = scales[1];
        float vs0 = scales[2], vs1 = scales[3];

        uint32_t k0_p = *reinterpret_cast<const uint32_t*>(row + lane * 4);
        uint32_t k1_p = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
        const uint8_t* k0b = reinterpret_cast<const uint8_t*>(&k0_p);
        const uint8_t* k1b = reinterpret_cast<const uint8_t*>(&k1_p);

        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = k0b[i];
            f1.__x = k1b[i];
            dot0 = fmaf(q0[i], static_cast<float>(f0), dot0);
            dot1 = fmaf(q1[i], static_cast<float>(f1), dot1);
        }
        float score = warp_reduce_sum(dot0 * ks0 + dot1 * ks1);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        uint32_t v0_p = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
        uint32_t v1_p = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
        const uint8_t* v0b = reinterpret_cast<const uint8_t*>(&v0_p);
        const uint8_t* v1b = reinterpret_cast<const uint8_t*>(&v1_p);

        float p_vs0 = p * vs0;
        float p_vs1 = p * vs1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = v0b[i];
            f1.__x = v1b[i];
            acc0[i] = fmaf(p_vs0, static_cast<float>(f0), acc0[i] * alpha);
            acc1[i] = fmaf(p_vs1, static_cast<float>(f1), acc1[i] * alpha);
        }
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HEAD_DIM];

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp][lane * 4 + i]       = acc0[i];
        s_o[warp][128 + lane * 4 + i] = acc1[i];
    }
    __syncthreads();

    if (warp == 0) {
        float m_global = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_global = fmaxf(m_global, s_m[w]);
        }
        float l_global = 0.0f;
        float w_scale[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_global) : 0.0f;
            l_global += s_l[w] * w_scale[w];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        __nv_bfloat16* o_dst = out + static_cast<int64_t>(g_row) * (16 * HEAD_DIM) + h * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum0 = fmaf(s_o[w][lane * 4 + i], w_scale[w], sum0);
                sum1 = fmaf(s_o[w][128 + lane * 4 + i], w_scale[w], sum1);
            }
            o_dst[lane * 4 + i]       = __float2bfloat16(sum0 * inv_l);
            o_dst[128 + lane * 4 + i] = __float2bfloat16(sum1 * inv_l);
        }
    }
}

// ============================================================================
// Round 4 Parallel Track P-B: Device-Resident SmqaLaneBatch Kernels (CUDA Graph Safe!)
// ============================================================================
__global__ void sparse_mqa_write_fp8_kv_strided_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ kv_buf,
    int row_stride, int kv_col_offset,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int part  = warp >> 1;
    int group = warp & 1;

    const __nv_bfloat16* src = kv_buf + static_cast<int64_t>(g_row) * row_stride + kv_col_offset + part * 256 + group * 128;
    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    float sc = ue8m0_scale_f32(amax, 0.0f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

    uint8_t* kv_layer = batch.kv_cache[l] +
        static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(batch.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    uint8_t* row = kv_page_row_ptr(kv_layer, batch.page_table[l], batch.start_pos[l] + t);
    uint8_t* dst = row + part * 256 + group * 128;
    dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
    dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
    if (lane == 0) reinterpret_cast<float*>(row + 512)[warp] = sc;
}

__global__ void dsa_indexer_prep_and_cache_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_normed,
    const __nv_bfloat16* __restrict__ weights_raw,
    int weights_stride,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ weights_out,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    constexpr float AMAX_FLOOR = 1e-10f;
    constexpr float WEIGHTS_SCALE = 0.04419417382415922f;

    if (warp < 4) {
        int h = warp;
        const __nv_bfloat16* q_src = q_raw + (static_cast<int64_t>(g_row) * 4 + h) * 128;
        float v0 = __bfloat162float(q_src[lane]);
        float v1 = __bfloat162float(q_src[lane + 32]);
        float v2 = __bfloat162float(q_src[lane + 64]);
        float v3 = __bfloat162float(q_src[lane + 96]);
        float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float q_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv  = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
        uint8_t* q_dst = q_fp8_out + (static_cast<int64_t>(g_row) * 4 + h) * 128;
        q_dst[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        q_dst[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
        if (lane == 0) {
            float w = __bfloat162float(weights_raw[static_cast<int64_t>(g_row) * weights_stride + h]);
            weights_out[g_row * 4 + h] = w * q_sc * WEIGHTS_SCALE;
        }
    } else if (warp == 4) {
        const __nv_bfloat16* k_src = k_normed + static_cast<int64_t>(g_row) * 128;
        float v0 = __bfloat162float(k_src[lane]);
        float v1 = __bfloat162float(k_src[lane + 32]);
        float v2 = __bfloat162float(k_src[lane + 64]);
        float v3 = __bfloat162float(k_src[lane + 96]);
        float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float k_sc = ue8m0_scale_f32(amax, AMAX_FLOOR);
        float inv  = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
        int pos = batch.start_pos[l] + t;
        const uint32_t* pt = batch.page_table[l];
        uint8_t* idx_layer = batch.idx_cache[l] +
            static_cast<size_t>(cache_layer_idx) * idx_aligned_layer_bytes(batch.kv_layer_stride_rows);
        uint8_t* row = idx_page_k_ptr(idx_layer, pt, pos);
        row[lane]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
        row[lane + 32] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
        row[lane + 64] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
        row[lane + 96] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
        if (lane == 0) *idx_page_scale_ptr(idx_layer, pt, pos) = k_sc;
    }
}

__global__ void fill_causal_indices_lanes_dev_kernel(
    int32_t* __restrict__ topk_indices,
    const SmqaLaneBatch* __restrict__ d_batch,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        dst[i] = (i < valid_len) ? i : -1;
    }
}

// Grid-stride over key positions j so launch grid NEVER changes with start_pos (100% CUDA Graph safe!)
__global__ void dsa_indexer_score_lanes_dev_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx,
    float* __restrict__ scores,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int valid_len = batch.start_pos[l] + t + 1;
    if (valid_len <= topk) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;
    int j_start = blockIdx.x * warps_per_blk + warp;
    if (blockIdx.x * warps_per_blk >= valid_len) return;

    int g_row = batch.row0[l] + t;
    int score_stride = batch.score_stride;
    const uint8_t* idx_layer = batch.idx_cache[l] +
        static_cast<size_t>(cache_layer_idx) * idx_aligned_layer_bytes(batch.kv_layer_stride_rows);

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        int h = i >> 7;
        int d = i & 127;
        __nv_fp8_e4m3 qv;
        qv.__x = q_fp8[(static_cast<int64_t>(g_row) * 4 + h) * 128 + d];
        s_q[h][d] = static_cast<float>(qv);
    }
    if (threadIdx.x < 4) s_w[threadIdx.x] = weights[g_row * 4 + threadIdx.x];
    __syncthreads();

    const uint32_t* pt = batch.page_table[l];
    int stride_j = gridDim.x * warps_per_blk;
    for (int j = j_start; j < valid_len; j += stride_j) {
        const uint8_t* k_row = idx_page_k_ptr(idx_layer, pt, j);
        uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_pack);
        float k0 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[0]));
        float k1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[1]));
        float k2 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[2]));
        float k3 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[3]));

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int d = lane * 4;
            float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1], k1, fmaf(s_q[h][d + 2], k2, s_q[h][d + 3] * k3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (lane == 0) {
            float k_sc = *idx_page_scale_ptr(idx_layer, pt, j);
            scores[static_cast<int64_t>(g_row) * score_stride + j] = total * k_sc;
        }
    }
}

__global__ void select_topk_radix_lanes_dev_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_indices,
    const SmqaLaneBatch* __restrict__ d_batch,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;

    if (valid_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<int64_t>(g_row) * batch.score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) { prefix_bits = 0u; remaining_k = static_cast<uint32_t>(topk); }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord & pfx_mask) == pfx) atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

__global__ void sparse_mqa_fp8_attn_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk)
{
    constexpr int HEAD_DIM = 256;
    constexpr int NUM_WARPS = 4;
    constexpr float SCALE = 0.0625f;

    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int h = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;

    int g_row = batch.row0[l] + t;
    int start_pos = batch.start_pos[l];
    const uint8_t* kv_cache = batch.kv_cache[l] +
        static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(batch.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    const uint32_t* pt = batch.page_table[l];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* q_ptr = qkv + static_cast<int64_t>(g_row) * 4608 + h * HEAD_DIM;
    float q0[4], q1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = __bfloat162float(q_ptr[lane * 4 + i]) * SCALE;
        q1[i] = __bfloat162float(q_ptr[128 + lane * 4 + i]) * SCALE;
    }

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(g_row) * topk;
    int max_valid_pos = start_pos + t;
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;

    for (int ki = warp; ki < eff_topk; ki += NUM_WARPS) {
        int pos = (max_valid_pos < topk) ? ki : idx_row[ki];
        if (pos < 0 || pos > max_valid_pos) continue;

        const uint8_t* row = kv_page_row_ptr(kv_cache, pt, pos);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float ks0 = scales[0], ks1 = scales[1], vs0 = scales[2], vs1 = scales[3];

        uint32_t k0_p = *reinterpret_cast<const uint32_t*>(row + lane * 4);
        uint32_t k1_p = *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4);
        const uint8_t* k0b = reinterpret_cast<const uint8_t*>(&k0_p);
        const uint8_t* k1b = reinterpret_cast<const uint8_t*>(&k1_p);

        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = k0b[i]; f1.__x = k1b[i];
            dot0 = fmaf(q0[i], static_cast<float>(f0), dot0);
            dot1 = fmaf(q1[i], static_cast<float>(f1), dot1);
        }
        float score = warp_reduce_sum(dot0 * ks0 + dot1 * ks1);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        uint32_t v0_p = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
        uint32_t v1_p = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
        const uint8_t* v0b = reinterpret_cast<const uint8_t*>(&v0_p);
        const uint8_t* v1b = reinterpret_cast<const uint8_t*>(&v1_p);

        float p_vs0 = p * vs0;
        float p_vs1 = p * vs1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_fp8_e4m3 f0, f1;
            f0.__x = v0b[i]; f1.__x = v1b[i];
            acc0[i] = fmaf(p_vs0, static_cast<float>(f0), acc0[i] * alpha);
            acc1[i] = fmaf(p_vs1, static_cast<float>(f1), acc1[i] * alpha);
        }
    }

    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_l[NUM_WARPS];
    __shared__ float s_o[NUM_WARPS][HEAD_DIM];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp][lane * 4 + i]       = acc0[i];
        s_o[warp][128 + lane * 4 + i] = acc1[i];
    }
    __syncthreads();

    if (warp == 0) {
        float m_global = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) m_global = fmaxf(m_global, s_m[w]);
        float l_global = 0.0f;
        float w_scale[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_global) : 0.0f;
            l_global += s_l[w] * w_scale[w];
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        __nv_bfloat16* o_dst = out + static_cast<int64_t>(g_row) * (16 * HEAD_DIM) + h * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum0 = fmaf(s_o[w][lane * 4 + i], w_scale[w], sum0);
                sum1 = fmaf(s_o[w][128 + lane * 4 + i], w_scale[w], sum1);
            }
            o_dst[lane * 4 + i]       = __float2bfloat16(sum0 * inv_l);
            o_dst[128 + lane * 4 + i] = __float2bfloat16(sum1 * inv_l);
        }
    }
}

// ============================================================================
// Round 6 Frontier 2A: Persistent-K Native FP8 TC DSA Scorer + Certified Top-2048
//   - Planar 128B-aligned IndexPage (33,792 B = 256 tokens, 0 extra VRAM)
//   - Dynamic SMEM = 49,664 B (s_Q[64][4][128] + s_K[2][64][128] + s_ksc[2][64]) -> 2 CTAs/SM!
//   - Stage A: Adaptive 0.625% individual-key pilot (S = round_up_64(max(256, N/160)))
//   - Stage B: Persistent-K native m16n8k32.e4m3 (or m16n8k16.f16 fallback) + 4-lane compaction
//   - Stage C: Certified compact Top-2048 + zero-host-sync exact repair fallback
// ============================================================================

struct alignas(8) DsaCand {
    float    score;
    uint32_t key;
};

constexpr int DSA_MACRO_ROWS       = 512;
constexpr int DSA_CAND_CAP         = 12288;
constexpr int DSA_TOPK_MAX         = 2048;
constexpr int DSA_REPAIR_FAST_MAX  = 8;
constexpr int DSA_PERSIST_SMEM_B   = 64 * 4 * 128 + 2 * 64 * 128 + 2 * 64 * 4; // 49,664 B

struct DsaPrefillArena {
    DsaCand*  cand_buf    = nullptr; // [DSA_MACRO_ROWS, DSA_CAND_CAP] (48 MiB)
    uint32_t* eq_keys     = nullptr; // [DSA_MACRO_ROWS, DSA_TOPK_MAX] (4 MiB)
    float*    tau         = nullptr; // [DSA_MACRO_ROWS]
    uint32_t* gt_cnt      = nullptr; // [DSA_MACRO_ROWS]
    uint32_t* eq_cnt      = nullptr; // [DSA_MACRO_ROWS]
    int32_t*  repair_ids  = nullptr; // [DSA_MACRO_ROWS]
    uint32_t* repair_cnt  = nullptr; // [1]
    int       sm_count    = 48;
    bool      ready       = false;
};

static DsaPrefillArena g_dsa_pf;

__device__ __forceinline__ int dsa_pilot_key(int si, int t_base, int n_common) {
    uint64_t h = (static_cast<uint64_t>(si) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    h ^= (static_cast<uint64_t>(t_base) + 0x517CC1B727220A95ULL);
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    h *= 0x94D049BB133111EBULL;
    h ^= (h >> 31);
    return static_cast<int>(h % static_cast<uint32_t>(n_common));
}

// Warp-aggregated histogram increment using __match_any_sync (eliminates SMEM atomic storms!)
__device__ __forceinline__ void hist_add_warp_agg(uint32_t* s_hist, uint32_t bucket, bool active) {
    uint32_t act_mask = __ballot_sync(0xffffffffu, active);
    if (!active) return;
    uint32_t same = __match_any_sync(act_mask, bucket);
    int leader = __ffs(same) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(same)));
    }
}

// Compute 16x32 (4 N-tiles of 8) dot-products + ReLU + 4-head weighted sum for one warp!
template <bool USE_NATIVE_FP8>
__device__ __forceinline__ void dsa_warp_score_16x32(
    const uint8_t* __restrict__ s_Q_base, // [64][4][128] XOR-swizzled
    const uint8_t* __restrict__ s_K_stage,// [64][128] XOR-swizzled
    int q_warp_row0, // wq * 16
    int k_warp_col0, // wk * 32
    int g, int r,
    const float w_reg[4][2],
    float tot[4][4])
{
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        tot[nt][0] = 0.0f; tot[nt][1] = 0.0f; tot[nt][2] = 0.0f; tot[nt][3] = 0.0f;
    }

    const int qr0 = q_warp_row0 + g;
    const int qr1 = q_warp_row0 + g + 8;
    const int sw_q = (g << 4); // (qr0 & 7) == (qr1 & 7) == g!
    const int sw_k = (g << 4); // ((k_warp_col0 + nt*8 + g) & 7) == g!

    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        const uint8_t* q0_ptr = s_Q_base + ((qr0 * 4 + h) << 7);
        const uint8_t* q1_ptr = s_Q_base + ((qr1 * 4 + h) << 7);
        float w0 = (h == 0) ? w_reg[0][0] : ((h == 1) ? w_reg[1][0] : ((h == 2) ? w_reg[2][0] : w_reg[3][0]));
        float w1 = (h == 0) ? w_reg[0][1] : ((h == 1) ? w_reg[1][1] : ((h == 2) ? w_reg[2][1] : w_reg[3][1]));

        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
            const int nt0 = np * 2;
            const int nt1 = nt0 + 1;
            const uint8_t* k0_ptr = s_K_stage + ((k_warp_col0 + nt0 * 8 + g) << 7);
            const uint8_t* k1_ptr = s_K_stage + ((k_warp_col0 + nt1 * 8 + g) << 7);

            if constexpr (USE_NATIVE_FP8) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int off0 = (ks * 32 + 4 * r) ^ sw_q;
                    int off1 = (ks * 32 + 16 + 4 * r) ^ sw_q;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(q0_ptr + off0);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(q1_ptr + off0);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(q0_ptr + off1);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(q1_ptr + off1);

                    uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(k0_ptr + off0);
                    uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(k0_ptr + off1);
                    uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(k1_ptr + off0);
                    uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(k1_ptr + off1);

                    mma_m16n8k32_e4m3(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k32_e4m3(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int off0 = (ks * 16 + 2 * r) ^ sw_q;
                    int off1 = (ks * 16 + 8 + 2 * r) ^ sw_q;
                    uint32_t a0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(q0_ptr + off0));
                    uint32_t a1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(q1_ptr + off0));
                    uint32_t a2 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(q0_ptr + off1));
                    uint32_t a3 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(q1_ptr + off1));

                    uint32_t b0_0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k0_ptr + off0));
                    uint32_t b1_0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k0_ptr + off1));
                    uint32_t b0_1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k1_ptr + off0));
                    uint32_t b1_1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k1_ptr + off1));

                    mma_m16n8k16_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                }
            }

            tot[nt0][0] = fmaf(w0, fmaxf(0.0f, d0_0), tot[nt0][0]);
            tot[nt0][1] = fmaf(w0, fmaxf(0.0f, d0_1), tot[nt0][1]);
            tot[nt0][2] = fmaf(w1, fmaxf(0.0f, d0_2), tot[nt0][2]);
            tot[nt0][3] = fmaf(w1, fmaxf(0.0f, d0_3), tot[nt0][3]);
            tot[nt1][0] = fmaf(w0, fmaxf(0.0f, d1_0), tot[nt1][0]);
            tot[nt1][1] = fmaf(w0, fmaxf(0.0f, d1_1), tot[nt1][1]);
            tot[nt1][2] = fmaf(w1, fmaxf(0.0f, d1_2), tot[nt1][2]);
            tot[nt1][3] = fmaf(w1, fmaxf(0.0f, d1_3), tot[nt1][3]);
        }
    }
    (void)sw_k;
}

// 4-lane subgroup compaction (all 32 lanes participate in shuffles -> 100% ITS-safe!)
__device__ __forceinline__ void compact_row_subgroup4(
    int q_row, int r,
    const float sc[8], const int key[8], const bool ok[8],
    float tau, int topk,
    DsaCand* __restrict__ cand_buf,
    uint32_t* __restrict__ eq_keys,
    uint32_t* __restrict__ gt_cnt,
    uint32_t* __restrict__ eq_cnt)
{
    uint32_t gt_mask = 0u, eq_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (ok[i]) {
            if (sc[i] > tau) gt_mask |= (1u << i);
            else if (sc[i] == tau) eq_mask |= (1u << i);
        }
    }

    int my_gt = __popc(gt_mask);
    int p_gt = my_gt;
    int t1 = __shfl_up_sync(0xffffffffu, p_gt, 1, 4);
    if (r >= 1) p_gt += t1;
    int t2 = __shfl_up_sync(0xffffffffu, p_gt, 2, 4);
    if (r >= 2) p_gt += t2;
    int sub_tot = __shfl_sync(0xffffffffu, p_gt, 3, 4);

    uint32_t base_gt = 0u;
    if (r == 0 && sub_tot > 0) {
        base_gt = atomicAdd(&gt_cnt[q_row], static_cast<uint32_t>(sub_tot));
    }
    base_gt = __shfl_sync(0xffffffffu, base_gt, 0, 4);
    if (gt_mask != 0u) {
        uint32_t pos = base_gt + static_cast<uint32_t>(p_gt - my_gt);
        DsaCand* row_cand = cand_buf + static_cast<size_t>(q_row) * DSA_CAND_CAP;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (gt_mask & (1u << i)) {
                if (pos < static_cast<uint32_t>(DSA_CAND_CAP)) {
                    row_cand[pos] = DsaCand{sc[i], static_cast<uint32_t>(key[i])};
                }
                ++pos;
            }
        }
    }

    int my_eq = __popc(eq_mask);
    int p_eq = my_eq;
    t1 = __shfl_up_sync(0xffffffffu, p_eq, 1, 4);
    if (r >= 1) p_eq += t1;
    t2 = __shfl_up_sync(0xffffffffu, p_eq, 2, 4);
    if (r >= 2) p_eq += t2;
    int sub_eq = __shfl_sync(0xffffffffu, p_eq, 3, 4);

    uint32_t base_eq = static_cast<uint32_t>(topk);
    if (r == 0 && sub_eq > 0) {
        uint32_t cur_eq = *reinterpret_cast<const volatile uint32_t*>(&eq_cnt[q_row]);
        if (cur_eq < static_cast<uint32_t>(topk)) {
            base_eq = atomicAdd(&eq_cnt[q_row], static_cast<uint32_t>(sub_eq));
        }
    }
    base_eq = __shfl_sync(0xffffffffu, base_eq, 0, 4);
    if (eq_mask != 0u && base_eq < static_cast<uint32_t>(topk)) {
        uint32_t pos = base_eq + static_cast<uint32_t>(p_eq - my_eq);
        uint32_t* row_eq = eq_keys + static_cast<size_t>(q_row) * topk;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (eq_mask & (1u << i)) {
                if (pos < static_cast<uint32_t>(topk)) {
                    row_eq[pos] = static_cast<uint32_t>(key[i]);
                }
                ++pos;
            }
        }
    }
}

// Stage A1: Adaptive uniform individual-key pilot scorer (BQ=64, BK=64, 256 threads, 49,664 B SMEM)
template <bool USE_NATIVE_FP8>
__global__ __launch_bounds__(256, 2) void dsa_prefill_pilot_score_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T_macro, 4, 128]
    const float* __restrict__ weights,       // [T_macro, 4]
    const uint8_t* __restrict__ idx_k_cache, // planar IndexPage
    float* __restrict__ pilot_scores,        // [T_macro, pilot_stride]
    int T_macro, int start_pos, int S_total, int pilot_stride, int tiles_per_part,
    const uint32_t* __restrict__ page_table)
{
    extern __shared__ uint8_t smem[];
    uint8_t* s_Q   = smem;                                       // 32,768 B
    uint8_t* s_K   = s_Q + 64 * 4 * 128;                         // 16,384 B (2 x 64 x 128)
    float*   s_ksc = reinterpret_cast<float*>(s_K + 2 * 64 * 128); // 512 B (2 x 64)

    int t_base = blockIdx.x * 64;
    if (t_base >= T_macro) return;
    int n_common = start_pos + t_base + 1;
    int tile_begin = blockIdx.y * tiles_per_part;
    int tile_end   = tile_begin + tiles_per_part;
    int total_tiles = (S_total + 63) >> 6;
    if (tile_begin >= total_tiles) return;
    if (tile_end > total_tiles) tile_end = total_tiles;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wq   = warp >> 1;
    int wk   = warp & 1;
    int g    = lane >> 2;
    int r    = lane & 3;

    // Load Q[64][4][128] XOR-swizzled (32,768 B = 2048 x 16B = 8 x 16B per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int chunk = it * 256 + tid;
        int vec_id = chunk >> 3;      // 0..255 (tq*4 + h)
        int c16    = chunk & 7;       // 0..7
        int tq     = vec_id >> 2;     // 0..63
        int t_abs  = t_base + tq;
        int sw_off = (c16 ^ (tq & 7)) << 4;
        uint8_t* dst = s_Q + (vec_id << 7) + sw_off;
        if (t_abs < T_macro) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(t_abs) * 4 + (vec_id & 3)) * 128 + (c16 << 4));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    int q0 = t_base + wq * 16 + g;
    int q1 = q0 + 8;
    float w_reg[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        w_reg[h][0] = (q0 < T_macro) ? weights[static_cast<int64_t>(q0) * 4 + h] : 0.0f;
        w_reg[h][1] = (q1 < T_macro) ? weights[static_cast<int64_t>(q1) * 4 + h] : 0.0f;
    }

    auto issue_pilot_k = [&](int stage, int tile_idx) {
        int s_base = tile_idx << 6;
        uint8_t* sk_st = s_K + (stage << 13);
        float*   sc_st = s_ksc + (stage << 6);
        int c16 = tid & 7;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int ki = pass * 32 + (tid >> 3);
            int si = s_base + ki;
            bool ok = (si < S_total);
            int j_abs = ok ? dsa_pilot_key(si, t_base, n_common) : 0;
            const uint8_t* src = ok ? (idx_page_k_ptr(idx_k_cache, page_table, j_abs) + (c16 << 4)) : idx_k_cache;
            uint8_t* dst = sk_st + (ki << 7) + ((c16 ^ (ki & 7)) << 4);
            cp_async_cg_16_mqa_l2<256>(dst, src, ok);
            if (c16 == 0) {
                sc_st[ki] = ok ? *idx_page_scale_ptr(idx_k_cache, page_table, j_abs) : 0.0f;
            }
        }
    };

    issue_pilot_k(0, tile_begin);
    cp_async_commit_mqa();
    __syncthreads();

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int cur = (tile - tile_begin) & 1;
        int nxt = cur ^ 1;
        if (tile + 1 < tile_end) {
            issue_pilot_k(nxt, tile + 1);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        float tot[4][4];
        dsa_warp_score_16x32<USE_NATIVE_FP8>(
            s_Q, s_K + (cur << 13), wq * 16, wk * 32, g, r, w_reg, tot);

        const float* sc_cur = s_ksc + (cur << 6);
        int s_base = tile << 6;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int kc0 = wk * 32 + nt * 8 + 2 * r;
            int kc1 = kc0 + 1;
            int s0 = s_base + kc0;
            int s1 = s_base + kc1;
            float ks0 = sc_cur[kc0];
            float ks1 = sc_cur[kc1];
            if (q0 < T_macro) {
                float* dst = pilot_scores + static_cast<int64_t>(q0) * pilot_stride;
                if (s0 < S_total) dst[s0] = tot[nt][0] * ks0;
                if (s1 < S_total) dst[s1] = tot[nt][1] * ks1;
            }
            if (q1 < T_macro) {
                float* dst = pilot_scores + static_cast<int64_t>(q1) * pilot_stride;
                if (s0 < S_total) dst[s0] = tot[nt][2] * ks0;
                if (s1 < S_total) dst[s1] = tot[nt][3] * ks1;
            }
        }
        __syncthreads();
    }
}

// Stage A2: Select rank-r threshold tau[q] from L2-resident pilot scores + reset counters
__global__ void dsa_prefill_pilot_thresh_kernel(
    const float* __restrict__ pilot_scores,
    int T_macro, int start_pos, int S_total, int pilot_stride,
    int topk, bool skip_pilot, int force_bad_tau_mode,
    float* __restrict__ d_tau,
    uint32_t* __restrict__ d_gt_cnt,
    uint32_t* __restrict__ d_eq_cnt,
    uint32_t* __restrict__ d_repair_cnt)
{
    int q = blockIdx.x;
    if (q >= T_macro) return;
    if (threadIdx.x == 0) {
        d_gt_cnt[q] = 0u;
        d_eq_cnt[q] = 0u;
        if (q == 0) *d_repair_cnt = 0u;
    }

    int valid_len = start_pos + q + 1;
    if (force_bad_tau_mode == 1) {
        if (threadIdx.x == 0) d_tau[q] = FLT_MAX; // Force underflow -> tests exact repair
        return;
    }
    if (force_bad_tau_mode == 2 || skip_pilot || valid_len <= DSA_CAND_CAP) {
        if (threadIdx.x == 0) d_tau[q] = __int_as_float(0xFF800000); // -INFINITY
        return;
    }

    int t_base = q & ~63;
    int n_common = start_pos + t_base + 1;
    constexpr int TARGET_SURV = 5120;
    int rank_r = static_cast<int>((static_cast<int64_t>(TARGET_SURV) * S_total) / n_common);
    if (rank_r < 1) rank_r = 1;
    if (rank_r > S_total) rank_r = S_total;

    const float* row = pilot_scores + static_cast<int64_t>(q) * pilot_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;

    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(rank_r);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        int S_round = (S_total + 31) & ~31;
        for (int j = threadIdx.x; j < S_round; j += blockDim.x) {
            bool in_b = (j < S_total);
            uint32_t ord = in_b ? float_to_ord(row[j]) : 0u;
            bool match = in_b && ((ord & pfx_mask) == pfx);
            uint32_t b = (ord >> shift) & 0xFFu;
            hist_add_warp_agg(hist, b, match);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint32_t u = prefix_bits;
        uint32_t mask = ((u >> 31) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
        d_tau[q] = __uint_as_float(u ^ mask);
    }
    (void)topk;
}

// Stage B: Persistent-K Native FP8 TC Scorer + 4-Lane Subgroup Compaction (49,664 B SMEM -> 2 CTAs/SM!)
template <bool USE_NATIVE_FP8>
__global__ __launch_bounds__(256, 2) void dsa_prefill_persist_compact_kernel(
    const uint8_t* __restrict__ q_fp8,       // [T_macro, 4, 128]
    const float* __restrict__ weights,       // [T_macro, 4]
    const uint8_t* __restrict__ idx_k_cache, // planar IndexPage
    const float* __restrict__ d_tau,         // [T_macro]
    DsaCand* __restrict__ cand_buf,          // [T_macro, DSA_CAND_CAP]
    uint32_t* __restrict__ eq_keys,          // [T_macro, topk]
    uint32_t* __restrict__ gt_cnt,           // [T_macro]
    uint32_t* __restrict__ eq_cnt,           // [T_macro]
    int T_macro, int start_pos, int topk, int k_parts,
    const uint32_t* __restrict__ page_table)
{
    extern __shared__ uint8_t smem[];
    uint8_t* s_Q   = smem;
    uint8_t* s_K   = s_Q + 64 * 4 * 128;
    float*   s_ksc = reinterpret_cast<float*>(s_K + 2 * 64 * 128);

    int t_base = blockIdx.x * 64;
    if (t_base >= T_macro) return;
    int t_last = (t_base + 63 < T_macro) ? (t_base + 63) : (T_macro - 1);
    int max_valid_tile = start_pos + t_last + 1;
    if (max_valid_tile <= topk) return;

    int total_k_tiles = (max_valid_tile + 63) >> 6;
    int tiles_per_part = (total_k_tiles + k_parts - 1) / k_parts;
    int tile_begin = blockIdx.y * tiles_per_part;
    int tile_end   = tile_begin + tiles_per_part;
    if (tile_begin >= total_k_tiles) return;
    if (tile_end > total_k_tiles) tile_end = total_k_tiles;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wq   = warp >> 1;
    int wk   = warp & 1;
    int g    = lane >> 2;
    int r    = lane & 3;

    // Load Q[64][4][128] ONCE into XOR-swizzled SMEM
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int chunk  = it * 256 + tid;
        int vec_id = chunk >> 3;
        int c16    = chunk & 7;
        int tq     = vec_id >> 2;
        int t_abs  = t_base + tq;
        int sw_off = (c16 ^ (tq & 7)) << 4;
        uint8_t* dst = s_Q + (vec_id << 7) + sw_off;
        if (t_abs < T_macro) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(t_abs) * 4 + (vec_id & 3)) * 128 + (c16 << 4));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    int q0 = t_base + wq * 16 + g;
    int q1 = q0 + 8;
    int valid_lim0 = (q0 < T_macro && (start_pos + q0 + 1 > topk)) ? (start_pos + q0) : -1;
    int valid_lim1 = (q1 < T_macro && (start_pos + q1 + 1 > topk)) ? (start_pos + q1) : -1;
    float tau0 = (q0 < T_macro) ? d_tau[q0] : FLT_MAX;
    float tau1 = (q1 < T_macro) ? d_tau[q1] : FLT_MAX;

    float w_reg[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        w_reg[h][0] = (q0 < T_macro) ? weights[static_cast<int64_t>(q0) * 4 + h] : 0.0f;
        w_reg[h][1] = (q1 < T_macro) ? weights[static_cast<int64_t>(q1) * 4 + h] : 0.0f;
    }

    // Issue 64 keys (8,192 B) + 64 scales (256 B) from the SAME aligned IndexPage via cp.async.cg.16!
    auto issue_k_tile = [&](int stage, int tile_idx) {
        int j_base = tile_idx << 6;
        uint32_t page = resolve_phys_page(page_table, j_base >> 8);
        int off    = j_base & 255;
        const uint8_t* page_ptr = idx_k_cache + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
        const uint8_t* k_tile   = page_ptr + static_cast<size_t>(off) * 128;
        uint8_t* sk_st = s_K + (stage << 13);
        int c16 = tid & 7;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int ki = pass * 32 + (tid >> 3);
            bool ok = (j_base + ki) < max_valid_tile;
            const uint8_t* src = k_tile + (ki << 7) + (c16 << 4);
            uint8_t* dst = sk_st + (ki << 7) + ((c16 ^ (ki & 7)) << 4);
            cp_async_cg_16_mqa_l2<256>(dst, src, ok);
        }
        if (tid < 16) {
            const uint8_t* sc_src = page_ptr + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4 + (tid << 4);
            uint8_t* sc_dst = reinterpret_cast<uint8_t*>(s_ksc + (stage << 6)) + (tid << 4);
            cp_async_cg_16_mqa(sc_dst, sc_src, true);
        }
    };

    issue_k_tile(0, tile_begin);
    cp_async_commit_mqa();
    __syncthreads();

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int cur = (tile - tile_begin) & 1;
        int nxt = cur ^ 1;
        if (tile + 1 < tile_end) {
            issue_k_tile(nxt, tile + 1);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        float tot[4][4];
        dsa_warp_score_16x32<USE_NATIVE_FP8>(
            s_Q, s_K + (cur << 13), wq * 16, wk * 32, g, r, w_reg, tot);

        const float* sc_cur = s_ksc + (cur << 6);
        int j_base = tile << 6;
        float sc0[8], sc1[8];
        int   keys[8];
        bool  ok0[8], ok1[8];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int kc0 = wk * 32 + nt * 8 + 2 * r;
            int kc1 = kc0 + 1;
            int j0 = j_base + kc0;
            int j1 = j_base + kc1;
            float ks0 = sc_cur[kc0];
            float ks1 = sc_cur[kc1];
            keys[nt * 2 + 0] = j0;
            keys[nt * 2 + 1] = j1;
            sc0[nt * 2 + 0]  = tot[nt][0] * ks0;
            sc0[nt * 2 + 1]  = tot[nt][1] * ks1;
            sc1[nt * 2 + 0]  = tot[nt][2] * ks0;
            sc1[nt * 2 + 1]  = tot[nt][3] * ks1;
            ok0[nt * 2 + 0]  = (j0 <= valid_lim0);
            ok0[nt * 2 + 1]  = (j1 <= valid_lim0);
            ok1[nt * 2 + 0]  = (j0 <= valid_lim1);
            ok1[nt * 2 + 1]  = (j1 <= valid_lim1);
        }

        compact_row_subgroup4(q0, r, sc0, keys, ok0, tau0, topk, cand_buf, eq_keys, gt_cnt, eq_cnt);
        compact_row_subgroup4(q1, r, sc1, keys, ok1, tau1, topk, cand_buf, eq_keys, gt_cnt, eq_cnt);
        __syncthreads();
    }
}

// Stage C1: Certified Top-2048 Consumer (100% exact proof over compact candidates; flags repair if needed)
__global__ void dsa_prefill_certify_topk_kernel(
    const DsaCand* __restrict__ cand_buf,
    const uint32_t* __restrict__ eq_keys,
    const uint32_t* __restrict__ gt_cnt,
    const uint32_t* __restrict__ eq_cnt,
    int32_t* __restrict__ topk_indices,
    int32_t* __restrict__ repair_ids,
    uint32_t* __restrict__ repair_cnt,
    int T_macro, int start_pos, int topk)
{
    int q = blockIdx.x;
    if (q >= T_macro) return;
    int valid_len = start_pos + q + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(q) * topk;

    if (valid_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    uint32_t gt = gt_cnt[q];
    uint32_t eq = eq_cnt[q];
    if (gt > static_cast<uint32_t>(DSA_CAND_CAP) || gt + eq < static_cast<uint32_t>(topk)) {
        if (threadIdx.x == 0) {
            uint32_t ridx = atomicAdd(repair_cnt, 1u);
            repair_ids[ridx] = q;
        }
        return;
    }

    const DsaCand* row_cand = cand_buf + static_cast<size_t>(q) * DSA_CAND_CAP;
    if (gt < static_cast<uint32_t>(topk)) {
        // Certified exact Case 2: ALL gt elements (> tau) + (topk - gt) elements (== tau)
        for (uint32_t i = threadIdx.x; i < gt; i += blockDim.x) {
            dst[i] = static_cast<int32_t>(row_cand[i].key);
        }
        const uint32_t* row_eq = eq_keys + static_cast<size_t>(q) * topk;
        uint32_t need_eq = static_cast<uint32_t>(topk) - gt;
        for (uint32_t i = threadIdx.x; i < need_eq; i += blockDim.x) {
            dst[gt + i] = static_cast<int32_t>(row_eq[i]);
        }
        return;
    }

    // Certified exact Case 1: topk <= gt <= DSA_CAND_CAP -> 4-pass radix over compact L1/L2 buffer!
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(topk);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        uint32_t gt_round = (gt + 31u) & ~31u;
        for (uint32_t i = threadIdx.x; i < gt_round; i += blockDim.x) {
            bool in_b = (i < gt);
            uint32_t ord = in_b ? float_to_ord(row_cand[i].score) : 0u;
            bool match = in_b && ((ord & pfx_mask) == pfx);
            hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, match);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < gt; i += blockDim.x) {
        DsaCand c = row_cand[i];
        if (float_to_ord(c.score) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = static_cast<int32_t>(c.key);
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < gt; i += blockDim.x) {
        DsaCand c = row_cand[i];
        if (float_to_ord(c.score) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = static_cast<int32_t>(c.key);
        }
    }
}

// Stage C2: Zero-host-sync exact repair scorer for <= DSA_REPAIR_FAST_MAX rows (early exits in ~2us!)
__global__ void dsa_prefill_repair_score_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ repair_ids,
    const uint32_t* __restrict__ repair_cnt,
    float* __restrict__ score_scratch,
    int repair_stride, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    uint32_t rcnt = *repair_cnt;
    uint32_t ri = blockIdx.y;
    if (ri >= rcnt) return;

    int q = repair_ids[ri];
    int valid_len = start_pos + q + 1;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        __nv_fp8_e4m3 qv;
        qv.__x = q_fp8[(static_cast<int64_t>(q) * 4 + (i >> 7)) * 128 + (i & 127)];
        s_q[i >> 7][i & 127] = static_cast<float>(qv);
    }
    if (threadIdx.x < 4) s_w[threadIdx.x] = weights[static_cast<int64_t>(q) * 4 + threadIdx.x];
    __syncthreads();

    int stride_j = gridDim.x * warps_per_blk;
    float* dst = score_scratch + static_cast<int64_t>(ri) * repair_stride;
    for (int j = blockIdx.x * warps_per_blk + warp; j < valid_len; j += stride_j) {
        const uint8_t* k_row = idx_page_k_ptr(idx_k_cache, page_table, j);
        uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_pack);
        float k0 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[0]));
        float k1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[1]));
        float k2 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[2]));
        float k3 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[3]));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int d = lane * 4;
            float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1], k1, fmaf(s_q[h][d + 2], k2, s_q[h][d + 3] * k3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (lane == 0) dst[j] = total * (*idx_page_scale_ptr(idx_k_cache, page_table, j));
    }
}

__global__ void dsa_prefill_repair_select_kernel(
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ repair_ids,
    const uint32_t* __restrict__ repair_cnt,
    int32_t* __restrict__ topk_indices,
    int repair_stride, int start_pos, int topk)
{
    uint32_t rcnt = *repair_cnt;
    uint32_t ri = blockIdx.x;
    if (ri >= rcnt) return;

    int q = repair_ids[ri];
    int valid_len = start_pos + q + 1;
    const float* row = score_scratch + static_cast<int64_t>(ri) * repair_stride;
    int32_t* dst = topk_indices + static_cast<int64_t>(q) * topk;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) { prefix_bits = 0u; remaining_k = static_cast<uint32_t>(topk); }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        int vl_round = (valid_len + 31) & ~31;
        for (int j = threadIdx.x; j < vl_round; j += blockDim.x) {
            bool in_b = (j < valid_len);
            uint32_t ord = in_b ? float_to_ord(row[j]) : 0u;
            hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, in_b && ((ord & pfx_mask) == pfx));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (float_to_ord(row[j]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

// Stage C3: Self-contained overflow repair (only if > 8 rows in 1 chunk simultaneously fail!)
__global__ void dsa_prefill_repair_overflow_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ repair_ids,
    const uint32_t* __restrict__ repair_cnt,
    int32_t* __restrict__ topk_indices,
    int start_pos, int topk, int fast_limit,
    const uint32_t* __restrict__ page_table)
{
    uint32_t rcnt = *repair_cnt;
    uint32_t ri = static_cast<uint32_t>(fast_limit) + blockIdx.x;
    if (ri >= rcnt) return;

    int q = repair_ids[ri];
    int valid_len = start_pos + q + 1;
    int32_t* dst = topk_indices + static_cast<int64_t>(q) * topk;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        __nv_fp8_e4m3 qv;
        qv.__x = q_fp8[(static_cast<int64_t>(q) * 4 + (i >> 7)) * 128 + (i & 127)];
        s_q[i >> 7][i & 127] = static_cast<float>(qv);
    }
    if (threadIdx.x < 4) s_w[threadIdx.x] = weights[static_cast<int64_t>(q) * 4 + threadIdx.x];
    if (threadIdx.x == 0) { prefix_bits = 0u; remaining_k = static_cast<uint32_t>(topk); }
    __syncthreads();

    auto score_key = [&](int j) -> float {
        const uint8_t* k_row = idx_page_k_ptr(idx_k_cache, page_table, j);
        uint32_t k_pack = *reinterpret_cast<const uint32_t*>(k_row + lane * 4);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_pack);
        float k0 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[0]));
        float k1 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[1]));
        float k2 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[2]));
        float k3 = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(kb[3]));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int d = lane * 4;
            float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1], k1, fmaf(s_q[h][d + 2], k2, s_q[h][d + 3] * k3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        return total * (*idx_page_scale_ptr(idx_k_cache, page_table, j));
    };

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int j = warp; j < valid_len; j += warps_per_blk) {
            float sc = score_key(j);
            if (lane == 0) {
                uint32_t ord = float_to_ord(sc);
                if ((ord & pfx_mask) == pfx) atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_bits;
    if (threadIdx.x == 0) write_cnt = 0u;
    __syncthreads();
    for (int j = warp; j < valid_len; j += warps_per_blk) {
        float sc = score_key(j);
        if (lane == 0 && float_to_ord(sc) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = warp; j < valid_len; j += warps_per_blk) {
        float sc = score_key(j);
        if (lane == 0 && float_to_ord(sc) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

// ============================================================================
// Round 6 Frontier 2B: Long-Context Decode Breakthrough (100% CUDA Graph Safe!)
//   1. Cooperative K-Reuse Native FP8 TC Decode Indexer (loads IndexPage K ONCE for all R=1..4 rows!)
//   2. Fixed-Grid 11-Bit Striped Parallel Radix Selector (16 stripes/row, 2 passes in L2, 0 retries!)
//   3. Split-K Tensor-Core Sparse MQA Decode (16 Q heads share 1 KV read -> 16x fewer KV reads!)
// ============================================================================

constexpr int DEC_MAX_ROWS     = 32;
constexpr int DEC_STRIPES      = 16;
constexpr int DEC_HIST_BINS    = 2048;  // top 11 bits of float_to_ord
constexpr int DEC_CAND_CAP     = 32768; // per row boundary candidates
constexpr int DEC_ATTN_MAX_SPLITS = 12;

struct DsaDecodeArena {
    uint32_t* stripe_hist   = nullptr; // [DEC_MAX_ROWS, DEC_STRIPES, DEC_HIST_BINS] (2.0 MiB)
    uint32_t* top11_thresh  = nullptr; // [DEC_MAX_ROWS]
    uint32_t* gt_total      = nullptr; // [DEC_MAX_ROWS]
    uint32_t* out_cnt       = nullptr; // [DEC_MAX_ROWS]
    uint32_t* cand_cnt      = nullptr; // [DEC_MAX_ROWS]
    DsaCand*  dec_cand      = nullptr; // [DEC_MAX_ROWS, DEC_CAND_CAP] (4.0 MiB)
    float*    attn_o_part   = nullptr; // [DEC_MAX_ROWS, DEC_ATTN_MAX_SPLITS, 16, 256] (3.0 MiB)
    float*    attn_m_part   = nullptr; // [DEC_MAX_ROWS, DEC_ATTN_MAX_SPLITS, 16]
    float*    attn_l_part   = nullptr; // [DEC_MAX_ROWS, DEC_ATTN_MAX_SPLITS, 16]
    int       sm_count      = 48;
    bool      ready         = false;
};

static DsaDecodeArena g_dsa_dec;

// 2B.1: Cooperative K-Reuse Native FP8 TC Decode Indexer
// Grid: dim3(ctas_per_lane, num_lanes), Block: 128 threads (4 warps)
// Loads ALL R=1..4 query rows of lane l ONCE into s_Q[16][128], streams BK=32 keys from IndexPage!
__global__ void dsa_indexer_score_lanes_dev_wide_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx,
    float* __restrict__ scores,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int l = blockIdx.y;
    if (l >= batch.num_lanes) return;
    int R = batch.rows[l];
    if (R <= 0) return;
    int start_pos = batch.start_pos[l];
    int lane_max_valid = start_pos + R;
    if (lane_max_valid <= topk) return;

    int total_tiles = (lane_max_valid + 31) >> 5;
    int tile_start  = blockIdx.x;
    if (tile_start >= total_tiles) return;

    int row0 = batch.row0[l];
    int score_stride = batch.score_stride;
    const uint8_t* idx_layer = batch.idx_cache[l] +
        static_cast<size_t>(cache_layer_idx) * idx_aligned_layer_bytes(batch.kv_layer_stride_rows);

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;    // 0..3
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    __align__(16) __shared__ uint8_t s_Q[16][128];     // 2,048 B (XOR-swizzled)
    __align__(16) __shared__ uint8_t s_K[2][32][128];  // 8,192 B (XOR-swizzled, double-buffered)
    __align__(16) __shared__ float   s_ksc[2][32];     //   256 B
    __shared__ float s_W[16];                          //    64 B

    // Load Q[0..R-1, 0..3, 0..127] ONCE into XOR-swizzled s_Q[16][128] (128 threads x 16B = 2048 B!)
    {
        int qm  = tid >> 3;  // 0..15 (t*4 + h)
        int c16 = tid & 7;   // 0..7
        int tq  = qm >> 2;   // 0..3
        int h   = qm & 3;    // 0..3
        int sw  = (c16 ^ (qm & 7)) << 4;
        uint8_t* dst = &s_Q[qm][sw];
        if (tq < R) {
            int g_row = row0 + tq;
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(g_row) * 4 + h) * 128 + (c16 << 4));
            if (c16 == 0) s_W[qm] = weights[static_cast<int64_t>(g_row) * 4 + h];
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            if (c16 == 0) s_W[qm] = 0.0f;
        }
    }

    const uint32_t* pt = batch.page_table[l];
    auto issue_k32 = [&](int stage, int tile_idx) {
        int j_base = tile_idx << 5; // multiple of 32 -> ALL 32 keys lie inside ONE IndexPage!
        uint32_t page = resolve_phys_page(pt, j_base >> 8);
        int off    = j_base & 255;
        const uint8_t* page_ptr = idx_layer + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
        const uint8_t* k_tile   = page_ptr + static_cast<size_t>(off) * 128;
        int c16 = tid & 7;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int ki = pass * 16 + (tid >> 3); // 0..31
            bool ok = (j_base + ki) < lane_max_valid;
            cp_async_cg_16_mqa_l2<256>(&s_K[stage][ki][(c16 ^ (ki & 7)) << 4],
                               k_tile + (ki << 7) + (c16 << 4), ok);
        }
        if (tid < 8) {
            const uint8_t* sc_src = page_ptr + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4 + (tid << 4);
            cp_async_cg_16_mqa(reinterpret_cast<uint8_t*>(&s_ksc[stage][0]) + (tid << 4), sc_src, true);
        }
    };

    issue_k32(0, tile_start);
    cp_async_commit_mqa();
    __syncthreads();

    const float w_lo = s_W[g];
    const float w_hi = s_W[g + 8];
    const int sw_g = (g << 4);
    const int k_warp = warp * 8;
    const int t_lo = g >> 2;       // 0 (g=0..3) or 1 (g=4..7)
    const int t_hi = t_lo + 2;     // 2 (g=0..3) or 3 (g=4..7)
    const bool is_head0 = ((g & 3) == 0);
    const int lim_lo = (t_lo < R && (start_pos + t_lo + 1 > topk)) ? (start_pos + t_lo) : -1;
    const int lim_hi = (t_hi < R && (start_pos + t_hi + 1 > topk)) ? (start_pos + t_hi) : -1;

    int step = 0;
    for (int tile = tile_start; tile < total_tiles; tile += gridDim.x, ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int nxt_tile = tile + gridDim.x;
        if (nxt_tile < total_tiles) {
            issue_k32(nxt, nxt_tile);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint8_t* k_ptr = &s_K[cur][k_warp + g][0];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int off0 = (ks * 32 + 4 * r) ^ sw_g;
            int off1 = (ks * 32 + 16 + 4 * r) ^ sw_g;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr + off0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_ptr + off1);
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        // Exact ReLU BEFORE 4-head weighted sum, reduced across h=0..3 via 2 warp shuffles (xor 4, xor 8)!
        float v0 = w_lo * fmaxf(0.0f, d0);
        float v1 = w_lo * fmaxf(0.0f, d1);
        float v2 = w_hi * fmaxf(0.0f, d2);
        float v3 = w_hi * fmaxf(0.0f, d3);

        v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

        if (is_head0) {
            int kc0 = k_warp + 2 * r;
            int kc1 = kc0 + 1;
            int j0  = (tile << 5) + kc0;
            int j1  = j0 + 1;
            float ks0 = s_ksc[cur][kc0];
            float ks1 = s_ksc[cur][kc1];
            if (j0 <= lim_lo) scores[static_cast<int64_t>(row0 + t_lo) * score_stride + j0] = v0 * ks0;
            if (j1 <= lim_lo) scores[static_cast<int64_t>(row0 + t_lo) * score_stride + j1] = v1 * ks1;
            if (j0 <= lim_hi) scores[static_cast<int64_t>(row0 + t_hi) * score_stride + j0] = v2 * ks0;
            if (j1 <= lim_hi) scores[static_cast<int64_t>(row0 + t_hi) * score_stride + j1] = v3 * ks1;
        }
        __syncthreads();
    }
}

// Round 10 P1-C: CUDA-Graph-Safe Flattened-Queue Shared-Prefix Native FP8 TC Decode Indexer
//   - Packs up to 4 query rows from lanes sharing immutable physical IndexPages into s_Q[16][128]
//     (0 B extra SMEM, exact 4x IndexPage DRAM cut at C=32 K=0 / 2x at C=16 K=1!)
//   - Contiguous-chunk flattened work assignment across fixed captured grid dim3(ctas_per_lane, num_lanes)
//   - 0 bit diffs vs dsa_indexer_score_lanes_dev_wide_kernel; instant zero-overhead fallback when use_shared==0!
__global__ void dsa_indexer_score_lanes_dev_shared_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const SmqaLaneBatch* __restrict__ d_batch,
    const DsaSharedPlan* __restrict__ d_plan,
    int cache_layer_idx,
    float* __restrict__ scores,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    const int score_stride = batch.score_stride;
    const size_t layer_byte_off =
        static_cast<size_t>(cache_layer_idx) * idx_aligned_layer_bytes(batch.kv_layer_stride_rows);

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;    // 0..3
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    __align__(16) __shared__ uint8_t s_Q[16][128];     // 2,048 B (XOR-swizzled)
    __align__(16) __shared__ uint8_t s_K[2][32][128];  // 8,192 B (XOR-swizzled, double-buffered)
    __align__(16) __shared__ float   s_ksc[2][32];     //   256 B
    __shared__ float s_W[16];                          //    64 B

    const int sw_g = (g << 4);
    const int k_warp = warp * 8;
    const int t_lo = g >> 2;       // 0 (g=0..3) or 1 (g=4..7)
    const int t_hi = t_lo + 2;     // 2 (g=0..3) or 3 (g=4..7)
    const bool is_head0 = ((g & 3) == 0);

    if (d_plan == nullptr || d_plan->use_shared == 0) {
        // Exact legacy per-lane wide path (0 overhead when prefixes aren't shared!)
        int l = blockIdx.y;
        if (l >= batch.num_lanes) return;
        int R = batch.rows[l];
        if (R <= 0) return;
        int start_pos = batch.start_pos[l];
        int lane_max_valid = start_pos + R;
        if (lane_max_valid <= topk) return;

        int total_tiles = (lane_max_valid + 31) >> 5;
        int tile_start  = blockIdx.x;
        if (tile_start >= total_tiles) return;

        int row0 = batch.row0[l];
        const uint8_t* idx_layer = batch.idx_cache[l] + layer_byte_off;
        {
            int qm  = tid >> 3;
            int c16 = tid & 7;
            int tq  = qm >> 2;
            int h   = qm & 3;
            int sw  = (c16 ^ (qm & 7)) << 4;
            uint8_t* dst = &s_Q[qm][sw];
            if (tq < R) {
                int g_row = row0 + tq;
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(g_row) * 4 + h) * 128 + (c16 << 4));
                if (c16 == 0) s_W[qm] = weights[static_cast<int64_t>(g_row) * 4 + h];
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (c16 == 0) s_W[qm] = 0.0f;
            }
        }

        const uint32_t* pt = batch.page_table[l];
        auto issue_k32 = [&](int stage, int tile_idx) {
            int j_base = tile_idx << 5;
            uint32_t page = resolve_phys_page(pt, j_base >> 8);
            int off    = j_base & 255;
            const uint8_t* page_ptr = idx_layer + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
            const uint8_t* k_tile   = page_ptr + static_cast<size_t>(off) * 128;
            int c16 = tid & 7;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int ki = pass * 16 + (tid >> 3);
                bool ok = (j_base + ki) < lane_max_valid;
                cp_async_cg_16_mqa_l2<256>(&s_K[stage][ki][(c16 ^ (ki & 7)) << 4],
                                   k_tile + (ki << 7) + (c16 << 4), ok);
            }
            if (tid < 8) {
                const uint8_t* sc_src = page_ptr + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4 + (tid << 4);
                cp_async_cg_16_mqa(reinterpret_cast<uint8_t*>(&s_ksc[stage][0]) + (tid << 4), sc_src, true);
            }
        };

        issue_k32(0, tile_start);
        cp_async_commit_mqa();
        __syncthreads();

        const float w_lo = s_W[g];
        const float w_hi = s_W[g + 8];
        const int lim_lo = (t_lo < R && (start_pos + t_lo + 1 > topk)) ? (start_pos + t_lo) : -1;
        const int lim_hi = (t_hi < R && (start_pos + t_hi + 1 > topk)) ? (start_pos + t_hi) : -1;

        int step = 0;
        for (int tile = tile_start; tile < total_tiles; tile += gridDim.x, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            int nxt_tile = tile + gridDim.x;
            if (nxt_tile < total_tiles) {
                issue_k32(nxt, nxt_tile);
                cp_async_commit_mqa();
                cp_async_wait_mqa<1>();
            } else {
                cp_async_wait_mqa<0>();
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint8_t* k_ptr = &s_K[cur][k_warp + g][0];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int off0 = (ks * 32 + 4 * r) ^ sw_g;
                int off1 = (ks * 32 + 16 + 4 * r) ^ sw_g;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off1]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr + off0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_ptr + off1);
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            float v0 = w_lo * fmaxf(0.0f, d0);
            float v1 = w_lo * fmaxf(0.0f, d1);
            float v2 = w_hi * fmaxf(0.0f, d2);
            float v3 = w_hi * fmaxf(0.0f, d3);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

            if (is_head0) {
                int kc0 = k_warp + 2 * r;
                int kc1 = kc0 + 1;
                int j0  = (tile << 5) + kc0;
                int j1  = j0 + 1;
                float ks0 = s_ksc[cur][kc0];
                float ks1 = s_ksc[cur][kc1];
                if (j0 <= lim_lo) scores[static_cast<int64_t>(row0 + t_lo) * score_stride + j0] = v0 * ks0;
                if (j1 <= lim_lo) scores[static_cast<int64_t>(row0 + t_lo) * score_stride + j1] = v1 * ks1;
                if (j0 <= lim_hi) scores[static_cast<int64_t>(row0 + t_hi) * score_stride + j0] = v2 * ks0;
                if (j1 <= lim_hi) scores[static_cast<int64_t>(row0 + t_hi) * score_stride + j1] = v3 * ks1;
            }
            __syncthreads();
        }
        return;
    }

    // Flattened contiguous-chunk shared-prefix execution across fixed grid dim3(ctas_per_lane, num_lanes)
    const DsaSharedPlan& plan = *d_plan;
    const int total_tiles = plan.total_tiles;
    if (total_tiles <= 0) return;
    const int num_workers = gridDim.x * gridDim.y;
    const int worker = blockIdx.y * gridDim.x + blockIdx.x;
    const int chunk  = (total_tiles + num_workers - 1) / num_workers;
    const int g_beg  = worker * chunk;
    if (g_beg >= total_tiles) return;
    const int g_end  = (g_beg + chunk < total_tiles) ? (g_beg + chunk) : total_tiles;

    int si = 0;
    while (si < plan.num_spans && plan.spans[si].tile_prefix_end <= g_beg) ++si;

    for (int g_cur = g_beg; g_cur < g_end && si < plan.num_spans; ++si) {
        const DsaSharedSpan& sp = plan.spans[si];
        const int sp_g_start = (si == 0) ? 0 : plan.spans[si - 1].tile_prefix_end;
        const int sp_g_end   = sp.tile_prefix_end;
        const int sub_end    = (g_end < sp_g_end) ? g_end : sp_g_end;
        const int t_beg      = sp.tile_begin + (g_cur - sp_g_start);
        const int t_end      = sp.tile_begin + (sub_end - sp_g_start);
        g_cur = sub_end;

        const int n_q = sp.n_q;
        if (n_q <= 0 || t_beg >= t_end) continue;

        int span_max_valid = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < n_q && (sp.q_lim[q] + 1) > span_max_valid) {
                span_max_valid = sp.q_lim[q] + 1;
            }
        }
        if (span_max_valid <= 0) continue;

        const uint8_t* idx_layer = sp.idx_cache + layer_byte_off;
        const uint32_t* pt       = sp.page_table;

        {
            int qm  = tid >> 3;
            int c16 = tid & 7;
            int tq  = qm >> 2;
            int h   = qm & 3;
            int sw  = (c16 ^ (qm & 7)) << 4;
            uint8_t* dst = &s_Q[qm][sw];
            if (tq < n_q) {
                int g_row = sp.q_row[tq];
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(g_row) * 4 + h) * 128 + (c16 << 4));
                if (c16 == 0) s_W[qm] = weights[static_cast<int64_t>(g_row) * 4 + h];
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (c16 == 0) s_W[qm] = 0.0f;
            }
        }

        auto issue_k32 = [&](int stage, int tile_idx) {
            int j_base = tile_idx << 5;
            uint32_t page = resolve_phys_page(pt, j_base >> 8);
            int off    = j_base & 255;
            const uint8_t* page_ptr = idx_layer + static_cast<size_t>(page) * INDEXER_PAGE_BYTES;
            const uint8_t* k_tile   = page_ptr + static_cast<size_t>(off) * 128;
            int c16 = tid & 7;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int ki = pass * 16 + (tid >> 3);
                bool ok = (j_base + ki) < span_max_valid;
                cp_async_cg_16_mqa_l2<256>(&s_K[stage][ki][(c16 ^ (ki & 7)) << 4],
                                   k_tile + (ki << 7) + (c16 << 4), ok);
            }
            if (tid < 8) {
                const uint8_t* sc_src = page_ptr + INDEXER_PAGE_K_BYTES + static_cast<size_t>(off) * 4 + (tid << 4);
                cp_async_cg_16_mqa(reinterpret_cast<uint8_t*>(&s_ksc[stage][0]) + (tid << 4), sc_src, true);
            }
        };

        issue_k32(0, t_beg);
        cp_async_commit_mqa();
        __syncthreads();

        const float w_lo    = s_W[g];
        const float w_hi    = s_W[g + 8];
        const int   lim_lo  = (t_lo < n_q) ? sp.q_lim[t_lo] : -1;
        const int   lim_hi  = (t_hi < n_q) ? sp.q_lim[t_hi] : -1;
        const int   qrow_lo = (t_lo < n_q) ? sp.q_row[t_lo] : 0;
        const int   qrow_hi = (t_hi < n_q) ? sp.q_row[t_hi] : 0;

        for (int tile = t_beg, step = 0; tile < t_end; ++tile, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (tile + 1 < t_end) {
                issue_k32(nxt, tile + 1);
                cp_async_commit_mqa();
                cp_async_wait_mqa<1>();
            } else {
                cp_async_wait_mqa<0>();
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint8_t* k_ptr = &s_K[cur][k_warp + g][0];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int off0 = (ks * 32 + 4 * r) ^ sw_g;
                int off1 = (ks * 32 + 16 + 4 * r) ^ sw_g;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][off1]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr + off0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_ptr + off1);
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            float v0 = w_lo * fmaxf(0.0f, d0);
            float v1 = w_lo * fmaxf(0.0f, d1);
            float v2 = w_hi * fmaxf(0.0f, d2);
            float v3 = w_hi * fmaxf(0.0f, d3);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

            if (is_head0) {
                int kc0 = k_warp + 2 * r;
                int kc1 = kc0 + 1;
                int j0  = (tile << 5) + kc0;
                int j1  = j0 + 1;
                float ks0 = s_ksc[cur][kc0];
                float ks1 = s_ksc[cur][kc1];
                if (j0 <= lim_lo) scores[static_cast<int64_t>(qrow_lo) * score_stride + j0] = v0 * ks0;
                if (j1 <= lim_lo) scores[static_cast<int64_t>(qrow_lo) * score_stride + j1] = v1 * ks1;
                if (j0 <= lim_hi) scores[static_cast<int64_t>(qrow_hi) * score_stride + j0] = v2 * ks0;
                if (j1 <= lim_hi) scores[static_cast<int64_t>(qrow_hi) * score_stride + j1] = v3 * ks1;
            }
            __syncthreads();
        }
    }
}

// 2B.2: Fixed-Grid 11-Bit Striped Parallel Radix Selector (4 tiny graph-safe kernels, 2 passes in L2!)
__global__ void dsa_decode_hist11_kernel(
    const float* __restrict__ scores,
    const SmqaLaneBatch* __restrict__ d_batch,
    uint32_t* __restrict__ stripe_hist, // [DEC_MAX_ROWS, DEC_STRIPES, DEC_HIST_BINS]
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int s = blockIdx.x;
    int t = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;
    if (valid_len <= topk) return;

    __shared__ uint32_t s_hist[DEC_HIST_BINS]; // 8,192 B
    for (int b = threadIdx.x; b < DEC_HIST_BINS; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();

    int chunk = (valid_len + DEC_STRIPES - 1) / DEC_STRIPES;
    int j_beg = s * chunk;
    int j_end = j_beg + chunk;
    if (j_end > valid_len) j_end = valid_len;
    if (j_beg < j_end) {
        const float* row = scores + static_cast<int64_t>(g_row) * batch.score_stride;
        int len = j_end - j_beg;
        int len_round = (len + 31) & ~31;
        for (int off = threadIdx.x; off < len_round; off += blockDim.x) {
            bool ok = (off < len);
            uint32_t ord = ok ? float_to_ord(row[j_beg + off]) : 0u;
            hist_add_warp_agg(s_hist, ord >> 21, ok);
        }
    }
    __syncthreads();

    uint32_t* dst = stripe_hist + (static_cast<size_t>(g_row) * DEC_STRIPES + s) * DEC_HIST_BINS;
    for (int b = threadIdx.x; b < DEC_HIST_BINS; b += blockDim.x) dst[b] = s_hist[b];
}

__global__ void dsa_decode_reduce_hist_kernel(
    const SmqaLaneBatch* __restrict__ d_batch,
    const uint32_t* __restrict__ stripe_hist,
    uint32_t* __restrict__ top11_thresh,
    uint32_t* __restrict__ gt_total,
    uint32_t* __restrict__ out_cnt,
    uint32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ topk_indices,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    int valid_len = batch.start_pos[l] + t + 1;

    if (valid_len <= topk) {
        int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;
        for (int i = threadIdx.x; i < topk; i += blockDim.x) dst[i] = (i < valid_len) ? i : -1;
        if (threadIdx.x == 0) top11_thresh[g_row] = 0xFFFFFFFFu;
        return;
    }

    __shared__ uint32_t s_hist[DEC_HIST_BINS];
    const uint32_t* row_sh = stripe_hist + static_cast<size_t>(g_row) * DEC_STRIPES * DEC_HIST_BINS;
    for (int b = threadIdx.x; b < DEC_HIST_BINS; b += blockDim.x) {
        uint32_t sum = 0u;
        #pragma unroll
        for (int s = 0; s < DEC_STRIPES; ++s) {
            sum += row_sh[s * DEC_HIST_BINS + b];
        }
        s_hist[b] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        for (int b = DEC_HIST_BINS - 1; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= static_cast<uint32_t>(topk)) {
                chosen = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        top11_thresh[g_row] = chosen;
        gt_total[g_row]     = acc;
        out_cnt[g_row]      = 0u;
        cand_cnt[g_row]     = 0u;
    }
}

__global__ void dsa_decode_collect_kernel(
    const float* __restrict__ scores,
    const SmqaLaneBatch* __restrict__ d_batch,
    const uint32_t* __restrict__ top11_thresh,
    uint32_t* __restrict__ out_cnt,
    uint32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ topk_indices,
    DsaCand* __restrict__ dec_cand,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int s = blockIdx.x;
    int t = blockIdx.y;
    int l = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    uint32_t b_thresh = top11_thresh[g_row];
    if (b_thresh == 0xFFFFFFFFu) return;

    int valid_len = batch.start_pos[l] + t + 1;
    int chunk = (valid_len + DEC_STRIPES - 1) / DEC_STRIPES;
    int j_beg = s * chunk;
    int j_end = j_beg + chunk;
    if (j_end > valid_len) j_end = valid_len;
    if (j_beg >= j_end) return;

    const float* row = scores + static_cast<int64_t>(g_row) * batch.score_stride;
    int32_t* dst = topk_indices + static_cast<int64_t>(g_row) * topk;
    DsaCand* c_dst = dec_cand + static_cast<size_t>(g_row) * DEC_CAND_CAP;

    int lane = threadIdx.x & 31;
    int len = j_end - j_beg;
    int len_round = (len + 31) & ~31;
    for (int off = threadIdx.x; off < len_round; off += blockDim.x) {
        bool ok = (off < len);
        int j = j_beg + off;
        float sc = ok ? row[j] : 0.0f;
        uint32_t b = ok ? (float_to_ord(sc) >> 21) : 0u;
        bool is_gt = ok && (b > b_thresh);
        bool is_eq = ok && (b == b_thresh);

        uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        if (gt_mask != 0u) {
            int w_cnt = __popc(gt_mask);
            int w_off = __popc(gt_mask & ((1u << lane) - 1u));
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&out_cnt[g_row], static_cast<uint32_t>(w_cnt));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_gt && base + w_off < static_cast<uint32_t>(topk)) {
                dst[base + w_off] = j;
            }
        }

        uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (eq_mask != 0u) {
            int w_cnt = __popc(eq_mask);
            int w_off = __popc(eq_mask & ((1u << lane) - 1u));
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&cand_cnt[g_row], static_cast<uint32_t>(w_cnt));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_eq && base + w_off < static_cast<uint32_t>(DEC_CAND_CAP)) {
                c_dst[base + w_off] = DsaCand{sc, static_cast<uint32_t>(j)};
            }
        }
    }
}

__global__ void dsa_decode_finish_boundary_kernel(
    const float* __restrict__ scores,
    const SmqaLaneBatch* __restrict__ d_batch,
    const uint32_t* __restrict__ top11_thresh,
    const uint32_t* __restrict__ gt_total,
    const uint32_t* __restrict__ cand_cnt,
    const DsaCand* __restrict__ dec_cand,
    int32_t* __restrict__ topk_indices,
    int topk)
{
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;
    int g_row = batch.row0[l] + t;
    uint32_t b_thresh = top11_thresh[g_row];
    if (b_thresh == 0xFFFFFFFFu) return;

    uint32_t gt = gt_total[g_row];
    if (gt >= static_cast<uint32_t>(topk)) return;
    uint32_t need = static_cast<uint32_t>(topk) - gt;
    uint32_t bnd  = cand_cnt[g_row];
    int32_t* dst  = topk_indices + static_cast<int64_t>(g_row) * topk + gt;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) {
        prefix_bits = b_thresh << 21;
        remaining_k = need;
    }
    __syncthreads();

    if (bnd <= static_cast<uint32_t>(DEC_CAND_CAP)) {
        const DsaCand* c_row = dec_cand + static_cast<size_t>(g_row) * DEC_CAND_CAP;
        // 3 remaining radix steps covering bits [20..0]: (16..20, 8..15, 0..7)
        for (int shift = 16; shift >= 0; shift -= 8) {
            if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
            __syncthreads();
            uint32_t pfx = prefix_bits;
            uint32_t pfx_mask = (shift == 16) ? 0xFFE00000u : (~((1u << (shift + 8)) - 1u));
            uint32_t b_round = (bnd + 31u) & ~31u;
            for (uint32_t i = threadIdx.x; i < b_round; i += blockDim.x) {
                bool ok = (i < bnd);
                uint32_t ord = ok ? float_to_ord(c_row[i].score) : 0u;
                hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, ok && ((ord & pfx_mask) == pfx));
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t rem = remaining_k, chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = hist[b];
                    if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                    rem -= c;
                }
                prefix_bits = (pfx & pfx_mask) | (chosen << shift);
                remaining_k = rem;
            }
            __syncthreads();
        }
        uint32_t thresh = prefix_bits;
        if (threadIdx.x == 0) write_cnt = 0u;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < bnd; i += blockDim.x) {
            DsaCand c = c_row[i];
            if (float_to_ord(c.score) > thresh) {
                uint32_t pos = atomicAdd(&write_cnt, 1u);
                if (pos < need) dst[pos] = static_cast<int32_t>(c.key);
            }
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < bnd; i += blockDim.x) {
            DsaCand c = c_row[i];
            if (float_to_ord(c.score) == thresh) {
                uint32_t pos = atomicAdd(&write_cnt, 1u);
                if (pos < need) dst[pos] = static_cast<int32_t>(c.key);
            }
        }
    } else {
        // Rare overflow path (e.g., >32,768 elements share the exact top-11-bit boundary bin, like all-0s!)
        int valid_len = batch.start_pos[l] + t + 1;
        const float* row = scores + static_cast<int64_t>(g_row) * batch.score_stride;
        for (int shift = 16; shift >= 0; shift -= 8) {
            if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
            __syncthreads();
            uint32_t pfx = prefix_bits;
            uint32_t pfx_mask = (shift == 16) ? 0xFFE00000u : (~((1u << (shift + 8)) - 1u));
            int vl_round = (valid_len + 31) & ~31;
            for (int j = threadIdx.x; j < vl_round; j += blockDim.x) {
                bool ok = (j < valid_len);
                uint32_t ord = ok ? float_to_ord(row[j]) : 0u;
                hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, ok && ((ord & pfx_mask) == pfx));
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t rem = remaining_k, chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = hist[b];
                    if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                    rem -= c;
                }
                prefix_bits = (pfx & pfx_mask) | (chosen << shift);
                remaining_k = rem;
            }
            __syncthreads();
        }
        uint32_t thresh = prefix_bits;
        if (threadIdx.x == 0) write_cnt = 0u;
        __syncthreads();
        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord >> 21) == b_thresh && ord > thresh) {
                uint32_t pos = atomicAdd(&write_cnt, 1u);
                if (pos < need) dst[pos] = j;
            }
        }
        __syncthreads();
        for (int j = threadIdx.x; j < valid_len; j += blockDim.x) {
            uint32_t ord = float_to_ord(row[j]);
            if ((ord >> 21) == b_thresh && ord == thresh) {
                uint32_t pos = atomicAdd(&write_cnt, 1u);
                if (pos < need) dst[pos] = j;
            }
        }
    }
}

// 2B.3: Split-K Tensor-Core Sparse MQA Decode (16 Q heads share 1 KV read -> 16x fewer KV reads!)
__global__ void sparse_mqa_fp8_attn_lanes_dev_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const SmqaLaneBatch* __restrict__ d_batch,
    int cache_layer_idx,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ o_part, // [DEC_MAX_ROWS, num_splits, 16, 256]
    float* __restrict__ m_part, // [DEC_MAX_ROWS, num_splits, 16]
    float* __restrict__ l_part, // [DEC_MAX_ROWS, num_splits, 16]
    int topk, int num_splits)
{
    constexpr int HEAD_DIM = 256;
    constexpr int BK       = 32;
    constexpr float SCALE_LOG2  = 0.0625f * 1.4426950408889634f;

    const SmqaLaneBatch& batch = *d_batch;
    int sp = blockIdx.x;
    int t  = blockIdx.y;
    int l  = blockIdx.z;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;

    int g_row = batch.row0[l] + t;
    int start_pos = batch.start_pos[l];
    int max_valid_pos = start_pos + t;
    int eff_topk = (max_valid_pos + 1 < topk) ? (max_valid_pos + 1) : topk;

    int total_tiles = (eff_topk + BK - 1) / BK;
    int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    int tile_beg = sp * tiles_per_split;
    int tile_end = tile_beg + tiles_per_split;
    if (tile_end > total_tiles) tile_end = total_tiles;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    if (tile_beg >= tile_end) {
        if (tid < 16) {
            size_t ml_idx = (static_cast<size_t>(g_row) * num_splits + sp) * 16 + tid;
            m_part[ml_idx] = -FLT_MAX;
            l_part[ml_idx] = 0.0f;
        }
        return;
    }

    const uint8_t* kv_cache = batch.kv_cache[l] +
        static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(batch.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    const uint32_t* pt = batch.page_table[l];

    __align__(16) __shared__ uint8_t s_KV[2][BK][SPARSE_MQA_FP8_ROW_BYTES]; // 33,792 B
    __align__(16) __shared__ __half  s_Q[16][264];                          //  8,448 B
    __align__(16) __shared__ __half  s_P0[16][40];                          //  1,280 B
    __align__(16) __shared__ __half  s_P1[16][40];                          //  1,280 B
    __shared__ float   s_S[16][BK];                                         //  2,048 B
    __shared__ uint8_t s_valid[2][BK];                                      //     64 B
    __shared__ float   s_vs0_rel[BK];                                       //    128 B
    __shared__ float   s_vs1_rel[BK];                                       //    128 B
    __shared__ float   s_alpha[16];                                         //     64 B
    __shared__ float   s_qmax[4];                                           //     16 B
    __shared__ float   s_vs_max[2];                                         //      8 B

    const __nv_bfloat16* q_base = qkv + static_cast<int64_t>(g_row) * 4608;
    float local_amax = 0.0f;
    for (int idx = tid; idx < 16 * HEAD_DIM; idx += 128) {
        local_amax = fmaxf(local_amax, fabsf(__bfloat162float(q_base[idx])));
    }
    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) s_qmax[warp] = local_amax;
    __syncthreads();

    float q_amax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    float inv_q_scale = 1.0f / q_scale;
    float qk_scale = q_scale * SCALE_LOG2;

    for (int idx = tid; idx < 16 * HEAD_DIM; idx += 128) {
        s_Q[idx >> 8][idx & 255] = __float2half(__bfloat162float(q_base[idx]) * inv_q_scale);
    }

    const int32_t* idx_row = topk_indices + static_cast<int64_t>(g_row) * topk;
    auto issue_kv = [&](int st, int kb) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int k_local = warp * 8 + ri;
            int k_abs   = kb + k_local;
            int pos     = (k_abs < eff_topk) ? ((max_valid_pos < topk) ? k_abs : idx_row[k_abs]) : -1;
            bool ok     = (pos >= 0 && pos <= max_valid_pos);
            if (lane == 0) s_valid[st][k_local] = ok ? 1 : 0;
            const uint8_t* src_row = ok
                ? kv_page_row_ptr(kv_cache, pt, pos)
                : kv_cache;
            cp_async_cg_16_mqa_l2<256>(&s_KV[st][k_local][lane * 16], src_row + lane * 16, ok);
            if (lane == 0) {
                cp_async_cg_16_mqa(&s_KV[st][k_local][512], src_row + 512, ok);
            }
        }
    };

    float m_i[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    issue_kv(0, tile_beg * BK);
    cp_async_commit_mqa();
    __syncthreads();

    for (int ti = tile_beg; ti < tile_end; ++ti) {
        int cur = (ti - tile_beg) & 1;
        int nxt = cur ^ 1;
        if (ti + 1 < tile_end) {
            issue_kv(nxt, (ti + 1) * BK);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        int k_off = warp * 8;
        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* k_row_ptr = s_KV[cur][k_off + g];

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);
            uint32_t b0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r));
            uint32_t b1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r + 8));
            mma_m16n8k16_f16(acc_g0[0], acc_g0[1], acc_g0[2], acc_g0[3], a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = 128 + ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);
            uint32_t b0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r));
            uint32_t b1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(k_row_ptr + d0 + 2 * r + 8));
            mma_m16n8k16_f16(acc_g1[0], acc_g1[1], acc_g1[2], acc_g1[3], a0, a1, a2, a3, b0, b1);
        }

        int kc0 = k_off + 2 * r;
        int kc1 = kc0 + 1;
        const float* sc_c0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512);
        const float* sc_c1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512);
        float ks0_0 = sc_c0[0] * qk_scale, ks1_0 = sc_c0[1] * qk_scale;
        float ks0_1 = sc_c1[0] * qk_scale, ks1_1 = sc_c1[1] * qk_scale;
        bool v0 = (s_valid[cur][kc0] != 0);
        bool v1 = (s_valid[cur][kc1] != 0);

        s_S[g    ][kc0] = v0 ? fmaf(acc_g0[0], ks0_0, acc_g1[0] * ks1_0) : -FLT_MAX;
        s_S[g    ][kc1] = v1 ? fmaf(acc_g0[1], ks0_1, acc_g1[1] * ks1_1) : -FLT_MAX;
        s_S[g + 8][kc0] = v0 ? fmaf(acc_g0[2], ks0_0, acc_g1[2] * ks1_0) : -FLT_MAX;
        s_S[g + 8][kc1] = v1 ? fmaf(acc_g0[3], ks0_1, acc_g1[3] * ks1_1) : -FLT_MAX;

        if (warp == 0) {
            float vs0 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520) : 0.0f;
            float vmax0 = warp_reduce_max(vs0);
            s_vs0_rel[lane] = (vmax0 > 0.0f) ? (vs0 / vmax0) : 0.0f;
            if (lane == 0) s_vs_max[0] = vmax0;
        } else if (warp == 1) {
            float vs1 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 524) : 0.0f;
            float vmax1 = warp_reduce_max(vs1);
            s_vs1_rel[lane] = (vmax1 > 0.0f) ? (vs1 / vmax1) : 0.0f;
            if (lane == 0) s_vs_max[1] = vmax1;
        }
        __syncthreads();

        float rel0 = s_vs0_rel[lane];
        float rel1 = s_vs1_rel[lane];
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            int h = warp * 4 + hi;
            float score = s_S[h][lane];
            float tile_max = warp_reduce_max(score);
            float m_new = fmaxf(m_i[hi], tile_max);
            float alpha = (m_i[hi] == -FLT_MAX) ? 0.0f : exp2f(m_i[hi] - m_new);
            float p     = (score == -FLT_MAX) ? 0.0f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + warp_reduce_sum(p);
            m_i[hi] = m_new;
            if (lane == 0) s_alpha[h] = alpha;
            s_P0[h][lane] = __float2half(p * rel0);
            s_P1[h][lane] = __float2half(p * rel1);
        }
        __syncthreads();

        const int v_group = warp >> 1;
        const __half (*s_P)[40] = (v_group == 0) ? s_P0 : s_P1;
        const float vs_max = s_vs_max[v_group];
        const float alpha0 = s_alpha[g];
        const float alpha1 = s_alpha[g + 8];

        uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][2 * r     ]);
        uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][2 * r     ]);
        uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][2 * r +  8]);
        uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][2 * r +  8]);
        uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][16 + 2 * r    ]);
        uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][16 + 2 * r    ]);
        uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&s_P[g    ][16 + 2 * r + 8]);
        uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&s_P[g + 8][16 + 2 * r + 8]);

        const int v_col_base = 256 + warp * 64 + g;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int vc = v_col_base + nt * 8;
            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
            {
                uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][2 * r    ][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][2 * r + 1][vc]) << 8);
                uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][2 * r + 8][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][2 * r + 9][vc]) << 8);
                mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_0, pa1_0, pa2_0, pa3_0,
                                 cvt_e4m3x2_to_f16x2_u32(vp0), cvt_e4m3x2_to_f16x2_u32(vp1));
            }
            {
                uint16_t vp0 = static_cast<uint16_t>(s_KV[cur][16 + 2 * r    ][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 1][vc]) << 8);
                uint16_t vp1 = static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 8][vc]) |
                              (static_cast<uint16_t>(s_KV[cur][16 + 2 * r + 9][vc]) << 8);
                mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_1, pa1_1, pa2_1, pa3_1,
                                 cvt_e4m3x2_to_f16x2_u32(vp0), cvt_e4m3x2_to_f16x2_u32(vp1));
            }
            o_acc[nt][0] = fmaf(pv0, vs_max, o_acc[nt][0] * alpha0);
            o_acc[nt][1] = fmaf(pv1, vs_max, o_acc[nt][1] * alpha0);
            o_acc[nt][2] = fmaf(pv2, vs_max, o_acc[nt][2] * alpha1);
            o_acc[nt][3] = fmaf(pv3, vs_max, o_acc[nt][3] * alpha1);
        }
        __syncthreads();
    }

    constexpr float LN2_SCALE  = 0.6931471805599453f;
    // Store partial m, l, and unnormalized FP32 O
    size_t ml_base = (static_cast<size_t>(g_row) * num_splits + sp) * 16;
    if (lane == 0) {
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            m_part[ml_base + warp * 4 + hi] = (m_i[hi] == -FLT_MAX) ? -FLT_MAX : (m_i[hi] * LN2_SCALE);
            l_part[ml_base + warp * 4 + hi] = l_i[hi];
        }
    }
    float* o_dst0 = o_part + (ml_base + g) * HEAD_DIM;
    float* o_dst1 = o_dst0 + 8 * HEAD_DIM;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int col = warp * 64 + nt * 8 + 2 * r;
        *reinterpret_cast<float2*>(o_dst0 + col) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(o_dst1 + col) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
}

// ============================================================================
// Round 11 (ported from NemoChonk-Flash Round 8/9):
//   - Zero-barrier 1-warp BK=16 FP8->FP16 TC attention core (exp2f, in-register P & vs_rel, L2::256B)
//   - Dense causal BQ=4 Flash-MQA prefill (`sparse_mqa_fp8_attn_dense_bq4_kernel`, 4x KV reuse, 1.50x faster!)
// Note: 1-warp standalone sparse prefill & split-k decode were A/B benchmarked on GB10 and removed
//       because FP8 byte-gather V decode needs 4-warp/CTA occupancy (8 warps/SM) to hide latency.
// ============================================================================
__device__ __forceinline__ uint32_t pack_f16x2_rn(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h2);
}

template <int Q_STRIDE>
__device__ __forceinline__ void mqa_w1_bk16_step(
    const __half (*s_Q)[Q_STRIDE],
    const uint8_t (*s_KV_cur)[SPARSE_MQA_FP8_ROW_BYTES],
    uint32_t valid_mask,
    float qk_scale_log2,
    int g, int r,
    float& m0, float& m1, float& l0, float& l1,
    float (&o_acc)[32][4])
{
    float acc_g0[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    float acc_g1[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};

    // Group 0: d = 0..127 (8 steps of k=16)
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int d0 = ks * 16;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint8_t* kp = s_KV_cur[nt * 8 + g] + d0 + 2 * r;
            uint32_t b0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp));
            uint32_t b1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp + 8));
            mma_m16n8k16_f16(acc_g0[nt][0], acc_g0[nt][1], acc_g0[nt][2], acc_g0[nt][3], a0, a1, a2, a3, b0, b1);
        }
    }

    // Group 1: d = 128..255 (8 steps of k=16)
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int d0 = 128 + ks * 16;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r    ]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r    ]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[g    ][d0 + 2 * r + 8]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8][d0 + 2 * r + 8]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint8_t* kp = s_KV_cur[nt * 8 + g] + d0 + 2 * r;
            uint32_t b0 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp));
            uint32_t b1 = cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp + 8));
            mma_m16n8k16_f16(acc_g1[nt][0], acc_g1[nt][1], acc_g1[nt][2], acc_g1[nt][3], a0, a1, a2, a3, b0, b1);
        }
    }

    float s[2][4];
    float vs0_k[2][2], vs1_k[2][2];
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float vm0 = 0.0f, vm1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int kc0 = nt * 8 + 2 * r;
        int kc1 = kc0 + 1;
        bool ok0 = ((valid_mask >> kc0) & 1u) != 0u;
        bool ok1 = ((valid_mask >> kc1) & 1u) != 0u;
        float4 sc0 = *reinterpret_cast<const float4*>(s_KV_cur[kc0] + 512);
        float4 sc1 = *reinterpret_cast<const float4*>(s_KV_cur[kc1] + 512);
        vs0_k[nt][0] = ok0 ? sc0.z : 0.0f;
        vs0_k[nt][1] = ok1 ? sc1.z : 0.0f;
        vs1_k[nt][0] = ok0 ? sc0.w : 0.0f;
        vs1_k[nt][1] = ok1 ? sc1.w : 0.0f;
        vm0 = fmaxf(vm0, fmaxf(vs0_k[nt][0], vs0_k[nt][1]));
        vm1 = fmaxf(vm1, fmaxf(vs1_k[nt][0], vs1_k[nt][1]));

        float k00 = sc0.x * qk_scale_log2, k01 = sc0.y * qk_scale_log2;
        float k10 = sc1.x * qk_scale_log2, k11 = sc1.y * qk_scale_log2;
        s[nt][0] = ok0 ? fmaf(acc_g0[nt][0], k00, acc_g1[nt][0] * k01) : -FLT_MAX;
        s[nt][1] = ok1 ? fmaf(acc_g0[nt][1], k10, acc_g1[nt][1] * k11) : -FLT_MAX;
        s[nt][2] = ok0 ? fmaf(acc_g0[nt][2], k00, acc_g1[nt][2] * k01) : -FLT_MAX;
        s[nt][3] = ok1 ? fmaf(acc_g0[nt][3], k10, acc_g1[nt][3] * k11) : -FLT_MAX;
        mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }

    // 2-step reduction across the 4 lanes owning the same row/key-set (r=0..3 covers all 16 keys via nt=0,1!)
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    vm0 = fmaxf(vm0, __shfl_xor_sync(0xffffffffu, vm0, 1));
    vm0 = fmaxf(vm0, __shfl_xor_sync(0xffffffffu, vm0, 2));
    vm1 = fmaxf(vm1, __shfl_xor_sync(0xffffffffu, vm1, 1));
    vm1 = fmaxf(vm1, __shfl_xor_sync(0xffffffffu, vm1, 2));

    float mn0 = fmaxf(m0, mx0);
    float mn1 = fmaxf(m1, mx1);
    float eo0 = (m0 == -FLT_MAX || mn0 == -FLT_MAX) ? 0.0f : exp2f(m0 - mn0);
    float eo1 = (m1 == -FLT_MAX || mn1 == -FLT_MAX) ? 0.0f : exp2f(m1 - mn1);
    float inv_vm0 = (vm0 > 0.0f) ? (1.0f / vm0) : 0.0f;
    float inv_vm1 = (vm1 > 0.0f) ? (1.0f / vm1) : 0.0f;

    float ls0 = 0.0f, ls1 = 0.0f;
    uint32_t pa0[4], pa1[4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : exp2f(s[nt][0] - mn0);
        float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : exp2f(s[nt][1] - mn0);
        float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : exp2f(s[nt][2] - mn1);
        float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : exp2f(s[nt][3] - mn1);
        ls0 += p0 + p1;
        ls1 += p2 + p3;
        float r00 = vs0_k[nt][0] * inv_vm0, r01 = vs0_k[nt][1] * inv_vm0;
        float r10 = vs1_k[nt][0] * inv_vm1, r11 = vs1_k[nt][1] * inv_vm1;
        pa0[nt * 2 + 0] = pack_f16x2_rn(p0 * r00, p1 * r01);
        pa0[nt * 2 + 1] = pack_f16x2_rn(p2 * r00, p3 * r01);
        pa1[nt * 2 + 0] = pack_f16x2_rn(p0 * r10, p1 * r11);
        pa1[nt * 2 + 1] = pack_f16x2_rn(p2 * r10, p3 * r11);
    }
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
    ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
    ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
    l0 = fmaf(l0, eo0, ls0);
    l1 = fmaf(l1, eo1, ls1);
    m0 = mn0;
    m1 = mn1;

    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        const bool g1 = (dt >= 16);
        const uint32_t* pa = g1 ? pa1 : pa0;
        const float vm = g1 ? vm1 : vm0;
        int vc = 256 + dt * 8 + g;
        uint16_t vp0 = static_cast<uint16_t>(s_KV_cur[2 * r    ][vc]) |
                      (static_cast<uint16_t>(s_KV_cur[2 * r + 1][vc]) << 8);
        uint16_t vp1 = static_cast<uint16_t>(s_KV_cur[8 + 2 * r    ][vc]) |
                      (static_cast<uint16_t>(s_KV_cur[8 + 2 * r + 1][vc]) << 8);
        float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
        mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa[0], pa[1], pa[2], pa[3],
                         cvt_e4m3x2_to_f16x2_u32(vp0), cvt_e4m3x2_to_f16x2_u32(vp1));
        o_acc[dt][0] = fmaf(pv0, vm, o_acc[dt][0] * eo0);
        o_acc[dt][1] = fmaf(pv1, vm, o_acc[dt][1] * eo0);
        o_acc[dt][2] = fmaf(pv2, vm, o_acc[dt][2] * eo1);
        o_acc[dt][3] = fmaf(pv3, vm, o_acc[dt][3] * eo1);
    }
}

// Dense causal BQ=4 Flash-MQA prefill (4 warps = 4 query tokens sharing 1 double-buffered KV tile!)
// Requires dynamic shared memory: 49,664 B -> 2 CTAs/SM (99,328 B <= 101,376 B on SM120/SM121).
__global__ void __launch_bounds__(128, 2) sparse_mqa_fp8_attn_dense_bq4_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ kv_cache,
    __nv_bfloat16* __restrict__ out,
    int T_dense, int start_pos,
    const uint32_t* __restrict__ page_table)
{
    constexpr int HEAD_DIM = 256;
    constexpr int BK       = 16;
    constexpr int BQ       = 4;
    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t (*s_KV)[BK][SPARSE_MQA_FP8_ROW_BYTES] =
        reinterpret_cast<uint8_t (*)[BK][SPARSE_MQA_FP8_ROW_BYTES]>(smem_raw); // 16,896 B
    __half (*s_Q)[16][256] =
        reinterpret_cast<__half (*)[16][256]>(smem_raw + 2 * BK * SPARSE_MQA_FP8_ROW_BYTES); // 32,768 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int r    = lane & 3;

    const int t0 = blockIdx.x * BQ;
    const int t_w = t0 + warp;
    const bool t_valid = (t_w < T_dense);
    const int max_valid_w = t_valid ? (start_pos + t_w) : -1;
    const int block_max_pos = start_pos + ((t0 + BQ - 1 < T_dense) ? (t0 + BQ - 1) : (T_dense - 1));
    const int n_keys_blk = block_max_pos + 1;

    // Each warp loads & scales its own Q[16, 256]
    float qk_scale_log2 = 0.0f;
    if (t_valid) {
        const __nv_bfloat16* q_base = qkv + static_cast<int64_t>(t_w) * 4608;
        float local_amax = 0.0f;
        #pragma unroll
        for (int idx = lane; idx < 16 * HEAD_DIM; idx += 32) {
            local_amax = fmaxf(local_amax, fabsf(__bfloat162float(q_base[idx])));
        }
        float q_amax = warp_reduce_max(local_amax);
        float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
        float inv_q_scale = 1.0f / q_scale;
        qk_scale_log2 = q_scale * SCALE_LOG2;
        #pragma unroll
        for (int idx = lane; idx < 16 * HEAD_DIM; idx += 32) {
            s_Q[warp][idx >> 8][idx & 255] = __float2half(__bfloat162float(q_base[idx]) * inv_q_scale);
        }
    }

    auto issue_kv_blk = [&](int st, int kb) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int ki = warp * 4 + ri;
            int pos = kb + ki;
            bool ok = (pos < n_keys_blk);
            const uint8_t* src_row = ok ? kv_page_row_ptr(kv_cache, page_table, pos) : kv_cache;
            cp_async_cg_16_mqa_l2<256>(&s_KV[st][ki][lane * 16], src_row + lane * 16, ok);
            if (lane == 0) {
                cp_async_cg_16_mqa(&s_KV[st][ki][512], src_row + 512, ok);
            }
        }
    };

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    if (n_keys_blk > 0) {
        issue_kv_blk(0, 0);
        cp_async_commit_mqa();
    }
    __syncthreads();

    for (int k_base = 0; k_base < n_keys_blk; k_base += BK) {
        int cur = (k_base >> 4) & 1;
        int nxt = cur ^ 1;
        bool has_nxt = (k_base + BK) < n_keys_blk;
        if (has_nxt) {
            issue_kv_blk(nxt, k_base + BK);
            cp_async_commit_mqa();
            cp_async_wait_mqa<1>();
        } else {
            cp_async_wait_mqa<0>();
        }
        __syncthreads();

        if (t_valid && k_base <= max_valid_w) {
            int rem = max_valid_w - k_base + 1;
            uint32_t vmask = (rem >= BK) ? 0xFFFFu : ((1u << rem) - 1u);
            mqa_w1_bk16_step<256>(s_Q[warp], s_KV[cur], vmask, qk_scale_log2, g, r, m0, m1, l0, l1, o_acc);
        }
        __syncthreads();
    }

    if (t_valid) {
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* o0 = out + (static_cast<int64_t>(t_w) * 16 + g) * HEAD_DIM;
        __nv_bfloat16* o1 = o0 + 8 * HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            int col = dt * 8 + 2 * r;
            *reinterpret_cast<__nv_bfloat162*>(o0 + col) = __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(o1 + col) = __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
}

template <int NUM_SPLITS>
__global__ void sparse_mqa_splitk_merge_kernel(
    const SmqaLaneBatch* __restrict__ d_batch,
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    __nv_bfloat16* __restrict__ out)
{
    constexpr int HEAD_DIM = 256;
    const SmqaLaneBatch& batch = *d_batch;
    int t = blockIdx.x;
    int l = blockIdx.y;
    if (l >= batch.num_lanes || t >= batch.rows[l]) return;

    int g_row = batch.row0[l] + t;
    int h = threadIdx.x >> 4;     // 0..15 (16 threads per head!)
    int c = threadIdx.x & 15;     // 0..15 (each thread handles 16 columns = 8 float2s!)

    float m_global = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float ms = m_part[(static_cast<size_t>(g_row) * NUM_SPLITS + s) * 16 + h];
        m_global = fmaxf(m_global, ms);
    }

    float l_global = 0.0f;
    float w_s[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        size_t idx = (static_cast<size_t>(g_row) * NUM_SPLITS + s) * 16 + h;
        float ls = l_part[idx];
        float ms = m_part[idx];
        float w  = (ls > 0.0f) ? expf(ms - m_global) : 0.0f;
        w_s[s]   = w;
        l_global += ls * w;
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    __nv_bfloat16* o_dst = out + (static_cast<size_t>(g_row) * 16 + h) * HEAD_DIM;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int col = c * 16 + i * 2;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < NUM_SPLITS; ++s) {
            float w = w_s[s];
            if (w > 0.0f) {
                const float* p = o_part + ((static_cast<size_t>(g_row) * NUM_SPLITS + s) * 16 + h) * HEAD_DIM + col;
                float2 v = *reinterpret_cast<const float2*>(p);
                sum0 = fmaf(v.x, w, sum0);
                sum1 = fmaf(v.y, w, sum1);
            }
        }
        *reinterpret_cast<__nv_bfloat162*>(o_dst + col) =
            __floats2bfloat162_rn(sum0 * inv_l, sum1 * inv_l);
    }
}

void ensure_dsa_decode_arena() {
    if (g_dsa_dec.ready) return;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_dsa_dec.sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (g_dsa_dec.sm_count <= 0) g_dsa_dec.sm_count = 48;

    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.stripe_hist,  static_cast<size_t>(DEC_MAX_ROWS) * DEC_STRIPES * DEC_HIST_BINS * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.top11_thresh, static_cast<size_t>(DEC_MAX_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.gt_total,     static_cast<size_t>(DEC_MAX_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.out_cnt,      static_cast<size_t>(DEC_MAX_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.cand_cnt,     static_cast<size_t>(DEC_MAX_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.dec_cand,     static_cast<size_t>(DEC_MAX_ROWS) * DEC_CAND_CAP * sizeof(DsaCand)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.attn_o_part,  static_cast<size_t>(DEC_MAX_ROWS) * DEC_ATTN_MAX_SPLITS * 16 * 256 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.attn_m_part,  static_cast<size_t>(DEC_MAX_ROWS) * DEC_ATTN_MAX_SPLITS * 16 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_dec.attn_l_part,  static_cast<size_t>(DEC_MAX_ROWS) * DEC_ATTN_MAX_SPLITS * 16 * sizeof(float)));

    cudaFuncSetAttribute(sparse_mqa_fp8_attn_lanes_dev_tc_splitk_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    g_dsa_dec.ready = true;
}

void ensure_dsa_prefill_arena() {
    if (g_dsa_pf.ready) return;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_dsa_pf.sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (g_dsa_pf.sm_count <= 0) g_dsa_pf.sm_count = 48;

    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.cand_buf,   static_cast<size_t>(DSA_MACRO_ROWS) * DSA_CAND_CAP * sizeof(DsaCand)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.eq_keys,    static_cast<size_t>(DSA_MACRO_ROWS) * DSA_TOPK_MAX * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.tau,        static_cast<size_t>(DSA_MACRO_ROWS) * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.gt_cnt,     static_cast<size_t>(DSA_MACRO_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.eq_cnt,     static_cast<size_t>(DSA_MACRO_ROWS) * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.repair_ids, static_cast<size_t>(DSA_MACRO_ROWS) * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&g_dsa_pf.repair_cnt, sizeof(uint32_t)));

    auto set_smem = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_PERSIST_SMEM_B);
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_smem(reinterpret_cast<const void*>(dsa_prefill_pilot_score_kernel<true>));
    set_smem(reinterpret_cast<const void*>(dsa_prefill_pilot_score_kernel<false>));
    set_smem(reinterpret_cast<const void*>(dsa_prefill_persist_compact_kernel<true>));
    set_smem(reinterpret_cast<const void*>(dsa_prefill_persist_compact_kernel<false>));

    g_dsa_pf.ready = true;
}

} // namespace

void launch_kv_idx_copy_page(
    uint8_t* kv_base,
    uint8_t* idx_base,
    int page_capacity,
    uint32_t src_phys,
    uint32_t dst_phys,
    cudaStream_t stream)
{
    if (!kv_base || !idx_base || page_capacity <= 0 || src_phys == dst_phys) return;
    kv_idx_copy_page_kernel<<<192, 256, 0, stream>>>(
        kv_base, idx_base, page_capacity, src_phys, dst_phys);
}

void launch_dsa_indexer_prep_and_cache(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_normed,
    const __nv_bfloat16* weights_raw,
    int weights_stride,
    uint8_t* q_fp8_out,
    float* weights_out,
    uint8_t* idx_k_cache,
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    dsa_indexer_prep_and_cache_kernel<<<T, 160, 0, stream>>>(
        q_raw, k_normed, weights_raw, weights_stride,
        q_fp8_out, weights_out, idx_k_cache, T, start_pos, page_table);
}

void launch_dsa_indexer_score_topk(
    const uint8_t* q_fp8,
    const float* weights,
    const uint8_t* idx_k_cache,
    float* score_scratch,
    int32_t* topk_indices,
    int T, int start_pos, int topk, int max_seq_len,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    int max_valid = start_pos + T;
    if (max_valid <= topk) {
        fill_causal_indices_kernel<<<T, 256, 0, stream>>>(topk_indices, T, start_pos, topk);
        return;
    }
    if (T >= 16) {
        // P1.2: Macro-tiled FP8->FP16 Tensor Core DSA Indexer scoring (BQ=16, BK=64)
        dim3 tc_grid((max_valid + 63) / 64, (T + 15) / 16);
        dsa_indexer_score_tc_kernel<<<tc_grid, 128, 0, stream>>>(
            q_fp8, weights, idx_k_cache, score_scratch, T, start_pos, topk, max_seq_len, page_table);
    } else {
        constexpr int WARPS = 8;
        dim3 score_grid((max_valid + WARPS - 1) / WARPS, T);
        dsa_indexer_score_kernel<<<score_grid, WARPS * 32, 0, stream>>>(
            q_fp8, weights, idx_k_cache, score_scratch, T, start_pos, max_seq_len, page_table);
    }

    select_topk_radix_kernel<<<T, 256, 0, stream>>>(
        score_scratch, max_seq_len, topk_indices, T, start_pos, topk);
}

void launch_dsa_indexer_score_topk_prefill(
    const uint8_t* q_fp8,
    const float* weights,
    const uint8_t* idx_k_cache,
    float* score_scratch,
    int64_t score_cap_floats,
    int32_t* topk_indices,
    int T, int start_pos, int topk,
    cudaStream_t stream,
    bool use_native_fp8,
    int force_bad_tau_mode,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    int max_valid_all = start_pos + T;
    if (max_valid_all <= topk) {
        fill_causal_indices_kernel<<<T, 256, 0, stream>>>(topk_indices, T, start_pos, topk);
        return;
    }
    ensure_dsa_prefill_arena();

    for (int t0 = 0; t0 < T; t0 += DSA_MACRO_ROWS) {
        int tb = (t0 + DSA_MACRO_ROWS <= T) ? DSA_MACRO_ROWS : (T - t0);
        int sp = start_pos + t0;
        int max_valid = sp + tb;
        int n_qtiles = (tb + 63) / 64;

        const uint8_t* q_sub = q_fp8 + static_cast<size_t>(t0) * 512;
        const float*   w_sub = weights + static_cast<size_t>(t0) * 4;
        int32_t* topk_sub    = topk_indices + static_cast<size_t>(t0) * topk;

        if (max_valid <= topk) {
            fill_causal_indices_kernel<<<tb, 256, 0, stream>>>(topk_sub, tb, sp, topk);
            continue;
        }

        // Stage A: Adaptive Uniform Pilot (skipped completely when max_valid <= DSA_CAND_CAP!)
        bool skip_pilot = (max_valid <= DSA_CAND_CAP) || (force_bad_tau_mode != 0);
        int S_total = 0;
        int pilot_stride = 0;
        if (!skip_pilot) {
            int max_pilot_per_row = static_cast<int>(score_cap_floats / tb) & ~63;
            int raw_S = (max_valid / 160);
            if (raw_S < 256) raw_S = 256;
            S_total = ((raw_S + 63) / 64) * 64;
            if (S_total > max_pilot_per_row) S_total = max_pilot_per_row;
            if (S_total > sp + 1) S_total = ((sp + 1) & ~63);
            if (S_total < 256) S_total = 256;
            pilot_stride = S_total;

            int s_tiles = (S_total + 63) / 64;
            int target_ctas = g_dsa_pf.sm_count * 2;
            int s_parts = (target_ctas + n_qtiles - 1) / n_qtiles;
            if (s_parts > s_tiles) s_parts = s_tiles;
            if (s_parts < 1) s_parts = 1;
            int tiles_per_part = (s_tiles + s_parts - 1) / s_parts;
            int actual_parts = (s_tiles + tiles_per_part - 1) / tiles_per_part;
            dim3 pgrid(n_qtiles, actual_parts);
            if (use_native_fp8) {
                dsa_prefill_pilot_score_kernel<true><<<pgrid, 256, DSA_PERSIST_SMEM_B, stream>>>(
                    q_sub, w_sub, idx_k_cache, score_scratch, tb, sp, S_total, pilot_stride, tiles_per_part, page_table);
            } else {
                dsa_prefill_pilot_score_kernel<false><<<pgrid, 256, DSA_PERSIST_SMEM_B, stream>>>(
                    q_sub, w_sub, idx_k_cache, score_scratch, tb, sp, S_total, pilot_stride, tiles_per_part, page_table);
            }
        }

        dsa_prefill_pilot_thresh_kernel<<<tb, 256, 0, stream>>>(
            score_scratch, tb, sp, S_total, pilot_stride, topk, skip_pilot, force_bad_tau_mode,
            g_dsa_pf.tau, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt, g_dsa_pf.repair_cnt);

        // Stage B: Persistent-K Native FP8 TC Scorer + 4-Lane Subgroup Compaction
        int total_k_tiles = (max_valid + 63) / 64;
        int target_ctas = g_dsa_pf.sm_count * 2; // 96 on GB10 (2 CTAs/SM), 376 on RTX PRO 6000!
        int k_parts = (target_ctas + n_qtiles - 1) / n_qtiles;
        if (k_parts > total_k_tiles) k_parts = total_k_tiles;
        if (k_parts < 1) k_parts = 1;
        dim3 bgrid(n_qtiles, k_parts);
        if (use_native_fp8) {
            dsa_prefill_persist_compact_kernel<true><<<bgrid, 256, DSA_PERSIST_SMEM_B, stream>>>(
                q_sub, w_sub, idx_k_cache, g_dsa_pf.tau,
                g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt,
                tb, sp, topk, k_parts, page_table);
        } else {
            dsa_prefill_persist_compact_kernel<false><<<bgrid, 256, DSA_PERSIST_SMEM_B, stream>>>(
                q_sub, w_sub, idx_k_cache, g_dsa_pf.tau,
                g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt,
                tb, sp, topk, k_parts, page_table);
        }

        // Stage C: Certified Compact Top-2048 + Zero-Sync Exact Repair
        dsa_prefill_certify_topk_kernel<<<tb, 256, 0, stream>>>(
            g_dsa_pf.cand_buf, g_dsa_pf.eq_keys, g_dsa_pf.gt_cnt, g_dsa_pf.eq_cnt,
            topk_sub, g_dsa_pf.repair_ids, g_dsa_pf.repair_cnt, tb, sp, topk);

        int repair_stride = ((max_valid + 15) / 16) * 16;
        int fast_limit = static_cast<int>(score_cap_floats / std::max(1, repair_stride));
        if (fast_limit > DSA_REPAIR_FAST_MAX) fast_limit = DSA_REPAIR_FAST_MAX;
        if (fast_limit > tb) fast_limit = tb;
        if (fast_limit > 0) {
            dim3 rscore_grid(g_dsa_pf.sm_count, fast_limit);
            dsa_prefill_repair_score_kernel<<<rscore_grid, 256, 0, stream>>>(
                q_sub, w_sub, idx_k_cache, g_dsa_pf.repair_ids, g_dsa_pf.repair_cnt,
                score_scratch, repair_stride, sp, page_table);
            dsa_prefill_repair_select_kernel<<<fast_limit, 256, 0, stream>>>(
                score_scratch, g_dsa_pf.repair_ids, g_dsa_pf.repair_cnt,
                topk_sub, repair_stride, sp, topk);
        }
        if (tb > fast_limit) {
            dsa_prefill_repair_overflow_kernel<<<tb - fast_limit, 256, 0, stream>>>(
                q_sub, w_sub, idx_k_cache, g_dsa_pf.repair_ids, g_dsa_pf.repair_cnt,
                topk_sub, sp, topk, fast_limit, page_table);
        }
    }
}

void launch_sparse_mqa_write_fp8_kv(
    const __nv_bfloat16* qkv,
    uint8_t* kv_cache,
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    sparse_mqa_write_fp8_kv_kernel<<<T, 128, 0, stream>>>(qkv, kv_cache, T, start_pos, page_table);
}

void launch_sparse_mqa_fp8_attn(
    const __nv_bfloat16* qkv,
    const uint8_t* kv_cache,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int T, int start_pos, int topk,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    if (T > 8) {
        static int s_dense_bq4 = -1;
        if (s_dense_bq4 < 0) {
            const char* e1 = std::getenv("NC_DSA_DENSE_BQ4");
            s_dense_bq4 = (e1 && std::atoi(e1) == 0) ? 0 : 1;
        }

        // Dense causal BQ=4 Flash-MQA fast path for rows with start_pos + t < topk!
        int t_dense = 0;
        if (s_dense_bq4 && start_pos < topk) {
            t_dense = topk - start_pos;
            if (t_dense > T) t_dense = T;
        }
        if (t_dense >= 8) {
            static bool s_bq4_attr = false;
            constexpr size_t BQ4_SMEM = 2 * 16 * SPARSE_MQA_FP8_ROW_BYTES + 4 * 16 * 256 * sizeof(__half); // 49,664 B
            if (!s_bq4_attr) {
                cudaFuncSetAttribute(sparse_mqa_fp8_attn_dense_bq4_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(BQ4_SMEM));
                cudaFuncSetAttribute(sparse_mqa_fp8_attn_dense_bq4_kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_bq4_attr = true;
            }
            int blocks = (t_dense + 3) / 4;
            sparse_mqa_fp8_attn_dense_bq4_kernel<<<blocks, 128, BQ4_SMEM, stream>>>(
                qkv, kv_cache, out, t_dense, start_pos, page_table);
            if (t_dense == T) return;
        } else {
            t_dense = 0;
        }

        int T_rem = T - t_dense;
        const __nv_bfloat16* qkv_rem = qkv + static_cast<int64_t>(t_dense) * 4608;
        const int32_t* topk_rem = topk_indices + static_cast<int64_t>(t_dense) * topk;
        __nv_bfloat16* out_rem = out + static_cast<int64_t>(t_dense) * 16 * 256;

        static bool s_mqa_tc_carveout = false;
        if (!s_mqa_tc_carveout) {
            cudaFuncSetAttribute(sparse_mqa_fp8_attn_tc_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_mqa_tc_carveout = true;
        }
        sparse_mqa_fp8_attn_tc_kernel<<<T_rem, 128, 0, stream>>>(
            qkv_rem, kv_cache, topk_rem, out_rem, T_rem, start_pos + t_dense, topk, page_table);
    } else {
        dim3 grid(T, 16);
        sparse_mqa_fp8_attn_kernel<<<grid, 128, 0, stream>>>(
            qkv, kv_cache, topk_indices, out, T, start_pos, topk, page_table);
    }
}

void launch_dsa_indexer_cache_k_only(
    const __nv_bfloat16* k_normed,
    uint8_t* idx_k_cache,
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    dsa_indexer_cache_k_only_kernel<<<T, 32, 0, stream>>>(k_normed, idx_k_cache, T, start_pos, page_table);
}

void launch_sparse_mqa_write_fp8_kv_strided(
    const __nv_bfloat16* kv_buf,
    int row_stride,
    int kv_col_offset,
    uint8_t* kv_cache,
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table)
{
    if (T <= 0) return;
    sparse_mqa_write_fp8_kv_strided_kernel<<<T, 128, 0, stream>>>(
        kv_buf, row_stride, kv_col_offset, kv_cache, T, start_pos, page_table);
}

void launch_dsa_indexer_cache_k_only_lanes(
    const __nv_bfloat16* k_normed,
    const SmqaLaneBatch& batch,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0 || batch.max_rows <= 0) return;
    dim3 g(batch.max_rows, batch.num_lanes);
    dsa_indexer_cache_k_only_lanes_kernel<<<g, 32, 0, stream>>>(k_normed, batch);
}

void launch_sparse_mqa_write_fp8_kv_strided_lanes(
    const __nv_bfloat16* kv_buf,
    int row_stride,
    int kv_col_offset,
    const SmqaLaneBatch& batch,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0 || batch.max_rows <= 0) return;
    dim3 g(batch.max_rows, batch.num_lanes);
    sparse_mqa_write_fp8_kv_strided_lanes_kernel<<<g, 128, 0, stream>>>(
        kv_buf, row_stride, kv_col_offset, batch);
}

void launch_dsa_indexer_prep_and_cache_lanes(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_normed,
    const __nv_bfloat16* weights_raw,
    int weights_stride,
    uint8_t* q_fp8_out,
    float* weights_out,
    const SmqaLaneBatch& batch,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0 || batch.max_rows <= 0) return;
    dim3 g(batch.max_rows, batch.num_lanes);
    dsa_indexer_prep_and_cache_lanes_kernel<<<g, 160, 0, stream>>>(
        q_raw, k_normed, weights_raw, weights_stride, q_fp8_out, weights_out, batch);
}

void launch_dsa_indexer_score_topk_lanes(
    const uint8_t* q_fp8,
    const float* weights,
    const SmqaLaneBatch& batch,
    float* score_scratch,
    int64_t score_cap,
    int32_t* topk_indices,
    int topk,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0 || batch.max_rows <= 0) return;
    int max_valid_all = 0;
    int total_rows = 0;
    for (int l = 0; l < batch.num_lanes; ++l) {
        int mv = batch.start_pos[l] + batch.rows[l];
        if (mv > max_valid_all) max_valid_all = mv;
        int end_row = batch.row0[l] + batch.rows[l];
        if (end_row > total_rows) total_rows = end_row;
    }
    if (max_valid_all <= topk) {
        dim3 g(batch.max_rows, batch.num_lanes);
        fill_causal_indices_lanes_kernel<<<g, 256, 0, stream>>>(topk_indices, batch, topk);
        return;
    }

    int score_stride = ((max_valid_all + 15) / 16) * 16;
    if (static_cast<int64_t>(total_rows) * score_stride <= score_cap) {
        constexpr int WARPS = 8;
        dim3 score_grid((max_valid_all + WARPS - 1) / WARPS, batch.max_rows, batch.num_lanes);
        dsa_indexer_score_lanes_kernel<<<score_grid, WARPS * 32, 0, stream>>>(
            q_fp8, weights, batch, score_scratch, topk, score_stride);
        dim3 topk_grid(batch.max_rows, batch.num_lanes);
        select_topk_radix_lanes_kernel<<<topk_grid, 256, 0, stream>>>(
            score_scratch, score_stride, topk_indices, batch, topk);
    } else {
        // Ultra-long context fallback (>512K seq len with 16 rows): process per-lane safely
        for (int l = 0; l < batch.num_lanes; ++l) {
            int mv = batch.start_pos[l] + batch.rows[l];
            int ls = ((mv + 15) / 16) * 16;
            launch_dsa_indexer_score_topk(
                q_fp8 + static_cast<size_t>(batch.row0[l]) * 512,
                weights + static_cast<size_t>(batch.row0[l]) * 4,
                batch.idx_cache[l], score_scratch,
                topk_indices + static_cast<size_t>(batch.row0[l]) * topk,
                batch.rows[l], batch.start_pos[l], topk, ls, stream, batch.page_table[l]);
        }
    }
}

void launch_sparse_mqa_fp8_attn_lanes(
    const __nv_bfloat16* qkv,
    const SmqaLaneBatch& batch,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int topk,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0 || batch.max_rows <= 0) return;
    dim3 g(batch.max_rows, 16, batch.num_lanes);
    sparse_mqa_fp8_attn_lanes_kernel<<<g, 128, 0, stream>>>(qkv, batch, topk_indices, out, topk);
}

void warmup_sparse_mqa_kernels() {
    cudaFuncSetAttribute(sparse_mqa_fp8_attn_tc_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    ensure_dsa_prefill_arena();
    ensure_dsa_decode_arena();
}

void launch_dsa_indexer_cache_k_only_lanes_dev(
    const __nv_bfloat16* k_normed,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream)
{
    if (num_lanes <= 0 || max_rows <= 0) return;
    dim3 g(max_rows, num_lanes);
    dsa_indexer_cache_k_only_lanes_dev_kernel<<<g, 32, 0, stream>>>(k_normed, d_batch, cache_layer_idx);
}

void launch_dsa_indexer_prep_and_cache_lanes_dev(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_normed,
    const __nv_bfloat16* weights_raw,
    int weights_stride,
    uint8_t* q_fp8_out,
    float* weights_out,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream)
{
    if (num_lanes <= 0 || max_rows <= 0) return;
    dim3 g(max_rows, num_lanes);
    dsa_indexer_prep_and_cache_lanes_dev_kernel<<<g, 160, 0, stream>>>(
        q_raw, k_normed, weights_raw, weights_stride, q_fp8_out, weights_out, d_batch, cache_layer_idx);
}

void launch_dsa_indexer_score_topk_lanes_dev(
    const uint8_t* q_fp8,
    const float* weights,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    bool long_ctx,
    float* score_scratch,
    int32_t* topk_indices,
    int topk,
    cudaStream_t stream,
    int total_rows,
    const DsaSharedPlan* d_shared_plan)
{
    if (num_lanes <= 0 || max_rows <= 0) return;
    if (!long_ctx) {
        dim3 g(max_rows, num_lanes);
        fill_causal_indices_lanes_dev_kernel<<<g, 256, 0, stream>>>(topk_indices, d_batch, topk);
        return;
    }

    static int s_decode_dsa_wide = -1;
    if (s_decode_dsa_wide < 0) {
        const char* e = std::getenv("NC_DECODE_DSA_WIDE");
        s_decode_dsa_wide = (e && std::atoi(e) == 0) ? 0 : 1;
    }
    static int s_dsa_shared_prefix = -1;
    if (s_dsa_shared_prefix < 0) {
        const char* e = std::getenv("NC_DSA_SHARED_PREFIX");
        s_dsa_shared_prefix = (e && std::atoi(e) == 0) ? 0 : 1;
    }

    int eff_rows = (total_rows > 0) ? total_rows : (num_lanes * max_rows);
    bool can_wide = (s_decode_dsa_wide != 0) && (eff_rows <= DEC_MAX_ROWS) && (max_rows <= 4);
    if (can_wide && !g_dsa_dec.ready) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            ensure_dsa_decode_arena();
        } else {
            can_wide = false;
        }
    }

    if (can_wide) {
        // 2B.1: Cooperative K-Reuse Native FP8 TC Decode Indexer (loads IndexPage ONCE across R=1..4 rows!)
        int ctas_per_lane = (g_dsa_dec.sm_count + num_lanes - 1) / num_lanes;
        if (ctas_per_lane < 16) ctas_per_lane = 16;
        if (ctas_per_lane > 48) ctas_per_lane = 48;
        dim3 score_grid(ctas_per_lane, num_lanes);
        if (s_dsa_shared_prefix != 0 && d_shared_plan != nullptr) {
            dsa_indexer_score_lanes_dev_shared_kernel<<<score_grid, 128, 0, stream>>>(
                q_fp8, weights, d_batch, d_shared_plan, cache_layer_idx, score_scratch, topk);
        } else {
            dsa_indexer_score_lanes_dev_wide_kernel<<<score_grid, 128, 0, stream>>>(
                q_fp8, weights, d_batch, cache_layer_idx, score_scratch, topk);
        }

        // 2B.2: Fixed-Grid 11-Bit Striped Parallel Radix Selector (16 stripes/row, 2 passes in L2!)
        dim3 sgrid(DEC_STRIPES, max_rows, num_lanes);
        dim3 rgrid(max_rows, num_lanes);
        dsa_decode_hist11_kernel<<<sgrid, 256, 0, stream>>>(
            score_scratch, d_batch, g_dsa_dec.stripe_hist, topk);
        dsa_decode_reduce_hist_kernel<<<rgrid, 256, 0, stream>>>(
            d_batch, g_dsa_dec.stripe_hist, g_dsa_dec.top11_thresh, g_dsa_dec.gt_total,
            g_dsa_dec.out_cnt, g_dsa_dec.cand_cnt, topk_indices, topk);
        dsa_decode_collect_kernel<<<sgrid, 256, 0, stream>>>(
            score_scratch, d_batch, g_dsa_dec.top11_thresh, g_dsa_dec.out_cnt,
            g_dsa_dec.cand_cnt, topk_indices, g_dsa_dec.dec_cand, topk);
        dsa_decode_finish_boundary_kernel<<<rgrid, 256, 0, stream>>>(
            score_scratch, d_batch, g_dsa_dec.top11_thresh, g_dsa_dec.gt_total,
            g_dsa_dec.cand_cnt, g_dsa_dec.dec_cand, topk_indices, topk);
        return;
    }

    constexpr int WARPS = 8;
    dim3 score_grid(64, max_rows, num_lanes); // Fixed grid-stride (512 keys/wave) -> 100% CUDA Graph safe!
    dsa_indexer_score_lanes_dev_kernel<<<score_grid, WARPS * 32, 0, stream>>>(
        q_fp8, weights, d_batch, cache_layer_idx, score_scratch, topk);
    dim3 topk_grid(max_rows, num_lanes);
    select_topk_radix_lanes_dev_kernel<<<topk_grid, 256, 0, stream>>>(
        score_scratch, topk_indices, d_batch, topk);
}

void launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
    const __nv_bfloat16* kv_buf,
    int row_stride,
    int kv_col_offset,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream)
{
    if (num_lanes <= 0 || max_rows <= 0) return;
    dim3 g(max_rows, num_lanes);
    sparse_mqa_write_fp8_kv_strided_lanes_dev_kernel<<<g, 128, 0, stream>>>(
        kv_buf, row_stride, kv_col_offset, d_batch, cache_layer_idx);
}

void launch_sparse_mqa_fp8_attn_lanes_dev(
    const __nv_bfloat16* qkv,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int topk,
    cudaStream_t stream,
    bool long_ctx,
    int total_rows)
{
    if (num_lanes <= 0 || max_rows <= 0) return;

    static int s_decode_attn_splitk = -1;
    if (s_decode_attn_splitk < 0) {
        const char* e = std::getenv("NC_DECODE_ATTN_SPLITK");
        s_decode_attn_splitk = (e && std::atoi(e) == 0) ? 0 : 1;
    }

    int eff_rows = (total_rows > 0) ? total_rows : (num_lanes * max_rows);
    bool can_splitk = long_ctx && (s_decode_attn_splitk != 0) && (eff_rows <= DEC_MAX_ROWS);
    if (can_splitk && !g_dsa_dec.ready) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            ensure_dsa_decode_arena();
        } else {
            can_splitk = false;
        }
    }

    if (can_splitk) {
        int num_splits = (num_lanes == 1) ? 12 : 8;
        dim3 g_sp(num_splits, max_rows, num_lanes);
        sparse_mqa_fp8_attn_lanes_dev_tc_splitk_kernel<<<g_sp, 128, 0, stream>>>(
            qkv, d_batch, cache_layer_idx, topk_indices,
            g_dsa_dec.attn_o_part, g_dsa_dec.attn_m_part, g_dsa_dec.attn_l_part,
            topk, num_splits);
        dim3 g_mg(max_rows, num_lanes);
        if (num_splits == 12) {
            sparse_mqa_splitk_merge_kernel<12><<<g_mg, 256, 0, stream>>>(
                d_batch, g_dsa_dec.attn_o_part, g_dsa_dec.attn_m_part, g_dsa_dec.attn_l_part, out);
        } else {
            sparse_mqa_splitk_merge_kernel<8><<<g_mg, 256, 0, stream>>>(
                d_batch, g_dsa_dec.attn_o_part, g_dsa_dec.attn_m_part, g_dsa_dec.attn_l_part, out);
        }
        return;
    }

    dim3 g(max_rows, 16, num_lanes);
    sparse_mqa_fp8_attn_lanes_dev_kernel<<<g, 128, 0, stream>>>(
        qkv, d_batch, cache_layer_idx, topk_indices, out, topk);
}


} // namespace nc
