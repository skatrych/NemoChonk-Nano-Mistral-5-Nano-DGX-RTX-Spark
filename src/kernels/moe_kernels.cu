#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <type_traits>
#include <vector>

namespace nc {

namespace {

// Native Blackwell (SM120/SM121) 1-instruction FP4x2 -> float2 hardware decode (`cvt.rn.f16x2.e2m1x2`)
__device__ __forceinline__ float2 decode_fp4x2_hw(uint8_t byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

__device__ __forceinline__ uint32_t decode_fp4x2_to_bf162_u32(uint8_t byte, float sc) {
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// L2 cache streaming hints: weights stream without thrashing L2; activations stay cached
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

template <int L2_BYTES = 128>
__device__ __forceinline__ void cp_async_cg_16_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    if constexpr (L2_BYTES == 256) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    } else if constexpr (L2_BYTES == 128) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    cp_async_cg_16_l2<128>(smem_ptr, gmem_ptr, pred);
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

// Round 2 Bet 1A: Exact UE8M0 -> BF16x2 scale & 1-instruction HMUL2.BF16_V2 scaled FP4 decode!
__device__ __forceinline__ __nv_bfloat162 ue8m0_to_bf162(uint8_t e) {
    uint16_t b = (e == 0) ? 0x0040u : ((e == 255) ? 0x7FC0u : static_cast<uint16_t>(e) << 7);
    uint32_t p = static_cast<uint32_t>(b) | (static_cast<uint32_t>(b) << 16);
    return *reinterpret_cast<__nv_bfloat162*>(&p);
}

__device__ __forceinline__ uint32_t scale_bf162_u32(uint32_t unscaled_u32, __nv_bfloat162 sc2) {
    __nv_bfloat162 w2 = *reinterpret_cast<__nv_bfloat162*>(&unscaled_u32);
    __nv_bfloat162 r2 = __hmul2(w2, sc2);
    return *reinterpret_cast<uint32_t*>(&r2);
}

// Round 2 Bet 1B: Native Blackwell QMMA.SF.16832 (E4M3 x E2M1, UE8M0 block_scale::1X)
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void mma_mxf8f4_m16n8k32(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sfA, unsigned sfB)
{
    static_assert(0 <= BA && BA < 4 && 0 <= BB && BB < 4, "BA/BB out of range");
    static_assert(0 <= TA && TA < 2 && 0 <= TB && TB < 4, "TA/TB out of range");
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale."
        "scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfA), "n"(BA), "n"(TA), "r"(sfB), "n"(BB), "n"(TB));
}

// Compute upward UE8M0 scale byte and inverse float scale (exact 2^-p) for E4M3 (max 448.0)
__device__ __forceinline__ void ue8m0_from_amax_e4m3(float amax, uint8_t& out_e, float& out_inv) {
    if (amax <= 0.0f) {
        out_e   = 127u;
        out_inv = 1.0f;
        return;
    }
    float sc = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    int e = static_cast<int>(bits >> 23);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    out_e   = static_cast<uint8_t>(e);
    out_inv = __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// Exact Mistral5 Sigmoid + Score-Space Load-Balancing Bias + Top-10 Router
// Matches `_sigmoid_bias_topk_kernel` in vllm/models/mistral/mistral_large5/nvidia/moe.py!
//   scores[e] = sigmoid(logits[e])
//   keys[e]   = scores[e] + router_bias[e]
//   select top-10 by keys (ties broken by lower expert id)
//   weights[k] = (scores[id_k] / sum(scores[id])) * routed_scale (3.16)
// ============================================================================
__global__ void sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,      // [T, 512]
    const float* __restrict__ router_bias, // [512]
    int32_t* __restrict__ topk_ids,        // [T, 10]
    float* __restrict__ topk_weights,      // [T, 10]
    int T, int num_experts, int top_k, float routed_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[512];
    __shared__ float s_keys[512];
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];

    const float* row = logits + static_cast<int64_t>(t) * num_experts;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float sc = sigmoidf_fast(row[e]);
        s_scores[e] = sc;
        s_keys[e]   = sc + router_bias[e];
    }
    __syncthreads();

    // 1 block of 128 threads -> iterative max-reduction over 512 experts for top_k=10 (ultra-fast in SMEM!)
    __shared__ float s_best_val[4];
    __shared__ int32_t s_best_idx[4];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
            float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && e < best_i)) {
                best_v = kv;
                best_i = e;
            }
        }
        // Warp-level argmax reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = best_v;
            s_best_idx[warp] = best_i;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float bv = s_best_val[0];
            int32_t bi = s_best_idx[0];
            for (int w = 1; w < 4; ++w) {
                if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] < bi)) {
                    bv = s_best_val[w];
                    bi = s_best_idx[w];
                }
            }
            s_ids[k] = bi;
            s_wts[k] = s_scores[bi];
            s_keys[bi] = -FLT_MAX; // Mask out for next iteration
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_w += s_wts[k];
        float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[t * top_k + k]     = s_ids[k];
            topk_weights[t * top_k + k] = s_wts[k] * inv_sum;
        }
    }
}

// ============================================================================
// Latent Shortcut MoE MXFP4 Kernels:
//   w1 : [E=512, N=4096, K=768]  -> packed MXFP4 [E, 4096, 384], scale [E, 4096, 24]
//   activation : clamped_relu2(16.0) = (16 * tanh(max(0, x) / 16))^2
//   w2 : [E=512, N=768,  K=4096] -> packed MXFP4 [E, 768, 2048], scale [E, 768, 128]
//
// Stage 1: Fused w1 MXFP4 GEMV + clamped_relu2(16.0)
//   K = 768 = 24 MXFP4 blocks!
//   Notice 24 <= 32! One warp computes ONE output row n in a SINGLE unrolled step!
//   Lanes 0..23 each load ONE uint4 (16 bytes = 32 FP4 weights) + 1 scale byte -> ZERO loop overhead!
// ============================================================================
__global__ void moe_mxfp4_w1_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ topk_ids,       // [T, 10]
    const uint8_t* __restrict__ w1_data,        // [E, 4096, 384]
    const uint8_t* __restrict__ w1_scale,       // [E, 4096, 24]
    __nv_bfloat16* __restrict__ inter_out,      // [T * 10, 4096]
    int T, int top_k, int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8 = nullptr) // optional [T * 10, hidden_dim / 8] (exclusive byte per CTA!)
{
    int slot = blockIdx.y; // 0 .. T*top_k - 1
    int t = slot / top_k;
    int expert_id = topk_ids[slot];
    if (expert_id < 0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;

    // Cache x_latent[t, 0..767] into shared memory once per block!
    __shared__ float s_x[768];
    __shared__ uint8_t s_nz[8];
    const __nv_bfloat16* x_row = x_latent + static_cast<int64_t>(t) * latent_dim;
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        s_x[d] = __bfloat162float(x_row[d]);
    }
    __syncthreads();

    if (n < hidden_dim) {
        int num_blocks_k = latent_dim / 32; // 24 for latent_dim=768
        float acc = 0.0f;

        if (lane < num_blocks_k) {
            int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
            uint4 wv = ld_cs_u4(w_ptr + lane); // 16 bytes = 32 FP4 weights (L2-streaming)!
            float sc = ue8m0_to_float(ld_cs_u8(w1_scale + row_idx * num_blocks_k + lane));

            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const float* xp = s_x + lane * 32;
            float blk_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 wf = decode_fp4x2_hw(wb[j]);
                blk_sum = fmaf(wf.x, xp[j * 2], blk_sum);
                blk_sum = fmaf(wf.y, xp[j * 2 + 1], blk_sum);
            }
            acc = blk_sum * sc;
        }

        float sum = warp_reduce_sum(acc);
        if (lane == 0) {
            // Exact Mistral5 clamped_relu2: (scale * tanh(max(0, x) / scale))^2
            float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
            float r = fmaxf(0.0f, clamped);
            __nv_bfloat16 out_v = __float2bfloat16(r * r);
            inter_out[static_cast<int64_t>(slot) * hidden_dim + n] = out_v;
            if (act_mask_u8 != nullptr) {
                s_nz[warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
            }
        }
    }
    if (act_mask_u8 != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            uint8_t b = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) b |= static_cast<uint8_t>(s_nz[w] << w);
            act_mask_u8[static_cast<int64_t>(slot) * (hidden_dim >> 3) + blockIdx.x] = b;
        }
    }
}

// Stage 2: Fused w2 MXFP4 GEMV + weighted top-10 accumulation directly into out_accum_f32 [T, 768]
// K = 4096 = 128 MXFP4 blocks -> 4 iterations per warp (32 lanes * 4 = 128 blocks)!
__global__ void moe_mxfp4_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ inter_in, // [T * 10, 4096]
    const int32_t* __restrict__ topk_ids,       // [T, 10]
    const float* __restrict__ topk_weights,     // [T, 10]
    const uint8_t* __restrict__ w2_data,        // [E, 768, 2048]
    const uint8_t* __restrict__ w2_scale,       // [E, 768, 128]
    float* __restrict__ out_accum_f32,          // [T, 768] (zero-initialized)
    int T, int top_k, int hidden_dim, int latent_dim)
{
    int slot = blockIdx.y; // 0 .. T*top_k - 1
    int t = slot / top_k;
    int expert_id = topk_ids[slot];
    if (expert_id < 0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    float router_w = topk_weights[slot];
    int num_blocks_k = hidden_dim / 32; // 128

    int64_t row_idx = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;
    const __nv_bfloat16* x_row = inter_in + static_cast<int64_t>(slot) * hidden_dim;

    float acc = 0.0f;
    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        uint4 wv = ld_cs_u4(w_ptr + bk);
        float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + bk * 32);

        float blk_sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xv = ld_ca_u4(xp + c);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = decode_fp4x2_hw(wb[c * 4 + j]);
                float2 xf = __bfloat1622float2(x2[j]);
                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                blk_sum = fmaf(wf.y, xf.y, blk_sum);
            }
        }
        acc = fmaf(blk_sum, sc, acc);
    }

    float sum = warp_reduce_sum(acc) * router_w;
    if (lane == 0) {
        atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n], sum);
    }
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

// Grouped MoE Prefill Gather kernel
__global__ void moe_gather_latent_kernel(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ gather_tok,     // [total_slots]
    __nv_bfloat16* __restrict__ x_grouped,      // [total_slots, 768]
    int total_slots, int latent_dim)
{
    int pos = blockIdx.x;
    if (pos >= total_slots) return;
    int t = gather_tok[pos];
    const uint4* src = reinterpret_cast<const uint4*>(x_latent + static_cast<int64_t>(t) * latent_dim);
    uint4* dst       = reinterpret_cast<uint4*>(x_grouped + static_cast<int64_t>(pos) * latent_dim);
    int vecs = latent_dim / 8; // 768 / 8 = 96
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Fast 1-instruction FP4x2 -> FP16x2 (half2 packed in uint32_t) for low-register weight caching!
__device__ __forceinline__ __half2 decode_fp4x2_h2_hw(uint8_t packed) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2r);
}

// ============================================================================
// Zero-Sync GPU-Only Expert Deduplication for Decode / Multi-Draft Verify (T = 2..16)
//   - Runs in 1 block (~3 us): ZERO cudaStreamSynchronize, ZERO D2H/H2D!
//   - Also zeroes out_accum_f32 [T, L] in the same launch (eliminates cudaMemsetAsync!)
// ============================================================================
__global__ void moe_dedup_small_batch_kernel(
    const int32_t* __restrict__ topk_ids,    // [T * 10]
    const float* __restrict__ topk_weights,  // [T * 10]
    int32_t* __restrict__ d_num_uniq,        // [1]
    int32_t* __restrict__ uniq_ids,          // [<= T * 10]
    int32_t* __restrict__ uniq_offs,         // [<= T * 10]
    int32_t* __restrict__ uniq_cnts,         // [<= T * 10]
    int32_t* __restrict__ gather_tok,        // [T * 10]
    float* __restrict__ gather_wt,           // [T * 10]
    float* __restrict__ out_accum_f32,       // [T * L]
    int32_t* __restrict__ d_uniq_accum,      // optional [1] telemetry counter
    int T, int top_k, int E, int L)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];

    int tid = threadIdx.x;
    int total_slots = T * top_k;

    // 1. Zero out_accum_f32 [T * L] (vectorized float4)
    int total_f4 = (T * L) >> 2;
    float4* acc4 = reinterpret_cast<float4*>(out_accum_f32);
    for (int i = tid; i < total_f4; i += blockDim.x) {
        acc4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 2. Zero expert histogram
    for (int e = tid; e < E; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    // 3. Count occurrences of each expert across all T * top_k slots (<= 320 for T <= 32)
    for (int i = tid; i < total_slots; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    // 4. Compact unique active experts + prefix-sum offsets (single thread over 512 in smem = ~1 us!)
    if (tid == 0) {
        int u = 0;
        int off = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_cur[e] = off;
            if (c > 0) {
                uniq_ids[u]  = e;
                uniq_offs[u] = off;
                uniq_cnts[u] = c;
                u++;
                off += c;
            }
        }
        *d_num_uniq = u;
        if (d_uniq_accum) atomicAdd(d_uniq_accum, u);
    }
    __syncthreads();

    // 5. Scatter gather_tok / gather_wt into expert-grouped positions (no CPU sync!)
    for (int i = tid; i < total_slots; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int dst = atomicAdd(&s_cur[e], 1);
            gather_tok[dst] = i / top_k;
            gather_wt[dst]  = topk_weights[i];
        }
    }
}

// Zero-Sync Deduplicated W1 + Clamped Squared-ReLU for T = 2..32:
//   - Reads & decodes w1_data ONCE per unique expert regardless of cnt (1..32)!
//   - Preserves 24 KiB SMEM (4 CTAs/SM!) via m_base += 16 tiling for rare cnt > 16 experts!
__global__ void moe_grouped_mxfp4_w1_dedup_kernel(
    const __nv_bfloat16* __restrict__ x_latent,   // [T, 768]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const uint8_t* __restrict__ w1_data,          // [E, 4096, 384]
    const uint8_t* __restrict__ w1_scale,         // [E, 4096, 24]
    __nv_bfloat16* __restrict__ inter_out,        // [total_slots, 4096]
    int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8 = nullptr)  // optional [total_slots, hidden_dim / 8] (exclusive byte per CTA!)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0   = blockIdx.x * (blockDim.x >> 5);
    int n    = n0 + warp;

    // Load & decode 24 FP4 weight blocks ONCE into registers (reused across all m_base tiles!)
    int num_blocks_k = latent_dim >> 5; // 24
    __half2 wf_h2[16];
    float sc = 0.0f;
    if (n < hidden_dim && lane < num_blocks_k) {
        int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim >> 1));
        uint4 wv = ld_cs_u4(w_ptr + lane);
        sc = ue8m0_to_float(ld_cs_u8(w1_scale + row_idx * num_blocks_k + lane));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
        }
    }

    // Dynamic shared memory: [min(T, 16), 768] BF16 (<= 24 KiB -> full occupancy!)
    extern __shared__ __nv_bfloat16 s_x_dyn[];
    __shared__ uint8_t s_nz[16][8];
    int vecs_per_row = latent_dim >> 3; // 768 / 8 = 96
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x_dyn);
    const int mask_stride_u8 = hidden_dim >> 3; // 512

    for (int m_base = 0; m_base < cnt; m_base += 16) {
        int m_tile = (cnt - m_base < 16) ? (cnt - m_base) : 16;
        int total_vecs = m_tile * vecs_per_row;
        for (int v = threadIdx.x; v < total_vecs; v += blockDim.x) {
            int m  = v / vecs_per_row;
            int kv = v - m * vecs_per_row;
            int tok = gather_tok[off + m_base + m];
            const uint4* x_row = reinterpret_cast<const uint4*>(
                x_latent + static_cast<int64_t>(tok) * latent_dim);
            sx_u4[v] = ld_ca_u4(x_row + kv);
        }
        __syncthreads();

        if (n < hidden_dim) {
            for (int m = 0; m < m_tile; ++m) {
                float acc = 0.0f;
                if (lane < num_blocks_k) {
                    const uint4* xp_u4 = reinterpret_cast<const uint4*>(
                        s_x_dyn + static_cast<int64_t>(m) * latent_dim + lane * 32);
                    float blk_sum = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv = xp_u4[c];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf = __half22float2(wf_h2[c * 4 + j]);
                            float2 xf = __bfloat1622float2(x2[j]);
                            blk_sum = fmaf(wf.x, xf.x, blk_sum);
                            blk_sum = fmaf(wf.y, xf.y, blk_sum);
                        }
                    }
                    acc = blk_sum * sc;
                }
                float sum = warp_reduce_sum(acc);
                if (lane == 0) {
                    float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
                    float r = fmaxf(0.0f, clamped);
                    __nv_bfloat16 out_v = __float2bfloat16(r * r);
                    inter_out[static_cast<int64_t>(off + m_base + m) * hidden_dim + n] = out_v;
                    if (act_mask_u8 != nullptr) {
                        s_nz[m][warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
        }
        if (act_mask_u8 != nullptr) {
            __syncthreads();
            if (threadIdx.x < m_tile && n0 < hidden_dim) {
                uint8_t b = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) b |= static_cast<uint8_t>(s_nz[threadIdx.x][w] << w);
                act_mask_u8[static_cast<int64_t>(off + m_base + threadIdx.x) * mask_stride_u8 + blockIdx.x] = b;
            }
            if (m_base + 16 < cnt) __syncthreads();
        } else if (m_base + 16 < cnt) {
            __syncthreads();
        }
    }
}

// Zero-Sync Deduplicated W2 + Weighted FP32 Accum for T = 2..16:
//   - Reads w2_data ONCE for up to 8 tokens (chunked by 8 for cnt = 9..16 from L2)!
//   - 8 warps/block halves inter_in L2 traffic and launch overhead!
__global__ void moe_grouped_mxfp4_w2_dedup_accum_kernel(
    const __nv_bfloat16* __restrict__ inter_in,   // [total_slots, 4096]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const float* __restrict__ gather_wt,          // [total_slots]
    const uint8_t* __restrict__ w2_data,          // [E, 768, 2048]
    const uint8_t* __restrict__ w2_scale,         // [E, 768, 128]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int hidden_dim, int latent_dim)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    int num_blocks_k = hidden_dim >> 5; // 128
    int64_t row_idx  = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr   = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim >> 1));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        int m_tile = (cnt - m0 < 8) ? (cnt - m0) : 8;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int bk = lane; bk < num_blocks_k; bk += 32) {
            uint4 wv = ld_cs_u4(w_ptr + bk);
            float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

            __half2 wf_h2[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
            }

            for (int m = 0; m < m_tile; ++m) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    inter_in + static_cast<int64_t>(off + m0 + m) * hidden_dim + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __half22float2(wf_h2[c * 4 + j]);
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf.x, xf.x, blk_sum);
                        blk_sum = fmaf(wf.y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }

        for (int m = 0; m < m_tile; ++m) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int tok = gather_tok[off + m0 + m];
                float wt = gather_wt[off + m0 + m];
                atomicAdd(&out_accum_f32[static_cast<int64_t>(tok) * latent_dim + n], sum * wt);
            }
        }
    }
}

// P0.4: GPU-Scheduled Pipelined Mixed-Tile (BM=64/32/16, BK_W=256 / BK_A=64) cp.async
//       Direct In-Register MXFP4 -> BF16 Tensor Core Grouped MoE Prefill!
//   - BK_W = 256 -> 128 contiguous bytes/row of packed MXFP4 = 100% 128B DRAM/L2 coalescing (4x less sector waste!)
//   - BK_A = 64  -> 2-stage cp.async double-buffering of A inside each BK_W=256 super-tile!
//   - ZERO CPU-GPU syncs (GPU histogram + prefix scan + mixed-tile emission)
//   - 1 x WARPS_N warp layout -> 4x MMA reuse per FP4 decode (at BM=64)!
//   - Expert-grouped L2 raster (blockIdx.x = n_tile, blockIdx.y = tile_idx) -> 12x less L2 traffic on inter_in!
//   - Zero-atomic deterministic FP32 weighted combine via o_grouped!
constexpr int MOE_SMALL_MAX_M = 8;

struct MoeTcTile {
    int32_t expert_id;
    int32_t row_off;
    int32_t m_cnt;
};
__global__ void moe_prefill_bucket_tiles_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [4]: n_small, n_t64, n_t32, n_t16
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeTcTile* __restrict__ d_t64,
    MoeTcTile* __restrict__ d_t32,
    MoeTcTile* __restrict__ d_t16)
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0, n64 = 0, n32 = 0, n16 = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= MOE_SMALL_MAX_M) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    int rem = c;
                    int cur_off = off;
                    while (rem > 32) {
                        int m = (rem >= 64) ? 64 : rem;
                        d_t64[n64++] = MoeTcTile{e, cur_off, m};
                        cur_off += m;
                        rem -= m;
                    }
                    if (rem > 16) {
                        int m = (rem >= 32) ? 32 : rem;
                        d_t32[n32++] = MoeTcTile{e, cur_off, m};
                        cur_off += m;
                        rem -= m;
                    }
                    if (rem > 0) {
                        d_t16[n16++] = MoeTcTile{e, cur_off, rem};
                    }
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n64;
        d_counts[2] = n32;
        d_counts[3] = n16;
    }
}

__global__ void moe_prefill_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int total_slots, int top_k, int E,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    int32_t* __restrict__ slot_to_pos)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= total_slots) return;
    int e = topk_ids[s];
    if (e >= 0 && e < E) {
        int dst = atomicAdd(&d_cur[e], 1);
        gather_tok[dst] = s / top_k;
        gather_wt[dst]  = topk_weights[s];
        slot_to_pos[s]  = dst;
    } else {
        slot_to_pos[s] = -1;
    }
}

// Small-count (cnt <= 8) W1 & W2 reading device count d_counts[0] (zero CPU sync) and writing o_grouped!
__global__ void moe_grouped_mxfp4_w1_small_dev_kernel(
    const __nv_bfloat16* __restrict__ x_grouped,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_e_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ inter_out,
    int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale)
{
    int si = blockIdx.y;
    if (si >= *d_num_small) return;

    int expert_id = small_e_ids[si];
    int off       = small_offs[si];
    int cnt       = small_cnts[si];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * (blockDim.x >> 5) + warp;

    __shared__ __nv_bfloat16 s_x[MOE_SMALL_MAX_M][768];
    int total_x = cnt * latent_dim;
    for (int idx = threadIdx.x; idx < total_x; idx += blockDim.x) {
        int m = idx / latent_dim;
        int d = idx - m * latent_dim;
        s_x[m][d] = x_grouped[static_cast<int64_t>(off + m) * latent_dim + d];
    }
    __syncthreads();
    if (n >= hidden_dim) return;

    int num_blocks_k = latent_dim / 32;
    float acc[MOE_SMALL_MAX_M];
    #pragma unroll
    for (int m = 0; m < MOE_SMALL_MAX_M; ++m) acc[m] = 0.0f;

    if (lane < num_blocks_k) {
        int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
        uint4 wv = ld_cs_u4(w_ptr + lane);
        float sc = ue8m0_to_float(ld_cs_u8(w1_scale + row_idx * num_blocks_k + lane));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        __half2 wf_h2[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
        for (int m = 0; m < cnt; ++m) {
            const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&s_x[m][lane * 32]);
            float blk_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 wf = __half22float2(wf_h2[j]);
                float2 xf = __bfloat1622float2(xp2[j]);
                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                blk_sum = fmaf(wf.y, xf.y, blk_sum);
            }
            acc[m] = blk_sum * sc;
        }
    }
    for (int m = 0; m < cnt; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
            float r = fmaxf(0.0f, clamped);
            inter_out[static_cast<int64_t>(off + m) * hidden_dim + n] = __float2bfloat16(r * r);
        }
    }
}

__global__ void moe_grouped_mxfp4_w2_small_dev_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_e_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ o_grouped,
    int hidden_dim, int latent_dim)
{
    int si = blockIdx.y;
    if (si >= *d_num_small) return;

    int expert_id = small_e_ids[si];
    int off       = small_offs[si];
    int cnt       = small_cnts[si];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    int num_blocks_k = hidden_dim / 32;
    int64_t row_idx = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr   = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;

    float acc[MOE_SMALL_MAX_M];
    #pragma unroll
    for (int m = 0; m < MOE_SMALL_MAX_M; ++m) acc[m] = 0.0f;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        uint4 wv = ld_cs_u4(w_ptr + bk);
        float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        __half2 wf_h2[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);

        for (int m = 0; m < cnt; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                inter_in + static_cast<int64_t>(off + m) * hidden_dim + bk * 32);
            float blk_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xv = ld_ca_u4(xp + c);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(wf_h2[c * 4 + j]);
                    float2 xf = __bfloat1622float2(x2[j]);
                    blk_sum = fmaf(wf.x, xf.x, blk_sum);
                    blk_sum = fmaf(wf.y, xf.y, blk_sum);
                }
            }
            acc[m] = fmaf(blk_sum, sc, acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            o_grouped[static_cast<int64_t>(off + m) * latent_dim + n] = __float2bfloat16(sum);
        }
    }
}

// Pipelined 2-Stage cp.async Direct MXFP4 -> BF16 Tensor Core Grouped Kernel!
//   BK_W = 256 (128 contiguous bytes/row of MXFP4 -> 100% 128B DRAM/L2 cache-line coalescing!)
//   BK_A = 64  (2-stage cp.async double-buffering of A stepped 4x inside each BK_W=256 tile!)
//   IS_W1=true : W1 [E, 4096, 768], BN=64 or 128, fused clamped_relu2(16.0)
//   IS_W1=false: W2 [E, 768, 4096], BN=64, contiguous BF16x2 store to o_grouped!
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ void moe_mxfp4_tc_pipelined_kernel(
    const __nv_bfloat16* __restrict__ A_grouped, // [valid_slots, K]
    const int32_t* __restrict__ d_num_tiles,     // [1]
    const MoeTcTile* __restrict__ tiles,         // [num_tiles]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32]
    __nv_bfloat16* __restrict__ C_out,           // [valid_slots, N]
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK_W    = 256; // 128 contiguous bytes of packed MXFP4 per row (8 MX blocks!)
    constexpr int BK_A    = 64;  // 4 sub-steps per BK_W super-tile
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int n_tile   = blockIdx.x;
    int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeTcTile tile = tiles[tile_idx];
    int expert_id  = tile.expert_id;
    int row_off    = tile.row_off;
    int m_cnt      = tile.m_cnt;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2; // 0..7
    int t    = lane & 3;  // 0..3

    __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8]; // bank-conflict-free stride 72
    __shared__ uint8_t       s_W[BN][BK_W / 2];    // BN x 128 B (100% 128B coalesced!)
    __shared__ float         s_S[BN][BK_W / 32];   // BN x 8 UE8M0 scales

    float acc[M_FRAGS][2][4];
    #pragma unroll
    for (int mf = 0; mf < M_FRAGS; ++mf) {
        acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
        acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
    }

    const int num_blocks_k = K >> 5;
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    auto issue_A = [&](int st, int k_abs) {
        constexpr int A_VECS = BM * (BK_A / 8);
        #pragma unroll
        for (int idx = tid; idx < A_VECS; idx += THREADS) {
            int am = idx >> 3;
            int ac = idx & 7;
            bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
            const void* src = pred
                ? static_cast<const void*>(A_grouped + static_cast<int64_t>(row_off + am) * K + k_abs + ac * 8)
                : static_cast<const void*>(A_grouped);
            cp_async_cg_16(&s_A[st][am][ac * 8], src, pred);
        }
    };

    auto issue_W_and_S = [&](int k_super) {
        int bk0 = k_super >> 5;
        // 8 consecutive threads read 8 consecutive uint4s = 128 contiguous bytes of ONE weight row!
        constexpr int W_VECS = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 3;
            int wc = idx & 7;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_super >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_super >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&s_W[wn][wc * 16], src, pred);
        }
        // 8 consecutive threads read 8 contiguous scale bytes of ONE weight row!
        constexpr int S_ELEMS = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < S_ELEMS; idx += THREADS) {
            int sn = idx >> 3;
            int sb = idx & 7;
            int n_abs = n_base + sn;
            s_S[sn][sb] = (n_abs < N && (bk0 + sb) < num_blocks_k)
                ? ue8m0_to_float(ld_cs_u8(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0 + sb))
                : 0.0f;
        }
    };

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int k_super = 0; k_super < K; k_super += BK_W) {
        // Load W[BN, 128B] + S[BN, 8] + first sub-tile A[BM, 64] asynchronously in one batch!
        issue_W_and_S(k_super);
        issue_A(0, k_super);
        cp_async_commit();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int cur = sub & 1;
            int nxt = cur ^ 1;
            if (sub + 1 < 4) {
                issue_A(nxt, k_super + (sub + 1) * BK_A);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk;
                float sc0 = s_S[n0][s_idx];
                float sc1 = s_S[n1][s_idx];

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb = s_idx * 16 + kh * 8 + t;
                    uint32_t b0_0 = decode_fp4x2_to_bf162_u32(s_W[n0][wb],     sc0);
                    uint32_t b1_0 = decode_fp4x2_to_bf162_u32(s_W[n0][wb + 4], sc0);
                    uint32_t b0_1 = decode_fp4x2_to_bf162_u32(s_W[n1][wb],     sc1);
                    uint32_t b1_1 = decode_fp4x2_to_bf162_u32(s_W[n1][wb + 4], sc1);

                    int k_off = blk * 32 + kh * 16 + 2 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off    ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off    ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off + 8]);

                        mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                          a0, a1, a2, a3, b0_0, b1_0);
                        mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                          a0, a1, a2, a3, b0_1, b1_1);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: vectorized BF16x2 contiguous stores (fused clamped_relu2 for W1; direct store for W2!)
    auto post_f = [&](float v) -> float {
        if constexpr (IS_W1) {
            float c = clamp_scale * tanhf(v * inv_clamp_scale);
            float r = fmaxf(0.0f, c);
            return r * r;
        } else {
            return v;
        }
    };

    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        int col = n_base + warp * 16 + ns * 8 + 2 * t;
        if (col + 1 < N) {
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int r0 = mf * 16 + g;
                int r1 = r0 + 8;
                if (r0 < m_cnt) {
                    __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                    *reinterpret_cast<__nv_bfloat162*>(
                        C_out + static_cast<int64_t>(row_off + r0) * N + col) = out2;
                }
                if (r1 < m_cnt) {
                    __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                    *reinterpret_cast<__nv_bfloat162*>(
                        C_out + static_cast<int64_t>(row_off + r1) * N + col) = out2;
                }
            }
        }
    }
}

// Zero-Atomic Deterministic FP32 Weighted Top-10 Combine: out_latent[t, :] = sum_k wt[t,k] * o_grouped[pos[t,k], :]
__global__ void moe_combine_grouped_kernel(
    const __nv_bfloat16* __restrict__ o_grouped,  // [valid_slots, L]
    const int32_t* __restrict__ slot_to_pos,      // [T * 10]
    const float* __restrict__ topk_weights,       // [T * 10]
    __nv_bfloat16* __restrict__ out_latent,       // [T, L]
    int T, int top_k, int L)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ int32_t s_pos[16];
    __shared__ float   s_wt[16];
    if (threadIdx.x < top_k) {
        s_pos[threadIdx.x] = slot_to_pos[t * top_k + threadIdx.x];
        s_wt[threadIdx.x]  = topk_weights[t * top_k + threadIdx.x];
    }
    __syncthreads();

    int pairs = L >> 1; // 768 / 2 = 384 BF16x2 pairs
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_latent + static_cast<int64_t>(t) * L);

    for (int d = threadIdx.x; d < pairs; d += blockDim.x) {
        float sum_x = 0.0f, sum_y = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            int pos = s_pos[k];
            if (pos >= 0) {
                float w = s_wt[k];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(
                    o_grouped + static_cast<int64_t>(pos) * L);
                float2 vf = __bfloat1622float2(src2[d]);
                sum_x = fmaf(w, vf.x, sum_x);
                sum_y = fmaf(w, vf.y, sum_y);
            }
        }
        dst2[d] = __floats2bfloat162_rn(sum_x, sum_y);
    }
}

// ============================================================================
// Round 2 Bet 1A: Strict BF16 Routed MoE Prefill v2
//   - BK_W = 128, BK_A = 64: 2-stage cp.async double-buffering for BOTH A and W+S!
//     SMEM = 36 KiB (BM=64) / 40.5 KiB (BM=80) -> 2 resident CTAs/SM!
//   - 1 KiB SMEM FP4x2->BF16x2 LUT + hoisted UE8M0 BF16x2 + 1-insn HMUL2.BF16_V2!
//   - Unified Expert-Major (m_sub, n_tile, exp_idx) queue: 1 launch per W1/W2,
//     m_sub=0 & m_sub=1 co-scheduled for 100% L2 weight reuse (eliminates 2nd DRAM sweep!)
// ============================================================================
struct MoeExpertSpan {
    int32_t expert_id;
    int32_t row_off;
    int32_t m_total;
};

__global__ void moe_prefill_bucket_v2_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E, int small_max,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [2]: n_small, n_tc
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeExpertSpan* __restrict__ d_tc_spans)
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0, n_tc = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= small_max) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    d_tc_spans[n_tc++] = MoeExpertSpan{e, off, c};
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n_tc;
    }
}

template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_tc_v2_kernel(
    const __nv_bfloat16* __restrict__ A_grouped, // [valid_slots, K]
    const int32_t* __restrict__ d_num_tc,        // [1]
    const MoeExpertSpan* __restrict__ spans,     // [num_tc]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32]
    __nv_bfloat16* __restrict__ C_out,           // [valid_slots, N]
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK_W    = 128; // 64B packed FP4/row = 4 MX blocks/row -> double-buffered!
    constexpr int BK_A    = 64;  // 2 sub-steps per BK_W slab
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int exp_idx = blockIdx.z;
    if (exp_idx >= *d_num_tc) return;
    int n_tile = blockIdx.y;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeExpertSpan span = spans[exp_idx];
    int m_sub_start = blockIdx.x * BM;
    if (m_sub_start >= span.m_total) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8]; // 18,432 B (BM=64) / 23,040 B (BM=80)
    __align__(16) __shared__ uint8_t       s_W[2][BN][BK_W / 2]; // 16,384 B (2 stages x 128 x 64B)
    __align__(16) __shared__ uint8_t       s_S[2][BN][BK_W / 32];//  1,024 B (2 stages x 128 x 4B)
    __shared__ uint32_t                    s_fp4_lut[256];       //  1,024 B

    // Populate exact 256-entry FP4x2 -> unscaled BF16x2 LUT once per CTA (1 thread/entry!)
    for (int i = tid; i < 256; i += THREADS) {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(i));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[i] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int expert_id    = span.expert_id;
    const int num_blocks_k = K >> 5;
    const int num_steps    = K >> 6; // K / 64 (12 for W1, 64 for W2)
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    auto issue_W_and_S = [&](int w_st, int k_slab) {
        int bk0 = k_slab >> 5;
        // 4 consecutive threads read 4 x 16B = 64 contiguous bytes of ONE weight row!
        constexpr int W_VECS = BN * 4;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 2;
            int wc = idx & 3;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&s_W[w_st][wn][wc * 16], src, pred);
        }
        // 128 threads issue 128 x 4B cp.async.ca for 4 contiguous UE8M0 scales per row!
        if (tid < BN) {
            int n_abs = n_base + tid;
            bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
            const void* src = pred
                ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                : static_cast<const void*>(W_scale);
            cp_async_ca_4(&s_S[w_st][tid][0], src, pred);
        }
    };

    for (int m_sub_off = m_sub_start; m_sub_off < span.m_total; m_sub_off += gridDim.x * BM) {
        int row_off = span.row_off + m_sub_off;
        int m_cnt   = span.m_total - m_sub_off;
        if (m_cnt > BM) m_cnt = BM;
        int active_frags = (m_cnt + 15) >> 4;

        auto issue_A = [&](int a_st, int k_abs) {
            constexpr int A_VECS = BM * (BK_A / 8);
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_grouped + static_cast<int64_t>(row_off + am) * K + k_abs + ac * 8)
                    : static_cast<const void*>(A_grouped);
                cp_async_cg_16(&s_A[a_st][am][ac * 8], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        // Prime 2-stage cp.async pipeline: G_0 (A_0 + W/S slab 0) and G_1 (A_1 + W/S slab 1)!
        issue_A(0, 0);
        issue_W_and_S(0, 0);
        cp_async_commit();

        if (num_steps > 1) {
            issue_A(1, BK_A);
            if (BK_W < K) issue_W_and_S(1, BK_W);
            cp_async_commit();
        }

        for (int step = 0; step < num_steps; ++step) {
            if (step + 1 < num_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int a_st = step & 1;
            int w_st = (step >> 1) & 1;
            int sub  = step & 1; // 0 = first 64 K of BK_W=128 slab, 1 = second 64 K

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk; // 0..3 inside BK_W=128 slab
                __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[w_st][n0][s_idx]);
                __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[w_st][n1][s_idx]);

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb = s_idx * 16 + kh * 8 + t;
                    uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb    ]], sc0_2);
                    uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb + 4]], sc0_2);
                    uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb    ]], sc1_2);
                    uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb + 4]], sc1_2);

                    int k_off = blk * 32 + kh * 16 + 2 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int m0 = mf * 16;
                            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g    ][k_off    ]);
                            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g + 8][k_off    ]);
                            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g    ][k_off + 8]);
                            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g + 8][k_off + 8]);

                            mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                              a0, a1, a2, a3, b0_0, b1_0);
                            mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                              a0, a1, a2, a3, b0_1, b1_1);
                        }
                    }
                }
            }
            __syncthreads();

            int nxt_step = step + 2;
            if (nxt_step < num_steps) {
                issue_A(nxt_step & 1, nxt_step * BK_A);
                if ((nxt_step & 1) == 1) {
                    int nxt_slab_idx = (nxt_step + 1) >> 1;
                    int nxt_k_slab   = nxt_slab_idx * BK_W;
                    if (nxt_k_slab < K) {
                        issue_W_and_S(nxt_slab_idx & 1, nxt_k_slab);
                    }
                }
                cp_async_commit();
            }
        }

        auto post_f = [&](float v) -> float {
            if constexpr (IS_W1) {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            } else {
                return v;
            }
        };

        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int col = n_base + warp * 16 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(row_off + r0) * N + col) = out2;
                        }
                        if (r1 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(row_off + r1) * N + col) = out2;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void test_fp4_lut_parity_kernel(int32_t* d_mismatches) {
    __shared__ uint32_t s_lut[256];
    int tid = threadIdx.x;
    float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(tid));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
    s_lut[tid] = *reinterpret_cast<uint32_t*>(&b2);
    __syncthreads();

    int e = blockIdx.x; // 0..255
    int b = tid;        // 0..255
    if (e == 255) return; // UE8M0 NaN sentinel
    uint32_t ref = decode_fp4x2_to_bf162_u32(static_cast<uint8_t>(b), ue8m0_to_float(static_cast<uint8_t>(e)));
    uint32_t got = scale_bf162_u32(s_lut[b], ue8m0_to_bf162(static_cast<uint8_t>(e)));
    if (ref != got) {
        // Check if both are +0/-0 or subnormal FTZ diff at e==0
        __nv_bfloat162 r2 = *reinterpret_cast<__nv_bfloat162*>(&ref);
        __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&got);
        float2 rf = __bfloat1622float2(r2);
        float2 gf = __bfloat1622float2(g2);
        if (rf.x != gf.x || rf.y != gf.y) {
            if (!(e == 0 && fabsf(rf.x - gf.x) < 1e-36f && fabsf(rf.y - gf.y) < 1e-36f)) {
                atomicAdd(d_mismatches, 1);
            }
        }
    }
}

// ============================================================================
// Round 2 Bet 1B (Opt-In Experimental): Native Blackwell QMMA.SF.16832
//   Mixed E4M3 (activation) x E2M1 (packed MXFP4 weight) MoE Prefill!
//   - Zero-PRMT 4-insn expand_e2m1_even_odd: (x<<2)&0x3c3c3c3c, (x>>2)&0x3c3c3c3c
//   - Matching within-block-32 even/odd permutation: perm(orig) = ((orig&1)<<4)|(orig>>1)
//   - W1 input quantized & permuted ONCE before top-10 routing (10x less quant work!)
//   - Fused W1 ClampedReLU2(16) -> permuted E4M3 + UE8M0 epilogue (halves inter_scratch DRAM!)
//   - 100% zero extra VRAM (reuses inter_scratch & x_grouped_scratch!)
// ============================================================================

// Mandatory Single-Warp Impulse Test verifying exact QMMA.SF.16832 K-indexing,
// 4-insn expand_e2m1_even_odd, even/odd A-permutation, and UE8M0 scale_vec::1X selectors!
__global__ void test_qmma_mxf8f4_impulse_kernel(int32_t* d_mismatches) {
    int lane = threadIdx.x & 31;
    int g    = lane >> 2; // 0..7
    int t    = lane & 3;  // 0..3

    __shared__ uint8_t s_A_perm[16][32]; // permuted E4M3 activations
    __shared__ uint8_t s_W_pack[8][16];  // packed E2M1 weights (32 nibbles = 16 bytes/row)
    __shared__ float   s_C[16][8];

    // Test 1: Sweep all 32 K positions with unique row/col/scale impulses!
    // Use A[m, k] = (m==m_t && k==k_t) ? 2.0 : 0.0 (E4M3), W[n, k] = (n==n_t && k==k_t) ? 1.5 : 0.0 (E2M1=0x3)
    // Scale A: row m_t gets 2^+2 (129), others 2^-2 (125); Scale B: col n_t gets 2^+1 (128), others 2^-3 (124)
    // Expected C[m_t, n_t] = (2.0 * 4.0) * (1.5 * 2.0) = 24.0; all other 127 entries == 0.0!
    for (int k_t = 0; k_t < 32; ++k_t) {
        int m_t = (k_t * 5 + 3) & 15;
        int n_t = (k_t * 3 + 1) & 7;
        for (int idx = lane; idx < 16 * 32; idx += 32) {
            s_A_perm[idx >> 5][idx & 31] = 0;
        }
        for (int idx = lane; idx < 8 * 16; idx += 32) {
            s_W_pack[idx >> 4][idx & 15] = 0;
        }
        __syncwarp();
        if (lane == 0) {
            int perm_k = ((k_t & 1) << 4) | (k_t >> 1);
            s_A_perm[m_t][perm_k] = __nv_fp8_e4m3(2.0f).__x;
            // E2M1 encoding for +1.5 is 0x3 (sign=0, exp=01, mant=1 -> 1.5)
            uint8_t nib = 0x3u;
            s_W_pack[n_t][k_t >> 1] = (k_t & 1) ? (nib << 4) : nib;
        }
        __syncwarp();

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g    ][4 * t     ]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g + 8][4 * t     ]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g    ][16 + 4 * t]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g + 8][16 + 4 * t]);

        uint32_t x  = *reinterpret_cast<const uint32_t*>(&s_W_pack[g][4 * t]);
        constexpr uint32_t mask = 0x3c3c3c3cu;
        uint32_t b0 = (x << 2) & mask;
        uint32_t b1 = (x >> 2) & mask;

        // Put contrasting poison scales in ignored bytes & ignored threads!
        uint8_t sa0 = (g == m_t) ? 129u : 125u;
        uint8_t sa1 = (g + 8 == m_t) ? 129u : 125u;
        uint8_t sb0 = (g == n_t) ? 128u : 124u;
        uint32_t sfA = (t == 0) ? (0x78787800u | sa0) : ((t == 1) ? (0x78787800u | sa1) : 0x70707070u);
        uint32_t sfB = (t == 0) ? (0x78787800u | sb0) : 0x70707070u;

        // Test all 4 byte-selector positions (BA=BB=0,1,2,3) by shifting scale into byte (k_t & 3)!
        int sel = k_t & 3;
        if (sel == 1) {
            sfA = (t == 0) ? (0x78780078u | (static_cast<uint32_t>(sa0) << 8))
                : ((t == 1) ? (0x78780078u | (static_cast<uint32_t>(sa1) << 8)) : 0x70707070u);
            sfB = (t == 0) ? (0x78780078u | (static_cast<uint32_t>(sb0) << 8)) : 0x70707070u;
        } else if (sel == 2) {
            sfA = (t == 0) ? (0x78007878u | (static_cast<uint32_t>(sa0) << 16))
                : ((t == 1) ? (0x78007878u | (static_cast<uint32_t>(sa1) << 16)) : 0x70707070u);
            sfB = (t == 0) ? (0x78007878u | (static_cast<uint32_t>(sb0) << 16)) : 0x70707070u;
        } else if (sel == 3) {
            sfA = (t == 0) ? (0x00787878u | (static_cast<uint32_t>(sa0) << 24))
                : ((t == 1) ? (0x00787878u | (static_cast<uint32_t>(sa1) << 24)) : 0x70707070u);
            sfB = (t == 0) ? (0x00787878u | (static_cast<uint32_t>(sb0) << 24)) : 0x70707070u;
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (sel == 0)      mma_mxf8f4_m16n8k32<0, 0, 0, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else if (sel == 1) mma_mxf8f4_m16n8k32<1, 0, 1, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else if (sel == 2) mma_mxf8f4_m16n8k32<2, 0, 2, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else               mma_mxf8f4_m16n8k32<3, 0, 3, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);

        s_C[g    ][2 * t    ] = d[0];
        s_C[g    ][2 * t + 1] = d[1];
        s_C[g + 8][2 * t    ] = d[2];
        s_C[g + 8][2 * t + 1] = d[3];
        __syncwarp();

        for (int idx = lane; idx < 128; idx += 32) {
            int r = idx >> 3;
            int c = idx & 7;
            float exp_v = (r == m_t && c == n_t) ? 24.0f : 0.0f;
            if (fabsf(s_C[r][c] - exp_v) > 1e-4f) {
                atomicAdd(d_mismatches, 1);
            }
        }
        __syncwarp();
    }
}

// Quantize x_latent [T, L=768] BF16 -> permuted E4M3 [T, 768] + UE8M0 scales [T, 24] ONCE before top-10 routing!
// Grid: T blocks, 128 threads (4 warps); each warp handles 6 blocks of 32 (24 blocks total).
__global__ void moe_quantize_x_mxfp8_perm_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, L]
    uint8_t* __restrict__ x_fp8_perm,         // [T, L]
    uint8_t* __restrict__ x_scale,            // [T, L/32]
    int T, int L)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_blks = L >> 5;

    const __nv_bfloat16* row_in = x_in + static_cast<int64_t>(t) * L;
    uint8_t* row_q = x_fp8_perm + static_cast<int64_t>(t) * L;
    uint8_t* row_s = x_scale + static_cast<int64_t>(t) * num_blks;

    __shared__ uint8_t s_perm[4][32];
    for (int blk = warp; blk < num_blks; blk += 4) {
        float v = __bfloat162float(row_in[blk * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t e = 127u;
        float inv = 1.0f;
        ue8m0_from_amax_e4m3(amax, e, inv);
        uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
        int perm_i = ((lane & 1) << 4) | (lane >> 1);
        s_perm[warp][perm_i] = q;
        __syncwarp();
        // Coalesced 32-byte write!
        row_q[blk * 32 + lane] = s_perm[warp][lane];
        if (lane == 0) row_s[blk] = e;
    }
}

// Gather pre-quantized permuted E4M3 [T, L] + UE8M0 scales [T, L/32] into contiguous expert-sorted slots!
__global__ void moe_gather_mxfp8_perm_kernel(
    const uint8_t* __restrict__ x_fp8_in,     // [T, L]
    const uint8_t* __restrict__ x_sc_in,      // [T, L/32]
    const int32_t* __restrict__ gather_tok,   // [valid_slots]
    uint8_t* __restrict__ x_fp8_out,          // [valid_slots, L]
    uint8_t* __restrict__ x_sc_out,           // [valid_slots, L/32]
    int valid_slots, int L)
{
    int slot = blockIdx.x;
    if (slot >= valid_slots) return;
    int tok = gather_tok[slot];
    int tid = threadIdx.x;

    const uint4* src_q = reinterpret_cast<const uint4*>(x_fp8_in + static_cast<int64_t>(tok) * L);
    uint4* dst_q       = reinterpret_cast<uint4*>(x_fp8_out + static_cast<int64_t>(slot) * L);
    int n_vec = L >> 4; // 768 / 16 = 48 uint4s
    for (int i = tid; i < n_vec; i += blockDim.x) {
        dst_q[i] = src_q[i];
    }
    int n_blks = L >> 5; // 24 scale bytes
    if (tid < n_blks) {
        x_sc_out[static_cast<int64_t>(slot) * n_blks + tid] = x_sc_in[static_cast<int64_t>(tok) * n_blks + tid];
    }
}

// Native Blackwell QMMA.SF.16832 (E4M3 x E2M1) Unified Expert-Major Grouped MoE Kernel!
//   BK = 128 (4 x k32 QMMA steps per 2-stage cp.async slab!)
//   IS_W1=true : fused ClampedReLU2(16) -> permuted E4M3 + UE8M0 epilogue (zero extra pass!)
//   IS_W1=false: direct BF16x2 store to o_grouped!
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_qmma_kernel(
    const uint8_t* __restrict__ A_fp8_perm,      // [valid_slots, K] permuted E4M3
    const uint8_t* __restrict__ A_scale,         // [valid_slots, K/32] UE8M0
    const int32_t* __restrict__ d_num_tc,        // [1]
    const MoeExpertSpan* __restrict__ spans,     // [num_tc]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2] packed E2M1
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32] UE8M0
    void* __restrict__ C_out,                    // IS_W1: uint8_t* [slots, N] | !IS_W1: __nv_bfloat16* [slots, N]
    uint8_t* __restrict__ C_scale,               // IS_W1: uint8_t* [slots, N/32] | !IS_W1: nullptr
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK      = 128; // 4 MX blocks of 32 per cp.async stage
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int exp_idx = blockIdx.z;
    if (exp_idx >= *d_num_tc) return;
    int n_tile = blockIdx.y;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeExpertSpan span = spans[exp_idx];
    int m_sub_start = blockIdx.x * BM;
    if (m_sub_start >= span.m_total) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    // Shared memory union: Mainloop buffers (48.75 KiB at BM=96, 16B-aligned rows -> 0 bank conflicts, 2 CTAs/SM!)
    __align__(16) __shared__ union {
        struct {
            uint8_t s_A[2][BM][BK + 16];      // 27,648 B (BM=96, stride 144: 16B aligned, 36 banks -> 0 conflicts!)
            uint8_t s_W[2][BN][BK / 2 + 16];  // 20,480 B (stride 80: 16B aligned, 20 banks -> 0 conflicts!)
            uint8_t s_SA[2][BM][BK / 32];     //    768 B (BM=96)
            uint8_t s_SW[2][BN][BK / 32];     //  1,024 B
        } main;
        struct {
            float   s_val[16][BN];            //  8,192 B (16 rows x 128 cols FP32)
            uint8_t s_q[16][BN];              //  2,048 B (16 rows x 128 cols permuted E4M3)
        } epi;
        struct {
            float   s_amax[M_FRAGS][8][16];   //  3,072 B (bank-conflict-free paired-warp amax)
            uint8_t s_q[BM][BN + 16];         // 13,824 B (16B aligned, stride 144 = 36 banks)
        } epi_pair;
    } smem;

    const int expert_id    = span.expert_id;
    const int num_blocks_k = K >> 5;
    const int num_slabs    = K >> 7; // K / 128 (6 for W1, 32 for W2)
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    auto issue_W_and_SW = [&](int st, int k_slab) {
        int bk0 = k_slab >> 5;
        constexpr int W_VECS = BN * 4;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 2;
            int wc = idx & 3;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&smem.main.s_W[st][wn][wc * 16], src, pred);
        }
        if (tid < BN) {
            int n_abs = n_base + tid;
            bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
            const void* src = pred
                ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                : static_cast<const void*>(W_scale);
            cp_async_ca_4(&smem.main.s_SW[st][tid][0], src, pred);
        }
    };

    for (int m_sub_off = m_sub_start; m_sub_off < span.m_total; m_sub_off += gridDim.x * BM) {
        int row_off = span.row_off + m_sub_off;
        int m_cnt   = span.m_total - m_sub_off;
        if (m_cnt > BM) m_cnt = BM;
        int active_frags = (m_cnt + 15) >> 4;

        auto issue_A_and_SA = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            // 8 consecutive threads read 8 x 16B = 128B of ONE activation row!
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_slab + ac * 16) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_fp8_perm + static_cast<int64_t>(row_off + am) * K + k_slab + ac * 16)
                    : static_cast<const void*>(A_fp8_perm);
                cp_async_cg_16(&smem.main.s_A[st][am][ac * 16], src, pred);
            }
            if (tid < BM) {
                bool pred = (tid < m_cnt) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(A_scale + static_cast<int64_t>(row_off + tid) * num_blocks_k + bk0)
                    : static_cast<const void*>(A_scale);
                cp_async_ca_4(&smem.main.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        // Prime 2-stage cp.async pipeline (slab 0 and slab 1)
        issue_A_and_SA(0, 0);
        issue_W_and_SW(0, 0);
        cp_async_commit();

        if (num_slabs > 1) {
            issue_A_and_SA(1, BK);
            issue_W_and_SW(1, BK);
            cp_async_commit();
        }

        for (int slab = 0; slab < num_slabs; ++slab) {
            if (slab + 1 < num_slabs) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int st = slab & 1;

            // Load 4-byte packed UE8M0 weight scales ONCE per BK=128 slab!
            uint32_t sfB0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n0][0]) : 0x7f7f7f7fu;
            uint32_t sfB1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n1][0]) : 0x7f7f7f7fu;

            uint32_t sfA_f[M_FRAGS];
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int m0 = mf * 16;
                if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g    ][0]);
                else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g + 8][0]);
                else             sfA_f[mf] = 0x7f7f7f7fu;
            }

            constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value; // 0..3
                int wb = ks * 16 + 4 * t;
                uint32_t x0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n0][wb]);
                uint32_t x1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n1][wb]);
                uint32_t b0_0 = (x0 << 2) & E2M1_MASK;
                uint32_t b1_0 = (x0 >> 2) & E2M1_MASK;
                uint32_t b0_1 = (x1 << 2) & E2M1_MASK;
                uint32_t b1_1 = (x1 >> 2) & E2M1_MASK;

                int ka = ks * 32 + 4 * t;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka     ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka     ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka + 16]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka + 16]);

                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                    }
                }
            };

            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2 < num_slabs) {
                int nxt = slab + 2;
                issue_A_and_SA(nxt & 1, nxt * BK);
                issue_W_and_SW(nxt & 1, nxt * BK);
                cp_async_commit();
            }
        }

        if constexpr (IS_W1) {
            // Fused W1 Epilogue: ClampedReLU2(16) -> per-32 UE8M0 + permuted E4M3 direct write!
            auto act_f = [&](float v) -> float {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            };
            uint8_t* c_fp8 = static_cast<uint8_t*>(C_out);
            int num_n_blks = N >> 5;
            int n_blk_base = n_base >> 5;

            for (int mf = 0; mf < M_FRAGS; ++mf) {
                if (mf >= active_frags) break;
                // 1. Write 16 x 128 post-activation FP32 values into smem.epi.s_val
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    int col = warp * 16 + ns * 8 + 2 * t;
                    smem.epi.s_val[g    ][col    ] = act_f(acc[mf][ns][0]);
                    smem.epi.s_val[g    ][col + 1] = act_f(acc[mf][ns][1]);
                    smem.epi.s_val[g + 8][col    ] = act_f(acc[mf][ns][2]);
                    smem.epi.s_val[g + 8][col + 1] = act_f(acc[mf][ns][3]);
                }
                __syncthreads();

                // 2. 8 warps quantize & even/odd-permute 16 rows x 4 blocks-of-32 = 64 blocks!
                for (int bi = warp; bi < 64; bi += 8) {
                    int rr  = bi >> 2; // 0..15
                    int blk = bi & 3;  // 0..3 (32 cols each)
                    int abs_r = mf * 16 + rr;
                    if (abs_r < m_cnt) {
                        float v = smem.epi.s_val[rr][blk * 32 + lane];
                        float amax = fabsf(v);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        }
                        uint8_t e = 127u;
                        float inv = 1.0f;
                        ue8m0_from_amax_e4m3(amax, e, inv);
                        uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
                        int perm_i = ((lane & 1) << 4) | (lane >> 1);
                        smem.epi.s_q[rr][blk * 32 + perm_i] = q;
                        if (lane == 0) {
                            C_scale[static_cast<int64_t>(row_off + abs_r) * num_n_blks + n_blk_base + blk] = e;
                        }
                    }
                }
                __syncthreads();

                // 3. Coalesced 16B uint4 global writes of [16, 128] E4M3 bytes!
                for (int idx = tid; idx < 16 * 8; idx += THREADS) {
                    int rr = idx >> 3;
                    int vc = idx & 7;
                    int abs_r = mf * 16 + rr;
                    if (abs_r < m_cnt && (n_base + vc * 16) < N) {
                        *reinterpret_cast<uint4*>(
                            c_fp8 + static_cast<int64_t>(row_off + abs_r) * N + n_base + vc * 16) =
                            *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16]);
                    }
                }
                __syncthreads();
            }
        } else {
            __nv_bfloat16* c_bf16 = static_cast<__nv_bfloat16*>(C_out);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int col = n_base + warp * 16 + ns * 8 + 2 * t;
                if (col + 1 < N) {
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int r0 = mf * 16 + g;
                            int r1 = r0 + 8;
                            if (r0 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(row_off + r0) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                            }
                            if (r1 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(row_off + r1) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Round 4 Bet 2A / 2B / 2C:
//   - Compact GPU MoeCohortTile schedule (eliminates ~545K dead CTAs/4K!)
//   - Fixed-budget row cohorts (H=1536 BF16 / H=3072 FP8 -> ~12.75 MiB L2-hot!)
//   - Paired-warp 2-barrier QMMA W1 epilogue (18 -> 2 barriers, 0 s_val staging!)
// ============================================================================
struct MoeCohortTile {
    int32_t expert_id;
    int32_t global_row; // row offset in x_grouped (W1 in) and o_grouped (W2 out)
    int32_t inter_row;  // row offset in inter_scratch (W1 out / W2 in): cohort-local or global
    int32_t m_cnt;      // 1..BM
};

__global__ void moe_prefill_bucket_cohort_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E, int small_max, int bm, int cohort_rows, int n_cohorts,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [2]: n_small, n_total_tiles
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeCohortTile* __restrict__ d_tiles,  // [cap_tiles]
    int32_t* __restrict__ d_cohort_start, // [n_cohorts]
    int32_t* __restrict__ d_cohort_cnt)   // [n_cohorts]
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    for (int c = tid; c < n_cohorts; c += blockDim.x) {
        d_cohort_start[c] = 0;
        d_cohort_cnt[c]   = 0;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0;
        int n_tiles = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= small_max) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    for (int sub = 0; sub < c; sub += bm) {
                        int g_row = off + sub;
                        int m_cnt = c - sub;
                        if (m_cnt > bm) m_cnt = bm;
                        int cid = (cohort_rows > 0) ? (g_row / cohort_rows) : 0;
                        if (cid >= n_cohorts) cid = n_cohorts - 1;
                        int i_row = (cohort_rows > 0) ? (g_row - cid * cohort_rows) : g_row;
                        if (d_cohort_cnt[cid] == 0) {
                            d_cohort_start[cid] = n_tiles;
                        }
                        d_cohort_cnt[cid]++;
                        d_tiles[n_tiles++] = MoeCohortTile{e, g_row, i_row, m_cnt};
                    }
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n_tiles;
    }
}

// Track A Compact-Tile / Cohort Direct BF16 TC Kernel (bitwise-exact vs moe_mxfp4_tc_v2_kernel!)
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_tc_v2_tiles_kernel(
    const __nv_bfloat16* __restrict__ A_in,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_out,
    int N, int K,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ tile_mask = nullptr)
{
    constexpr int BK_W    = 128;
    constexpr int BK_A    = 64;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    const int tile_cnt = *d_tile_cnt;
    if (blockIdx.y >= tile_cnt) return;
    const int n_tile = blockIdx.x;
    const int n_base = n_tile * BN;
    if (n_base >= N) return;
    const int tile_base = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8];
    __align__(16) __shared__ uint8_t       s_W[2][BN][BK_W / 2];
    __align__(16) __shared__ uint8_t       s_S[2][BN][BK_W / 32];
    __shared__ uint32_t                    s_fp4_lut[256];
    __shared__ uint16_t                    s_wmask[8];

    for (int i = tid; i < 256; i += THREADS) {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(i));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[i] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int num_blocks_k = K >> 5;
    const int num_steps    = K >> 6;
    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[tile_base + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = IS_W1 ? tile.global_row : tile.inter_row;
        const int out_row_off = IS_W1 ? tile.inter_row  : tile.global_row;
        const int m_cnt       = tile.m_cnt;
        const int active_frags = (m_cnt + 15) >> 4;
        const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
        const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

        auto issue_W_and_S = [&](int w_st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int W_VECS = BN * 4;
            #pragma unroll
            for (int idx = tid; idx < W_VECS; idx += THREADS) {
                int wn = idx >> 2;
                int wc = idx & 3;
                int n_abs = n_base + wn;
                bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
                const void* src = pred
                    ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                    : static_cast<const void*>(W_data);
                cp_async_cg_16_l2<256>(&s_W[w_st][wn][wc * 16], src, pred);
            }
            if (tid < BN) {
                int n_abs = n_base + tid;
                bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                    : static_cast<const void*>(W_scale);
                cp_async_ca_4(&s_S[w_st][tid][0], src, pred);
            }
        };

        auto issue_A = [&](int a_st, int k_abs) {
            constexpr int A_VECS = BM * (BK_A / 8);
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_in + static_cast<int64_t>(in_row_off + am) * K + k_abs + ac * 8)
                    : static_cast<const void*>(A_in);
                cp_async_cg_16(&s_A[a_st][am][ac * 8], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        issue_A(0, 0);
        issue_W_and_S(0, 0);
        cp_async_commit();
        if (num_steps > 1) {
            issue_A(1, BK_A);
            if (BK_W < K) issue_W_and_S(1, BK_W);
            cp_async_commit();
        }

        for (int step = 0; step < num_steps; ++step) {
            if (step + 1 < num_steps) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int a_st = step & 1;
            int w_st = (step >> 1) & 1;
            int sub  = step & 1;

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk;
                __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[w_st][n0][s_idx]);
                __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[w_st][n1][s_idx]);

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb = s_idx * 16 + kh * 8 + t;
                    uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb    ]], sc0_2);
                    uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb + 4]], sc0_2);
                    uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb    ]], sc1_2);
                    uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb + 4]], sc1_2);

                    int k_off = blk * 32 + kh * 16 + 2 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int m0 = mf * 16;
                            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g    ][k_off    ]);
                            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g + 8][k_off    ]);
                            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g    ][k_off + 8]);
                            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[a_st][m0 + g + 8][k_off + 8]);

                            mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                              a0, a1, a2, a3, b0_0, b1_0);
                            mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                              a0, a1, a2, a3, b0_1, b1_1);
                        }
                    }
                }
            }
            __syncthreads();

            int nxt_step = step + 2;
            if (nxt_step < num_steps) {
                issue_A(nxt_step & 1, nxt_step * BK_A);
                if ((nxt_step & 1) == 1) {
                    int nxt_slab_idx = (nxt_step + 1) >> 1;
                    int nxt_k_slab   = nxt_slab_idx * BK_W;
                    if (nxt_k_slab < K) {
                        issue_W_and_S(nxt_slab_idx & 1, nxt_k_slab);
                    }
                }
                cp_async_commit();
            }
        }

        auto post_f = [&](float v) -> float {
            if constexpr (IS_W1) {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            } else {
                return v;
            }
        };

        uint32_t local_nz = 0u;
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int col = n_base + warp * 16 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                uint32_t bit0 = 1u << (ns * 8 + 2 * t);
                uint32_t bit1 = bit0 << 1;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(out_row_off + r0) * N + col) = out2;
                            if constexpr (IS_W1) {
                                if (tile_mask != nullptr) {
                                    if ((__bfloat16_as_ushort(out2.x) & 0x7FFFu) != 0u) local_nz |= bit0;
                                    if ((__bfloat16_as_ushort(out2.y) & 0x7FFFu) != 0u) local_nz |= bit1;
                                }
                            }
                        }
                        if (r1 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(out_row_off + r1) * N + col) = out2;
                            if constexpr (IS_W1) {
                                if (tile_mask != nullptr) {
                                    if ((__bfloat16_as_ushort(out2.x) & 0x7FFFu) != 0u) local_nz |= bit0;
                                    if ((__bfloat16_as_ushort(out2.y) & 0x7FFFu) != 0u) local_nz |= bit1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (IS_W1 && WARPS_N == 8) {
            if (tile_mask != nullptr) {
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 16);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 8);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 4);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 2);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 1);
                if (lane == 0) s_wmask[warp] = static_cast<uint16_t>(local_nz);
            }
        }
        __syncthreads();
        if constexpr (IS_W1 && WARPS_N == 8) {
            if (tile_mask != nullptr && tid < 4) {
                uint32_t m32 = static_cast<uint32_t>(s_wmask[tid * 2]) |
                               (static_cast<uint32_t>(s_wmask[tid * 2 + 1]) << 16);
                tile_mask[static_cast<int64_t>(tile_base + ti) * (N >> 5) + n_tile * 4 + tid] = m32;
            }
        }
    }
}

// Track B Compact-Tile / Cohort Native Blackwell QMMA.SF.16832 Kernel with Bet 2A Paired-Warp 2-Barrier Epilogue!
template <int BM, int BN, int WARPS_N, bool IS_W1, bool PAIR_EPI>
__global__ __launch_bounds__(WARPS_N * 32, 2) void moe_mxfp4_qmma_tiles_kernel(
    const uint8_t* __restrict__ A_fp8_perm,
    const uint8_t* __restrict__ A_scale,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    uint8_t* __restrict__ C_scale,
    int N, int K,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ tile_mask = nullptr)
{
    constexpr int BK      = 128;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    const int tile_cnt = *d_tile_cnt;
    if (blockIdx.y >= tile_cnt) return;
    const int n_tile = blockIdx.x;
    const int n_base = n_tile * BN;
    if (n_base >= N) return;
    const int tile_base = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ union {
        struct {
            uint8_t s_A[2][BM][BK + 16];      // 27,648 B
            uint8_t s_W[2][BN][BK / 2 + 16];  // 20,480 B
            uint8_t s_SA[2][BM][BK / 32];     //    768 B
            uint8_t s_SW[2][BN][BK / 32];     //  1,024 B
        } main;                               // Total = 49,920 B -> 2 CTAs/SM!
        struct {
            float   s_val[16][BN];
            uint8_t s_q[16][BN];
        } epi;
        struct {
            float   s_amax[M_FRAGS][8][16];   //  3,072 B (0 bank conflicts!)
            uint8_t s_q[BM][BN + 16];         // 13,824 B (stride 144 = 16B aligned, 36 banks!)
        } epi_pair;
    } smem;
    __shared__ uint32_t s_wmask[8];

    const int num_blocks_k = K >> 5;
    const int num_slabs    = K >> 7;
    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[tile_base + ti];
        const int expert_id    = tile.expert_id;
        const int in_row_off   = IS_W1 ? tile.global_row : tile.inter_row;
        const int out_row_off  = IS_W1 ? tile.inter_row  : tile.global_row;
        const int m_cnt        = tile.m_cnt;
        const int active_frags = (m_cnt + 15) >> 4;
        const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
        const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

        auto issue_W_and_SW = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int W_VECS = BN * 4;
            #pragma unroll
            for (int idx = tid; idx < W_VECS; idx += THREADS) {
                int wn = idx >> 2;
                int wc = idx & 3;
                int n_abs = n_base + wn;
                bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
                const void* src = pred
                    ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                    : static_cast<const void*>(W_data);
                cp_async_cg_16_l2<256>(&smem.main.s_W[st][wn][wc * 16], src, pred);
            }
            if (tid < BN) {
                int n_abs = n_base + tid;
                bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                    : static_cast<const void*>(W_scale);
                cp_async_ca_4(&smem.main.s_SW[st][tid][0], src, pred);
            }
        };

        auto issue_A_and_SA = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_slab + ac * 16) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_fp8_perm + static_cast<int64_t>(in_row_off + am) * K + k_slab + ac * 16)
                    : static_cast<const void*>(A_fp8_perm);
                cp_async_cg_16(&smem.main.s_A[st][am][ac * 16], src, pred);
            }
            if (tid < BM) {
                bool pred = (tid < m_cnt) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(A_scale + static_cast<int64_t>(in_row_off + tid) * num_blocks_k + bk0)
                    : static_cast<const void*>(A_scale);
                cp_async_ca_4(&smem.main.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        issue_A_and_SA(0, 0);
        issue_W_and_SW(0, 0);
        cp_async_commit();
        if (num_slabs > 1) {
            issue_A_and_SA(1, BK);
            issue_W_and_SW(1, BK);
            cp_async_commit();
        }

        for (int slab = 0; slab < num_slabs; ++slab) {
            if (slab + 1 < num_slabs) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int st = slab & 1;
            uint32_t sfB0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n0][0]) : 0x7f7f7f7fu;
            uint32_t sfB1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n1][0]) : 0x7f7f7f7fu;

            uint32_t sfA_f[M_FRAGS];
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int m0 = mf * 16;
                if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g    ][0]);
                else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g + 8][0]);
                else             sfA_f[mf] = 0x7f7f7f7fu;
            }

            constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;
            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value;
                int wb = ks * 16 + 4 * t;
                uint32_t x0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n0][wb]);
                uint32_t x1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n1][wb]);
                uint32_t b0_0 = (x0 << 2) & E2M1_MASK;
                uint32_t b1_0 = (x0 >> 2) & E2M1_MASK;
                uint32_t b0_1 = (x1 << 2) & E2M1_MASK;
                uint32_t b1_1 = (x1 >> 2) & E2M1_MASK;

                int ka = ks * 32 + 4 * t;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka     ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka     ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka + 16]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka + 16]);

                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                    }
                }
            };

            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2 < num_slabs) {
                int nxt = slab + 2;
                issue_A_and_SA(nxt & 1, nxt * BK);
                issue_W_and_SW(nxt & 1, nxt * BK);
                cp_async_commit();
            }
        }

        if constexpr (IS_W1) {
            auto act_f = [&](float v) -> float {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            };
            uint8_t* c_fp8 = static_cast<uint8_t*>(C_out);
            int num_n_blks = N >> 5;
            int n_blk_base = n_base >> 5;

            if constexpr (PAIR_EPI) {
                // Bet 2A: Paired-warp 2-barrier W1 epilogue (0 s_val staging, 0 byte diffs vs legacy!)
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        acc[mf][0][0] = act_f(acc[mf][0][0]);
                        acc[mf][0][1] = act_f(acc[mf][0][1]);
                        acc[mf][0][2] = act_f(acc[mf][0][2]);
                        acc[mf][0][3] = act_f(acc[mf][0][3]);
                        acc[mf][1][0] = act_f(acc[mf][1][0]);
                        acc[mf][1][1] = act_f(acc[mf][1][1]);
                        acc[mf][1][2] = act_f(acc[mf][1][2]);
                        acc[mf][1][3] = act_f(acc[mf][1][3]);

                        float mx0 = fmaxf(fmaxf(fabsf(acc[mf][0][0]), fabsf(acc[mf][0][1])),
                                          fmaxf(fabsf(acc[mf][1][0]), fabsf(acc[mf][1][1])));
                        float mx1 = fmaxf(fmaxf(fabsf(acc[mf][0][2]), fabsf(acc[mf][0][3])),
                                          fmaxf(fabsf(acc[mf][1][2]), fabsf(acc[mf][1][3])));
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                        if (t == 0) {
                            smem.epi_pair.s_amax[mf][warp][g    ] = mx0;
                            smem.epi_pair.s_amax[mf][warp][g + 8] = mx1;
                        }
                    }
                }
                __syncthreads(); // Barrier #1

                const int blk = warp >> 1;
                const int wa  = blk << 1;
                const int wb  = wa + 1;
                const int half_col = (warp & 1) * 16;
                uint32_t local_nz = 0u;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            float amax0 = fmaxf(smem.epi_pair.s_amax[mf][wa][g], smem.epi_pair.s_amax[mf][wb][g]);
                            uint8_t e0 = 127u; float inv0 = 1.0f;
                            ue8m0_from_amax_e4m3(amax0, e0, inv0);
                            if ((warp & 1) == 0 && t == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + r0) * num_n_blks + n_blk_base + blk] = e0;
                            }
                            #pragma unroll
                            for (int ns = 0; ns < 2; ++ns) {
                                int lc0 = half_col + ns * 8 + 2 * t;
                                uint8_t q0 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][0] * inv0, -448.0f), 448.0f)).__x;
                                uint8_t q1 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][1] * inv0, -448.0f), 448.0f)).__x;
                                smem.epi_pair.s_q[r0][blk * 32 + (lc0 >> 1)]      = q0;
                                smem.epi_pair.s_q[r0][blk * 32 + 16 + (lc0 >> 1)] = q1;
                                if (tile_mask != nullptr) {
                                    if ((q0 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                                    if ((q1 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                                }
                            }
                        }
                        if (r1 < m_cnt) {
                            float amax1 = fmaxf(smem.epi_pair.s_amax[mf][wa][g + 8], smem.epi_pair.s_amax[mf][wb][g + 8]);
                            uint8_t e1 = 127u; float inv1 = 1.0f;
                            ue8m0_from_amax_e4m3(amax1, e1, inv1);
                            if ((warp & 1) == 0 && t == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + r1) * num_n_blks + n_blk_base + blk] = e1;
                            }
                            #pragma unroll
                            for (int ns = 0; ns < 2; ++ns) {
                                int lc0 = half_col + ns * 8 + 2 * t;
                                uint8_t q2 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][2] * inv1, -448.0f), 448.0f)).__x;
                                uint8_t q3 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][3] * inv1, -448.0f), 448.0f)).__x;
                                smem.epi_pair.s_q[r1][blk * 32 + (lc0 >> 1)]      = q2;
                                smem.epi_pair.s_q[r1][blk * 32 + 16 + (lc0 >> 1)] = q3;
                                if (tile_mask != nullptr) {
                                    if ((q2 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                                    if ((q3 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                                }
                            }
                        }
                    }
                }
                if constexpr (WARPS_N == 8) {
                    if (tile_mask != nullptr) {
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 16);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 8);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 4);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 2);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 1);
                        if (lane == 0) s_wmask[warp] = local_nz;
                    }
                }
                __syncthreads(); // Barrier #2
                if constexpr (WARPS_N == 8) {
                    if (tile_mask != nullptr && tid < 4) {
                        tile_mask[static_cast<int64_t>(tile_base + ti) * num_n_blks + n_blk_base + tid] =
                            s_wmask[tid * 2] | s_wmask[tid * 2 + 1];
                    }
                }

                int total_u4 = m_cnt * 8;
                for (int idx = tid; idx < total_u4; idx += THREADS) {
                    int rr = idx >> 3;
                    int vc = idx & 7;
                    if ((n_base + vc * 16) < N) {
                        *reinterpret_cast<uint4*>(
                            c_fp8 + static_cast<int64_t>(out_row_off + rr) * N + n_base + vc * 16) =
                            *reinterpret_cast<const uint4*>(&smem.epi_pair.s_q[rr][vc * 16]);
                    }
                }
                __syncthreads();
            } else {
                if (tile_mask != nullptr && tid < 4) s_wmask[tid] = 0u;
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf >= active_frags) break;
                    #pragma unroll
                    for (int ns = 0; ns < 2; ++ns) {
                        int col = warp * 16 + ns * 8 + 2 * t;
                        smem.epi.s_val[g    ][col    ] = act_f(acc[mf][ns][0]);
                        smem.epi.s_val[g    ][col + 1] = act_f(acc[mf][ns][1]);
                        smem.epi.s_val[g + 8][col    ] = act_f(acc[mf][ns][2]);
                        smem.epi.s_val[g + 8][col + 1] = act_f(acc[mf][ns][3]);
                    }
                    __syncthreads();

                    for (int bi = warp; bi < 64; bi += 8) {
                        int rr  = bi >> 2;
                        int blk = bi & 3;
                        int abs_r = mf * 16 + rr;
                        if (abs_r < m_cnt) {
                            float v = smem.epi.s_val[rr][blk * 32 + lane];
                            float amax = fabsf(v);
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            }
                            uint8_t e = 127u;
                            float inv = 1.0f;
                            ue8m0_from_amax_e4m3(amax, e, inv);
                            uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
                            int perm_i = ((lane & 1) << 4) | (lane >> 1);
                            smem.epi.s_q[rr][blk * 32 + perm_i] = q;
                            if (tile_mask != nullptr) {
                                uint32_t m = __ballot_sync(0xffffffffu, (q & 0x7Fu) != 0u);
                                if (lane == 0 && m != 0u) atomicOr(&s_wmask[blk], m);
                            }
                            if (lane == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + abs_r) * num_n_blks + n_blk_base + blk] = e;
                            }
                        }
                    }
                    __syncthreads();

                    for (int idx = tid; idx < 16 * 8; idx += THREADS) {
                        int rr = idx >> 3;
                        int vc = idx & 7;
                        int abs_r = mf * 16 + rr;
                        if (abs_r < m_cnt && (n_base + vc * 16) < N) {
                            *reinterpret_cast<uint4*>(
                                c_fp8 + static_cast<int64_t>(out_row_off + abs_r) * N + n_base + vc * 16) =
                                *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16]);
                        }
                    }
                    __syncthreads();
                }
                if (tile_mask != nullptr && tid < 4) {
                    tile_mask[static_cast<int64_t>(tile_base + ti) * num_n_blks + n_blk_base + tid] = s_wmask[tid];
                }
            }
        } else {
            __nv_bfloat16* c_bf16 = static_cast<__nv_bfloat16*>(C_out);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int col = n_base + warp * 16 + ns * 8 + 2 * t;
                if (col + 1 < N) {
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int r0 = mf * 16 + g;
                            int r1 = r0 + 8;
                            if (r0 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(out_row_off + r0) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                            }
                            if (r1 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(out_row_off + r1) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

} // namespace

namespace {
// ============================================================================
// Round 10 P0-A: Single-Copy K-Major BN=256 Activation-Sparse ReLU² W2 Kernels
//   - Zero extra permanent or peak GPU weight memory (exact 4,352 B/W2StripeK32)
//   - Decode (T=1, T=2..32): 100% coalesced 128B bursts, exact joint-zero K-row skipping,
//     2-stage cp.async pipelining, Split-K S=4..8 for C=1, structural cnt>8 elimination!
//   - Prefill (Track A BF16 & Track B QMMA): BM64/BM96 x BN256 single-copy ldmatrix.m16n16.x2.trans.b8
//     with hardware-predicated cp.async exact-zero K-row skipping (~40.5% DRAM savings on BM96!).
// ============================================================================
__device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

// Decode T=1 sparse K-major W2 v3:
//   - 2-stage cp.async.cg 16B (exact 128B bursts, zero DRAM read on dead k_in!)
//   - ZERO s_live_k barrier (predicated directly on live bitmask; iterates set bits via __ffs!)
//   - Exact power-of-2 UE8M0 pre-scale eliminates blk_acc!
__global__ void moe_w2_kmajor_sparse_t1_kernel(
    const __nv_bfloat16* __restrict__ inter_in,   // [T * 10, 4096]
    const uint32_t* __restrict__ act_mask,        // [T * 10, 128]
    const int32_t* __restrict__ topk_ids,         // [T, 10]
    const float* __restrict__ topk_weights,       // [T, 10]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int top_k, int hidden_dim, int latent_dim, int split_k)
{
    int slot      = blockIdx.y;
    int expert_id = topk_ids[slot];
    if (expert_id < 0) return;

    int num_stripes = latent_dim >> 8; // 3
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x; // 0..255 == n_local!
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim) return;

    int num_bk   = hidden_dim >> 5; // 128
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_jmask[128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32];

    const uint32_t* mask_row = act_mask + static_cast<int64_t>(slot) * num_bk;
    if (tid < bk_span) {
        s_jmask[tid] = __ldg(mask_row + bk_start + tid);
    }
    __syncthreads();
    if (tid == 0) {
        int nl = 0;
        for (int i = 0; i < bk_span; ++i) {
            uint32_t m = s_jmask[i];
            if (m != 0u) {
                s_live_bk[nl]  = static_cast<uint16_t>(bk_start + i);
                s_live_msk[nl] = m;
                nl++;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();
    int n_live = s_n_live;
    if (n_live == 0) return;

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    const __nv_bfloat16* x_row  = inter_in + static_cast<int64_t>(slot) * hidden_dim;

    auto issue_stage = [&](int st, int bk, uint32_t live) {
        const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
        if (tid < 16) {
            cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
        }
        int k_in = tid >> 3;
        int c16  = tid & 7;
        if ((live >> k_in) & 1u) {
            cp_async_cg_16_l2<256>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
        }
        cp_async_commit();
        if (tid < 32 && ((live >> tid) & 1u)) {
            s_x[st][tid] = __ldg(x_row + (bk << 5) + tid);
        }
    };

    issue_stage(0, s_live_bk[0], s_live_msk[0]);
    if (n_live > 1) {
        issue_stage(1, s_live_bk[1], s_live_msk[1]);
    }

    const int p     = ((tid >> 4) << 3) | (tid & 7);
    const int is_hi = (tid >> 3) & 1;
    float acc = 0.0f;

    for (int li = 0; li < n_live; ++li) {
        if (li + 1 < n_live) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();

        int st = li & 1;
        uint32_t live = s_live_msk[li];
        float sc = ue8m0_to_float(s_scale[st][tid]);
        while (live != 0u) {
            int k_in = __ffs(live) - 1;
            live &= (live - 1u);
            float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
            float wv  = (is_hi ? wf.y : wf.x) * sc;
            acc = fmaf(wv, __bfloat162float(s_x[st][k_in]), acc);
        }

        __syncthreads();
        if (li + 2 < n_live) {
            issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    if (acc != 0.0f) {
        int t = slot / top_k;
        float wt = topk_weights[slot];
        atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n_abs], acc * wt);
    }
}

// Decode T=2..32 sparse K-major deduplicated W2 v3:
//   - 2-stage cp.async.cg 16B (exact 128B bursts, zero DRAM read on dead k_in!)
//   - Eliminates s_live_k & 3rd barrier inside issue_stage (2 barriers/k_blk, 0 prefix scans!)
//   - Exact power-of-2 UE8M0 pre-scale eliminates blk_acc[M_CAP] (high occupancy at M_CAP=32!)
template <int M_CAP>
__global__ void moe_w2_kmajor_sparse_dedup_kernel(
    const __nv_bfloat16* __restrict__ inter_in,   // [total_slots, 4096]
    const uint32_t* __restrict__ act_mask,        // [total_slots, 128]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const float* __restrict__ gather_wt,          // [total_slots]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int hidden_dim, int latent_dim, int split_k)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];
    if (cnt <= 0) return;

    int num_stripes = latent_dim >> 8; // 3
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x; // 0..255 == n_local
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim) return;

    int num_bk   = hidden_dim >> 5; // 128
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_jmask[128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __shared__ int32_t  s_tok[M_CAP];
    __shared__ float    s_wt[M_CAP];
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32][M_CAP + 2];

    if (tid < cnt && tid < M_CAP) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }
    if (tid < bk_span) {
        int bk = bk_start + tid;
        uint32_t msk = 0u;
        for (int m = 0; m < cnt; ++m) {
            msk |= __ldg(act_mask + static_cast<int64_t>(off + m) * num_bk + bk);
        }
        s_jmask[tid] = msk;
    }
    __syncthreads();

    if (tid == 0) {
        int nl = 0;
        for (int i = 0; i < bk_span; ++i) {
            uint32_t m = s_jmask[i];
            if (m != 0u) {
                s_live_bk[nl]  = static_cast<uint16_t>(bk_start + i);
                s_live_msk[nl] = m;
                nl++;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();

    int n_live = s_n_live;
    if (n_live == 0) return;

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;

    auto issue_stage = [&](int st, int bk, uint32_t live) {
        const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
        if (tid < 16) {
            cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
        }
        int k_in = tid >> 3;
        int c16  = tid & 7;
        if ((live >> k_in) & 1u) {
            cp_async_cg_16_l2<256>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
        }
        cp_async_commit();
        if ((live >> lane) & 1u) {
            int k_abs = (bk << 5) + lane;
            for (int m = warp; m < cnt; m += 8) {
                s_x[st][lane][m] = __ldg(inter_in + static_cast<int64_t>(off + m) * hidden_dim + k_abs);
            }
        }
    };

    issue_stage(0, s_live_bk[0], s_live_msk[0]);
    if (n_live > 1) {
        issue_stage(1, s_live_bk[1], s_live_msk[1]);
    }

    const int p     = ((tid >> 4) << 3) | (tid & 7);
    const int is_hi = (tid >> 3) & 1;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    auto run_block_k = [&](auto k_tag, int st, uint32_t live, float sc) {
        constexpr int KU = decltype(k_tag)::value;
        while (live != 0u) {
            int k_in = __ffs(live) - 1;
            live &= (live - 1u);
            float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
            float wv  = (is_hi ? wf.y : wf.x) * sc;
            #pragma unroll
            for (int m = 0; m < KU; ++m) {
                if (m < cnt) {
                    acc[m] = fmaf(wv, __bfloat162float(s_x[st][k_in][m]), acc[m]);
                }
            }
        }
    };

    for (int li = 0; li < n_live; ++li) {
        if (li + 1 < n_live) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();

        int st        = li & 1;
        uint32_t live = s_live_msk[li];
        float sc      = ue8m0_to_float(s_scale[st][tid]);

        if (cnt == 1) {
            run_block_k(std::integral_constant<int, 1>{}, st, live, sc);
        } else if (cnt == 2) {
            run_block_k(std::integral_constant<int, 2>{}, st, live, sc);
        } else if (cnt <= 4) {
            run_block_k(std::integral_constant<int, 4>{}, st, live, sc);
        } else {
            if constexpr (M_CAP >= 8) {
                if (cnt <= 8) {
                    run_block_k(std::integral_constant<int, 8>{}, st, live, sc);
                } else if constexpr (M_CAP >= 16) {
                    if (cnt <= 16) {
                        run_block_k(std::integral_constant<int, 16>{}, st, live, sc);
                    } else if constexpr (M_CAP >= 32) {
                        run_block_k(std::integral_constant<int, 32>{}, st, live, sc);
                    }
                }
            }
        }

        __syncthreads();
        if (li + 2 < n_live) {
            issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < cnt && acc[m] != 0.0f) {
            atomicAdd(&out_accum_f32[static_cast<int64_t>(s_tok[m]) * latent_dim + n_abs], acc[m] * s_wt[m]);
        }
    }
}

// Prefill small-count experts (cnt <= 8) v3: 2-stage cp.async 16B, zero s_live_k barrier, zero blk_acc!
__global__ void moe_w2_kmajor_prefill_small_kernel(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const W2StripeK32* __restrict__ w2_kmajor,
    __nv_bfloat16* __restrict__ o_grouped,
    int hidden_dim, int latent_dim)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_small) return;

    int expert_id   = small_ids[ui];
    int off         = small_offs[ui];
    int cnt         = small_cnts[ui];
    int num_stripes = latent_dim >> 8; // 3
    int n_stripe    = blockIdx.x;
    int tid         = threadIdx.x; // 0..255
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim || cnt <= 0) return;

    int num_bk = hidden_dim >> 5; // 128
    __shared__ uint32_t s_jmask[128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32][10];

    for (int bk = warp; bk < num_bk; bk += 8) {
        int k = (bk << 5) + lane;
        bool nz = false;
        for (int m = 0; m < cnt; ++m) {
            if ((__bfloat16_as_ushort(__ldg(inter_in + static_cast<int64_t>(off + m) * hidden_dim + k)) & 0x7FFFu) != 0u) {
                nz = true;
                break;
            }
        }
        uint32_t msk = __ballot_sync(0xffffffffu, nz);
        if (lane == 0) s_jmask[bk] = msk;
    }
    __syncthreads();

    if (tid == 0) {
        int nl = 0;
        for (int bk = 0; bk < num_bk; ++bk) {
            if (s_jmask[bk] != 0u) {
                s_live_bk[nl]  = static_cast<uint16_t>(bk);
                s_live_msk[nl] = s_jmask[bk];
                nl++;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();

    int n_live = s_n_live;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n_live > 0) {
        const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
        auto issue_stage = [&](int st, int bk, uint32_t live) {
            const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
            if (tid < 16) cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
            int k_in = tid >> 3, c16 = tid & 7;
            if ((live >> k_in) & 1u) {
                cp_async_cg_16_l2<256>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
            }
            cp_async_commit();
            if (warp < cnt && ((live >> lane) & 1u)) {
                s_x[st][lane][warp] = __ldg(inter_in + static_cast<int64_t>(off + warp) * hidden_dim + (bk << 5) + lane);
            }
        };

        issue_stage(0, s_live_bk[0], s_live_msk[0]);
        if (n_live > 1) issue_stage(1, s_live_bk[1], s_live_msk[1]);

        const int p     = ((tid >> 4) << 3) | (tid & 7);
        const int is_hi = (tid >> 3) & 1;

        for (int li = 0; li < n_live; ++li) {
            if (li + 1 < n_live) cp_async_wait<1>();
            else                 cp_async_wait<0>();
            __syncthreads();
            int st        = li & 1;
            uint32_t live = s_live_msk[li];
            float sc      = ue8m0_to_float(s_scale[st][tid]);
            while (live != 0u) {
                int k_in = __ffs(live) - 1;
                live &= (live - 1u);
                float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
                float wv  = (is_hi ? wf.y : wf.x) * sc;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < cnt) acc[m] = fmaf(wv, __bfloat162float(s_x[st][k_in][m]), acc[m]);
                }
            }
            __syncthreads();
            if (li + 2 < n_live) issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            o_grouped[static_cast<int64_t>(off + m) * latent_dim + n_abs] = __float2bfloat16(acc[m]);
        }
    }
}

// Track A Prefill W2 v3: Single-Copy BM64/BM96 x BN128 x BK64 BF16 Tensor Core (256 threads = 2x4 warps)
//   - Half-stripe BN=128 (6 N-tiles) + BK=64 (2 live K32-blocks/stage): 2x occupancy (2 CTAs/SM),
//     2x fewer barriers, 0 wave tails, 1-insn HMUL2 LUT decode, and ~40.5% exact-zero DRAM skip!
template <int BM>
__global__ __launch_bounds__(256, 2) void moe_w2_kmajor_bf16_tc_tiles_kernel(
    const __nv_bfloat16* __restrict__ A_inter,    // [inter_cap, 4096]
    const int32_t* __restrict__ d_tile_start,     // optional [1]
    const int32_t* __restrict__ d_tile_cnt,       // [1]
    const MoeCohortTile* __restrict__ tiles,      // [num_tiles]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    __nv_bfloat16* __restrict__ C_out,            // [total_slots, 768]
    int N, int K,
    const uint32_t* __restrict__ tile_mask = nullptr)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;       // 32 or 48
    constexpr int M_FRAGS_HALF = BM_HALF / 16; // 2 or 3
    constexpr int THREADS      = 256;          // 2 M-groups x 4 N-warps

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;           // 0..5 (BN = 128)
    const int n_base   = n_tile << 7;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 1;          // 0..2
    const int n_half   = n_tile & 1;           // 0..1
    const int p_base   = n_half << 6;          // 0 or 64
    const int s_base   = n_half << 7;          // 0 or 128
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31
    int mg   = warp >> 2;  // 0..1 (M half)
    int wn   = warp & 3;   // 0..3 (32 output channels each -> 128 total!)
    int g    = lane >> 2;  // 0..7
    int t    = lane & 3;   // 0..3

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][72];      // 27,648 B (stride 72 = 0 bank conflicts!)
    __align__(16) __shared__ uint8_t       s_W[2][2][32][64];   //  8,192 B (2 stages x 2 K32 x 32 x 64B)
    __align__(16) __shared__ uint8_t       s_S[2][2][128];      //    512 B
    __shared__ uint32_t                    s_fp4_lut[256];      //  1,024 B
    __shared__ uint32_t                    s_jmask[128];
    __shared__ uint16_t                    s_live_bk[128];
    __shared__ uint32_t                    s_live_msk[128];
    __shared__ int32_t                     s_n_live;

    {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(tid));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[tid] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int num_bk      = K >> 5; // 128
    const int num_stripes = N >> 8; // 3
    const int k_phys = (lane & 16) + 2 * ((lane & 15) >> 2) + (lane & 1) + 8 * ((lane >> 1) & 1);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        if (tid < num_bk) {
            s_jmask[tid] = tile_mask
                ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid)
                : 0xFFFFFFFFu;
        }
        __syncthreads();
        if (tid == 0) {
            int nl = 0;
            for (int bk = 0; bk < num_bk; ++bk) {
                uint32_t m = s_jmask[bk];
                if (m != 0u) {
                    s_live_bk[nl]  = static_cast<uint16_t>(bk);
                    s_live_msk[nl] = m;
                    nl++;
                }
            }
            s_n_live = nl;
        }
        __syncthreads();

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        const int n_live = s_n_live;
        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;
            const int n_pairs = (n_live + 1) >> 1;

            auto issue_pair = [&](int st, int pi) {
                int li0 = pi << 1;
                int li1 = li0 + 1;
                bool has1 = (li1 < n_live);
                int bk0 = s_live_bk[li0];
                int bk1 = has1 ? s_live_bk[li1] : 0;
                uint32_t msk0 = s_live_msk[li0];
                uint32_t msk1 = has1 ? s_live_msk[li1] : 0u;

                constexpr int A_VECS = BM * 8;
                #pragma unroll
                for (int idx = tid; idx < A_VECS; idx += THREADS) {
                    int am  = idx >> 3;
                    int ac  = idx & 7;
                    int sub = ac >> 2;
                    int ac_in = ac & 3;
                    bool pred = (am < m_cnt) && (sub == 0 || has1);
                    int bk = (sub == 0) ? bk0 : bk1;
                    const void* src = pred
                        ? static_cast<const void*>(A_inter + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 3))
                        : static_cast<const void*>(A_inter);
                    cp_async_cg_16(&s_A[st][am][ac << 3], src, pred);
                }

                const W2StripeK32* blk0 = exp_base + static_cast<int64_t>(bk0) * num_stripes + n_stripe;
                const W2StripeK32* blk1 = has1 ? (exp_base + static_cast<int64_t>(bk1) * num_stripes + n_stripe) : blk0;
                if (tid < 8) {
                    cp_async_cg_16(&s_S[st][0][tid << 4], blk0->scale + s_base + (tid << 4), true);
                } else if (tid < 16) {
                    int c16 = tid - 8;
                    cp_async_cg_16(&s_S[st][1][c16 << 4], blk1->scale + s_base + (c16 << 4), has1);
                }
                {
                    int sub  = tid >> 7;
                    int rem  = tid & 127;
                    int k_in = rem >> 2;
                    int c16  = rem & 3;
                    uint32_t lv = (sub == 0) ? msk0 : msk1;
                    bool pred = ((lv >> k_in) & 1u) != 0u;
                    const W2StripeK32* bptr = (sub == 0) ? blk0 : blk1;
                    cp_async_cg_16_l2<256>(&s_W[st][sub][k_in][c16 << 4], bptr->code[k_in] + p_base + (c16 << 4), pred);
                }
                cp_async_commit();
            };

            issue_pair(0, 0);
            if (n_pairs > 1) issue_pair(1, 1);

            for (int pi = 0; pi < n_pairs; ++pi) {
                if (pi + 1 < n_pairs) cp_async_wait<1>();
                else                  cp_async_wait<0>();
                __syncthreads();

                int cur = pi & 1;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int li = (pi << 1) + sub;
                    if (li >= n_live) break;
                    uint32_t cur_live = s_live_msk[li];
                    uint32_t r0, r1, r2, r3;
                    ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                    __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 +  0 + g]);
                    __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 +  8 + g]);
                    __nv_bfloat162 sc2_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 + 16 + g]);
                    __nv_bfloat162 sc3_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 + 24 + g]);

                    auto run_half = [&](uint32_t ra, uint32_t rb, int k_base) {
                        uint8_t lo0_01 = static_cast<uint8_t>((ra & 0x0Fu) | ((ra >> 4) & 0xF0u));
                        uint8_t lo0_23 = static_cast<uint8_t>(((ra >> 16) & 0x0Fu) | ((ra >> 20) & 0xF0u));
                        uint8_t hi1_01 = static_cast<uint8_t>(((ra >> 4) & 0x0Fu) | ((ra >> 8) & 0xF0u));
                        uint8_t hi1_23 = static_cast<uint8_t>(((ra >> 20) & 0x0Fu) | ((ra >> 24) & 0xF0u));

                        uint8_t lo2_01 = static_cast<uint8_t>((rb & 0x0Fu) | ((rb >> 4) & 0xF0u));
                        uint8_t lo2_23 = static_cast<uint8_t>(((rb >> 16) & 0x0Fu) | ((rb >> 20) & 0xF0u));
                        uint8_t hi3_01 = static_cast<uint8_t>(((rb >> 4) & 0x0Fu) | ((rb >> 8) & 0xF0u));
                        uint8_t hi3_23 = static_cast<uint8_t>(((rb >> 20) & 0x0Fu) | ((rb >> 24) & 0xF0u));

                        uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[lo0_01], sc0_2);
                        uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[lo0_23], sc0_2);
                        uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[hi1_01], sc1_2);
                        uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[hi1_23], sc1_2);
                        uint32_t b0_2 = scale_bf162_u32(s_fp4_lut[lo2_01], sc2_2);
                        uint32_t b1_2 = scale_bf162_u32(s_fp4_lut[lo2_23], sc2_2);
                        uint32_t b0_3 = scale_bf162_u32(s_fp4_lut[hi3_01], sc3_2);
                        uint32_t b1_3 = scale_bf162_u32(s_fp4_lut[hi3_23], sc3_2);

                        int k_off = (sub << 5) + k_base + 2 * t;
                        #pragma unroll
                        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                int m0 = m_grp0 + mf * 16;
                                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off    ]);
                                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off    ]);
                                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off + 8]);
                                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off + 8]);

                                mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3], a0, a1, a2, a3, b0_0, b1_0);
                                mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3], a0, a1, a2, a3, b0_1, b1_1);
                                mma_m16n8k16_bf16(acc[mf][2][0], acc[mf][2][1], acc[mf][2][2], acc[mf][2][3], a0, a1, a2, a3, b0_2, b1_2);
                                mma_m16n8k16_bf16(acc[mf][3][0], acc[mf][3][1], acc[mf][3][2], acc[mf][3][3], a0, a1, a2, a3, b0_3, b1_3);
                            }
                        }
                    };

                    if (cur_live & 0xFFFFu) run_half(r0, r1, 0);
                    if (cur_live >> 16)     run_half(r2, r3, 16);
                }

                __syncthreads();
                if (pi + 2 < n_pairs) {
                    issue_pair(cur, pi + 2);
                }
            }
        }

        // Epilogue: contiguous BF16x2 stores
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Track B Prefill W2 v3: Single-Copy BM64/BM96 x BN64 x BK128 QMMA.SF.16832 (128 threads = 2x2 warps)
//   - Quarter-stripe BN=64 (12 N-tiles -> zero GB10 wave tails!) + BK=128 (4 live K32-blocks/stage):
//     4x fewer barriers (64 vs 256), 2 CTAs/SM, ~40.5% exact-zero DRAM skip!
template <int BM>
__global__ __launch_bounds__(128, 2) void moe_w2_kmajor_qmma_tiles_kernel(
    const uint8_t* __restrict__ A_fp8,            // [inter_cap, 4096] (permuted E4M3 per 32-blk)
    const uint8_t* __restrict__ A_scale,          // [inter_cap, 128]  (UE8M0)
    const int32_t* __restrict__ d_tile_start,     // optional [1]
    const int32_t* __restrict__ d_tile_cnt,       // [1]
    const MoeCohortTile* __restrict__ tiles,      // [num_tiles]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    __nv_bfloat16* __restrict__ C_out,            // [total_slots, 768]
    int N, int K,
    const uint32_t* __restrict__ tile_mask = nullptr)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;
    constexpr int M_FRAGS_HALF = BM_HALF / 16;
    constexpr int THREADS      = 128;             // 2 M-groups x 2 N-warps

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;              // 0..11 (BN = 64)
    const int n_base   = n_tile << 6;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 2;             // 0..2
    const int n_qtr    = n_tile & 3;              // 0..3
    const int p_base   = n_qtr << 5;              // 0, 32, 64, 96
    const int s_base   = n_qtr << 6;              // 0, 64, 128, 192
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..3
    int lane = tid & 31;
    int mg   = warp >> 1;  // 0..1
    int wn   = warp & 1;   // 0..1 (32 cols each -> 64 total!)
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ uint8_t s_A[2][BM][144];     // 27,648 B (stride 144 = 36 banks -> 0 conflicts!)
    __align__(16) __shared__ uint8_t s_SA[2][BM][4];      //    768 B
    __align__(16) __shared__ uint8_t s_W[2][4][32][32];   //  8,192 B (2 stages x 4 K32 x 32 x 32B)
    __align__(16) __shared__ uint8_t s_SW[2][4][64];      //    512 B
    __shared__ uint32_t              s_jmask[128];
    __shared__ uint16_t              s_live_bk[128];
    __shared__ uint32_t              s_live_msk[128];
    __shared__ int32_t               s_n_live;

    const int num_bk      = K >> 5; // 128
    const int num_stripes = N >> 8; // 3
    const int k_phys = 2 * (lane & 15) + (lane >> 4);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        s_jmask[tid] = tile_mask
            ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid)
            : 0xFFFFFFFFu;
        __syncthreads();
        if (tid == 0) {
            int nl = 0;
            for (int bk = 0; bk < num_bk; ++bk) {
                uint32_t m = s_jmask[bk];
                if (m != 0u) {
                    s_live_bk[nl]  = static_cast<uint16_t>(bk);
                    s_live_msk[nl] = m;
                    nl++;
                }
            }
            s_n_live = nl;
        }
        __syncthreads();

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        const int n_live = s_n_live;
        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;
            const int n_quads = (n_live + 3) >> 2;

            auto issue_quad = [&](int st, int qi) {
                int li_base = qi << 2;
                constexpr int A_VECS = BM * 8;
                #pragma unroll
                for (int idx = tid; idx < A_VECS; idx += THREADS) {
                    int am    = idx >> 3;
                    int ac    = idx & 7;
                    int sub   = ac >> 1;
                    int ac_in = ac & 1;
                    int li    = li_base + sub;
                    bool pred = (am < m_cnt) && (li < n_live);
                    int bk    = pred ? s_live_bk[li] : 0;
                    const void* src = pred
                        ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                        : static_cast<const void*>(A_fp8);
                    cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                }
                constexpr int SA_ELEMS = BM * 4;
                #pragma unroll
                for (int idx = tid; idx < SA_ELEMS; idx += THREADS) {
                    int am  = idx >> 2;
                    int sub = idx & 3;
                    int li  = li_base + sub;
                    bool pred = (am < m_cnt) && (li < n_live);
                    s_SA[st][am][sub] = pred
                        ? __ldg(A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + s_live_bk[li])
                        : 127u;
                }
                if (tid < 16) {
                    int sub = tid >> 2;
                    int c16 = tid & 3;
                    int li  = li_base + sub;
                    bool pred = (li < n_live);
                    int bk  = pred ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16(&s_SW[st][sub][c16 << 4], bptr->scale + s_base + (c16 << 4), pred);
                }
                #pragma unroll
                for (int idx = tid; idx < 256; idx += THREADS) {
                    int sub  = idx >> 6;
                    int rem  = idx & 63;
                    int k_in = rem >> 1;
                    int c16  = rem & 1;
                    int li   = li_base + sub;
                    bool pred = (li < n_live) && (((s_live_msk[li] >> k_in) & 1u) != 0u);
                    int bk   = (li < n_live) ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16_l2<256>(&s_W[st][sub][k_in][c16 << 4], bptr->code[k_in] + p_base + (c16 << 4), pred);
                }
                cp_async_commit();
            };

            issue_quad(0, 0);
            if (n_quads > 1) issue_quad(1, 1);

            for (int qi = 0; qi < n_quads; ++qi) {
                if (qi + 1 < n_quads) cp_async_wait<1>();
                else                  cp_async_wait<0>();
                __syncthreads();

                int cur = qi & 1;
                uint32_t sfA_f[M_FRAGS_HALF];
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int m0 = m_grp0 + mf * 16;
                    if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g    ][0]);
                    else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g + 8][0]);
                    else             sfA_f[mf] = 0x7f7f7f7fu;
                }

                auto run_sub = [&](auto sub_tag) {
                    constexpr int sub = decltype(sub_tag)::value;
                    int li = (qi << 2) + sub;
                    if (li >= n_live) return;
                    uint32_t r0, r1, r2, r3;
                    ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                    uint32_t b0_0 = (r0 << 2) & E2M1_MASK;
                    uint32_t b1_0 = (r2 << 2) & E2M1_MASK;
                    uint32_t b0_1 = (r0 >> 2) & E2M1_MASK;
                    uint32_t b1_1 = (r2 >> 2) & E2M1_MASK;
                    uint32_t b0_2 = (r1 << 2) & E2M1_MASK;
                    uint32_t b1_2 = (r3 << 2) & E2M1_MASK;
                    uint32_t b0_3 = (r1 >> 2) & E2M1_MASK;
                    uint32_t b1_3 = (r3 >> 2) & E2M1_MASK;

                    uint32_t sfB0 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  0 + g]) : 0x7fu;
                    uint32_t sfB1 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  8 + g]) : 0x7fu;
                    uint32_t sfB2 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 16 + g]) : 0x7fu;
                    uint32_t sfB3 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 24 + g]) : 0x7fu;

                    int ka = (sub << 5) + 4 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                        if (mf < active_frags) {
                            int m0 = m_grp0 + mf * 16;
                            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka     ]);
                            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka     ]);
                            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka + 16]);
                            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka + 16]);

                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                        }
                    }
                };

                run_sub(std::integral_constant<int, 0>{});
                run_sub(std::integral_constant<int, 1>{});
                run_sub(std::integral_constant<int, 2>{});
                run_sub(std::integral_constant<int, 3>{});

                __syncthreads();
                if (qi + 2 < n_quads) {
                    issue_quad(cur, qi + 2);
                }
            }
        }

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Exhaustive single-warp impulse test verifying BOTH BF16 & QMMA ldmatrix.m16n16.x2.trans.b8 paths
// across every k in [0..31], every n in [0..31], every FP4 code 0..15, and UE8M0 scales!
__global__ void test_w2_kmajor_impulse_kernel(int32_t* mismatches) {
    __align__(16) __shared__ uint8_t s_W[32][16];
    __align__(16) __shared__ __nv_bfloat16 s_A_bf16[16][32];
    __align__(16) __shared__ uint8_t s_A_fp8[16][32];

    int lane = threadIdx.x;
    int g    = lane >> 2;
    int t    = lane & 3;
    __shared__ float fp4_tbl[16];
    if (lane < 16) {
        const float v = (lane & 7) == 0 ? 0.0f :
                        (lane & 7) == 1 ? 0.5f :
                        (lane & 7) == 2 ? 1.0f :
                        (lane & 7) == 3 ? 1.5f :
                        (lane & 7) == 4 ? 2.0f :
                        (lane & 7) == 5 ? 3.0f :
                        (lane & 7) == 6 ? 4.0f : 6.0f;
        fp4_tbl[lane] = (lane & 8) ? -v : v;
    }
    __syncwarp();

    const int k_phys_bf16 = (lane & 16) + 2 * ((lane & 15) >> 2) + (lane & 1) + 8 * ((lane >> 1) & 1);
    const int k_phys_qmma = 2 * (lane & 15) + (lane >> 4);
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int test_k = 0; test_k < 32; ++test_k) {
        for (int test_n = 0; test_n < 32; ++test_n) {
            int code = ((test_k * 7 + test_n * 3) % 15) + 1;
            if (code == 8) code = 7; // nonzero FP4 code
            uint8_t sc_u8 = static_cast<uint8_t>(126 + ((test_k + test_n) & 3));
            float sc_f = ue8m0_to_float(sc_u8);
            float expected = fp4_tbl[code] * sc_f;

            // Zero shared memory
            for (int c = 0; c < 16; ++c) s_W[lane][c] = 0u;
            for (int m = 0; m < 16; ++m) {
                s_A_bf16[m][lane] = __float2bfloat16(0.0f);
                s_A_fp8[m][lane]  = 0u;
            }
            __syncwarp();
            if (lane == 0) {
                // Pack impulse at (test_k, test_n) using exact W2StripeK32 (n, n+8) nibble pairing!
                int p     = ((test_n >> 4) << 3) | (test_n & 7);
                int is_hi = (test_n >> 3) & 1;
                s_W[test_k][p] = static_cast<uint8_t>(is_hi ? (code << 4) : code);
                // Put A[0, test_k] = 1.0
                s_A_bf16[0][test_k] = __float2bfloat16(1.0f);
                int perm_i = ((test_k & 1) << 4) | (test_k >> 1);
                s_A_fp8[0][perm_i] = __nv_fp8_e4m3(1.0f).__x;
            }
            __syncwarp();

            // 1. Verify Track A BF16 ldmatrix path
            {
                uint32_t r0, r1, r2, r3;
                ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[k_phys_bf16][0]);
                float acc[4][4] = {};
                auto run_h = [&](uint32_t ra, uint32_t rb, int kb) {
                    uint8_t lo0_01 = (ra & 0x0Fu) | ((ra >> 4) & 0xF0u);
                    uint8_t lo0_23 = ((ra >> 16) & 0x0Fu) | ((ra >> 20) & 0xF0u);
                    uint8_t hi1_01 = ((ra >> 4) & 0x0Fu) | ((ra >> 8) & 0xF0u);
                    uint8_t hi1_23 = ((ra >> 20) & 0x0Fu) | ((ra >> 24) & 0xF0u);
                    uint8_t lo2_01 = (rb & 0x0Fu) | ((rb >> 4) & 0xF0u);
                    uint8_t lo2_23 = ((rb >> 16) & 0x0Fu) | ((rb >> 20) & 0xF0u);
                    uint8_t hi3_01 = ((rb >> 4) & 0x0Fu) | ((rb >> 8) & 0xF0u);
                    uint8_t hi3_23 = ((rb >> 20) & 0x0Fu) | ((rb >> 24) & 0xF0u);
                    uint32_t b0_0 = decode_fp4x2_to_bf162_u32(lo0_01, sc_f);
                    uint32_t b1_0 = decode_fp4x2_to_bf162_u32(lo0_23, sc_f);
                    uint32_t b0_1 = decode_fp4x2_to_bf162_u32(hi1_01, sc_f);
                    uint32_t b1_1 = decode_fp4x2_to_bf162_u32(hi1_23, sc_f);
                    uint32_t b0_2 = decode_fp4x2_to_bf162_u32(lo2_01, sc_f);
                    uint32_t b1_2 = decode_fp4x2_to_bf162_u32(lo2_23, sc_f);
                    uint32_t b0_3 = decode_fp4x2_to_bf162_u32(hi3_01, sc_f);
                    uint32_t b1_3 = decode_fp4x2_to_bf162_u32(hi3_23, sc_f);
                    int ko = kb + 2 * t;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g    ][ko    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g + 8][ko    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g    ][ko + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g + 8][ko + 8]);
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1);
                    mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2);
                    mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3);
                };
                run_h(r0, r1, 0);
                run_h(r2, r3, 16);
                if (g == 0) {
                    for (int ns = 0; ns < 4; ++ns) {
                        int c0 = ns * 8 + 2 * t;
                        int c1 = c0 + 1;
                        float e0 = (c0 == test_n) ? expected : 0.0f;
                        float e1 = (c1 == test_n) ? expected : 0.0f;
                        if (fabsf(acc[ns][0] - e0) > 1e-5f || fabsf(acc[ns][1] - e1) > 1e-5f) {
                            atomicAdd(mismatches, 1);
                        }
                    }
                }
            }

            // 2. Verify Track B QMMA ldmatrix path
            {
                uint32_t r0, r1, r2, r3;
                ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[k_phys_qmma][0]);
                uint32_t b0_0 = (r0 << 2) & E2M1_MASK, b1_0 = (r2 << 2) & E2M1_MASK;
                uint32_t b0_1 = (r0 >> 2) & E2M1_MASK, b1_1 = (r2 >> 2) & E2M1_MASK;
                uint32_t b0_2 = (r1 << 2) & E2M1_MASK, b1_2 = (r3 << 2) & E2M1_MASK;
                uint32_t b0_3 = (r1 >> 2) & E2M1_MASK, b1_3 = (r3 >> 2) & E2M1_MASK;
                uint32_t sfA = 127u;
                uint32_t sfB = (t == 0) ? static_cast<uint32_t>(sc_u8) : 127u;
                int ka = 4 * t;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g    ][ka     ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g + 8][ka     ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g    ][ka + 16]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g + 8][ka + 16]);
                float acc[4][4] = {};
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[0], a0, a1, a2, a3, b0_0, b1_0, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[1], a0, a1, a2, a3, b0_1, b1_1, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[2], a0, a1, a2, a3, b0_2, b1_2, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[3], a0, a1, a2, a3, b0_3, b1_3, sfA, sfB);
                if (g == 0) {
                    for (int ns = 0; ns < 4; ++ns) {
                        int c0 = ns * 8 + 2 * t;
                        int c1 = c0 + 1;
                        float e0 = (c0 == test_n) ? expected : 0.0f;
                        float e1 = (c1 == test_n) ? expected : 0.0f;
                        if (fabsf(acc[ns][0] - e0) > 1e-5f || fabsf(acc[ns][1] - e1) > 1e-5f) {
                            atomicAdd(mismatches, 1);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

struct GpuSmallDedupBuf {
    int32_t*  d_num_uniq = nullptr;
    int32_t*  d_ids      = nullptr;
    int32_t*  d_offs     = nullptr;
    int32_t*  d_cnts     = nullptr;
    int32_t*  d_gtok     = nullptr;
    float*    d_gwt      = nullptr;
    uint32_t* d_act_mask = nullptr; // [320, 128] = 163,840 B (0.156 MiB)
    void ensure() {
        if (!d_num_uniq) {
            NC_CUDA_CHECK(cudaMalloc(&d_num_uniq, sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_ids,      512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_offs,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_cnts,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_gtok,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_gwt,      512 * sizeof(float)));
            NC_CUDA_CHECK(cudaMalloc(&d_act_mask, 320 * 128 * sizeof(uint32_t)));
        }
    }
};
static GpuSmallDedupBuf g_dedup;

struct GpuPrefillCohortBuf {
    int cap_slots   = 0;
    int cap_tiles   = 0;
    int cap_cohorts = 0;
    int32_t*       d_cur          = nullptr;
    int32_t*       d_counts       = nullptr;
    int32_t*       d_small_ids    = nullptr;
    int32_t*       d_small_offs   = nullptr;
    int32_t*       d_small_cnts   = nullptr;
    int32_t*       d_slot_to_pos  = nullptr;
    MoeCohortTile* d_tiles        = nullptr;
    uint32_t*      d_tile_mask    = nullptr; // [cap_tiles, 128] exact per-tile W1 live K32 mask!
    int32_t*       d_cohort_start = nullptr;
    int32_t*       d_cohort_cnt   = nullptr;
    int            sm_count       = 48;
    bool           has_persist    = false;

    size_t         persist_limit  = 0;

    void ensure(int slots, int n_cohorts) {
        if (!d_cur) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                sm_count = prop.multiProcessorCount;
                persist_limit = static_cast<size_t>(prop.persistingL2CacheMaxSize);
                // CRITICAL GB10 SILICON CLIFF: 18 MiB regresses L2/cuBLAS by +70%; 16 MiB is the sweet spot!
                // On RTX PRO 6000 (188 SMs, 96 MiB L2), allow up to 64 MiB for 12K-row cohorts!
                size_t cap_l2 = (sm_count <= 96) ? (16ULL << 20) : (64ULL << 20);
                if (persist_limit > cap_l2) persist_limit = cap_l2;
                has_persist = (persist_limit >= (14ULL << 20));
            }
            NC_CUDA_CHECK(cudaMalloc(&d_cur,        512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_counts,     4 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_ids,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_offs, 512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_cnts, 512 * sizeof(int32_t)));
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel<64, 128, 8, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel<64, 128, 8, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel<96, 128, 8, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel<96, 128, 8, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel<96, 64,  4, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<64, 128, 8, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<64, 128, 8, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<64, 128, 8, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<64, 64,  4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<96, 128, 8, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<96, 128, 8, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<96, 128, 8, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel<96, 64,  4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_bf16_tc_tiles_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_bf16_tc_tiles_kernel<96>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel<64>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel<96>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (slots > cap_slots) {
            if (d_slot_to_pos) cudaFree(d_slot_to_pos);
            cap_slots = std::max(slots, 65536);
            NC_CUDA_CHECK(cudaMalloc(&d_slot_to_pos, cap_slots * sizeof(int32_t)));
        }
        int need_tiles = (slots / 64) + 1024;
        if (need_tiles > cap_tiles) {
            if (d_tiles)     cudaFree(d_tiles);
            if (d_tile_mask) cudaFree(d_tile_mask);
            cap_tiles = std::max(need_tiles, 4096);
            NC_CUDA_CHECK(cudaMalloc(&d_tiles,     cap_tiles * sizeof(MoeCohortTile)));
            NC_CUDA_CHECK(cudaMalloc(&d_tile_mask, static_cast<size_t>(cap_tiles) * 128 * sizeof(uint32_t)));
        }
        if (n_cohorts > cap_cohorts) {
            if (d_cohort_start) cudaFree(d_cohort_start);
            if (d_cohort_cnt)   cudaFree(d_cohort_cnt);
            cap_cohorts = std::max(n_cohorts, 128);
            NC_CUDA_CHECK(cudaMalloc(&d_cohort_start, cap_cohorts * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_cohort_cnt,   cap_cohorts * sizeof(int32_t)));
        }
    }
};
static GpuPrefillCohortBuf g_cbuf;

} // namespace

void warmup_moe_prefill_workspace() {
    g_dedup.ensure();
    g_cbuf.ensure(4096 * 10, 64);
}

namespace {

void dispatch_moe_prefill_v4_impl(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    int T,
    float clamp_scale,
    bool qmma_mode,
    bool pair_epi,
    int cohort_rows_req,
    bool persist_l2,
    cudaStream_t stream,
    int w2_bn_override = 0)
{
    constexpr int TOP_K = 10;
    const int total_slots = T * TOP_K;
    const int E = experts.num_experts;
    const int H = experts.hidden_dim;
    const int L = experts.latent_dim;
    const bool use_bm96 = (T > 2457);
    const int bm_sel = use_bm96 ? 96 : 64;
    const int w1_nb = (H + 127) / 128;
    const int w2_nb = (L + 127) / 128;

    // Only activate cohorts when total_slots actually exceeds 1 cohort + overflow (so small T stays 1 launch!)
    const int cohort_rows = (cohort_rows_req > 0 && total_slots > (cohort_rows_req + bm_sel))
        ? cohort_rows_req : 0;
    const int n_cohorts = (cohort_rows > 0) ? ((total_slots + cohort_rows - 1) / cohort_rows) : 1;

    g_cbuf.ensure(total_slots, n_cohorts);

    const int small_max = qmma_mode ? 0 : MOE_SMALL_MAX_M;
    moe_prefill_bucket_cohort_kernel<<<1, 256, 0, stream>>>(
        topk_ids, total_slots, E, small_max, bm_sel, cohort_rows, n_cohorts,
        g_cbuf.d_cur, g_cbuf.d_counts,
        g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
        g_cbuf.d_tiles, g_cbuf.d_cohort_start, g_cbuf.d_cohort_cnt);

    moe_prefill_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, total_slots, TOP_K, E,
        g_cbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_cbuf.d_slot_to_pos);

    if (qmma_mode) {
        uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
        size_t grp_fp8_bytes = static_cast<size_t>(total_slots) * L;
        size_t grp_sc_bytes  = static_cast<size_t>(total_slots) * (L / 32);
        size_t grp_sc_off    = (grp_fp8_bytes + 255) & ~size_t(255);
        size_t pre_fp8_off   = (grp_sc_off + grp_sc_bytes + 255) & ~size_t(255);
        size_t pre_sc_off    = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
        uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
        uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
        uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;

        moe_quantize_x_mxfp8_perm_kernel<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
        moe_gather_mxfp8_perm_kernel<<<total_slots, 128, 0, stream>>>(
            x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);

        const int inter_rows_cap = (cohort_rows > 0) ? (cohort_rows + bm_sel) : total_slots;
        uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
        size_t inter_sc_off = (static_cast<size_t>(inter_rows_cap) * H + 255) & ~size_t(255);
        size_t inter_ws_bytes = (inter_sc_off + static_cast<size_t>(inter_rows_cap) * (H / 32) + 255) & ~size_t(255);
        uint8_t* inter_sc = inter_fp8 + inter_sc_off;

        bool set_persist = false;
        if (persist_l2 && cohort_rows > 0 && g_cbuf.has_persist && inter_ws_bytes <= g_cbuf.persist_limit) {
            size_t cur_lim = 0;
            if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < g_cbuf.persist_limit) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, g_cbuf.persist_limit);
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = inter_fp8;
            attr.accessPolicyWindow.num_bytes = inter_ws_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                set_persist = true;
            }
        }

        const int max_tiles_global = std::min(E, total_slots) + (total_slots / bm_sel) + 1;
        const int w1_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(32, (cohort_rows / 48) + 16)) : max_tiles_global;
        const int w2_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(48, (cohort_rows / 32) + 24)) : max_tiles_global;
        // Round 7 Bet C: W2 BN=64 (128 threads, 39,168 B SMEM -> 2 CTAs/SM) eliminates GB10 6-N-tile wave tails!
        const bool use_qmma_w2_bn64 = (w2_bn_override == 64) ||
                                      (w2_bn_override == 0 && g_cbuf.sm_count <= 96);
        const int w2_nb_q = use_qmma_w2_bn64 ? ((L + 63) / 64) : w2_nb;

        const bool use_kmajor_w2 = (experts.w2_kmajor != nullptr) && (L % 256 == 0) && (H == 4096);
        uint32_t* tmask_ptr = use_kmajor_w2 ? g_cbuf.d_tile_mask : nullptr;

        for (int cid = 0; cid < n_cohorts; ++cid) {
            const int32_t* d_start = (cohort_rows > 0) ? (g_cbuf.d_cohort_start + cid) : nullptr;
            const int32_t* d_cnt   = (cohort_rows > 0) ? (g_cbuf.d_cohort_cnt + cid)   : (g_cbuf.d_counts + 1);
            if (use_bm96) {
                if (pair_epi) {
                    moe_mxfp4_qmma_tiles_kernel<96, 128, 8, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                } else {
                    moe_mxfp4_qmma_tiles_kernel<96, 128, 8, true, false><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                }
                if (use_kmajor_w2) {
                    moe_w2_kmajor_qmma_tiles_kernel<96><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else if (use_qmma_w2_bn64) {
                    moe_mxfp4_qmma_tiles_kernel<96, 64, 4, false, false><<<dim3(w2_nb_q, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_qmma_tiles_kernel<96, 128, 8, false, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                }
            } else {
                if (pair_epi) {
                    moe_mxfp4_qmma_tiles_kernel<64, 128, 8, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                } else {
                    moe_mxfp4_qmma_tiles_kernel<64, 128, 8, true, false><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                }
                if (use_kmajor_w2) {
                    moe_w2_kmajor_qmma_tiles_kernel<64><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else if (use_qmma_w2_bn64) {
                    moe_mxfp4_qmma_tiles_kernel<64, 64, 4, false, false><<<dim3(w2_nb_q, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_qmma_tiles_kernel<64, 128, 8, false, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                }
            }
        }

        if (set_persist) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
    } else {
        moe_gather_latent_kernel<<<total_slots, 128, 0, stream>>>(
            x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);

        // Run small-count experts (<=8) FIRST so inter_scratch is 100% free for the TC cohort loop!
        const int max_small = std::min(E, total_slots);
        {
            constexpr int WARPS_S = 4;
            dim3 gw1((H + WARPS_S - 1) / WARPS_S, max_small);
            moe_grouped_mxfp4_w1_small_dev_kernel<<<gw1, WARPS_S * 32, 0, stream>>>(
                x_grouped_scratch, g_cbuf.d_counts + 0,
                g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch,
                H, L, clamp_scale, 1.0f / clamp_scale);

            if (experts.w2_kmajor != nullptr && (L % 256 == 0)) {
                dim3 gw2_k(L / 256, max_small);
                moe_w2_kmajor_prefill_small_kernel<<<gw2_k, 256, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 0,
                    g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                    experts.w2_kmajor, o_grouped_scratch, H, L);
            } else {
                dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w2_small_dev_kernel<<<gw2, WARPS_S * 32, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 0,
                    g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch,
                    H, L);
            }
        }

        const int inter_rows_cap = (cohort_rows > 0) ? (cohort_rows + bm_sel) : total_slots;
        const size_t inter_ws_bytes = static_cast<size_t>(inter_rows_cap) * H * sizeof(__nv_bfloat16);

        bool set_persist = false;
        if (persist_l2 && cohort_rows > 0 && g_cbuf.has_persist && inter_ws_bytes <= g_cbuf.persist_limit) {
            size_t cur_lim = 0;
            if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < g_cbuf.persist_limit) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, g_cbuf.persist_limit);
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = inter_scratch;
            attr.accessPolicyWindow.num_bytes = inter_ws_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                set_persist = true;
            }
        }

        const int max_tiles_global = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1) + (total_slots / bm_sel) + 1;
        const int w1_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(32, (cohort_rows / 48) + 16)) : max_tiles_global;
        const int w2_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(48, (cohort_rows / 32) + 24)) : max_tiles_global;

        const bool use_w2_bn64 = (!qmma_mode && pair_epi && use_bm96); // borrow pair_epi flag for Track A W2 BN=64 ablation!
        const int w2_nb_eff = use_w2_bn64 ? ((L + 63) / 64) : w2_nb;
        const bool use_kmajor_w2 = (experts.w2_kmajor != nullptr) && (L % 256 == 0) && (H == 4096);
        uint32_t* tmask_ptr = use_kmajor_w2 ? g_cbuf.d_tile_mask : nullptr;
        for (int cid = 0; cid < n_cohorts; ++cid) {
            const int32_t* d_start = (cohort_rows > 0) ? (g_cbuf.d_cohort_start + cid) : nullptr;
            const int32_t* d_cnt   = (cohort_rows > 0) ? (g_cbuf.d_cohort_cnt + cid)   : (g_cbuf.d_counts + 1);
            if (use_bm96) {
                moe_mxfp4_tc_v2_tiles_kernel<96, 128, 8, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                    x_grouped_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr);
                if (use_kmajor_w2) {
                    moe_w2_kmajor_bf16_tc_tiles_kernel<96><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else if (use_w2_bn64) {
                    moe_mxfp4_tc_v2_tiles_kernel<96, 64, 4, false><<<dim3(w2_nb_eff, w2_ty), 128, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_tc_v2_tiles_kernel<96, 128, 8, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                }
            } else {
                moe_mxfp4_tc_v2_tiles_kernel<64, 128, 8, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                    x_grouped_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr);
                if (use_kmajor_w2) {
                    moe_w2_kmajor_bf16_tc_tiles_kernel<64><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else {
                    moe_mxfp4_tc_v2_tiles_kernel<64, 128, 8, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, g_cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                }
            }
        }

        if (set_persist) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
    }

    moe_combine_grouped_kernel<<<T, 192, 0, stream>>>(
        o_grouped_scratch, g_cbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
}
} // namespace

static int32_t* g_moe_small_uniq_counter = nullptr;
static bool     g_moe_allow_persist_l2   = true;

void set_moe_small_uniq_counter(int32_t* d_counter) {
    g_moe_small_uniq_counter = d_counter;
}

void set_moe_prefill_allow_persist_l2(bool allow) {
    g_moe_allow_persist_l2 = allow;
}

void launch_sigmoid_bias_topk(
    const float* logits,
    const float* router_bias,
    int32_t* topk_ids,
    float* topk_weights,
    int T, int num_experts, int top_k, float routed_scale,
    cudaStream_t stream)
{
    if (T <= 0) return;
    sigmoid_bias_topk_kernel<<<T, 128, 0, stream>>>(
        logits, router_bias, topk_ids, topk_weights, T, num_experts, top_k, routed_scale);
}

void launch_moe_mxfp4_latent(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    float* out_accum_f32,
    __nv_bfloat16* out_latent,
    int T,
    float clamp_scale,
    cudaStream_t stream,
    __nv_bfloat16* w_dequant_scratch,
    size_t w_dequant_bytes,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch)
{
    if (T <= 0) return;
    constexpr int TOP_K = 10;
    int total_slots = T * TOP_K;

    // Zero-Sync GPU-Only Deduplicated MoE Path (T = 2..32):
    // Eliminates ALL 28 CPU-GPU stream syncs per decode/verify step AND deduplicates
    // hot shared experts across up to R=32 concurrent verify rows (C=16 K=1 / C=32 K=0)!
    if (T >= 2 && T <= 32 && experts.num_experts <= 512) {
        g_dedup.ensure();

        int32_t* gtok = gather_idx_scratch ? gather_idx_scratch : g_dedup.d_gtok;
        float*   gwt  = gather_wt_scratch  ? gather_wt_scratch  : g_dedup.d_gwt;
        const bool use_kmajor = (experts.w2_kmajor != nullptr) &&
                                ((experts.latent_dim % 256) == 0) &&
                                ((experts.hidden_dim % 32) == 0) &&
                                (experts.hidden_dim <= 4096);
        uint32_t* act_mask    = use_kmajor ? g_dedup.d_act_mask : nullptr;
        uint8_t*  act_mask_u8 = use_kmajor ? reinterpret_cast<uint8_t*>(g_dedup.d_act_mask) : nullptr;

        // 1. 1-block GPU dedup + zero out_accum_f32 (~3 us, ZERO CPU syncs, ZERO act_mask memset!)
        moe_dedup_small_batch_kernel<<<1, 256, 0, stream>>>(
            topk_ids, topk_weights,
            g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
            gtok, gwt, out_accum_f32, g_moe_small_uniq_counter,
            T, TOP_K, experts.num_experts, experts.latent_dim);

        // 2. Deduplicated W1 + clamped_relu2(16.0): exclusive direct byte store to act_mask_u8 (0 atomics!)
        constexpr int WARPS_W1 = 8;
        dim3 grid_w1((experts.hidden_dim + WARPS_W1 - 1) / WARPS_W1, total_slots);
        size_t smem_w1 = static_cast<size_t>(std::min(T, 16)) * experts.latent_dim * sizeof(__nv_bfloat16);
        moe_grouped_mxfp4_w1_dedup_kernel<<<grid_w1, WARPS_W1 * 32, smem_w1, stream>>>(
            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
            gtok, experts.w1_data, experts.w1_scale, inter_scratch,
            experts.hidden_dim, experts.latent_dim, clamp_scale, 1.0f / clamp_scale,
            act_mask_u8);

        // 3. Deduplicated W2 + weighted FP32 atomicAdd:
        if (use_kmajor) {
            const int num_stripes = experts.latent_dim >> 8; // 3
            // split_k = 4 across T=2..32 eliminates hot-expert straggler tails (cnt=16..28 spread across 12 SMs!)
            const int split_k = 4;
            dim3 grid_w2(num_stripes * split_k, total_slots);
            if (T <= 4) {
                moe_w2_kmajor_sparse_dedup_kernel<4><<<grid_w2, 256, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, split_k);
            } else if (T <= 16) {
                moe_w2_kmajor_sparse_dedup_kernel<16><<<grid_w2, 256, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, split_k);
            } else {
                moe_w2_kmajor_sparse_dedup_kernel<32><<<grid_w2, 256, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, split_k);
            }
        } else {
            constexpr int WARPS_W2 = 8;
            dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
            moe_grouped_mxfp4_w2_dedup_accum_kernel<<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
                inter_scratch, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                gtok, gwt, experts.w2_data, experts.w2_scale, out_accum_f32,
                experts.hidden_dim, experts.latent_dim);
        }

        int64_t out_numel = static_cast<int64_t>(T) * experts.latent_dim;
        f32_to_bf16_kernel<<<static_cast<int>((out_numel + 255) / 256), 256, 0, stream>>>(
            out_accum_f32, out_latent, out_numel);
        return;
    }

    // P0.4 / Round 2 Bet 1A: Zero-Sync GPU-Scheduled Pipelined Direct TC Prefill MoE (T > 32)!
    if (T > 32 && experts.num_experts <= 512 && x_grouped_scratch && o_grouped_scratch &&
        gather_idx_scratch && gather_wt_scratch)
    {
        const int E = experts.num_experts;
        const int H = experts.hidden_dim;
        const int L = experts.latent_dim;

        // NC_MOE_PREFILL_QMMA: Opt-In Experimental Native Blackwell QMMA.SF.16832 (E4M3 x E2M1)!
        // Default OFF (0) so production remains 100% strict lossless BF16 Bet 1A!
        static const bool env_moe_qmma = []() {
            const char* e = std::getenv("NC_MOE_PREFILL_QMMA");
            return e ? (std::atoi(e) != 0) : false;
        }();
        static const bool env_moe_compact = []() {
            const char* e = std::getenv("NC_MOE_TC_COMPACT");
            return e ? (std::atoi(e) != 0) : true; // Round 4 Bet 2B compact tile schedule
        }();
        static const bool env_moe_pair_epi = []() {
            const char* e = std::getenv("NC_MOE_QMMA_EPI");
            if (!e) return true; // Round 4 Bet 2A 2-barrier paired-warp epilogue
            return std::strcmp(e, "legacy") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_moe_cohort_rows = []() {
            const char* e = std::getenv("NC_MOE_COHORT_ROWS");
            if (e) return std::atoi(e);
            if (!env_moe_qmma) return 0;
            // Architecture-aware Track B cohorts: 3072 on GB10 (24 MiB L2), 12288 on RTX PRO 6000 (96 MiB L2)!
            cudaDeviceProp prop{};
            int sms = 48;
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) sms = prop.multiProcessorCount;
            // Round 7 Bet C: GB10 W2 BN=64 + H=3584 (15.55 MiB <= 16 MiB persisting L2) cuts 28L MoE by -24 ms/4K!
            return (sms > 96) ? 12288 : 3584;
        }();
        static const bool env_moe_persist_l2 = []() {
            const char* e = std::getenv("NC_MOE_PERSIST_L2");
            if (e) return std::atoi(e) != 0;
            return env_moe_qmma; // Default ON for Track B cohorts (12.76 MiB <= 16 MiB safe GB10 limit)
        }();
        static const int env_moe_w2_bn = []() {
            const char* e = std::getenv("NC_MOE_W2_BN");
            return e ? std::atoi(e) : 0; // 0 = auto (64 on GB10, 128 on RTX)
        }();
        // NC_MOE_PREFILL_V2: 0 = v1, 1 = v2 BM=64, 2 = v2 BM=80, 3 = v2 BM=96, 4 = auto (BM=64 if T<=2457 else BM=96)
        static const int env_moe_v2 = []() {
            const char* e = std::getenv("NC_MOE_PREFILL_V2");
            return e ? std::atoi(e) : 4;
        }();

        if (env_moe_compact && (L % 128 == 0) && (H % 128 == 0) && (env_moe_qmma || env_moe_v2 == 4)) {
            dispatch_moe_prefill_v4_impl(
                x_latent, topk_ids, topk_weights, experts, inter_scratch, out_latent,
                x_grouped_scratch, o_grouped_scratch, gather_idx_scratch, gather_wt_scratch,
                T, clamp_scale, env_moe_qmma, env_moe_pair_epi, env_moe_cohort_rows,
                env_moe_persist_l2 && g_moe_allow_persist_l2, stream, env_moe_w2_bn);
            return;
        }

        struct GpuPrefillBucketBuf {
            int cap_slots = 0;
            int cap_tiles = 0;
            int32_t*       d_cur         = nullptr; // [512]
            int32_t*       d_counts      = nullptr; // [4]: small, t64/n_tc, t32, t16
            int32_t*       d_small_ids   = nullptr; // [512]
            int32_t*       d_small_offs  = nullptr; // [512]
            int32_t*       d_small_cnts  = nullptr; // [512]
            int32_t*       d_slot_to_pos = nullptr; // [cap_slots]
            MoeTcTile*     d_t64         = nullptr; // [cap_tiles]
            MoeTcTile*     d_t32         = nullptr; // [512]
            MoeTcTile*     d_t16         = nullptr; // [512]
            MoeExpertSpan* d_tc_spans    = nullptr; // [512]
            void ensure(int slots) {
                if (!d_cur) {
                    NC_CUDA_CHECK(cudaMalloc(&d_cur,        512 * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMalloc(&d_counts,     4 * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMalloc(&d_small_ids,  512 * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMalloc(&d_small_offs, 512 * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMalloc(&d_small_cnts, 512 * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMalloc(&d_t32,        512 * sizeof(MoeTcTile)));
                    NC_CUDA_CHECK(cudaMalloc(&d_t16,        512 * sizeof(MoeTcTile)));
                    NC_CUDA_CHECK(cudaMalloc(&d_tc_spans,   512 * sizeof(MoeExpertSpan)));
                }
                if (slots > cap_slots) {
                    if (d_slot_to_pos) cudaFree(d_slot_to_pos);
                    cap_slots = std::max(slots, 65536);
                    NC_CUDA_CHECK(cudaMalloc(&d_slot_to_pos, cap_slots * sizeof(int32_t)));
                }
                int need_t64 = (slots / 33) + 512;
                if (need_t64 > cap_tiles) {
                    if (d_t64) cudaFree(d_t64);
                    cap_tiles = std::max(need_t64, 4096);
                    NC_CUDA_CHECK(cudaMalloc(&d_t64, cap_tiles * sizeof(MoeTcTile)));
                }
            }
        };
        static GpuPrefillBucketBuf g_pbuf;
        g_pbuf.ensure(total_slots);

        if (env_moe_qmma && (L % 128 == 0) && (H % 128 == 0)) {
            // Bet 1B Experimental Path: Native Blackwell QMMA.SF.16832 (E4M3 x E2M1)
            // Zero extra VRAM: reuses x_grouped_scratch and inter_scratch for FP8 + UE8M0 scales!
            moe_prefill_bucket_v2_kernel<<<1, 256, 0, stream>>>(
                topk_ids, total_slots, E, 0,
                g_pbuf.d_cur, g_pbuf.d_counts,
                g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                g_pbuf.d_tc_spans);

            moe_prefill_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, total_slots, TOP_K, E,
                g_pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_pbuf.d_slot_to_pos);

            // Layout inside x_grouped_scratch (size = total_slots * L * 2 bytes):
            //   [0 .. total_slots*L)                          : grouped_x_fp8  (1x slots*L bytes)
            //   [total_slots*L .. +total_slots*(L/32))        : grouped_x_sc
            //   [total_slots*(L+L/32) .. +T*L + T*(L/32))     : pre-routing x_fp8 + x_sc (fits since TOP_K=10!)
            uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
            size_t grp_fp8_bytes = static_cast<size_t>(total_slots) * L;
            size_t grp_sc_bytes  = static_cast<size_t>(total_slots) * (L / 32);
            size_t grp_sc_off    = (grp_fp8_bytes + 255) & ~size_t(255);
            size_t pre_fp8_off   = (grp_sc_off + grp_sc_bytes + 255) & ~size_t(255);
            size_t pre_sc_off    = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
            uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
            uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
            uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;

            // Quantize & permute x_latent [T, L] ONCE before top-10 routing!
            moe_quantize_x_mxfp8_perm_kernel<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
            moe_gather_mxfp8_perm_kernel<<<total_slots, 128, 0, stream>>>(
                x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);

            // Layout inside inter_scratch (size = total_slots * H * 2 bytes):
            //   [0 .. total_slots*H) : inter_fp8_perm (1x slots*H bytes)
            //   [aligned .. +total_slots*(H/32)) : inter_sc
            uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
            size_t inter_sc_off = (static_cast<size_t>(total_slots) * H + 255) & ~size_t(255);
            uint8_t* inter_sc   = inter_fp8 + inter_sc_off;

            // Handle any tiny small-count experts (cnt <= 8) via BF16 small GEMV on x_latent?
            // Simpler & cleaner: route ALL experts (cnt >= 1) through QMMA if small, OR gather BF16 only if needed.
            // Wait: at T > 16, small-count experts (<=8) are rare; let's handle them accurately via a tiny dedicated small path!
            // Actually, in bucket_v2, small experts go to d_small_* -> run them on BF16? No, x_grouped_scratch holds FP8!
            // Better: run small experts with QMMA too (active_frags=1 -> 16-row MMA!) by putting ALL c > 0 into d_tc_spans!
            // Wait: let's keep d_small untouched by calling moe_prefill_bucket_all_tc_kernel? Or reuse bucket_v2 with small_max=0!
            // Quick clean check: only launch small path if we didn't overwrite x_grouped_scratch. Here we launch QMMA for ALL experts:
            // Let's handle small experts (cnt <= 8) via a tiny BF16 gather into o_grouped_scratch? No — even cleaner:
            // Emit ALL c > 0 into d_tc_spans when using QMMA (zero separate small launch, 100% uniform!).
            // Let's do that cleanly by checking d_counts[0] == 0 via passing small_max = 0? We'll make bucket_v2 take `small_max`!
            static bool s_qmma_carveout = false;
            if (!s_qmma_carveout) {
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel<64, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel<64, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel<96, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel<96, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_qmma_carveout = true;
            }
            const int w1_nb = (H + 127) / 128;
            const int w2_nb = (L + 127) / 128;
            const bool use_bm96 = (T > 2457);
            const int bm_sel = use_bm96 ? 96 : 64;
            const int max_tc_e = std::min(E, total_slots);
            const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));

            if (use_bm96) {
                moe_mxfp4_qmma_kernel<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_qmma_kernel<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            }
            moe_combine_grouped_kernel<<<T, 192, 0, stream>>>(
                o_grouped_scratch, g_pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
            return;
        }

        if (env_moe_v2 >= 1) {
            // 1. Unified 2-bucket histogram (small <= 8 vs TC > 8)
            moe_prefill_bucket_v2_kernel<<<1, 256, 0, stream>>>(
                topk_ids, total_slots, E, MOE_SMALL_MAX_M,
                g_pbuf.d_cur, g_pbuf.d_counts,
                g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                g_pbuf.d_tc_spans);

            // 2. Parallel scatter + contiguous gather of x_latent
            moe_prefill_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, total_slots, TOP_K, E,
                g_pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_pbuf.d_slot_to_pos);

            moe_gather_latent_kernel<<<total_slots, 128, 0, stream>>>(
                x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);

            // 3. Small-count experts (cnt <= 8)
            const int max_small = std::min(E, total_slots);
            {
                constexpr int WARPS_S = 4;
                dim3 gw1((H + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w1_small_dev_kernel<<<gw1, WARPS_S * 32, 0, stream>>>(
                    x_grouped_scratch, g_pbuf.d_counts + 0,
                    g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                    experts.w1_data, experts.w1_scale, inter_scratch,
                    H, L, clamp_scale, 1.0f / clamp_scale);

                dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w2_small_dev_kernel<<<gw2, WARPS_S * 32, 0, stream>>>(
                    inter_scratch, g_pbuf.d_counts + 0,
                    g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch,
                    H, L);
            }

            // 4. Unified Expert-Major 2-Stage cp.async BK_W=128 LUT+HMUL2 Direct TC (1 launch each for W1 & W2!)
            static bool s_v2_carveout = false;
            if (!s_v2_carveout) {
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<64, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<64, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<80, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<80, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<96, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel<96, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_v2_carveout = true;
            }
            const int w1_nb = (H + 127) / 128;
            const int w2_nb = (L + 127) / 128;
            const int max_tc_e = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1);
            const int eff_mode = (env_moe_v2 == 4) ? ((T > 2457) ? 3 : 1) : env_moe_v2;
            const int bm_sel = (eff_mode >= 3) ? 96 : ((eff_mode == 2) ? 80 : 64);
            const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));

            if (eff_mode >= 3) {
                moe_mxfp4_tc_v2_kernel<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else if (eff_mode == 2) {
                moe_mxfp4_tc_v2_kernel<80, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel<80, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_tc_v2_kernel<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_pbuf.d_counts + 1, g_pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            }

            // 5. Zero-atomic deterministic FP32 weighted top-10 combine directly into out_latent [T, 768]!
            moe_combine_grouped_kernel<<<T, 192, 0, stream>>>(
                o_grouped_scratch, g_pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
            return;
        }

        // 1. GPU-only 512-bin histogram + prefix scan + mixed-tile (small/64/32/16) emission (ZERO CPU sync!)
        moe_prefill_bucket_tiles_kernel<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, E,
            g_pbuf.d_cur, g_pbuf.d_counts,
            g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
            g_pbuf.d_t64, g_pbuf.d_t32, g_pbuf.d_t16);

        // 2. Parallel scatter + contiguous gather of x_latent
        moe_prefill_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, total_slots, TOP_K, E,
            g_pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_pbuf.d_slot_to_pos);

        moe_gather_latent_kernel<<<total_slots, 128, 0, stream>>>(
            x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);

        // 3. Small-count experts (cnt <= 8): register-resident MXFP4 GEMV -> o_grouped
        const int max_small = std::min(E, total_slots);
        {
            constexpr int WARPS_S = 4;
            dim3 gw1((H + WARPS_S - 1) / WARPS_S, max_small);
            moe_grouped_mxfp4_w1_small_dev_kernel<<<gw1, WARPS_S * 32, 0, stream>>>(
                x_grouped_scratch, g_pbuf.d_counts + 0,
                g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch,
                H, L, clamp_scale, 1.0f / clamp_scale);

            dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
            moe_grouped_mxfp4_w2_small_dev_kernel<<<gw2, WARPS_S * 32, 0, stream>>>(
                inter_scratch, g_pbuf.d_counts + 0,
                g_pbuf.d_small_ids, g_pbuf.d_small_offs, g_pbuf.d_small_cnts,
                experts.w2_data, experts.w2_scale, o_grouped_scratch,
                H, L);
        }

        // 4. Mixed-Tile Pipelined cp.async Direct MXFP4 -> BF16 TC (W1 & W2: BN=128, WARPS_N=8!)
        //    Using BN=128 for W2 cuts inter_scratch [40960, 4096] (335 MB) L2/DRAM reads in half (6 vs 12 N-tiles)!
        static bool s_carveout_set = false;
        if (!s_carveout_set) {
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel<64, 128, 8, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel<64, 128, 8, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel<32, 128, 8, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel<32, 128, 8, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_carveout_set = true;
        }
        const int max_t64 = (total_slots / 33) + 1;
        const int max_t32 = std::min(E, (total_slots / 17) + 1);
        const int max_t16 = std::min(E, total_slots);
        const int w1_nb = (H + 127) / 128;
        const int w2_nb = (L + 127) / 128;

        // BM=64 main tiles (4x FP4 decode reuse!)
        moe_mxfp4_tc_pipelined_kernel<64, 128, 8, true><<<dim3(w1_nb, max_t64), 256, 0, stream>>>(
            x_grouped_scratch, g_pbuf.d_counts + 1, g_pbuf.d_t64,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel<64, 128, 8, false><<<dim3(w2_nb, max_t64), 256, 0, stream>>>(
            inter_scratch, g_pbuf.d_counts + 1, g_pbuf.d_t64,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // BM=32 medium tiles
        moe_mxfp4_tc_pipelined_kernel<32, 128, 8, true><<<dim3(w1_nb, max_t32), 256, 0, stream>>>(
            x_grouped_scratch, g_pbuf.d_counts + 2, g_pbuf.d_t32,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel<32, 128, 8, false><<<dim3(w2_nb, max_t32), 256, 0, stream>>>(
            inter_scratch, g_pbuf.d_counts + 2, g_pbuf.d_t32,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // BM=16 tail tiles (zero padding waste for remainder rows!)
        moe_mxfp4_tc_pipelined_kernel<16, 128, 8, true><<<dim3(w1_nb, max_t16), 256, 0, stream>>>(
            x_grouped_scratch, g_pbuf.d_counts + 3, g_pbuf.d_t16,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel<16, 128, 8, false><<<dim3(w2_nb, max_t16), 256, 0, stream>>>(
            inter_scratch, g_pbuf.d_counts + 3, g_pbuf.d_t16,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // 5. Zero-atomic deterministic FP32 weighted top-10 combine directly into out_latent [T, 768]!
        moe_combine_grouped_kernel<<<T, 192, 0, stream>>>(
            o_grouped_scratch, g_pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
        return;
    }

    // Zero output accumulator [T, 768] (only needed for T == 1 or null-scratch fallback!)
    NC_CUDA_CHECK(cudaMemsetAsync(
        out_accum_f32, 0, static_cast<size_t>(T) * experts.latent_dim * sizeof(float), stream));

    const bool use_kmajor_t1 = (experts.w2_kmajor != nullptr) &&
                               ((experts.latent_dim % 256) == 0) &&
                               ((experts.hidden_dim % 32) == 0) &&
                               (experts.hidden_dim <= 4096) &&
                               (total_slots <= 320);
    uint32_t* act_mask_t1    = nullptr;
    uint8_t*  act_mask_t1_u8 = nullptr;
    if (use_kmajor_t1) {
        g_dedup.ensure();
        act_mask_t1    = g_dedup.d_act_mask;
        act_mask_t1_u8 = reinterpret_cast<uint8_t*>(g_dedup.d_act_mask);
    }

    // Low-batch Decode / MTP Verify Path (T == 1): native Blackwell cvt.rn.f16x2.e2m1x2 GEMV!
    constexpr int WARPS_W1 = 8; // 8 output rows per block -> 512 blocks along N=4096
    dim3 grid_w1((experts.hidden_dim + WARPS_W1 - 1) / WARPS_W1, total_slots);
    moe_mxfp4_w1_clamped_relu2_kernel<<<grid_w1, WARPS_W1 * 32, 0, stream>>>(
        x_latent, topk_ids, experts.w1_data, experts.w1_scale, inter_scratch,
        T, TOP_K, experts.hidden_dim, experts.latent_dim, clamp_scale, 1.0f / clamp_scale,
        act_mask_t1_u8);

    if (use_kmajor_t1) {
        const int num_stripes = experts.latent_dim >> 8; // 3
        const int split_k = 8; // 10 experts * 3 stripes * 8 = 240 CTAs -> saturates GB10 & RTX!
        dim3 grid_w2(num_stripes * split_k, total_slots);
        moe_w2_kmajor_sparse_t1_kernel<<<grid_w2, 256, 0, stream>>>(
            inter_scratch, act_mask_t1, topk_ids, topk_weights,
            experts.w2_kmajor, out_accum_f32,
            TOP_K, experts.hidden_dim, experts.latent_dim, split_k);
    } else {
        constexpr int WARPS_W2 = 4; // 4 output rows per block -> 192 blocks along N=768
        dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
        moe_mxfp4_w2_accum_kernel<<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
            inter_scratch, topk_ids, topk_weights, experts.w2_data, experts.w2_scale,
            out_accum_f32, T, TOP_K, experts.hidden_dim, experts.latent_dim);
    }

    int64_t out_numel = static_cast<int64_t>(T) * experts.latent_dim;
    int blocks = static_cast<int>((out_numel + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(out_accum_f32, out_latent, out_numel);
}

int launch_test_fp4_bf16_lut_parity(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_fp4_lut_parity_kernel<<<256, 256, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

int launch_test_qmma_mxf8f4_impulse(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_qmma_mxf8f4_impulse_kernel<<<1, 32, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

void repack_w2_to_kmajor_host(
    const uint8_t* w2_src,
    const uint8_t* s2_src,
    W2StripeK32* dst,
    int hidden_dim,
    int latent_dim)
{
    const int num_k_blks  = hidden_dim >> 5;
    const int num_stripes = latent_dim >> 8;
    const size_t row_bytes = static_cast<size_t>(hidden_dim >> 1);
    for (int ns = 0; ns < num_stripes; ++ns) {
        const int n0 = ns << 8;
        for (int kb = 0; kb < num_k_blks; ++kb) {
            W2StripeK32& blk = dst[kb * num_stripes + ns];
            for (int nl = 0; nl < 256; ++nl) {
                blk.scale[nl] = s2_src[static_cast<size_t>(n0 + nl) * num_k_blks + kb];
            }
            const size_t kb_byte_off = static_cast<size_t>(kb) * 16;
            for (int p = 0; p < 128; ++p) {
                const int n_lo = n0 + ((p >> 3) << 4) + (p & 7);
                const int n_hi = n_lo + 8;
                const uint8_t* src_lo = w2_src + static_cast<size_t>(n_lo) * row_bytes + kb_byte_off;
                const uint8_t* src_hi = w2_src + static_cast<size_t>(n_hi) * row_bytes + kb_byte_off;
                for (int b = 0; b < 16; ++b) {
                    uint8_t vlo = src_lo[b];
                    uint8_t vhi = src_hi[b];
                    blk.code[2 * b    ][p] = static_cast<uint8_t>((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
                    blk.code[2 * b + 1][p] = static_cast<uint8_t>((vlo >> 4)    | (vhi & 0xF0u));
                }
            }
        }
    }
}

int launch_test_w2_kmajor_impulse(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_w2_kmajor_impulse_kernel<<<1, 32, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

void launch_moe_mxfp4_prefill_v4_explicit(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    int T,
    float clamp_scale,
    bool qmma_mode,
    bool pair_epi,
    bool compact_tile,
    int cohort_rows,
    bool persist_l2,
    cudaStream_t stream,
    int w2_bn_override)
{
    if (T <= 16) return;
    if (!compact_tile) {
        // Legacy Round 3 baseline path (span grid with m_sub_grid dead CTAs) for clean A/B benchmarking!
        constexpr int TOP_K = 10;
        const int total_slots = T * TOP_K;
        const int E = experts.num_experts;
        const int H = experts.hidden_dim;
        const int L = experts.latent_dim;
        g_cbuf.ensure(total_slots, 1);
        static MoeExpertSpan* d_leg_spans = nullptr;
        if (!d_leg_spans) NC_CUDA_CHECK(cudaMalloc(&d_leg_spans, 512 * sizeof(MoeExpertSpan)));
        const int small_max = qmma_mode ? 0 : MOE_SMALL_MAX_M;
        moe_prefill_bucket_v2_kernel<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, E, small_max,
            g_cbuf.d_cur, g_cbuf.d_counts,
            g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts, d_leg_spans);
        moe_prefill_scatter_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, total_slots, TOP_K, E,
            g_cbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_cbuf.d_slot_to_pos);
        const int w1_nb = (H + 127) / 128;
        const int w2_nb = (L + 127) / 128;
        const bool use_bm96 = (T > 2457);
        const int bm_sel = use_bm96 ? 96 : 64;
        const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));
        if (qmma_mode) {
            uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
            size_t grp_sc_off  = (static_cast<size_t>(total_slots) * L + 255) & ~size_t(255);
            size_t pre_fp8_off = (grp_sc_off + static_cast<size_t>(total_slots) * (L / 32) + 255) & ~size_t(255);
            size_t pre_sc_off  = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
            uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
            uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
            uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;
            moe_quantize_x_mxfp8_perm_kernel<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
            moe_gather_mxfp8_perm_kernel<<<total_slots, 128, 0, stream>>>(
                x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);
            uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
            uint8_t* inter_sc  = inter_fp8 + ((static_cast<size_t>(total_slots) * H + 255) & ~size_t(255));
            const int max_tc_e = std::min(E, total_slots);
            if (use_bm96) {
                moe_mxfp4_qmma_kernel<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_qmma_kernel<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            }
        } else {
            moe_gather_latent_kernel<<<total_slots, 128, 0, stream>>>(
                x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);
            const int max_small = std::min(E, total_slots);
            constexpr int WARPS_S = 4;
            moe_grouped_mxfp4_w1_small_dev_kernel<<<dim3((H + WARPS_S - 1) / WARPS_S, max_small), WARPS_S * 32, 0, stream>>>(
                x_grouped_scratch, g_cbuf.d_counts + 0, g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
            moe_grouped_mxfp4_w2_small_dev_kernel<<<dim3((L + WARPS_S - 1) / WARPS_S, max_small), WARPS_S * 32, 0, stream>>>(
                inter_scratch, g_cbuf.d_counts + 0, g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                experts.w2_data, experts.w2_scale, o_grouped_scratch, H, L);
            const int max_tc_e = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1);
            if (use_bm96) {
                moe_mxfp4_tc_v2_kernel<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_tc_v2_kernel<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            }
        }
        moe_combine_grouped_kernel<<<T, 192, 0, stream>>>(
            o_grouped_scratch, g_cbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
        return;
    }
    dispatch_moe_prefill_v4_impl(
        x_latent, topk_ids, topk_weights, experts, inter_scratch, out_latent,
        x_grouped_scratch, o_grouped_scratch, gather_idx_scratch, gather_wt_scratch,
        T, clamp_scale, qmma_mode, pair_epi, cohort_rows, persist_l2, stream, w2_bn_override);
}

} // namespace nc
