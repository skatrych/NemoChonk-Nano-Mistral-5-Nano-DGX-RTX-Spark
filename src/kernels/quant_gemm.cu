#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>

#define NC_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t st__ = (call);                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d (%s)\n",               \
                         static_cast<int>(st__), __FILE__, __LINE__, #call);      \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

namespace nc {

namespace {

// Native Blackwell (SM120/SM121) 1-instruction FP4x2 -> float2 hardware decode!
// Emits `cvt.rn.f16x2.e2m1x2` — ZERO constant-cache LUT, ZERO warp serialization!
__device__ __forceinline__ float2 decode_fp4x2_hw(uint8_t byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

// Native Blackwell/Ada 1-instruction FP8 E4M3x2 -> float2 hardware decode (`cvt.rn.f16x2.e4m3x2`)
__device__ __forceinline__ float2 decode_fp8x2_hw(uint16_t packed) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

__device__ __forceinline__ uint32_t decode_fp8x2_to_bf162_u32(uint16_t packed, float sc) {
    float2 wf = decode_fp8x2_hw(packed);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// Round 8 W1B: PTX 9.0 MXFP8 -> BF16x2 exponent-rebasing decode (100% bit-exact for e in {0} U [10, 142]).
//   1) cvt.rn.f16x2.e4m3x2 -> normal FP16 (bias 15; E4M3 mantissa bits sit in FP16 bits 9..7, bits 6..0 are 0)
//   2) shift right 3 preserving sign -> BF16 with value * 2^-112 (exact, zero truncation)
//   3) mul.rn.bf16x2 by 2^(e - 15) = BF16 exp (e + 112) (or 0 when e == 0)
__device__ __forceinline__ uint32_t ue8m0_to_bf162_rebased(uint8_t e) {
    return (e == 0) ? 0u : (((static_cast<uint32_t>(e) + 112u) << 7) * 0x00010001u);
}

__device__ __forceinline__ uint32_t decode_mx8_pair_rebase(uint16_t packed, uint32_t s_bf16x2) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
    uint32_t x = ((h >> 3) & 0x0fff0fffu) | (h & 0x80008000u);
    uint32_t y;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(x), "r"(s_bf16x2));
    return y;
}

__device__ __forceinline__ uint32_t decode_fp4x2_to_bf162_u32(uint8_t byte, float sc) {
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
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

// L2 cache streaming hints (learned from GB10 bandwidth tuning):
//   - Weights use `ld.global.cs` (streaming/evict-first) so huge weights never thrash activations/KV out of L2
//   - Activations use `ld.global.ca` (cache-all) so small input vectors stay pinned in L1/L2 across all rows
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

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ uint8_t quantize_fp4_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code;
    if (ax < 0.25f)      code = 0u; // 0.0
    else if (ax < 0.75f) code = 1u; // 0.5
    else if (ax < 1.25f) code = 2u; // 1.0
    else if (ax < 1.75f) code = 3u; // 1.5
    else if (ax < 2.50f) code = 4u; // 2.0
    else if (ax < 3.50f) code = 5u; // 3.0
    else if (ax < 5.00f) code = 6u; // 4.0
    else                 code = 7u; // 6.0
    return sign | code;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// Online GPU Weight Quantizers: BF16 -> MXFP8 / MXFP4 (Block-32, UE8M0)
// ============================================================================

__global__ void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ opt_qscale_f32,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    int64_t base = blk * 32;
    float val = __bfloat162float(src[base + lane]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    uint8_t e8m0 = 0;
    if (opt_qscale_f32 != nullptr) {
        float sc = opt_qscale_f32[blk];
        // Checkpoint stores power-of-two FP32 scale; convert directly to UE8M0 exponent
        if (sc > 0.0f) {
            uint32_t bits = __float_as_uint(sc);
            uint32_t exp = (bits >> 23) & 0xFFu;
            e8m0 = static_cast<uint8_t>(exp > 254u ? 254u : exp);
        }
    } else {
        e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    }

    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    float qf = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(qf);
    dst_fp8[base + lane] = q8.__x;
    if (lane == 0) {
        dst_ue8m0[blk] = e8m0;
    }
}

__global__ void quantize_bf16_to_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4_packed,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    int64_t base = blk * 32;
    float val = __bfloat162float(src[base + lane]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    uint8_t q4 = quantize_fp4_e2m1(val * inv_scale);

    // Pack pairs (lane 2*i -> low nibble, lane 2*i+1 -> high nibble)
    uint32_t hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(q4), 1);
    if ((lane & 1) == 0) {
        dst_fp4_packed[blk * 16 + (lane >> 1)] = static_cast<uint8_t>((q4 & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    if (lane == 0) {
        dst_ue8m0[blk] = e8m0;
    }
}

// ============================================================================
// Round 8 W3A: Opt-In E32-Class MSE-Clipped Asymmetric INT4-g32 / INT4-g16
//   - Row-major packed 4-bit unsigned codes q in [0..15] (lo nibble=even, hi=odd)
//   - Per-group metadata: __nv_bfloat162 (scale, bias), w = q * scale + bias
//   - Asymmetric 6x6 clip grid + 1 exact closed-form least-squares (scale, bias) refinement
//     scored under actual BF16-rounded (scale, bias) arithmetic!
//   - Exact 3-instruction zero-cancellation PTX BF16x2 reconstruct (lop3 + sub + fma)!
// ============================================================================

template <int G>
__device__ __forceinline__ float int4_grp_reduce_sum(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int G>
__device__ __forceinline__ float int4_grp_reduce_min(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int G>
__device__ __forceinline__ float int4_grp_reduce_max(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t decode_int4_pair_bf162(uint8_t packed_byte, uint32_t s_bf2, uint32_t b_bf2) {
    uint32_t pair_bits = (static_cast<uint32_t>(packed_byte) & 0x0Fu) |
                         ((static_cast<uint32_t>(packed_byte) & 0xF0u) << 12);
    uint32_t q128, q_bf, w_bf;
    asm("lop3.b32 %0, %1, 0x000f000f, 0x43004300, 0xea;" : "=r"(q128) : "r"(pair_bits));
    asm("sub.bf16x2 %0, %1, %2;" : "=r"(q_bf) : "r"(q128), "r"(0x43004300u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(w_bf) : "r"(q_bf), "r"(s_bf2), "r"(b_bf2));
    return w_bf;
}

template <int G>
__global__ void quantize_bf16_to_int4_mse_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    __nv_bfloat162* __restrict__ dst_meta,
    int N, int K)
{
    static_assert(G == 16 || G == 32);
    const int64_t total_grps = static_cast<int64_t>(N) * (K / G);
    const int grps_per_blk = blockDim.x / G;
    const int64_t grp = static_cast<int64_t>(blockIdx.x) * grps_per_blk + (threadIdx.x / G);
    const int sl = threadIdx.x & (G - 1);
    if (grp >= total_grps) return;

    const float val = __bfloat162float(src[grp * G + sl]);
    const float wmin = int4_grp_reduce_min<G>(val);
    const float wmax = int4_grp_reduce_max<G>(val);

    float best_s = 0.0f;
    float best_b = __bfloat162float(__float2bfloat16(wmin));
    float best_mse = 1e30f;

    if (wmax - wmin > 1e-12f) {
        // Asymmetric clip search anchored around 0 (if 0 in [wmin, wmax]) or group midpoint
        const float anchor = (wmin < 0.0f && wmax > 0.0f) ? 0.0f : 0.5f * (wmin + wmax);
        const float d_lo = anchor - wmin;
        const float d_hi = wmax - anchor;
        const float clips[6] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f};

        #pragma unroll
        for (int il = 0; il < 6; ++il) {
            float lo = anchor - d_lo * clips[il];
            #pragma unroll
            for (int ih = 0; ih < 6; ++ih) {
                float hi = anchor + d_hi * clips[ih];
                if (hi - lo <= 1e-12f) continue;
                float s_bf = __bfloat162float(__float2bfloat16((hi - lo) * (1.0f / 15.0f)));
                float b_bf = __bfloat162float(__float2bfloat16(lo));
                if (s_bf <= 0.0f) continue;
                float qf = rintf((val - b_bf) / s_bf);
                qf = fminf(fmaxf(qf, 0.0f), 15.0f);
                float rec = fmaf(qf, s_bf, b_bf);
                float err = val - rec;
                float mse = int4_grp_reduce_sum<G>(err * err);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_s = s_bf;
                    best_b = b_bf;
                }
            }
        }

        // Closed-form least-squares refinement of (scale, bias) for the best integer codes!
        if (best_s > 0.0f) {
            float qf = fminf(fmaxf(rintf((val - best_b) / best_s), 0.0f), 15.0f);
            float sum_q  = int4_grp_reduce_sum<G>(qf);
            float sum_x  = int4_grp_reduce_sum<G>(val);
            float sum_qq = int4_grp_reduce_sum<G>(qf * qf);
            float sum_qx = int4_grp_reduce_sum<G>(qf * val);
            float inv_g  = 1.0f / static_cast<float>(G);
            float mean_q = sum_q * inv_g;
            float mean_x = sum_x * inv_g;
            float var_q  = sum_qq - sum_q * mean_q;
            float cov_qx = sum_qx - sum_q * mean_x;
            if (var_q > 1e-6f) {
                float s_ls = __bfloat162float(__float2bfloat16(fmaxf(0.0f, cov_qx / var_q)));
                float b_ls = __bfloat162float(__float2bfloat16(mean_x - s_ls * mean_q));
                if (s_ls > 0.0f) {
                    float q2 = fminf(fmaxf(rintf((val - b_ls) / s_ls), 0.0f), 15.0f);
                    float err = val - fmaf(q2, s_ls, b_ls);
                    float mse = int4_grp_reduce_sum<G>(err * err);
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_s = s_ls;
                        best_b = b_ls;
                    }
                }
            }
        }
    }

    uint32_t q4 = 0u;
    if (best_s > 0.0f) {
        float qf = fminf(fmaxf(rintf((val - best_b) / best_s), 0.0f), 15.0f);
        q4 = static_cast<uint32_t>(qf);
    }
    uint32_t hi = __shfl_down_sync(0xffffffffu, q4, 1);
    if ((sl & 1) == 0) {
        dst_packed[grp * (G / 2) + (sl >> 1)] = static_cast<uint8_t>((q4 & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    if (sl == 0) {
        dst_meta[grp] = __floats2bfloat162_rn(best_s, best_b);
    }
}

template <int G>
__global__ void dequant_int4_to_bf16_kernel(
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    static_assert(G == 16 || G == 32);
    const int64_t total_pairs = static_cast<int64_t>(rows) * (K / 2);
    const int64_t pidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pidx >= total_pairs) return;

    const int64_t grp = pidx / (G / 2);
    const uint32_t m_u32 = *reinterpret_cast<const uint32_t*>(W_meta + grp);
    const uint32_t s_bf2 = __byte_perm(m_u32, m_u32, 0x1010u);
    const uint32_t b_bf2 = __byte_perm(m_u32, m_u32, 0x3232u);
    uint32_t out2 = decode_int4_pair_bf162(W_data[pidx], s_bf2, b_bf2);
    reinterpret_cast<uint32_t*>(dst_bf16)[pidx] = out2;
}

// High-bandwidth vectorized decode GEMV (M = 1..4) for INT4-g32 / INT4-g16!
// Algebraic identity: sum((q_j * s + b) * x_j) = s * sum(q_j * x_j) + b * sum(x_j) -> ZERO per-weight scale/bias ops!
template <int G, int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_int4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(G == 16 || G == 32);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int num_blk32 = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n) * (K >> 1));
    const __nv_bfloat162* m_row = W_meta + static_cast<int64_t>(n) * (K / G);

    for (int bk = lane; bk < num_blk32; bk += 32) {
        uint4 wv = ld_cs_u4(w_row + bk); // 16 bytes = 32 INT4 codes!
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

        // Hoist integer nibble unpack to float2 outside M loop (exact integer 0..15)
        float2 qf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wb[j];
            qf[j] = make_float2(static_cast<float>(byte & 0x0Fu), static_cast<float>(byte >> 4));
        }

        if constexpr (G == 32) {
            float2 sb = __bfloat1622float2(m_row[bk]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                    float q_dot = 0.0f;
                    float x_sum = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot = fmaf(qf[c * 4 + j].x, xf.x, q_dot);
                            q_dot = fmaf(qf[c * 4 + j].y, xf.y, q_dot);
                            x_sum += xf.x + xf.y;
                        }
                    }
                    acc[m] = fmaf(q_dot, sb.x, fmaf(x_sum, sb.y, acc[m]));
                }
            }
        } else {
            float2 sb0 = __bfloat1622float2(m_row[bk * 2 + 0]);
            float2 sb1 = __bfloat1622float2(m_row[bk * 2 + 1]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                    float q_dot0 = 0.0f, x_sum0 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot0 = fmaf(qf[c * 4 + j].x, xf.x, q_dot0);
                            q_dot0 = fmaf(qf[c * 4 + j].y, xf.y, q_dot0);
                            x_sum0 += xf.x + xf.y;
                        }
                    }
                    float q_dot1 = 0.0f, x_sum1 = 0.0f;
                    #pragma unroll
                    for (int c = 2; c < 4; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot1 = fmaf(qf[c * 4 + j].x, xf.x, q_dot1);
                            q_dot1 = fmaf(qf[c * 4 + j].y, xf.y, q_dot1);
                            x_sum1 += xf.x + xf.y;
                        }
                    }
                    acc[m] = fmaf(q_dot0, sb0.x, fmaf(x_sum0, sb0.y, acc[m]));
                    acc[m] = fmaf(q_dot1, sb1.x, fmaf(x_sum1, sb1.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// 128B-Coalesced Double-Buffered Tensor Core INT4-g32 / INT4-g16 GEMV (M = 5..32)
//   - BK = 256 weights = 128 contiguous bytes of packed nibbles per row (1 full 128B L2 line!)
//   - Reconstructs BF16x2 B-fragments directly via 3-inst zero-cancellation PTX (`lop3`+`sub`+`fma`)
//   - M_TILES=1 (M=5..16, 30.2 KiB SMEM) and M_TILES=2 (M=17..32, 47.1 KiB SMEM)
template <int G, int M_TILES, bool ACCUM, bool F32_OUT>
__global__ void gemv_int4_tc_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(G == 16 || G == 32);
    static_assert(M_TILES == 1 || M_TILES == 2);
    constexpr int BN      = 32;
    constexpr int THREADS = 128;
    constexpr int M_MAX   = M_TILES * 16;
    constexpr int GRPS_PER_TILE = 256 / G; // 8 for G=32, 16 for G=16

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][264];
    __shared__ uint8_t       s_W[2][BN][144];
    __shared__ uint32_t      s_M[2][BN][GRPS_PER_TILE];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int num_grps_k = K / G;
    constexpr int A_U4_TOT = M_MAX * 32; // M_MAX rows x 256 BF16 / 8
    constexpr int A_PER_T  = A_U4_TOT / THREADS; // 4 for M=16, 8 for M=32
    constexpr int W_PER_T  = 2;                  // 32 rows x 8 uint4 / 128 threads = 2
    constexpr int M_U32_TOT = BN * GRPS_PER_TILE; // 256 for G=32, 512 for G=16
    constexpr int M_PER_T   = M_U32_TOT / THREADS; // 2 for G=32, 4 for G=16

    auto prefetch_all = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T], uint32_t m_reg[M_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            int am  = idx >> 5;
            int c32 = idx & 31;
            a_reg[i] = (am < M && (k0 + c32 * 8) < K)
                ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + c32)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const int kb_byte = k0 >> 1;
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int wn    = idx >> 3;
            int col8  = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 32) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs) * (K >> 1) + kb_byte) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const int grp0 = k0 / G;
        #pragma unroll
        for (int i = 0; i < M_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int mn    = idx / GRPS_PER_TILE;
            int mg    = idx - mn * GRPS_PER_TILE;
            int n_abs = n_base + mn;
            m_reg[i] = (n_abs < N && (grp0 + mg) < num_grps_k)
                ? reinterpret_cast<const uint32_t*>(W_meta + static_cast<int64_t>(n_abs) * num_grps_k)[grp0 + mg]
                : 0u;
        }
    };

    auto store_all = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T], const uint32_t m_reg[M_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_A[buf][idx >> 5][(idx & 31) * 8]) = a_reg[i];
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 16]) = w_reg[i];
        }
        #pragma unroll
        for (int i = 0; i < M_PER_T; ++i) {
            int idx = tid + i * THREADS;
            int mn  = idx / GRPS_PER_TILE;
            int mg  = idx - mn * GRPS_PER_TILE;
            s_M[buf][mn][mg] = m_reg[i];
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    uint32_t r_m[M_PER_T];
    prefetch_all(0, r_a, r_w, r_m);
    store_all(0, r_a, r_w, r_m);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 256, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int k_next = k0 + 256;

        if (k_next < K) {
            prefetch_all(k_next, r_a, r_w, r_m);
        }

        const int n_steps = ((k0 + 256) <= K) ? 16 : ((K - k0) >> 4);
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            if (s < n_steps) {
                const int m_idx = (G == 32) ? (s >> 1) : s;
                const uint32_t m_u32 = s_M[cur][n_loc][m_idx];
                const uint32_t s_bf2 = __byte_perm(m_u32, m_u32, 0x1010u);
                const uint32_t b_bf2 = __byte_perm(m_u32, m_u32, 0x3232u);

                const uint8_t* w8 = &s_W[cur][n_loc][s * 8];
                uint32_t b0 = decode_int4_pair_bf162(w8[t    ], s_bf2, b_bf2);
                uint32_t b1 = decode_int4_pair_bf162(w8[t + 4], s_bf2, b_bf2);

                const int ks = s * 16;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mb = mt * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        if (k_next < K) {
            store_all(nxt, r_a, r_w, r_m);
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

// ============================================================================
// High-Bandwidth Vectorized Decode/Verify GEMV Kernels (M = 1..8)
// Each warp computes 1 output row n for all M rows of X simultaneously,
// reading the weight row W[n, :] ONCE for all M tokens!
// ============================================================================

template <int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    int k_vec = K / 8; // 8 bf16 per uint4 (128-bit coalesced load)

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = ld_cs_u4(w_row + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// MXFP8 GEMV: W_data [N, K] fp8_e4m3, W_scale [N, K/32] UE8M0
// Each block-32 of K maps cleanly to 4 threads (8 elements/thread) or 1 lane per 32-block!
// Here each lane handles one full 32-element MX block per loop step -> ZERO cross-lane scale sharing!
template <int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int num_blocks_k = K / 32;
    const uint8_t* w_row = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* s_row = W_scale + static_cast<int64_t>(n) * num_blocks_k;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(s_row + bk));
        // Load 32 FP8 bytes as 2x uint4 (128-bit L2-streaming loads)
        const uint4* wp = reinterpret_cast<const uint4*>(w_row + bk * 32);
        uint4 w0 = ld_cs_u4(wp);
        uint4 w1 = ld_cs_u4(wp + 1);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);

        // Hardware FP8x2 -> float2 decode (`cvt.rn.f16x2.e4m3x2`) hoisted OUTSIDE the M loop!
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j]     = decode_fp8x2_hw(w16_0[j]);
            wf[8 + j] = decode_fp8x2_hw(w16_1[j]);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf[c * 4 + j].x, xf.x, blk_sum);
                        blk_sum = fmaf(wf[c * 4 + j].y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// MXFP4 GEMV: W_data [N, K/2] packed 2x fp4_e2m1, W_scale [N, K/32] UE8M0
// Each lane loads 16 bytes (1 uint4) = 32 FP4 weights = 1 complete MXFP4 block!
template <int MAX_M, bool ACCUM, bool F32_OUT = false>
__global__ void gemv_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int num_blocks_k = K / 32;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n) * (K / 2));
    const uint8_t* s_row = W_scale + static_cast<int64_t>(n) * num_blocks_k;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(s_row + bk));
        uint4 wv = ld_cs_u4(w_row + bk); // 16 bytes = 32 FP4 values!
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

        // Hoist hardware FP4x2 decode outside M loop!
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2_hw(wb[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf[c * 4 + j].x, xf.x, blk_sum);
                        blk_sum = fmaf(wf[c * 4 + j].y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Native Tensor Core (`mma.sync.aligned.m16n8k16`) Multi-Draft Verify GEMV (M = 3..16):
// ============================================================================
// Round 5 v5.1: Double-Buffered 1-Barrier Tensor Core MXFP8 GEMV (M = 5..16)
//   - Coalesced 1024-K cached scale supertiles (32 B/row via uint2 -> 1 L2 sector/row!)
//     + explicit 512-K remainder (gdp.wo K=1536) + generic tail for arbitrary K%32==0
//   - Double-buffered s_A[2][16][136] + s_W[2][32][144] + s_S[2][8][33] (20,032 B static -> 4 CTAs/SM)
//   - Strictly 1 __syncthreads() per K-tile (halves barrier count vs v4!)
//   - Exact FP32 UE8M0 scale decode (0 bit diffs vs v4 across all 65,536 (fp8,e8m0) pairs!)
// ============================================================================
template <bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_tc_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int tid    = threadIdx.x;
    int warp   = tid >> 5;  // 0..3 (each warp owns 8 output rows)
    int lane   = tid & 31;
    int g      = lane >> 2; // 0..7
    int t      = lane & 3;  // 0..3
    int n_base = blockIdx.x * 32;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][16][136]; // 8,704 B (stride 136 bank-conflict-free)
    __shared__ uint8_t       s_W[2][32][144]; // 9,216 B (stride 144 B = 36 banks -> 0-conflict!)
    __shared__ uint32_t      s_S[2][8][33];   // 2,112 B (double-buffered 1024-K scale supertiles!)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int num_blocks_k = K >> 5;

    // 8 consecutive threads read 128 contiguous bytes (8 uint4s) of ONE weight row!
    int w_row_half = tid >> 3; // 0..15
    int w_col_u4   = tid & 7;  // 0..7
    int s_row      = tid >> 2; // 0..31
    int s_col      = tid & 3;  // 0..3
    int a_row_half = tid >> 4; // 0..7
    int a_col_u4   = tid & 15; // 0..15

    int wn0 = w_row_half,      n_abs0 = n_base + wn0;
    int wn1 = 16 + w_row_half, n_abs1 = n_base + wn1;
    int am0 = a_row_half,      am1    = 8 + a_row_half;
    int sn  = n_base + s_row;

    auto prefetch_aw = [&](int k0, uint4& a0, uint4& a1, uint4& w0, uint4& w1) {
        a0 = (am0 < M && (k0 + a_col_u4 * 8) < K)
            ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am0) * K + k0) + a_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (am1 < M && (k0 + a_col_u4 * 8) < K)
            ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am1) * K + k0) + a_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        w0 = (n_abs0 < N && (k0 + w_col_u4 * 16) < K)
            ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs0) * K + k0) + w_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (n_abs1 < N && (k0 + w_col_u4 * 16) < K)
            ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs1) * K + k0) + w_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto prefetch_scales_super = [&](int bk_super, uint2& sv) {
        if (sn < N && bk_super < num_blocks_k) {
            const uint8_t* sp = W_scale + static_cast<int64_t>(sn) * num_blocks_k + bk_super;
            if (bk_super + 32 <= num_blocks_k) {
                // 100% coalesced 32B/row sector load (cached in L2, zero .cs thrashing!)
                sv = *reinterpret_cast<const uint2*>(sp + s_col * 8);
            } else if (bk_super + 16 <= num_blocks_k) {
                // Exact 512-K remainder (e.g. gdp.wo K=1536 -> 48 blocks = 32 + 16)
                sv.x = *reinterpret_cast<const uint32_t*>(sp + s_col * 4);
                sv.y = 0u;
            } else {
                // Generic tail for arbitrary K % 32 == 0
                int rem = num_blocks_k - bk_super;
                uint32_t p0 = 0u, p1 = 0u;
                int b0 = s_col * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (b0 + j < rem)     p0 |= static_cast<uint32_t>(sp[b0 + j]) << (j * 8);
                    if (b0 + 4 + j < rem) p1 |= static_cast<uint32_t>(sp[b0 + 4 + j]) << (j * 8);
                }
                sv = make_uint2(p0, p1);
            }
        } else {
            sv = make_uint2(0u, 0u);
        }
    };

    auto store_scales_super = [&](int sbuf, int bk_super, uint2 sv) {
        if (bk_super + 32 <= num_blocks_k) {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        } else if (bk_super + 16 <= num_blocks_k) {
            s_S[sbuf][s_col][s_row] = sv.x;
        } else {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        }
    };

    // Prologue: load tile 0 (A, W) and supertile 0 (scales) into stage 0
    uint4 r_a0, r_a1, r_w0, r_w1;
    uint2 r_sv;
    prefetch_aw(0, r_a0, r_a1, r_w0, r_w1);
    prefetch_scales_super(0, r_sv);
    *reinterpret_cast<uint4*>(&s_A[0][am0][a_col_u4 * 8])  = r_a0;
    *reinterpret_cast<uint4*>(&s_A[0][am1][a_col_u4 * 8])  = r_a1;
    *reinterpret_cast<uint4*>(&s_W[0][wn0][w_col_u4 * 16]) = r_w0;
    *reinterpret_cast<uint4*>(&s_W[0][wn1][w_col_u4 * 16]) = r_w1;
    store_scales_super(0, 0, r_sv);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 128, ++tile_idx) {
        int cur  = tile_idx & 1;
        int nxt  = cur ^ 1;
        int sub  = tile_idx & 7;
        int sbuf = (tile_idx >> 3) & 1;
        int k_next = k0 + 128;

        // Issue NEXT tile DRAM loads into registers BEFORE running 8 Tensor Core MMAs!
        if (k_next < K) {
            prefetch_aw(k_next, r_a0, r_a1, r_w0, r_w1);
            if (sub == 7) {
                prefetch_scales_super(k_next >> 5, r_sv);
            }
        }

        int bk0 = k0 >> 5;
        int n_blocks = (bk0 + 4 <= num_blocks_k) ? 4 : (num_blocks_k - bk0);
        uint32_t sc_pack = s_S[sbuf][sub][n_loc];

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < n_blocks) {
                int kb = b * 32;
                float sc = ue8m0_to_float(static_cast<uint8_t>((sc_pack >> (b * 8)) & 0xFFu));
                uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t     ]);
                uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t     ]);
                uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t +  8]);
                uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t +  8]);
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&s_W[cur][n_loc][kb]);
                uint32_t b0_lo = decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                uint32_t b1_lo = decode_fp8x2_to_bf162_u32(w16[t +  4], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t + 16]);
                uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t + 16]);
                uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t + 24]);
                uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t + 24]);
                uint32_t b0_hi = decode_fp8x2_to_bf162_u32(w16[t +  8], sc);
                uint32_t b1_hi = decode_fp8x2_to_bf162_u32(w16[t + 12], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
            }
        }

        if (k_next < K) {
            *reinterpret_cast<uint4*>(&s_A[nxt][am0][a_col_u4 * 8])  = r_a0;
            *reinterpret_cast<uint4*>(&s_A[nxt][am1][a_col_u4 * 8])  = r_a1;
            *reinterpret_cast<uint4*>(&s_W[nxt][wn0][w_col_u4 * 16]) = r_w0;
            *reinterpret_cast<uint4*>(&s_W[nxt][wn1][w_col_u4 * 16]) = r_w1;
            if (sub == 7) {
                store_scales_super(sbuf ^ 1, k_next >> 5, r_sv);
            }
            __syncthreads();
        }
    }

    int col = n_base + warp * 8 + 2 * t;
    if constexpr (!ACCUM) {
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g)     * N + col]) = make_float2(d0, d1);
                if (g + 8 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = make_float2(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = d0;
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = d2;
            }
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g)     * N + col]) = __floats2bfloat162_rn(d0, d1);
                if (g + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = __floats2bfloat162_rn(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = __float2bfloat16(d0);
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = __float2bfloat16(d2);
            }
        }
    } else {
        auto store_val = [&](int row, int c, float v) {
            if (row < M && c < N) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    Y[static_cast<int64_t>(row) * N + c] += v;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                    Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                }
            }
        };
        store_val(g,     col,     d0);
        store_val(g,     col + 1, d1);
        store_val(g + 8, col,     d2);
        store_val(g + 8, col + 1, d3);
    }
}

// ============================================================================
// Round 8 W1B: Zero-s_W Register-Direct Tensor Core GEMV (M = 5..32)
//   1) certify_mxfp8_rebase_kernel: one-time load-time certification for PTX 9.0 rebase
//   2) gemv_bf16_tc_kernel<M_TILES, BN>: 8-lane 2-row octet + 1 SHFL.BFLY(4), zero s_W
//   3) gemv_bf16_tc_smalln_kernel<M_TILES>: 4-warp intra-CTA Split-K for N <= 192
//   4) gemv_mxfp8_tc_v2_kernel<M_TILES, BN, REBASE>: zero s_W, zero s_S, transpose_mx32
// ============================================================================

__global__ void certify_mxfp8_rebase_kernel(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    int64_t n_data,
    int64_t n_scale,
    int32_t* __restrict__ d_bad_flag)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int bad = 0;
    for (int64_t i = tid; i < n_scale; i += stride) {
        uint8_t e = W_scale[i];
        if (e != 0 && (e < 10 || e > 142)) {
            bad = 1;
            break;
        }
    }
    if (!bad) {
        // Check 4 FP8 bytes at a time for E4M3 NaN (0x7f or 0xff -> (b & 0x7f) == 0x7f)
        int64_t n_u32 = n_data >> 2;
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(W_data);
        for (int64_t i = tid; i < n_u32; i += stride) {
            uint32_t v = wp[i];
            if (((v & 0x7Fu) == 0x7Fu) || (((v >> 8) & 0x7Fu) == 0x7Fu) ||
                (((v >> 16) & 0x7Fu) == 0x7Fu) || (((v >> 24) & 0x7Fu) == 0x7Fu)) {
                bad = 1;
                break;
            }
        }
    }
    if (bad) atomicExch(d_bad_flag, 1);
}

// ============================================================================
// Round 8 W1B: 128B-Coalesced Double-Buffered Tensor Core GEMV (M = 5..32)
//   Why 128B coalesced s_W? On GB10 LPDDR5X, 8 consecutive threads x uint4 (128B/row)
//   achieves 248 GB/s (100% DRAM roof), whereas 32B strided row loads hit only ~110 GB/s!
//   1) gemv_bf16_tc_kernel<M_TILES, BN>: 128B-coalesced BF16 TC (M=5..32, BN=16/32)
//   2) gemv_bf16_tc_smalln_kernel<M_TILES>: 4-warp intra-CTA Split-K w/ 128B coalesced loads (N<=192)
//   3) gemv_mxfp8_tc_v2_kernel<M_TILES, BN, REBASE>: 128B-coalesced MXFP8 TC (M=5..32, BN=32/64, PTX 9.0 rebase)
// ============================================================================

template <int M_TILES, int BN, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    static_assert(BN == 16 || BN == 32);
    constexpr int WARPS   = BN / 8;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    // Double-buffered 128B-coalesced BK=64 tiles (stride 72 BF16 = 144 B = 36 banks -> 0 bank conflicts!)
    __shared__ __nv_bfloat16 s_A[2][M_MAX][72];
    __shared__ __nv_bfloat16 s_W[2][BN][72];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    // 8 consecutive threads read 128 contiguous bytes (64 BF16 = 8 uint4s) of ONE row!
    constexpr int A_U4_TOT  = M_MAX * 8;
    constexpr int W_U4_TOT  = BN * 8;
    constexpr int A_PER_T   = (A_U4_TOT + THREADS - 1) / THREADS;
    constexpr int W_PER_T   = W_U4_TOT / THREADS; // exact: BN=16 -> 2, BN=32 -> 2!

    auto prefetch_aw = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                int am   = idx >> 3;
                int col8 = idx & 7;
                a_reg[i] = (am < M && (k0 + col8 * 8) < K)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx  = tid + i * THREADS;
            int wn   = idx >> 3;
            int col8 = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 8) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_abs) * K + k0) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                *reinterpret_cast<uint4*>(&s_A[buf][idx >> 3][(idx & 7) * 8]) = a_reg[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 8]) = w_reg[i];
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    prefetch_aw(0, r_a, r_w);
    store_aw(0, r_a, r_w);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 64, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int k_next = k0 + 64;

        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t    ]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t    ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t    ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

// Intra-CTA 4-warp Split-K BF16 TC GEMV for tiny N (N <= 192) with 128B coalesced loads!
template <int M_TILES, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_tc_smalln_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    constexpr int WARPS   = 4;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[M_MAX][264];       // 8,448 B (M=16) or 16,896 B (M=32)
    __shared__ __nv_bfloat16 s_W[WARPS][8][72];     // 4,608 B (each warp loads 8 rows x 128B coalesced!)
    __shared__ float         s_red[WARPS][32][4 * M_TILES];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int wr_lo = lane >> 3; // 0..3 (8 consecutive lanes load 128B = 64 BF16 of 1 row!)
    const int wc8   = lane & 7;  // 0..7
    constexpr int TOTAL_A_U4 = M_MAX * 32;

    for (int k0 = 0; k0 < K; k0 += 256) {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_A_U4; idx += THREADS) {
            int am    = idx >> 5;
            int col32 = idx & 31;
            uint4 v = (am < M && (k0 + col32 * 8) < K)
                ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col32)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[am][col32 * 8]) = v;
        }
        const int kw = k0 + warp * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r_loc = p * 4 + wr_lo;
            int n_abs = n_base + r_loc;
            uint4 wv = (n_abs < N && (kw + wc8 * 8) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_abs) * K + kw) + wc8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[warp][r_loc][wc8 * 8]) = wv;
        }
        __syncthreads();

        if (kw < K) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int ks = warp * 64 + s * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[warp][g][s * 16 + 2 * t    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[warp][g][s * 16 + 2 * t + 8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mb = mt * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g    ][ks + 2 * t    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g + 8][ks + 2 * t    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g    ][ks + 2 * t + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g + 8][ks + 2 * t + 8]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        s_red[warp][lane][mt * 4 + 0] = d0[mt];
        s_red[warp][lane][mt * 4 + 1] = d1[mt];
        s_red[warp][lane][mt * 4 + 2] = d2[mt];
        s_red[warp][lane][mt * 4 + 3] = d3[mt];
    }
    __syncthreads();

    if (warp == 0) {
        const int col = n_base + 2 * t;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s0 = s_red[0][lane][mt * 4 + 0] + s_red[1][lane][mt * 4 + 0] + s_red[2][lane][mt * 4 + 0] + s_red[3][lane][mt * 4 + 0];
            float s1 = s_red[0][lane][mt * 4 + 1] + s_red[1][lane][mt * 4 + 1] + s_red[2][lane][mt * 4 + 1] + s_red[3][lane][mt * 4 + 1];
            float s2 = s_red[0][lane][mt * 4 + 2] + s_red[1][lane][mt * 4 + 2] + s_red[2][lane][mt * 4 + 2] + s_red[3][lane][mt * 4 + 2];
            float s3 = s_red[0][lane][mt * 4 + 3] + s_red[1][lane][mt * 4 + 3] + s_red[2][lane][mt * 4 + 3] + s_red[3][lane][mt * 4 + 3];
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if constexpr (!ACCUM) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if (col + 1 < N) {
                        if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(s0, s1);
                        if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(s2, s3);
                    } else if (col < N) {
                        if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = s0;
                        if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = s2;
                    }
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if (col + 1 < N) {
                        if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(s0, s1);
                        if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(s2, s3);
                    } else if (col < N) {
                        if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(s0);
                        if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(s2);
                    }
                }
            } else {
                auto store_val = [&](int row, int c, float v) {
                    if (row < M && c < N) {
                        if constexpr (F32_OUT) {
                            float* Y = reinterpret_cast<float*>(Y_ptr);
                            Y[static_cast<int64_t>(row) * N + c] += v;
                        } else {
                            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                            float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                            Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                        }
                    }
                };
                store_val(r0, col,     s0);
                store_val(r0, col + 1, s1);
                store_val(r1, col,     s2);
                store_val(r1, col + 1, s3);
            }
        }
    }
}

// Round 8 W1B: 128B-Coalesced Double-Buffered 1-Barrier MXFP8 TC GEMV v2 (M = 5..32, BN = 32 or 64)
//   - Preserves 100% 128B-burst coalescing through s_W (sustains 248 GB/s DRAM roof on GB10!)
//   - Adds M_TILES=2 (M=17..32) dual-tile weight reuse + BN=64 (2x s_A reuse) + PTX 9.0 BF16x2 rebase!
template <int M_TILES, int BN, bool REBASE, bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_tc_v2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    static_assert(BN == 32 || BN == 64);
    constexpr int WARPS   = BN / 8;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ uint8_t       s_W[2][BN][144];
    __shared__ uint32_t      s_S[2][8][BN + 1];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int num_blocks_k = K >> 5;
    // 8 consecutive threads read 128 contiguous bytes (8 uint4s) of ONE weight row!
    // 16 consecutive threads read 256 contiguous bytes (16 uint4s = 128 BF16) of ONE X row!
    constexpr int A_U4_TOT = M_MAX * 16;
    constexpr int W_U4_TOT = BN * 8;
    constexpr int A_PER_T  = (A_U4_TOT + THREADS - 1) / THREADS;
    constexpr int W_PER_T  = W_U4_TOT / THREADS; // Always 2!
    const int s_row = tid >> 2; // 0..BN-1
    const int s_col = tid & 3;  // 0..3
    const int sn    = n_base + s_row;

    auto prefetch_aw = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                int am    = idx >> 4;
                int col16 = idx & 15;
                a_reg[i] = (am < M && (k0 + col16 * 8) < K)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int wn    = idx >> 3;
            int col8  = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 16) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs) * K + k0) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                *reinterpret_cast<uint4*>(&s_A[buf][idx >> 4][(idx & 15) * 8]) = a_reg[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 16]) = w_reg[i];
        }
    };

    auto prefetch_scales_super = [&](int bk_super, uint2& sv) {
        if (sn < N && bk_super < num_blocks_k) {
            const uint8_t* sp = W_scale + static_cast<int64_t>(sn) * num_blocks_k + bk_super;
            if (bk_super + 32 <= num_blocks_k) {
                sv = *reinterpret_cast<const uint2*>(sp + s_col * 8);
            } else if (bk_super + 16 <= num_blocks_k) {
                sv.x = *reinterpret_cast<const uint32_t*>(sp + s_col * 4);
                sv.y = 0u;
            } else {
                int rem = num_blocks_k - bk_super;
                uint32_t p0 = 0u, p1 = 0u;
                int b0 = s_col * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (b0 + j < rem)     p0 |= static_cast<uint32_t>(sp[b0 + j]) << (j * 8);
                    if (b0 + 4 + j < rem) p1 |= static_cast<uint32_t>(sp[b0 + 4 + j]) << (j * 8);
                }
                sv = make_uint2(p0, p1);
            }
        } else {
            sv = make_uint2(0u, 0u);
        }
    };

    auto store_scales_super = [&](int sbuf, int bk_super, uint2 sv) {
        if (bk_super + 32 <= num_blocks_k) {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        } else if (bk_super + 16 <= num_blocks_k) {
            s_S[sbuf][s_col][s_row] = sv.x;
        } else {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    uint2 r_sv;
    prefetch_aw(0, r_a, r_w);
    prefetch_scales_super(0, r_sv);
    store_aw(0, r_a, r_w);
    store_scales_super(0, 0, r_sv);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 128, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int sub    = tile_idx & 7;
        const int sbuf   = (tile_idx >> 3) & 1;
        const int k_next = k0 + 128;

        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
            if (sub == 7) {
                prefetch_scales_super(k_next >> 5, r_sv);
            }
        }

        const int bk0 = k0 >> 5;
        const int n_blocks = (bk0 + 4 <= num_blocks_k) ? 4 : (num_blocks_k - bk0);
        const uint32_t sc_pack = s_S[sbuf][sub][n_loc];

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < n_blocks) {
                const int kb = b * 32;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&s_W[cur][n_loc][kb]);
                uint8_t e8 = static_cast<uint8_t>((sc_pack >> (b * 8)) & 0xFFu);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                if constexpr (REBASE) {
                    uint32_t s_bf = ue8m0_to_bf162_rebased(e8);
                    b0_lo = decode_mx8_pair_rebase(w16[t     ], s_bf);
                    b1_lo = decode_mx8_pair_rebase(w16[t +  4], s_bf);
                    b0_hi = decode_mx8_pair_rebase(w16[t +  8], s_bf);
                    b1_hi = decode_mx8_pair_rebase(w16[t + 12], s_bf);
                } else {
                    float sc = ue8m0_to_float(e8);
                    b0_lo = decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                    b1_lo = decode_fp8x2_to_bf162_u32(w16[t +  4], sc);
                    b0_hi = decode_fp8x2_to_bf162_u32(w16[t +  8], sc);
                    b1_hi = decode_fp8x2_to_bf162_u32(w16[t + 12], sc);
                }

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mb = mt * 16;
                    uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t     ]);
                    uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t     ]);
                    uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t +  8]);
                    uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t +  8]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                    uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 16]);
                    uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 16]);
                    uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 24]);
                    uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 24]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
                }
            }
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            if (sub == 7) {
                store_scales_super(sbuf ^ 1, k_next >> 5, r_sv);
            }
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

template <bool ACCUM, bool F32_OUT = false>
__global__ void gemv_mxfp4_tc_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int tid    = threadIdx.x;
    int warp   = tid >> 5;
    int lane   = tid & 31;
    int g      = lane >> 2;
    int t      = lane & 3;
    int n_base = blockIdx.x * 32;
    if (n_base >= N) return;

    // BK = 256 -> 128 contiguous bytes of packed MXFP4 per row (8 MX blocks = 1 full 128B L2 line!)
    __shared__ __nv_bfloat16 s_A[16][264]; // 8,448 B (stride 264 bank-conflict-free)
    __shared__ uint8_t       s_W[32][144]; // 4,608 B (stride 144 B = 36 banks -> 0-conflict 16B-aligned!)
    __shared__ float         s_S[32][8];   // 1,024 B (32 rows x 8 UE8M0 scales)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int num_blocks_k = K / 32;

    int w_row_half = tid >> 3; // 0..15 (8 consecutive threads load 128 contiguous bytes!)
    int w_col_u4   = tid & 7;  // 0..7
    int a_row_q    = tid >> 5; // 0..3 (32 consecutive threads load 256 BF16 = 512 B!)
    int a_col_u4   = tid & 31; // 0..31

    for (int k0 = 0; k0 < K; k0 += 256) {
        int bk0 = k0 >> 5;
        int n_blocks = (bk0 + 8 <= num_blocks_k) ? 8 : (num_blocks_k - bk0);

        // 1. Coalesced load of s_A[0..15][0..255] (4 iterations of 128 threads)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int am = p * 4 + a_row_q;
            if (am < M && (k0 + a_col_u4 * 8) < K) {
                const uint4* a_ptr = reinterpret_cast<const uint4*>(
                    X + static_cast<int64_t>(am) * K + k0);
                *reinterpret_cast<uint4*>(&s_A[am][a_col_u4 * 8]) = ld_ca_u4(a_ptr + a_col_u4);
            } else {
                *reinterpret_cast<uint4*>(&s_A[am][a_col_u4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 2. 128-byte coalesced streaming load of s_W[0..31][0..127] (2 iterations of 128 threads)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int wn = p * 16 + w_row_half;
            int n_abs = n_base + wn;
            if (n_abs < N && (k0 / 2 + w_col_u4 * 16) < (K / 2)) {
                const uint4* w_ptr = reinterpret_cast<const uint4*>(
                    W_data + static_cast<int64_t>(n_abs) * (K / 2) + (k0 / 2));
                *reinterpret_cast<uint4*>(&s_W[wn][w_col_u4 * 16]) = ld_cs_u4(w_ptr + w_col_u4);
            } else {
                *reinterpret_cast<uint4*>(&s_W[wn][w_col_u4 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 3. Load 32x8 UE8M0 scales (2 iterations of 128 threads)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int sn = p * 16 + w_row_half;
            int n_abs = n_base + sn;
            s_S[sn][w_col_u4] = (n_abs < N && (bk0 + w_col_u4) < num_blocks_k)
                ? ue8m0_to_float(ld_cs_u8(W_scale + static_cast<int64_t>(n_abs) * num_blocks_k + bk0 + w_col_u4))
                : 0.0f;
        }
        __syncthreads();

        // 4. Execute 8 consecutive BK=32 MXFP4 blocks (16 m16n8k16 Tensor Core MMAs!)
        int n_loc = warp * 8 + g;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < n_blocks) {
                int kb = b * 32;
                int wb = b * 16;
                float sc = s_S[n_loc][b];
                uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t     ]);
                uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t     ]);
                uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t +  8]);
                uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t +  8]);
                uint32_t b0_lo = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t     ], sc);
                uint32_t b1_lo = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t +  4], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t + 16]);
                uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t + 16]);
                uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t + 24]);
                uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t + 24]);
                uint32_t b0_hi = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t +  8], sc);
                uint32_t b1_hi = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t + 12], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
            }
        }
        __syncthreads();
    }

    int col = n_base + warp * 8 + 2 * t;
    if constexpr (!ACCUM) {
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g)     * N + col]) = make_float2(d0, d1);
                if (g + 8 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = make_float2(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = d0;
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = d2;
            }
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g)     * N + col]) = __floats2bfloat162_rn(d0, d1);
                if (g + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = __floats2bfloat162_rn(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = __float2bfloat16(d0);
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = __float2bfloat16(d2);
            }
        }
    } else {
        auto store_val = [&](int row, int c, float v) {
            if (row < M && c < N) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    Y[static_cast<int64_t>(row) * N + c] += v;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                    Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                }
            }
        };
        store_val(g,     col,     d0);
        store_val(g,     col + 1, d1);
        store_val(g + 8, col,     d2);
        store_val(g + 8, col + 1, d3);
    }
}

// Fast vectorized GPU Dequantization kernels for tiled cuBLAS prefill GEMM (M > 16)
// 16 threads per 32-element MX block -> each thread writes 1 packed __nv_bfloat162!
__global__ void dequant_mxfp8_to_bf16_kernel(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;
    float sc = ue8m0_to_float(ld_cs_u8(W_scale + half_warp));
    uint16_t packed = reinterpret_cast<const uint16_t*>(W_data + half_warp * 32)[pair];
    float2 wf = decode_fp8x2_hw(packed);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16 + half_warp * 32)[pair] = out2;
}

__global__ void dequant_mxfp4_to_bf16_kernel(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;
    float sc = ue8m0_to_float(W_scale[half_warp]);
    uint8_t byte = W_data[half_warp * 16 + pair];
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16 + half_warp * 32)[pair] = out2;
}

__global__ void dequant_mxfp4_experts_batch_kernel(
    const uint8_t* __restrict__ W_data_base,
    const uint8_t* __restrict__ W_scale_base,
    const int32_t* __restrict__ expert_ids,
    __nv_bfloat16* __restrict__ dst_bf16_base,
    int num_experts_batch, int rows, int K)
{
    int64_t blks_per_expert = static_cast<int64_t>(rows) * (K / 32);
    int64_t total_blks = static_cast<int64_t>(num_experts_batch) * blks_per_expert;
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;

    int bi = static_cast<int>(half_warp / blks_per_expert);
    int64_t local_blk = half_warp - static_cast<int64_t>(bi) * blks_per_expert;
    int e = expert_ids[bi];

    int64_t src_blk = static_cast<int64_t>(e) * blks_per_expert + local_blk;
    float sc = ue8m0_to_float(W_scale_base[src_blk]);
    uint8_t byte = W_data_base[src_blk * 16 + pair];
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16_base + half_warp * 32)[pair] = out2;
}

// Persistent cached cuBLAS handle + 32 MiB workspace (zero per-call descriptor/heuristic overhead!)
void* get_cached_cublas_ws(size_t* out_bytes = nullptr) {
    static void* g_ws = nullptr;
    static std::once_flag g_ws_once;
    constexpr size_t WS_BYTES = 32ULL * 1024 * 1024;
    std::call_once(g_ws_once, []() {
        NC_CUDA_CHECK(cudaMalloc(&g_ws, WS_BYTES));
    });
    if (out_bytes) *out_bytes = WS_BYTES;
    return g_ws;
}

cublasHandle_t get_cached_cublas_handle(cudaStream_t stream) {
    static cublasHandle_t g_handle = nullptr;
    static cudaStream_t g_last_stream = reinterpret_cast<cudaStream_t>(0x1);
    static std::once_flag g_once;
    std::call_once(g_once, []() {
        NC_CUBLAS_CHECK(cublasCreate(&g_handle));
        NC_CUBLAS_CHECK(cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH));
        size_t ws_bytes = 0;
        void* ws = get_cached_cublas_ws(&ws_bytes);
        NC_CUBLAS_CHECK(cublasSetWorkspace(g_handle, ws, ws_bytes));
    });
    if (stream != g_last_stream) {
        NC_CUBLAS_CHECK(cublasSetStream(g_handle, stream));
        g_last_stream = stream;
    }
    return g_handle;
}

// Round 3 Bet 1B: 128x4 cuBLASLt MXFP8 UE8M0 scale tiling + vectorized activation quantizer
__device__ __forceinline__ size_t mxfp8_lt_offset_dev(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

__global__ void pack_mxfp8_scales_lt_kernel(
    const uint8_t* __restrict__ src_flat, // [N, K/32]
    uint8_t* __restrict__ dst_lt,
    int N, int K, int sf_rows)
{
    int G = K >> 5;
    int64_t total = static_cast<int64_t>(sf_rows) * G;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = static_cast<int>(idx / G);
    int g = static_cast<int>(idx - static_cast<int64_t>(r) * G);
    uint8_t val = (r < N) ? src_flat[static_cast<int64_t>(r) * G + g] : 0u;
    dst_lt[mxfp8_lt_offset_dev(r, g, K)] = val;
}

// Fast vectorized BF16 [M, K] -> E4M3 [M, K] + 128x4 tiled UE8M0 scales (zero-filling padded rows M..sf_rows-1!)
// 4 threads per 32-element MX block -> each thread loads 8 BF16 (uint4) and writes 8 E4M3 (uint2)!
__global__ void quantize_bf16_to_mxfp8_lt_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int M, int K, int sf_rows)
{
    int G = K >> 5;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * G;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int sub = threadIdx.x & 3; // 0..3 (8 elements per thread)
    if (blk >= total_blks) return;

    int r = static_cast<int>(blk / G);
    int g = static_cast<int>(blk - static_cast<int64_t>(r) * G);

    if (r >= M) {
        if (sub == 0) {
            dst_scale_lt[mxfp8_lt_offset_dev(r, g, K)] = 0u;
        }
        return;
    }

    int64_t base = static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 32 + sub * 8;
    uint4 xv = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(x2[j]);
        vf[j * 2 + 0] = f2.x;
        vf[j * 2 + 1] = f2.y;
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);

    uint8_t q8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float qf = fminf(fmaxf(vf[j] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 qv(qf);
        q8[j] = qv.__x;
    }
    uint2 packed;
    packed.x = static_cast<uint32_t>(q8[0]) | (static_cast<uint32_t>(q8[1]) << 8) |
               (static_cast<uint32_t>(q8[2]) << 16) | (static_cast<uint32_t>(q8[3]) << 24);
    packed.y = static_cast<uint32_t>(q8[4]) | (static_cast<uint32_t>(q8[5]) << 8) |
               (static_cast<uint32_t>(q8[6]) << 16) | (static_cast<uint32_t>(q8[7]) << 24);
    *reinterpret_cast<uint2*>(dst_fp8 + base) = packed;

    if (sub == 0) {
        dst_scale_lt[mxfp8_lt_offset_dev(r, g, K)] = e8m0;
    }
}

struct Mx8PlanKey {
    int M, N, K;
    bool accum;
    bool operator==(const Mx8PlanKey& o) const {
        return M == o.M && N == o.N && K == o.K && accum == o.accum;
    }
};
struct Mx8PlanKeyHash {
    size_t operator()(const Mx8PlanKey& k) const {
        size_t h = static_cast<size_t>(k.M) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 40503ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 12289ULL + (h << 6) + (h >> 2);
        h ^= k.accum ? 0x9e3779b9ULL : 0ULL;
        return h;
    }
};
struct Mx8CachedPlan {
    bool valid = false;
    bool tuned = false;
    int  num_cands = 0;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulAlgo_t cands[8]{};
    cublasLtMatmulDesc_t   desc   = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
};

struct Mx8BucketKey {
    int M_bucket, N, K;
    bool operator==(const Mx8BucketKey& o) const {
        return M_bucket == o.M_bucket && N == o.N && K == o.K;
    }
};
struct Mx8BucketKeyHash {
    size_t operator()(const Mx8BucketKey& k) const {
        size_t h = static_cast<size_t>(k.M_bucket) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 40503ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 12289ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static int mx8_m_bucket(int M) {
    if (M >= 3072) return 4096;
    if (M >= 1536) return 2048;
    return 128;
}

static std::mutex g_mx8_plan_mu;
static std::unordered_map<Mx8BucketKey, cublasLtMatmulAlgo_t, Mx8BucketKeyHash> g_mx8_bucket_best;

Mx8CachedPlan* get_or_create_mx8_plan(cublasLtHandle_t lt, int M, int N, int K, bool accumulate_y) {
    static std::unordered_map<Mx8PlanKey, Mx8CachedPlan*, Mx8PlanKeyHash> g_cache;
    Mx8PlanKey key{M, N, K, accumulate_y};
    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto it = g_cache.find(key);
        if (it != g_cache.end()) return it->second;
    }

    auto* plan = new Mx8CachedPlan();
    if (lt == nullptr || M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || ((2 * N) % 16) != 0) {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }

    size_t ws_bytes = 0;
    void* ws = get_cached_cublas_ws(&ws_bytes);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr, d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup_all = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc) cublasLtMatmulDescDestroy(desc);
    };

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        cleanup_all();
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* dummy_sf = ws;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));

    if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup_all();
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    // Round 5 v5.5: Check if an empirically-tuned winning algo already exists for this (M_bucket, N, K)!
    bool matched_bucket = false;
    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto bit = g_mx8_bucket_best.find(Mx8BucketKey{mx8_m_bucket(M), N, K});
        if (bit != g_mx8_bucket_best.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(lt, desc, a_desc, b_desc, c_desc, d_desc, &bit->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
                plan->valid = true;
                plan->tuned = true;
                plan->algo  = bit->second;
                matched_bucket = true;
            }
        }
    }

    if (!matched_bucket) {
        cublasLtMatmulHeuristicResult_t results[16]{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, desc, a_desc, b_desc, c_desc, d_desc, pref, 16, results, &returned);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            bool picked_s1 = false;
            for (int i = 0; i < returned; ++i) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (results[i].state == CUBLAS_STATUS_SUCCESS &&
                    results[i].workspaceSize <= ws_bytes &&
                    cublasLtMatmulAlgoCheck(lt, desc, a_desc, b_desc, c_desc, d_desc, &results[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize <= ws_bytes) {
                    int splitk = 1, red = 0;
                    cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), nullptr);
                    cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), nullptr);
                    if (!plan->valid) {
                        plan->valid = true;
                        plan->algo  = results[i].algo;
                    }
                    if (splitk == 1 && red == 0) {
                        if (!picked_s1) {
                            plan->valid = true;
                            plan->algo  = results[i].algo;
                            picked_s1   = true;
                        }
                        if (plan->num_cands < 8) {
                            plan->cands[plan->num_cands++] = results[i].algo;
                        }
                    }
                }
            }
        }
    }

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (plan->valid) {
        // Persist immutable descriptors on cached plan (eliminates 700 create/destroy calls per 4K prefill!)
        plan->desc   = desc;
        plan->a_desc = a_desc;
        plan->b_desc = b_desc;
        plan->c_desc = c_desc;
        plan->d_desc = d_desc;
    } else {
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc)   cublasLtMatmulDescDestroy(desc);
    }

    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto res = g_cache.emplace(key, plan);
        if (!res.second) {
            if (plan->d_desc) cublasLtMatrixLayoutDestroy(plan->d_desc);
            if (plan->c_desc) cublasLtMatrixLayoutDestroy(plan->c_desc);
            if (plan->b_desc) cublasLtMatrixLayoutDestroy(plan->b_desc);
            if (plan->a_desc) cublasLtMatrixLayoutDestroy(plan->a_desc);
            if (plan->desc)   cublasLtMatmulDescDestroy(plan->desc);
            delete plan;
            return res.first->second;
        }
    }
    return plan;
}

// Fast Tensor Core BF16 GEMM: Y[M, N] (stride ldy) = X[M, K] @ W[N, K]^T
void run_cublas_bf16_gemm_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K,
    int ldy,
    bool accumulate_y,
    cudaStream_t stream)
{
    cublasHandle_t handle = get_cached_cublas_handle(stream);
    float alpha = 1.0f;
    float beta  = accumulate_y ? 1.0f : 0.0f;
    // Col-major: Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
    NC_CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, ldy,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Fast Tensor Core BF16 -> FP32 GEMM (used for MoE router gate during prefill!)
void run_cublas_bf16_to_f32_gemm_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    cublasHandle_t handle = get_cached_cublas_handle(stream);
    float alpha = 1.0f;
    float beta  = 0.0f;
    NC_CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

void launch_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* src_bf16,
    const float* opt_qscale_f32,
    uint8_t* dst_fp8,
    uint8_t* dst_ue8m0,
    int N, int K,
    cudaStream_t stream)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int warps_per_blk = 8;
    int grid = static_cast<int>((total_blocks + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_mxfp8_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        src_bf16, opt_qscale_f32, dst_fp8, dst_ue8m0, N, K);
}

void launch_quantize_bf16_to_mxfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_fp4_packed,
    uint8_t* dst_ue8m0,
    int N, int K,
    cudaStream_t stream)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int warps_per_blk = 8;
    int grid = static_cast<int>((total_blocks + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_mxfp4_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        src_bf16, dst_fp4_packed, dst_ue8m0, N, K);
}

void launch_quantize_bf16_to_int4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_int4_packed,
    uint8_t* dst_meta_bf162,
    int N, int K, int group_size,
    cudaStream_t stream)
{
    auto* meta = reinterpret_cast<__nv_bfloat162*>(dst_meta_bf162);
    if (group_size == 16) {
        int64_t total_grps = static_cast<int64_t>(N) * (K / 16);
        int grps_per_blk = 16; // 256 threads / 16
        int grid = static_cast<int>((total_grps + grps_per_blk - 1) / grps_per_blk);
        quantize_bf16_to_int4_mse_kernel<16><<<grid, 256, 0, stream>>>(
            src_bf16, dst_int4_packed, meta, N, K);
    } else {
        int64_t total_grps = static_cast<int64_t>(N) * (K / 32);
        int grps_per_blk = 8; // 256 threads / 32
        int grid = static_cast<int>((total_grps + grps_per_blk - 1) / grps_per_blk);
        quantize_bf16_to_int4_mse_kernel<32><<<grid, 256, 0, stream>>>(
            src_bf16, dst_int4_packed, meta, N, K);
    }
}

void launch_dequant_int4_rows(
    const uint8_t* W_data,
    const uint8_t* W_meta_bf162,
    __nv_bfloat16* dst_bf16,
    int rows, int K, int group_size,
    cudaStream_t stream)
{
    int64_t total_pairs = static_cast<int64_t>(rows) * (K / 2);
    int grid = static_cast<int>((total_pairs + 255) / 256);
    const auto* meta = reinterpret_cast<const __nv_bfloat162*>(W_meta_bf162);
    if (group_size == 16) {
        dequant_int4_to_bf16_kernel<16><<<grid, 256, 0, stream>>>(W_data, meta, dst_bf16, rows, K);
    } else {
        dequant_int4_to_bf16_kernel<32><<<grid, 256, 0, stream>>>(W_data, meta, dst_bf16, rows, K);
    }
}

bool launch_certify_mxfp8_rebase(
    LinearWeight& W,
    cudaStream_t stream)
{
    W.mx8_rebase_ok = false;
    if (W.mode != WeightQuantMode::MXFP8 || !W.data || !W.scale || W.N <= 0 || W.K <= 0 || (W.K % 32) != 0) {
        return false;
    }
    int32_t* d_bad = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(int32_t), stream));
    int64_t n_data  = static_cast<int64_t>(W.N) * W.K;
    int64_t n_scale = static_cast<int64_t>(W.N) * (W.K / 32);
    certify_mxfp8_rebase_kernel<<<256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W.data), W.scale, n_data, n_scale, d_bad);
    int32_t h_bad = 1;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaFree(d_bad));
    W.mx8_rebase_ok = (h_bad == 0);
    return W.mx8_rebase_ok;
}

namespace {

inline bool env_dense_bf16_tc() {
    static const bool v = []() {
        const char* e = std::getenv("NC_DENSE_BF16_TC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool env_mxfp8_tc_v2() {
    static const bool v = []() {
        const char* e = std::getenv("NC_MXFP8_TC_V2");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool env_mxfp8_rebase() {
    static const bool v = []() {
        const char* e = std::getenv("NC_MXFP8_REBASE");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline int env_mxfp8_bn_override() {
    static const int v = []() {
        const char* e = std::getenv("NC_MXFP8_BN");
        return e ? std::atoi(e) : 0; // 0 = shape-adaptive
    }();
    return v;
}

template <bool ACCUM, bool F32_OUT>
void dispatch_bf16_tc(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    void* Y,
    int M, int N, int K,
    cudaStream_t stream)
{
    // Intra-CTA 4-warp Split-K (BN=8, 4 warps/CTA) saturates all 48 SMs for N <= 768
    // (w_decay_beta N=96, idx_wk N=132, gate_weight N=512, routed_down_proj N=768)!
    if (M <= 16) {
        if (N <= 768) {
            gemv_bf16_tc_smalln_kernel<1, ACCUM, F32_OUT><<<(N + 7) / 8, 128, 0, stream>>>(X, W, Y, M, N, K);
        } else {
            gemv_bf16_tc_kernel<1, 32, ACCUM, F32_OUT><<<(N + 31) / 32, 128, 0, stream>>>(X, W, Y, M, N, K);
        }
    } else {
        if (N <= 768) {
            gemv_bf16_tc_smalln_kernel<2, ACCUM, F32_OUT><<<(N + 7) / 8, 128, 0, stream>>>(X, W, Y, M, N, K);
        } else {
            gemv_bf16_tc_kernel<2, 32, ACCUM, F32_OUT><<<(N + 31) / 32, 128, 0, stream>>>(X, W, Y, M, N, K);
        }
    }
}

template <bool ACCUM, bool F32_OUT>
void dispatch_mxfp8_tc(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    void* Y,
    int M,
    cudaStream_t stream)
{
    const uint8_t* wd = static_cast<const uint8_t*>(W.data);
    const bool use_v2 = (M > 16) || env_mxfp8_tc_v2();
    if (!use_v2) {
        gemv_mxfp8_tc_kernel<ACCUM, F32_OUT><<<(W.N + 31) / 32, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        return;
    }
    const bool use_rebase = W.mx8_rebase_ok && env_mxfp8_rebase();
    const int bn_ov = env_mxfp8_bn_override();
    const bool use_bn64 = (bn_ov == 64); // BN=32 default: highest occupancy & 248 GB/s on GB10!
    if (M <= 16) {
        if (use_bn64) {
            int g = (W.N + 63) / 64;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel<1, 64, true,  ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel<1, 64, false, ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else {
            int g = (W.N + 31) / 32;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel<1, 32, true,  ACCUM, F32_OUT><<<g, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel<1, 32, false, ACCUM, F32_OUT><<<g, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        }
    } else {
        if (use_bn64) {
            int g = (W.N + 63) / 64;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel<2, 64, true,  ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel<2, 64, false, ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else {
            int g = (W.N + 31) / 32;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel<2, 32, true,  ACCUM, F32_OUT><<<g, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel<2, 32, false, ACCUM, F32_OUT><<<g, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        }
    }
}

} // namespace

void warmup_quant_gemm_kernels() {
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<1, 32, true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<1, 32, false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<2, 32, true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<2, 32, false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<1, 32, true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel<2, 32, true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel<1, 32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel<1, 32, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel<2, 32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel<2, 32, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel<1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel<2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel<2, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<32, 1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<32, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<16, 1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<16, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<16, 1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel<16, 2, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void launch_linear(
    cublasLtHandle_t lt_handle,
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* scratch_w_bf16,
    size_t scratch_bytes,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;

    // Low-batch decode / multi-stream speculative verify path:
    //   - M <= 32 for BF16 (K%16==0), MXFP8 (K%32==0), INT4_G32, INT4_G16
    //   - M <= 16 for MXFP4 and non-multiple-of-16 BF16 (K%8==0)
    const bool use_custom =
        (W.mode == WeightQuantMode::MXFP8 && M <= 32) ||
        (is_int4_quant(W.mode) && M <= 32) ||
        (W.mode == WeightQuantMode::BF16  && ((M <= 16 && (W.K % 8 == 0)) || (M <= 32 && (W.K % 16 == 0) && env_dense_bf16_tc()))) ||
        (W.mode == WeightQuantMode::MXFP4 && M <= 16);

    if (use_custom) {
        const int warps = (W.N <= 192) ? 1 : ((W.N <= 512) ? 2 : 4);
        int grid = (W.N + warps - 1) / warps;
        if (W.mode == WeightQuantMode::BF16) {
            if (M == 1) {
                if (accumulate_y) gemv_bf16_kernel<1, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel<1, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else if (M <= 4) {
                if (accumulate_y) gemv_bf16_kernel<4, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel<4, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else if ((W.K % 16 == 0) && env_dense_bf16_tc()) {
                if (accumulate_y) dispatch_bf16_tc<true,  false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
                else              dispatch_bf16_tc<false, false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
            } else if (M <= 8) {
                if (accumulate_y) gemv_bf16_kernel<8, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel<8, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else {
                if (accumulate_y) gemv_bf16_kernel<16, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel<16, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            }
        } else if (W.mode == WeightQuantMode::MXFP8) {
            if (M == 1) {
                if (accumulate_y) gemv_mxfp8_kernel<1, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp8_kernel<1, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else if (M <= 4) {
                if (accumulate_y) gemv_mxfp8_kernel<4, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp8_kernel<4, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else {
                if (accumulate_y) dispatch_mxfp8_tc<true,  false>(X, W, Y, M, stream);
                else              dispatch_mxfp8_tc<false, false>(X, W, Y, M, stream);
            }
        } else if (is_int4_quant(W.mode)) {
            const uint8_t* wd = static_cast<const uint8_t*>(W.data);
            const auto* wm = reinterpret_cast<const __nv_bfloat162*>(W.scale);
            int tc_grid = (W.N + 31) / 32;
            if (W.mode == WeightQuantMode::INT4_G16) {
                if (M == 1) {
                    if (accumulate_y) gemv_int4_kernel<16, 1, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel<16, 1, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 4) {
                    if (accumulate_y) gemv_int4_kernel<16, 4, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel<16, 4, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 16) {
                    if (accumulate_y) gemv_int4_tc_kernel<16, 1, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel<16, 1, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else {
                    if (accumulate_y) gemv_int4_tc_kernel<16, 2, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel<16, 2, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                }
            } else {
                if (M == 1) {
                    if (accumulate_y) gemv_int4_kernel<32, 1, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel<32, 1, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 4) {
                    if (accumulate_y) gemv_int4_kernel<32, 4, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel<32, 4, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 16) {
                    if (accumulate_y) gemv_int4_tc_kernel<32, 1, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel<32, 1, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else {
                    if (accumulate_y) gemv_int4_tc_kernel<32, 2, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel<32, 2, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                }
            }
        } else {
            if (M == 1) {
                if (accumulate_y) gemv_mxfp4_kernel<1, true><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_kernel<1, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else if (M == 2) {
                if (accumulate_y) gemv_mxfp4_kernel<4, true><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_kernel<4, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else {
                int tc_grid = (W.N + 31) / 32;
                if (accumulate_y) gemv_mxfp4_tc_kernel<true, false><<<tc_grid, 128, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_tc_kernel<false, false><<<tc_grid, 128, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            }
        }
        return;
    }

    // Prefill path (M > 16): saturate SM120 / SM121 Tensor Cores via cached cuBLAS GEMM!
    (void)lt_handle;
    if (W.mode == WeightQuantMode::BF16) {
        run_cublas_bf16_gemm_impl(X, static_cast<const __nv_bfloat16*>(W.data), Y,
                                  M, W.N, W.K, W.N, accumulate_y, stream);
        return;
    }
    // Round 3 Bet 1A: Bitwise-identical VRAM-gated BF16 shadow residency (eliminates 38.7 ms/4K dequant!)
    if (W.bf16_shadow != nullptr) {
        run_cublas_bf16_gemm_impl(X, W.bf16_shadow, Y,
                                  M, W.N, W.K, W.N, accumulate_y, stream);
        return;
    }

    // Tiled on-the-fly dequant -> cuBLAS Tensor Core GEMM!
    // CRITICAL: round tile rows DOWN to a multiple of 128 so every tile is 16-byte / Tensor-Core aligned!
    int raw_tile_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(W.K) * sizeof(__nv_bfloat16)));
    int aligned_tile_rows = (raw_tile_rows >= 128) ? ((raw_tile_rows / 128) * 128) : raw_tile_rows;
    int max_tile_rows = std::max(1, std::min(W.N, aligned_tile_rows));

    for (int n0 = 0; n0 < W.N; n0 += max_tile_rows) {
        int nr = std::min(max_tile_rows, W.N - n0);
        int64_t total_blks = static_cast<int64_t>(nr) * (W.K / 32);
        constexpr int BLKS_PER_CTA = 16; // 256 threads / 16 threads per MX block
        int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
        if (W.mode == WeightQuantMode::MXFP8) {
            dequant_mxfp8_to_bf16_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * W.K,
                W.scale + static_cast<int64_t>(n0) * (W.K / 32),
                scratch_w_bf16, nr, W.K);
        } else if (is_int4_quant(W.mode)) {
            int gs = int4_group_size(W.mode);
            launch_dequant_int4_rows(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * (W.K / 2),
                W.scale + static_cast<int64_t>(n0) * (W.K / gs) * 4,
                scratch_w_bf16, nr, W.K, gs, stream);
        } else {
            dequant_mxfp4_to_bf16_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * (W.K / 2),
                W.scale + static_cast<int64_t>(n0) * (W.K / 32),
                scratch_w_bf16, nr, W.K);
        }
        run_cublas_bf16_gemm_impl(X, scratch_w_bf16, Y + n0,
                                  M, nr, W.K, W.N, accumulate_y, stream);
    }
}

void launch_dequant_mxfp8_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp8_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        W_data, W_scale, dst_bf16, rows, K);
}

void launch_pack_mxfp8_scales_lt(
    const uint8_t* src_flat_scale,
    uint8_t* dst_scale_lt,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((N + 127) / 128) * 128;
    int64_t total = static_cast<int64_t>(sf_rows) * (K / 32);
    int grid = static_cast<int>((total + 255) / 256);
    pack_mxfp8_scales_lt_kernel<<<grid, 256, 0, stream>>>(
        src_flat_scale, dst_scale_lt, N, K, sf_rows);
}

void launch_quantize_bf16_to_mxfp8_lt(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int M, int K,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((M + 127) / 128) * 128;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 64; // 256 threads / 4 threads per 32-block
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    quantize_bf16_to_mxfp8_lt_kernel<<<grid, 256, 0, stream>>>(
        src_bf16, dst_fp8, dst_scale_lt, M, K, sf_rows);
}

bool check_mxfp8_lt_plan(
    cublasLtHandle_t lt_handle,
    int M, int N, int K,
    bool accumulate_y)
{
    Mx8CachedPlan* p = get_or_create_mx8_plan(lt_handle, M, N, K, accumulate_y);
    return (p != nullptr && p->valid);
}

bool launch_cublaslt_mxfp8_gemm(
    cublasLtHandle_t lt_handle,
    const uint8_t* X_fp8,
    const uint8_t* X_scale_lt,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (W.mode != WeightQuantMode::MXFP8 || W.scale_lt == nullptr) return false;
    Mx8CachedPlan* plan = get_or_create_mx8_plan(lt_handle, M, W.N, W.K, accumulate_y);
    if (plan == nullptr || !plan->valid) return false;

    size_t ws_bytes = 0;
    void* ws = get_cached_cublas_ws(&ws_bytes);

    std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
    const void* a_sf_ptr = W.scale_lt;
    const void* b_sf_ptr = X_scale_lt;
    NC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf_ptr, sizeof(a_sf_ptr)));
    NC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf_ptr, sizeof(b_sf_ptr)));

    float alpha = 1.0f;
    float beta  = accumulate_y ? 1.0f : 0.0f;

    // Round 5 v5.5: Empirically select fastest Blackwell splitk==1,red==0 tile on canonical warmup M
    // (2048 & 4096) and share winning algo across the M_bucket (zero live-prompt autotune overhead!).
    if (!plan->tuned && !accumulate_y && plan->num_cands > 1 && (M == 2048 || M == 4096)) {
        float best_ms = 1e30f;
        int best_idx = 0;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int ci = 0; ci < plan->num_cands; ++ci) {
            cublasStatus_t wst = cublasLtMatmul(
                lt_handle, plan->desc, &alpha,
                W.data, plan->a_desc, X_fp8, plan->b_desc, &beta,
                Y, plan->c_desc, Y, plan->d_desc,
                &plan->cands[ci], ws, ws_bytes, stream);
            if (wst != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, stream);
            for (int rep = 0; rep < 3; ++rep) {
                cublasLtMatmul(
                    lt_handle, plan->desc, &alpha,
                    W.data, plan->a_desc, X_fp8, plan->b_desc, &beta,
                    Y, plan->c_desc, Y, plan->d_desc,
                    &plan->cands[ci], ws, ws_bytes, stream);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = ci;
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        plan->algo  = plan->cands[best_idx];
        plan->tuned = true;
        g_mx8_bucket_best[Mx8BucketKey{mx8_m_bucket(M), W.N, W.K}] = plan->algo;
    }

    cublasStatus_t st = cublasLtMatmul(
        lt_handle, plan->desc, &alpha,
        W.data, plan->a_desc,
        X_fp8,  plan->b_desc,
        &beta,
        Y, plan->c_desc,
        Y, plan->d_desc,
        &plan->algo, ws, ws_bytes, stream);
    return (st == CUBLAS_STATUS_SUCCESS);
}

void launch_dequant_mxfp4_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp4_to_bf16_kernel<<<grid, 256, 0, stream>>>(
        W_data, W_scale, dst_bf16, rows, K);
}

void launch_dequant_mxfp4_experts_batch(
    const uint8_t* W_data_base,
    const uint8_t* W_scale_base,
    const int32_t* d_expert_ids,
    __nv_bfloat16* dst_bf16_base,
    int num_experts_batch, int rows, int K,
    cudaStream_t stream)
{
    if (num_experts_batch <= 0) return;
    int64_t total_blks = static_cast<int64_t>(num_experts_batch) * rows * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp4_experts_batch_kernel<<<grid, 256, 0, stream>>>(
        W_data_base, W_scale_base, d_expert_ids, dst_bf16_base,
        num_experts_batch, rows, K);
}

void launch_cublas_bf16_gemm(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K, int ldy,
    bool accumulate_y,
    cudaStream_t stream)
{
    run_cublas_bf16_gemm_impl(X, W, Y, M, N, K, ldy, accumulate_y, stream);
}

void launch_linear_f32_out(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    float* Y_f32,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;

    // Fast cuBLAS Tensor Core path for BF16 router gate during prefill (M > 32, or M > 16 if TC disabled)!
    const int bf16_tc_max = (env_dense_bf16_tc() && (W.K % 16 == 0)) ? 32 : 16;
    if (M > bf16_tc_max && W.mode == WeightQuantMode::BF16) {
        run_cublas_bf16_to_f32_gemm_impl(
            X, static_cast<const __nv_bfloat16*>(W.data), Y_f32, M, W.N, W.K, stream);
        return;
    }

    const int warps = (W.N <= 192) ? 1 : ((W.N <= 512) ? 2 : 4);
    int grid = (W.N + warps - 1) / warps;
    const int step_m = (W.mode == WeightQuantMode::MXFP8 || is_int4_quant(W.mode) || (W.mode == WeightQuantMode::BF16 && bf16_tc_max == 32)) ? 32 : 16;
    for (int m0 = 0; m0 < M; m0 += step_m) {
        int mb = std::min(step_m, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W.K;
        float* ym = Y_f32 + static_cast<int64_t>(m0) * W.N;
        if (W.mode == WeightQuantMode::BF16) {
            if (mb == 1)      gemv_bf16_kernel<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else if (mb <= 4) gemv_bf16_kernel<4, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else if ((W.K % 16 == 0) && env_dense_bf16_tc()) {
                dispatch_bf16_tc<false, true>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K, stream);
            } else if (mb <= 8) gemv_bf16_kernel<8, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else              gemv_bf16_kernel<16, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
        } else if (W.mode == WeightQuantMode::MXFP8) {
            if (mb == 1)      gemv_mxfp8_kernel<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else if (mb <= 4) gemv_mxfp8_kernel<4, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else if (mb <= 6) gemv_mxfp8_kernel<6, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else              dispatch_mxfp8_tc<false, true>(xm, W, ym, mb, stream);
        } else if (is_int4_quant(W.mode)) {
            const uint8_t* wd = static_cast<const uint8_t*>(W.data);
            const auto* wm = reinterpret_cast<const __nv_bfloat162*>(W.scale);
            int tc_grid = (W.N + 31) / 32;
            if (W.mode == WeightQuantMode::INT4_G16) {
                if (mb == 1)       gemv_int4_kernel<16, 1, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 4)  gemv_int4_kernel<16, 4, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 16) gemv_int4_tc_kernel<16, 1, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else               gemv_int4_tc_kernel<16, 2, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
            } else {
                if (mb == 1)       gemv_int4_kernel<32, 1, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 4)  gemv_int4_kernel<32, 4, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 16) gemv_int4_tc_kernel<32, 1, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else               gemv_int4_tc_kernel<32, 2, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
            }
        } else {
            if (mb == 1)      gemv_mxfp4_kernel<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else if (mb == 2) gemv_mxfp4_kernel<4, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else              gemv_mxfp4_tc_kernel<false, true><<<(W.N + 31) / 32, 128, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
        }
    }
}

} // namespace nc
