#include "nc_kernels.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    val = warp_reduce_sum(val);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    float total = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); // Prevent WAR race when block_reduce_sum is called back-to-back!
    return res;
}

__global__ void embed_wide_init_kernel(
    const int* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ tok_embeddings,
    __nv_bfloat16* __restrict__ wide_streams,
    int T, int D, int num_streams)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = token_ids[t];
    const __nv_bfloat16* src = tok_embeddings + static_cast<int64_t>(tok) * D;
    __nv_bfloat16* dst_base = wide_streams + static_cast<int64_t>(t) * num_streams * D;

    // Vectorized 8x bf16 (128-bit) copy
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

// Fused Wide-Residual Write + Dual Read + RMSNorm
// Matches Mistral5 _fused_wide_read_rms_norm_kernel mathematically:
//   write_w[s]     = sigmoid(write_logit[s]) * 2.0f
//   retention[s]   = 1.0f - max_forget * sigmoid(-retention_logit[s])
//   stream[s]      = bf16(stream[s] * retention[s] + update * write_w[s])
//   read_w[s]      = bf16(sigmoid(read_logit[s]))
//   mix            = sum_s (float(read_w[s]) * float(stream[s]))
//   x_bf16         = bf16(mix)
//   out            = bf16(float(x_bf16) * rsqrt(mean(float(x_bf16)^2) + eps) * float(weight))
template <int BLOCK_THREADS, bool DO_WRITE, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ void wide_write_dual_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        if constexpr (DO_READ1) {
            float f1 = sigmoidf_fast(__bfloat162float(read1_logit[s]));
            s_r1[s] = __bfloat162float(__float2bfloat16(f1));
        }
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast(__bfloat162float(read2_logit[s]));
            s_r2[s] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    // Store mixed pre-norm vectors in shared memory (zero local stack frame / zero register spills!)
    // For D <= 3072: 3072 * 2 = 6 KiB per active read output (12 KiB max -> full SM occupancy!).
    __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? 3072 : 1];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 3072 : 1];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float upd_val = 0.0f;
        if constexpr (DO_WRITE) {
            upd_val = __bfloat162float(row_upd[d]);
            if constexpr (HAS_EXTRA) {
                upd_val += __bfloat162float(row_ext[d]);
            }
        }

        float m1 = 0.0f;
        float m2 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                float xv = __bfloat162float(*s_ptr);
                if constexpr (DO_WRITE) {
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                }
                if constexpr (DO_READ1) {
                    m1 = fmaf(s_r1[s], xv, m1);
                }
                if constexpr (DO_READ2) {
                    m2 = fmaf(s_r2[s], xv, m2);
                }
            }
        }

        if constexpr (DO_READ1) {
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            if (d < 3072) s_mix1[d] = b1;
            ss1 += x1 * x1;
        }
        if constexpr (DO_READ2) {
            __nv_bfloat16 b2 = __float2bfloat16(m2);
            float x2 = __bfloat162float(b2);
            if (d < 3072) s_mix2[d] = b2;
            ss2 += x2 * x2;
        }
    }

    float inv_rms1 = 0.0f;
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ1) {
        float total1 = block_reduce_sum<BLOCK_THREADS>(ss1, smem);
        inv_rms1 = rsqrtf(total1 / static_cast<float>(D) + eps);
    }
    if constexpr (DO_READ2) {
        float total2 = block_reduce_sum<BLOCK_THREADS>(ss2, smem);
        inv_rms2 = rsqrtf(total2 / static_cast<float>(D) + eps);
    }

    __nv_bfloat16* out1_row = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        if constexpr (DO_READ1) {
            float w1 = __bfloat162float(norm1_weight[d]);
            float x1 = __bfloat162float(s_mix1[d]);
            out1_row[d] = __float2bfloat16(x1 * inv_rms1 * w1);
        }
        if constexpr (DO_READ2) {
            float w2 = __bfloat162float(norm2_weight[d]);
            float x2 = __bfloat162float(s_mix2[d]);
            out2_row[d] = __float2bfloat16(x2 * inv_rms2 * w2);
        }
    }
}

template <int BLOCK_THREADS, bool ADD_RESIDUAL>
__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * D;
    __nv_bfloat16* res_row = ADD_RESIDUAL ? (residual + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = __bfloat162float(x_row[d]);
        if constexpr (ADD_RESIDUAL) {
            v += __bfloat162float(res_row[d]);
            __nv_bfloat16 vb = __float2bfloat16(v);
            res_row[d] = vb;
            v = __bfloat162float(vb);
        }
        ss += v * v;
    }
    float total = block_reduce_sum<BLOCK_THREADS>(ss, smem);
    float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = ADD_RESIDUAL ? __bfloat162float(res_row[d]) : __bfloat162float(x_row[d]);
        float w = __bfloat162float(weight[d]);
        out_row[d] = __float2bfloat16(v * inv_rms * w);
    }
}

// Fused dual-update residual add + RMSNorm (eliminates dead double add_rmsnorm in MTP!)
template <int BLOCK_THREADS>
__global__ void add2_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x1,
    const __nv_bfloat16* __restrict__ x2,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x1_row = x1 + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* x2_row = x2 + static_cast<int64_t>(t) * D;
    __nv_bfloat16* res_row = residual + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v1 = __bfloat162float(res_row[d]) + __bfloat162float(x1_row[d]);
        float v2 = __bfloat162float(__float2bfloat16(v1)) + __bfloat162float(x2_row[d]);
        __nv_bfloat16 vb = __float2bfloat16(v2);
        res_row[d] = vb;
        float vf = __bfloat162float(vb);
        ss += vf * vf;
    }
    float total = block_reduce_sum<BLOCK_THREADS>(ss, smem);
    float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = __bfloat162float(res_row[d]);
        float w = __bfloat162float(weight[d]);
        out_row[d] = __float2bfloat16(v * inv_rms * w);
    }
}

template <int BLOCK_THREADS>
__global__ void layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int in_stride, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * in_stride;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        sum += __bfloat162float(x_row[d]);
    }
    float mean = block_reduce_sum<BLOCK_THREADS>(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float diff = __bfloat162float(x_row[d]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum<BLOCK_THREADS>(var_sum, smem) / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float norm = (__bfloat162float(x_row[d]) - mean) * inv_std;
        float w = __bfloat162float(weight[d]);
        float b = bias ? __bfloat162float(bias[d]) : 0.0f;
        out_row[d] = __float2bfloat16(norm * w + b);
    }
}

__device__ __forceinline__ uint8_t wr_float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ size_t wr_mxfp8_lt_offset(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

__global__ void clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    float clamp_scale,
    float inv_clamp_scale)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = __bfloat162float(x[idx]);
    float clamped = clamp_scale * tanhf(v * inv_clamp_scale);
    float r = fmaxf(0.0f, clamped);
    out[idx] = __float2bfloat16(r * r);
}

// Round 3 Bet 1B Producer Fusion #1: Fused ClampedReLU2 -> exact BF16 round -> E4M3 + 128x4 UE8M0 scales!
// Preserves exact unfused BF16 rounding point before amax/E4M3 quantization and zero-fills padded scale rows!
__global__ void clamped_relu2_to_mxfp8_lt_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int M, int K, int sf_rows,
    float clamp_scale,
    float inv_clamp_scale)
{
    int G = K >> 5;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * G;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int sub = threadIdx.x & 3;
    if (blk >= total_blks) return;

    int r = static_cast<int>(blk / G);
    int g = static_cast<int>(blk - static_cast<int64_t>(r) * G);
    if (r >= M) {
        if (sub == 0) dst_scale_lt[wr_mxfp8_lt_offset(r, g, K)] = 0u;
        return;
    }

    int64_t base = static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 32 + sub * 8;
    uint4 xv = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(x2[j]);
        float r0 = fmaxf(0.0f, clamp_scale * tanhf(f2.x * inv_clamp_scale));
        float r1 = fmaxf(0.0f, clamp_scale * tanhf(f2.y * inv_clamp_scale));
        float y0 = __bfloat162float(__float2bfloat16(r0 * r0));
        float y1 = __bfloat162float(__float2bfloat16(r1 * r1));
        vf[j * 2 + 0] = y0;
        vf[j * 2 + 1] = y1;
        amax = fmaxf(amax, fmaxf(y0, y1));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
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
    if (sub == 0) dst_scale_lt[wr_mxfp8_lt_offset(r, g, K)] = e8m0;
}

// Round 3 Bet 1B Producer Fusion #2 & #4: Wide-Residual Write + Read1 RMSNorm -> E4M3 + 128x4 UE8M0
// Supports optional BF16 dual-emit for Read1 (when out1_bf16 != nullptr) and optional BF16 Read2!
template <int BLOCK_THREADS, bool DO_WRITE, bool HAS_EXTRA, bool DUAL_BF16, bool DO_READ2>
__global__ void wide_write_read_rmsnorm_to_mxfp8_lt_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_bf16,
    uint8_t* __restrict__ out1_fp8,
    uint8_t* __restrict__ out1_scale_lt,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int sf_rows, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= sf_rows) return;
    int G = D >> 5;
    if (t >= T) {
        for (int g = threadIdx.x; g < G; g += BLOCK_THREADS) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = 0u;
        }
        return;
    }

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        float f1 = sigmoidf_fast(__bfloat162float(read1_logit[s]));
        s_r1[s] = __bfloat162float(__float2bfloat16(f1));
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast(__bfloat162float(read2_logit[s]));
            s_r2[s] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    __shared__ __nv_bfloat16 s_mix1[3072];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 3072 : 1];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float upd_val = 0.0f;
        if constexpr (DO_WRITE) {
            upd_val = __bfloat162float(row_upd[d]);
            if constexpr (HAS_EXTRA) upd_val += __bfloat162float(row_ext[d]);
        }
        float m1 = 0.0f;
        float m2 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                float xv = __bfloat162float(*s_ptr);
                if constexpr (DO_WRITE) {
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                }
                m1 = fmaf(s_r1[s], xv, m1);
                if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xv, m2);
            }
        }
        __nv_bfloat16 b1 = __float2bfloat16(m1);
        float x1 = __bfloat162float(b1);
        if (d < 3072) s_mix1[d] = b1;
        ss1 += x1 * x1;
        if constexpr (DO_READ2) {
            __nv_bfloat16 b2 = __float2bfloat16(m2);
            float x2 = __bfloat162float(b2);
            if (d < 3072) s_mix2[d] = b2;
            ss2 += x2 * x2;
        }
    }

    float inv_rms1 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss1, smem) / static_cast<float>(D) + eps);
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ2) {
        inv_rms2 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss2, smem) / static_cast<float>(D) + eps);
    }

    // Emit Read1 as E4M3 + 128x4 UE8M0 (1 warp per 32-element block, preserving exact BF16 rounding point!)
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    uint8_t* out1_fp8_row = out1_fp8 + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out1_bf_row = DUAL_BF16 ? (out1_bf16 + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

    for (int g = warp; g < G; g += NUM_WARPS) {
        int d = g * 32 + lane;
        float w1 = __bfloat162float(norm1_weight[d]);
        float x1 = __bfloat162float(s_mix1[d]);
        __nv_bfloat16 ob1 = __float2bfloat16(x1 * inv_rms1 * w1);
        if constexpr (DUAL_BF16) out1_bf_row[d] = ob1;
        float v1 = __bfloat162float(ob1);
        float amax = fabsf(v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sc = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        __nv_fp8_e4m3 qv(fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f));
        out1_fp8_row[d] = qv.__x;
        if (lane == 0) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = e8m0;
        }
        if constexpr (DO_READ2) {
            float w2 = __bfloat162float(norm2_weight[d]);
            float x2 = __bfloat162float(s_mix2[d]);
            out2_row[d] = __float2bfloat16(x2 * inv_rms2 * w2);
        }
    }
}

} // namespace

void launch_embed_wide_init(
    const int* token_ids,
    const __nv_bfloat16* tok_embeddings,
    __nv_bfloat16* wide_streams,
    int T, int D, int num_streams,
    cudaStream_t stream)
{
    if (T <= 0) return;
    embed_wide_init_kernel<<<T, 256, 0, stream>>>(
        token_ids, tok_embeddings, wide_streams, T, D, num_streams);
}

void launch_wide_read_rmsnorm(
    const __nv_bfloat16* wide_streams,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    wide_write_dual_read_rmsnorm_kernel<256, false, false, true, false><<<T, 256, 0, stream>>>(
        const_cast<__nv_bfloat16*>(wide_streams),
        nullptr, nullptr, nullptr, nullptr, 0.0f,
        read_logit, norm_weight, out_normed,
        nullptr, nullptr, nullptr,
        T, D, num_streams, eps);
}

void launch_wide_write_dual_read_rmsnorm(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    bool has_extra = (extra_update != nullptr);
    bool has_r1    = (read1_logit != nullptr);
    bool has_r2    = (read2_logit != nullptr);

    if (!has_extra && !has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel<256, true, false, false, false><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (!has_extra && has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel<256, true, false, true, false><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (!has_extra && has_r1 && has_r2) {
        wide_write_dual_read_rmsnorm_kernel<256, true, false, true, true><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
    } else if (has_extra && !has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel<256, true, true, false, false><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (has_extra && has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel<256, true, true, true, false><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else {
        wide_write_dual_read_rmsnorm_kernel<256, true, true, true, true><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
    }
}

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    if (D <= 1024) {
        rmsnorm_kernel<128, false><<<T, 128, 0, stream>>>(x, nullptr, weight, out, T, D, eps);
    } else {
        rmsnorm_kernel<256, false><<<T, 256, 0, stream>>>(x, nullptr, weight, out, T, D, eps);
    }
}

void launch_add_rmsnorm(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    rmsnorm_kernel<256, true><<<T, 256, 0, stream>>>(x, residual, weight, out, T, D, eps);
}

void launch_add2_rmsnorm(
    const __nv_bfloat16* x1,
    const __nv_bfloat16* x2,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    add2_rmsnorm_kernel<256><<<T, 256, 0, stream>>>(x1, x2, residual, weight, out, T, D, eps);
}

void launch_layernorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream,
    int in_stride)
{
    if (T <= 0) return;
    int eff_stride = (in_stride > 0) ? in_stride : D;
    if (D <= 256) {
        layernorm_kernel<128><<<T, 128, 0, stream>>>(x, weight, bias, out, T, D, eff_stride, eps);
    } else {
        layernorm_kernel<256><<<T, 256, 0, stream>>>(x, weight, bias, out, T, D, eff_stride, eps);
    }
}

void launch_clamped_relu2(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t numel,
    float clamp_scale,
    cudaStream_t stream)
{
    if (numel <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((numel + threads - 1) / threads);
    clamped_relu2_kernel<<<blocks, threads, 0, stream>>>(
        x, out, numel, clamp_scale, 1.0f / clamp_scale);
}

void launch_clamped_relu2_to_mxfp8_lt(
    const __nv_bfloat16* x,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int M, int K,
    float clamp_scale,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((M + 127) / 128) * 128;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 64;
    int blocks = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    clamped_relu2_to_mxfp8_lt_kernel<<<blocks, 256, 0, stream>>>(
        x, dst_fp8, dst_scale_lt, M, K, sf_rows, clamp_scale, 1.0f / clamp_scale);
}

void launch_wide_write_read_rmsnorm_to_mxfp8_lt(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_bf16,
    uint8_t* out1_fp8,
    uint8_t* out1_scale_lt,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (T <= 0 || D <= 0 || (D % 128) != 0) return;
    int sf_rows = ((T + 127) / 128) * 128;
    const bool do_write  = (update != nullptr && write_logit != nullptr);
    const bool has_extra = (extra_update != nullptr);
    const bool dual_bf16 = (out1_bf16 != nullptr);
    const bool do_read2  = (read2_logit != nullptr && out2_normed != nullptr);

    #define LAUNCH_WWR_MX8(DW, HE, DB, R2) \
        wide_write_read_rmsnorm_to_mxfp8_lt_kernel<256, DW, HE, DB, R2><<<sf_rows, 256, 0, stream>>>( \
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget, \
            read1_logit, norm1_weight, out1_bf16, out1_fp8, out1_scale_lt, \
            read2_logit, norm2_weight, out2_normed, T, D, sf_rows, num_streams, eps)

    if (!do_write) {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(false, false, true, true);
            else          LAUNCH_WWR_MX8(false, false, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(false, false, false, true);
            else          LAUNCH_WWR_MX8(false, false, false, false);
        }
    } else if (!has_extra) {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(true, false, true, true);
            else          LAUNCH_WWR_MX8(true, false, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(true, false, false, true);
            else          LAUNCH_WWR_MX8(true, false, false, false);
        }
    } else {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(true, true, true, true);
            else          LAUNCH_WWR_MX8(true, true, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(true, true, false, true);
            else          LAUNCH_WWR_MX8(true, true, false, false);
        }
    }
    #undef LAUNCH_WWR_MX8
}

} // namespace nc
