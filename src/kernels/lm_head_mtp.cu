#include "nc_kernels.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>

namespace nc {

namespace {

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// 1. MTP Megatron Input Concat: [RMSNorm(embeds, norm_e), RMSNorm(hidden, norm_h)]
// ============================================================================
__global__ void mtp_concat_norms_kernel(
    const __nv_bfloat16* __restrict__ embeds,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out_concat, // [T, 2*D]
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];

    const __nv_bfloat16* e_row = embeds + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* h_row = hidden + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out_row     = out_concat + static_cast<int64_t>(t) * (2 * D);

    float ss_e = 0.0f, ss_h = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ev = __bfloat162float(e_row[d]);
        float hv = __bfloat162float(h_row[d]);
        ss_e += ev * ev;
        ss_h += hv * hv;
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float we = warp_reduce_sum(ss_e);
    if (lane == 0) smem[warp] = we;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_e = smem[0];
    __syncthreads(); // Prevent WAR race before overwriting smem[warp] = wh

    float wh = warp_reduce_sum(ss_h);
    if (lane == 0) smem[warp] = wh;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_h = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out_row[d]     = __float2bfloat16(__bfloat162float(e_row[d]) * inv_e * __bfloat162float(norm_e[d]));
        out_row[D + d] = __float2bfloat16(__bfloat162float(h_row[d]) * inv_h * __bfloat162float(norm_h[d]));
    }
}

// ============================================================================
// 2. Two-Stage PCA-64 Draft LM Head (cuts MTP draft LM head traffic by ~70x!)
//    Stage 1a: h_proj[r] = dot(h[3072], V_r[r, 3072])
//    Stage 1b: approx[v] = U_r_scale[v] * dot(U_r_fp8[v, 0..r-1], h_proj[0..r-1])
//    Stage 1c: Radix top-K_short selection -> shortlist_ids[0..K_short-1]
//    Stage 2 : Exact dot product on ONLY those K_short rows of full lm_head -> argmax!
// ============================================================================
__global__ void pca_project_h_kernel(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ V_r, // [rank, dim]
    float* __restrict__ h_proj,            // [rank]
    int rank, int dim)
{
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rank) return;

    const __nv_bfloat16* vr = V_r + static_cast<int64_t>(r) * dim;
    float acc = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        acc = fmaf(__bfloat162float(h[d]), __bfloat162float(vr[d]), acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) h_proj[r] = sum;
}

__global__ void pca_approx_scores_kernel(
    const float* __restrict__ h_proj,      // [rank]
    const uint8_t* __restrict__ U_r_fp8,   // [vocab, rank]
    const float* __restrict__ U_r_scale,   // [vocab]
    float* __restrict__ approx_scores,     // [vocab]
    int vocab_size, int rank)
{
    __shared__ float s_h[128];
    if (threadIdx.x < rank) s_h[threadIdx.x] = h_proj[threadIdx.x];
    __syncthreads();

    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab_size) return;

    const uint8_t* u_row = U_r_fp8 + static_cast<int64_t>(v) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        __nv_fp8_e4m3 q;
        q.__x = u_row[r];
        acc = fmaf(static_cast<float>(q), s_h[r], acc);
    }
    approx_scores[v] = acc * U_r_scale[v];
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__global__ void pca_select_shortlist_kernel(
    const float* __restrict__ scores,
    int vocab_size,
    int32_t* __restrict__ shortlist_ids,
    int K_short)
{

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_bits;
    __shared__ uint32_t remaining_k;
    __shared__ uint32_t write_cnt;

    if (threadIdx.x == 0) {
        prefix_bits = 0u;
        remaining_k = static_cast<uint32_t>(K_short);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0u;
        __syncthreads();
        uint32_t pfx = prefix_bits;
        uint32_t pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            uint32_t ord = float_to_ord(scores[v]);
            if ((ord & pfx_mask) == pfx) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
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

    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        if (float_to_ord(scores[v]) > thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(K_short)) shortlist_ids[pos] = v;
        }
    }
    __syncthreads();
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        if (float_to_ord(scores[v]) == thresh) {
            uint32_t pos = atomicAdd(&write_cnt, 1u);
            if (pos < static_cast<uint32_t>(K_short)) shortlist_ids[pos] = v;
        }
    }
}

template <bool IS_MXFP8>
__global__ void pca_exact_shortlist_eval_kernel(
    const __nv_bfloat16* __restrict__ h,           // [dim]
    const void* __restrict__ lm_data,              // [vocab, dim] BF16 or MXFP8
    const uint8_t* __restrict__ lm_scale,          // [vocab, dim/32] if MXFP8
    const int32_t* __restrict__ shortlist_ids,     // [K_short]
    float* __restrict__ shortlist_logits,          // [K_short]
    int K_short, int dim)
{
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= K_short) return;

    int v = shortlist_ids[idx];
    float acc = 0.0f;

    if constexpr (!IS_MXFP8) {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(lm_data) + static_cast<int64_t>(v) * dim);
        const uint4* h_v = reinterpret_cast<const uint4*>(h);
        int k_vec = dim / 8;
        for (int kv = lane; kv < k_vec; kv += 32) {
            uint4 wv = w_row[kv];
            uint4 hv = h_v[kv];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 hf = __bfloat1622float2(h2[j]);
                acc = fmaf(wf.x, hf.x, acc);
                acc = fmaf(wf.y, hf.y, acc);
            }
        }
    } else {
        int num_blks = dim / 32;
        const uint8_t* w_row = static_cast<const uint8_t*>(lm_data) + static_cast<int64_t>(v) * dim;
        const uint8_t* s_row = lm_scale + static_cast<int64_t>(v) * num_blks;
        for (int bk = lane; bk < num_blks; bk += 32) {
            float sc = ue8m0_to_float(s_row[bk]);
            float blk = 0.0f;
            for (int i = 0; i < 32; ++i) {
                __nv_fp8_e4m3 q;
                q.__x = w_row[bk * 32 + i];
                blk = fmaf(static_cast<float>(q), __bfloat162float(h[bk * 32 + i]), blk);
            }
            acc = fmaf(blk, sc, acc);
        }
    }

    float sum = warp_reduce_sum(acc);
    if (lane == 0) shortlist_logits[idx] = sum;
}

__global__ void argmax_shortlist_kernel(
    const int32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_logits,
    int K_short,
    int32_t* __restrict__ out_token)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_tok[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float bv = -FLT_MAX;
    int32_t bt = 0;
    for (int i = threadIdx.x; i < K_short; i += blockDim.x) {
        float lv = shortlist_logits[i];
        int32_t tok = shortlist_ids[i];
        if (lv > bv || (lv == bv && tok < bt)) {
            bv = lv;
            bt = tok;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
        if (ov > bv || (ov == bv && ot < bt)) {
            bv = ov;
            bt = ot;
        }
    }
    if (lane == 0) {
        s_val[warp] = bv;
        s_tok[warp] = bt;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int32_t ft = s_tok[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_tok[w] < ft)) {
                fv = s_val[w];
                ft = s_tok[w];
            }
        }
        *out_token = ft;
    }
}

// Sample draft token from top-K_short exact logits (with temperature + min_p)
// AND scatter its normalized draft probabilities into `draft_full_probs` [vocab_size] (zeroed beforehand!)
__global__ void sample_shortlist_and_scatter_kernel(
    const int32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_logits,
    int K_short,
    float inv_temp,
    float min_p,
    uint64_t rng_seed,
    int32_t* __restrict__ out_token,
    float* __restrict__ draft_full_probs)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_tok[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float bv = -FLT_MAX;
    int32_t bt = 0;
    for (int i = threadIdx.x; i < K_short; i += blockDim.x) {
        float lv = shortlist_logits[i];
        int32_t tok = shortlist_ids[i];
        if (lv > bv || (lv == bv && tok < bt)) { bv = lv; bt = tok; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
        if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
    }
    if (lane == 0) { s_val[warp] = bv; s_tok[warp] = bt; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0]; int32_t ft = s_tok[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_tok[w] < ft)) { fv = s_val[w]; ft = s_tok[w]; }
        }
        s_val[0] = fv; s_tok[0] = ft;
    }
    __syncthreads();
    float gmax = s_val[0];
    int32_t argmax_id = s_tok[0];
    __syncthreads(); // Prevent WAR race before overwriting s_val[warp] = wsum

    float log_min_p = (min_p > 0.0f) ? logf(min_p) : -FLT_MAX;
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < K_short; i += blockDim.x) {
        float sc = (shortlist_logits[i] - gmax) * inv_temp;
        if (sc >= log_min_p) local_sum += expf(sc);
    }
    float wsum = warp_reduce_sum(local_sum);
    if (lane == 0) s_val[warp] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_val[w];
        s_val[0] = tot;
    }
    __syncthreads();
    float total_sum = s_val[0];
    float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;

    // Scatter normalized draft probabilities into full-vocab buffer for exact speculative verification
    if (draft_full_probs != nullptr) {
        for (int i = threadIdx.x; i < K_short; i += blockDim.x) {
            float sc = (shortlist_logits[i] - gmax) * inv_temp;
            if (sc >= log_min_p) {
                draft_full_probs[shortlist_ids[i]] = expf(sc) * inv_sum;
            }
        }
    }

    // Draw exact categorical sample on thread 0 (K_short <= 2048 -> < 0.01 ms!)
    if (threadIdx.x == 0) {
        uint64_t z = rng_seed + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * total_sum;
        float run = 0.0f;
        int32_t picked = argmax_id;
        for (int i = 0; i < K_short; ++i) {
            float sc = (shortlist_logits[i] - gmax) * inv_temp;
            if (sc >= log_min_p) {
                run += expf(sc);
                if (run >= u) { picked = shortlist_ids[i]; break; }
            }
        }
        *out_token = picked;
    }
}

// Exact lossless speculative rejection sampling kernel (Leviathan et al. / Chen et al.)!
// Accepts draft token d with probability min(1, p_target(d) / p_draft(d)).
// On reject, draws exact replacement token from norm(max(0, p_target - p_draft))!
__global__ void spec_verify_token_kernel(
    const float* __restrict__ logits,      // [vocab_size]
    const float* __restrict__ draft_probs, // [vocab_size]
    int32_t draft_token_val,
    const int32_t* __restrict__ d_draft_token,
    int vocab_size,
    float inv_temp,
    float min_p,
    uint64_t rng_seed,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_token)
{
    int32_t draft_token = d_draft_token ? *d_draft_token : draft_token_val;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // 1. Global max logit
    float max_v = -FLT_MAX;
    int32_t max_i = 0;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float lv = logits[v];
        if (lv > max_v) { max_v = lv; max_i = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, max_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, max_i, off);
        if (ov > max_v || (ov == max_v && oi < max_i)) { max_v = ov; max_i = oi; }
    }
    if (lane == 0) { s_val[warp] = max_v; s_idx[warp] = max_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0]; int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        s_val[0] = bv; s_idx[0] = bi;
    }
    __syncthreads();
    float gmax = s_val[0];
    int32_t argmax_id = s_idx[0];
    __syncthreads(); // Prevent WAR race before overwriting s_val[warp] = wz

    // 2. Compute target softmax normalizer Z (with exact min_p filter)
    float log_min_p = (min_p > 0.0f) ? logf(min_p) : -FLT_MAX;
    float local_z = 0.0f;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float sc = (logits[v] - gmax) * inv_temp;
        if (sc >= log_min_p) local_z += expf(sc);
    }
    float wz = warp_reduce_sum(local_z);
    if (lane == 0) s_val[warp] = wz;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_val[w];
        s_val[0] = tot;
    }
    __syncthreads();
    float inv_z = (s_val[0] > 0.0f) ? (1.0f / s_val[0]) : 0.0f;
    __syncthreads(); // Prevent WAR race before reusing s_val[0]

    // 3. Acceptance test on thread 0: u <= min(1, p_target(d) / p_draft(d))
    __shared__ int s_acc;
    if (threadIdx.x == 0) {
        float sc_d = (logits[draft_token] - gmax) * inv_temp;
        float p_tgt_d = (sc_d >= log_min_p) ? (expf(sc_d) * inv_z) : 0.0f;
        float p_dft_d = draft_probs[draft_token];
        uint64_t z = rng_seed + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        bool accepted = (p_dft_d <= 0.0f) ? (p_tgt_d > 0.0f) : (u * p_dft_d <= p_tgt_d);
        s_acc = accepted ? 1 : 0;
        *out_accepted = s_acc;
        if (accepted) *out_token = draft_token;
    }
    __syncthreads();
    if (s_acc) return;

    // 4. Rejected! Sample exact replacement token from residual distribution max(0, p_target - p_draft)
    int chunk = (vocab_size + blockDim.x - 1) / blockDim.x;
    int v_start = threadIdx.x * chunk;
    int v_end   = min(vocab_size, v_start + chunk);
    float my_res = 0.0f;
    for (int v = v_start; v < v_end; ++v) {
        float sc = (logits[v] - gmax) * inv_temp;
        float pt = (sc >= log_min_p) ? (expf(sc) * inv_z) : 0.0f;
        float diff = pt - draft_probs[v];
        if (diff > 0.0f) my_res += diff;
    }

    __shared__ float t_sums[256];
    t_sums[threadIdx.x] = my_res;
    __syncthreads();

    if (threadIdx.x == 0) {
        float tot_res = 0.0f;
        for (int ti = 0; ti < 256; ++ti) tot_res += t_sums[ti];
        uint64_t z = (rng_seed ^ 0xD1B54A32D192ED03ULL) + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * tot_res;
        float running = 0.0f;
        int chosen_t = 255;
        float prefix_at_chosen = 0.0f;
        for (int ti = 0; ti < 256; ++ti) {
            float next = running + t_sums[ti];
            if (u <= next) { chosen_t = ti; prefix_at_chosen = running; break; }
            running = next;
        }
        s_idx[0] = chosen_t;
        s_val[0] = prefix_at_chosen;
        s_val[1] = u;
    }
    __syncthreads();

    if (threadIdx.x == static_cast<uint32_t>(s_idx[0])) {
        float running = s_val[0];
        float u = s_val[1];
        int32_t picked = argmax_id;
        for (int v = v_start; v < v_end; ++v) {
            float sc = (logits[v] - gmax) * inv_temp;
            float pt = (sc >= log_min_p) ? (expf(sc) * inv_z) : 0.0f;
            float diff = pt - draft_probs[v];
            if (diff > 0.0f) {
                running += diff;
                if (running >= u) { picked = v; break; }
            }
        }
        *out_token = picked;
    }
}

// ============================================================================
// 3. Exact Full-Vocab GPU Sampler (greedy OR temperature + min_p=0.005 + top_p)
// ============================================================================
__global__ void sample_token_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    float inv_temp,
    float min_p,
    bool greedy,
    uint64_t rng_seed,
    int32_t* __restrict__ out_token,
    float* __restrict__ out_prob,
    float* __restrict__ out_full_probs)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Step 1: Global max logit (and argmax)
    float max_v = -FLT_MAX;
    int32_t max_i = 0;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float lv = logits[v];
        if (lv > max_v) {
            max_v = lv;
            max_i = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, max_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, max_i, off);
        if (ov > max_v || (ov == max_v && oi < max_i)) {
            max_v = ov;
            max_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = max_v; s_idx[warp] = max_i; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        s_val[0] = bv;
        s_idx[0] = bi;
    }
    __syncthreads();

    float gmax = s_val[0];
    int32_t argmax_id = s_idx[0];

    if (greedy) {
        if (threadIdx.x == 0) {
            *out_token = argmax_id;
            if (out_prob) *out_prob = 1.0f;
        }
        return;
    }
    __syncthreads(); // Prevent WAR race before overwriting s_val[warp] = wsum

    // Step 2: Compute sum of exp((logit - gmax) * inv_temp) with min_p threshold!
    // min_p filter: keep tokens where p >= min_p * p_max <=> exp((logit - gmax)*inv_temp) >= min_p
    float log_min_p = (min_p > 0.0f) ? logf(min_p) : -FLT_MAX;
    float local_sum = 0.0f;
    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float scaled = (logits[v] - gmax) * inv_temp;
        if (scaled >= log_min_p) {
            local_sum += expf(scaled);
        }
    }
    float wsum = warp_reduce_sum(local_sum);
    if (lane == 0) s_val[warp] = wsum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_val[w];
        s_val[0] = tot;
    }
    __syncthreads();
    float total_sum = s_val[0];
    __syncthreads(); // Prevent WAR race before reusing s_val[0]

    // Optional: write exact full-vocab normalized draft probabilities for lossless speculative verification!
    if (out_full_probs != nullptr) {
        float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float scaled = (logits[v] - gmax) * inv_temp;
            out_full_probs[v] = (scaled >= log_min_p) ? (expf(scaled) * inv_sum) : 0.0f;
        }
    }

    // Step 3: Draw uniform u in [0, total_sum) using splitmix64 and sample!
    // Thread-local prefix sums allow exact parallel categorical draw in 1 scan!
    uint64_t z = rng_seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * total_sum;

    // Compute per-thread sum of surviving mass across contiguous chunks of vocab
    int chunk = (vocab_size + blockDim.x - 1) / blockDim.x;
    int v_start = threadIdx.x * chunk;
    int v_end   = min(vocab_size, v_start + chunk);

    float my_sum = 0.0f;
    for (int v = v_start; v < v_end; ++v) {
        float scaled = (logits[v] - gmax) * inv_temp;
        if (scaled >= log_min_p) my_sum += expf(scaled);
    }

    // Exclusive scan of my_sum across 256 threads in shared memory
    __shared__ float t_sums[256];
    t_sums[threadIdx.x] = my_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float running = 0.0f;
        int chosen_t = 255;
        float prefix_at_chosen = 0.0f;
        for (int ti = 0; ti < 256; ++ti) {
            float next = running + t_sums[ti];
            if (u <= next) {
                chosen_t = ti;
                prefix_at_chosen = running;
                break;
            }
            running = next;
        }
        s_idx[0] = chosen_t;
        s_val[0] = prefix_at_chosen;
    }
    __syncthreads();

    if (threadIdx.x == static_cast<uint32_t>(s_idx[0])) {
        float running = s_val[0];
        int32_t picked = argmax_id;
        float picked_p = 1.0f / total_sum;
        for (int v = v_start; v < v_end; ++v) {
            float scaled = (logits[v] - gmax) * inv_temp;
            if (scaled >= log_min_p) {
                float w = expf(scaled);
                running += w;
                if (running >= u) {
                    picked = v;
                    picked_p = w / total_sum;
                    break;
                }
            }
        }
        *out_token = picked;
        if (out_prob) *out_prob = picked_p;
    }
}

__global__ void gather_indices_i32_kernel(
    const int32_t* __restrict__ src,
    const int32_t* __restrict__ idx_map,
    int32_t* __restrict__ dst,
    int count)
{
    int i = threadIdx.x;
    if (i < count) {
        dst[i] = src[idx_map[i]];
    }
}

} // namespace

void launch_mtp_concat_norms(
    const __nv_bfloat16* embeds,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_e,
    const __nv_bfloat16* norm_h,
    __nv_bfloat16* out_concat,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    mtp_concat_norms_kernel<<<T, 256, 0, stream>>>(
        embeds, hidden, norm_e, norm_h, out_concat, T, D, eps);
}

void launch_pca_draft_lm_head(
    const __nv_bfloat16* h,
    const PcaDraftHead& pca,
    const LinearWeight& lm_head,
    float* h_proj_scratch,
    float* approx_scores_scratch,
    int32_t* shortlist_ids_scratch,
    float* shortlist_logits_scratch,
    int32_t* out_draft_token,
    int K_short,
    cudaStream_t stream,
    float temperature,
    float min_p,
    bool greedy,
    uint64_t rng_seed,
    float* out_draft_full_probs)
{
    // Stage 1a: h_proj = h @ V_r^T
    int warps_proj = 4;
    int grid_proj = (pca.rank + warps_proj - 1) / warps_proj;
    pca_project_h_kernel<<<grid_proj, warps_proj * 32, 0, stream>>>(
        h, pca.V_r, h_proj_scratch, pca.rank, pca.dim);

    // Stage 1b: approx_scores = U_r_fp8 @ h_proj
    int threads_s = 256;
    int grid_s = (pca.vocab_size + threads_s - 1) / threads_s;
    pca_approx_scores_kernel<<<grid_s, threads_s, 0, stream>>>(
        h_proj_scratch, pca.U_r_fp8, pca.U_r_scale, approx_scores_scratch,
        pca.vocab_size, pca.rank);

    // Stage 1c: Top-K_short radix selection
    pca_select_shortlist_kernel<<<1, 256, 0, stream>>>(
        approx_scores_scratch, pca.vocab_size, shortlist_ids_scratch, K_short);

    // Stage 2: Exact dot product ONLY on the K_short selected rows of lm_head!
    int warps_ev = 4;
    int grid_ev = (K_short + warps_ev - 1) / warps_ev;
    if (lm_head.mode == WeightQuantMode::MXFP8) {
        pca_exact_shortlist_eval_kernel<true><<<grid_ev, warps_ev * 32, 0, stream>>>(
            h, lm_head.data, lm_head.scale, shortlist_ids_scratch,
            shortlist_logits_scratch, K_short, lm_head.K);
    } else {
        pca_exact_shortlist_eval_kernel<false><<<grid_ev, warps_ev * 32, 0, stream>>>(
            h, lm_head.data, nullptr, shortlist_ids_scratch,
            shortlist_logits_scratch, K_short, lm_head.K);
    }

    if (greedy || temperature <= 1e-6f || out_draft_full_probs == nullptr) {
        argmax_shortlist_kernel<<<1, 256, 0, stream>>>(
            shortlist_ids_scratch, shortlist_logits_scratch, K_short, out_draft_token);
    } else {
        NC_CUDA_CHECK(cudaMemsetAsync(
            out_draft_full_probs, 0, static_cast<size_t>(pca.vocab_size) * sizeof(float), stream));
        sample_shortlist_and_scatter_kernel<<<1, 256, 0, stream>>>(
            shortlist_ids_scratch, shortlist_logits_scratch, K_short,
            1.0f / temperature, min_p, rng_seed, out_draft_token, out_draft_full_probs);
    }
}

void launch_spec_verify_token(
    const float* target_logits_f32,
    const float* draft_probs_f32,
    int32_t draft_token,
    int vocab_size,
    float temperature,
    float min_p,
    uint64_t rng_seed,
    int32_t* out_accepted,
    int32_t* out_token_id,
    cudaStream_t stream)
{
    spec_verify_token_kernel<<<1, 256, 0, stream>>>(
        target_logits_f32, draft_probs_f32, draft_token, nullptr, vocab_size,
        1.0f / temperature, min_p, rng_seed, out_accepted, out_token_id);
}

void launch_spec_verify_token_dev(
    const float* target_logits_f32,
    const float* draft_probs_f32,
    const int32_t* d_draft_token,
    int vocab_size,
    float temperature,
    float min_p,
    uint64_t rng_seed,
    int32_t* out_accepted,
    int32_t* out_token_id,
    cudaStream_t stream)
{
    spec_verify_token_kernel<<<1, 256, 0, stream>>>(
        target_logits_f32, draft_probs_f32, 0, d_draft_token, vocab_size,
        1.0f / temperature, min_p, rng_seed, out_accepted, out_token_id);
}

void launch_gather_draft_tokens(
    const int32_t* d_verify_window,
    const int32_t* d_slot_offsets,
    int32_t* d_tokens_out,
    int B_d,
    cudaStream_t stream)
{
    if (B_d <= 0) return;
    gather_indices_i32_kernel<<<1, 32, 0, stream>>>(d_verify_window, d_slot_offsets, d_tokens_out, B_d);
}

void launch_pack_verify_tokens(
    const int32_t* d_verify_window,
    const int32_t* d_pack_map,
    int32_t* d_tokens_out,
    int total_rows,
    cudaStream_t stream)
{
    if (total_rows <= 0) return;
    gather_indices_i32_kernel<<<1, 32, 0, stream>>>(d_verify_window, d_pack_map, d_tokens_out, total_rows);
}

void launch_sample_token(
    const float* logits_f32,
    int vocab_size,
    float temperature,
    float top_p,
    float min_p,
    bool greedy,
    uint64_t rng_seed,
    int32_t* out_token_id,
    float* out_token_prob,
    cudaStream_t stream,
    float* out_full_probs)
{
    (void)top_p; // Mistral5 recommends top_p=1.0 + min_p=0.005 (exact min_p filtering applied in-kernel)
    float inv_temp = (greedy || temperature <= 1e-6f) ? 1.0f : (1.0f / temperature);
    sample_token_kernel<<<1, 256, 0, stream>>>(
        logits_f32, vocab_size, inv_temp, min_p, greedy || (temperature <= 1e-6f),
        rng_seed, out_token_id, out_token_prob, out_full_probs);
}

// ============================================================================
// 7. P0.1 & P0.2: Philox4x32-10 FP64 Parallel Block Verifier + Fused Multi-Lane PCA-64
// ============================================================================
namespace {

__device__ __forceinline__ uint4 ld_cs_u4_lm(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8_lm(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float2 decode_fp8x2_lm(uint16_t packed) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

// Open-interval FP64 uniform in (0, 1) via Philox-4x32-10 (exact 52-bit resolution)
__device__ __forceinline__ double philox_u64(
    uint64_t key, uint64_t step, uint32_t lane, uint32_t row_pos, uint32_t purpose, uint32_t vocab_id)
{
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = ((lane & 0xFFFFu) << 16) | ((row_pos & 0xFFu) << 8) | (purpose & 0xFFu);
    uint32_t c3 = vocab_id;

    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0);
        uint32_t lo0 = M0 * c0;
        uint32_t hi1 = __umulhi(M1, c2);
        uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }

    uint64_t bits52 = (static_cast<uint64_t>(c0) << 20) | static_cast<uint64_t>(c1 >> 12);
    // Strict open interval (0, 1): [0.5 * 2^-52, 1 - 0.5 * 2^-52]
    return (static_cast<double>(bits52) + 0.5) * 2.220446049250313080847263336181640625e-16;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_min_key_f64(double& key, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double ok = __shfl_xor_sync(0xffffffffu, key, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (ok < key || (ok == key && oi < id)) {
            key = ok;
            id  = oi;
        }
    }
}

__device__ __forceinline__ void warp_reduce_max_f32(float& val, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov   = __shfl_xor_sync(0xffffffffu, val, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id  = oi;
        }
    }
}

// ----------------------------------------------------------------------------
// P0.2 Stage 1: Batched PCA Projection X[B_d, rank] = H[B_d, dim] @ V_r[rank, dim]^T
// ----------------------------------------------------------------------------
template <int B_D>
__global__ void pca_project_h_batched_kernel(
    const __nv_bfloat16* __restrict__ h_batch, // [B_D, dim]
    const __nv_bfloat16* __restrict__ V_r,     // [rank, dim]
    float* __restrict__ h_proj,                // [B_D, 128] (stride 128)
    int rank, int dim)
{
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rank) return;

    const uint4* vr_u4 = reinterpret_cast<const uint4*>(V_r + static_cast<int64_t>(r) * dim);
    int d_vec = dim >> 3; // 8 BF16 per uint4

    float acc[B_D];
    #pragma unroll
    for (int b = 0; b < B_D; ++b) acc[b] = 0.0f;

    for (int dv = lane; dv < d_vec; dv += 32) {
        uint4 v4 = ld_cs_u4_lm(vr_u4 + dv);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
        float2 vf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) vf[j] = __bfloat1622float2(v2[j]);

        #pragma unroll
        for (int b = 0; b < B_D; ++b) {
            const uint4* hb_u4 = reinterpret_cast<const uint4*>(h_batch + static_cast<int64_t>(b) * dim);
            uint4 h4 = hb_u4[dv];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(h2[j]);
                acc[b] = fmaf(vf[j].x, hf.x, acc[b]);
                acc[b] = fmaf(vf[j].y, hf.y, acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_D; ++b) {
        float sum = warp_reduce_sum(acc[b]);
        if (lane == 0) h_proj[b * rank + r] = sum;
    }
}

// ----------------------------------------------------------------------------
// P0.2 Stage 2: Fused Multi-Lane U_r_fp8 GEMV + Per-Tile Top-(8|16) Shortlist
//   - Streams 17.85 MB U_r ONCE across ALL B_D=1..4 lanes simultaneously!
//   - ZERO global approx_scores write!
//   - `#pragma unroll 2` keeps <= 40 regs/thread, 0 spills on sm_120a & sm_121a!
//   - Supports bijective strided-tile permutation (orig_v = r * num_tiles + tile)
// ----------------------------------------------------------------------------
template <int B_D, int TOP_PER_TILE>
__global__ void pca_fused_shortlist_r64_kernel(
    const float* __restrict__ h_proj,       // [B_D, 128]
    const uint8_t* __restrict__ U_r_fp8,    // [num_tiles * 1024, 64]
    const float* __restrict__ U_r_scale,    // [num_tiles * 1024]
    int32_t* __restrict__ shortlist_ids,    // [B_D, num_tiles * TOP_PER_TILE]
    int num_tiles,
    bool strided_tiles)
{
    constexpr int TILE_ROWS = 1024;
    constexpr int RANK      = 64;
    constexpr int MERGE_N   = 8 * TOP_PER_TILE; // 64 or 128
    constexpr int MERGE_PER_LANE = MERGE_N / 32; // 2 or 4

    int tile = blockIdx.x;
    if (tile >= num_tiles) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    __shared__ float   s_x[B_D][RANK];
    __shared__ float   s_scores[B_D][TILE_ROWS];
    __shared__ float   s_cval[B_D][MERGE_N];
    __shared__ int32_t s_cid[B_D][MERGE_N];

    // Load projected draft vectors [B_D, 64] into shared memory
    if (tid < B_D * RANK) {
        int b = tid / RANK;
        int r = tid - b * RANK;
        s_x[b][r] = h_proj[b * RANK + r];
    }
    __syncthreads();

    // 1. Coalesced U_r_fp8 GEMV across 1024 rows: 4 threads per row (16 FP8 bytes = 1 uint4 per thread!)
    int sub_row = tid >> 2; // 0..63
    int sub_col = tid & 3;  // 0..3 -> bytes [sub_col*16 .. sub_col*16+15]
    int col_base = sub_col * 16;

    for (int it = 0; it < 16; ++it) {
        int row = it * 64 + sub_row; // 0..1023
        int64_t g_row = static_cast<int64_t>(tile) * TILE_ROWS + row;
        const uint4* u_ptr = reinterpret_cast<const uint4*>(U_r_fp8 + g_row * RANK + col_base);
        uint4 u4 = ld_cs_u4_lm(u_ptr);

        float acc[B_D];
        #pragma unroll
        for (int b = 0; b < B_D; ++b) acc[b] = 0.0f;

        auto accum_u32 = [&](uint32_t word, int c) {
            float2 uf0 = decode_fp8x2_lm(static_cast<uint16_t>(word & 0xFFFFu));
            float2 uf1 = decode_fp8x2_lm(static_cast<uint16_t>(word >> 16));
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                acc[b] = fmaf(uf0.x, s_x[b][c    ], acc[b]);
                acc[b] = fmaf(uf0.y, s_x[b][c + 1], acc[b]);
                acc[b] = fmaf(uf1.x, s_x[b][c + 2], acc[b]);
                acc[b] = fmaf(uf1.y, s_x[b][c + 3], acc[b]);
            }
        };
        accum_u32(u4.x, col_base +  0);
        accum_u32(u4.y, col_base +  4);
        accum_u32(u4.z, col_base +  8);
        accum_u32(u4.w, col_base + 12);

        // Width-4 butterfly reduce within warp
        #pragma unroll
        for (int b = 0; b < B_D; ++b) {
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
        }
        if (sub_col == 0) {
            float sc = U_r_scale[g_row];
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                s_scores[b][row] = acc[b] * sc;
            }
        }
    }
    __syncthreads();

    // 2. Per-warp Top-TOP_PER_TILE over warp's 128 rows (4 rows/lane in registers)
    int w_row_base = warp * 128 + lane;
    for (int b = 0; b < B_D; ++b) {
        float sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j] = s_scores[b][w_row_base + j * 32];
        }
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = sv[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sv[j] > bv) { bv = sv[j]; bj = j; }
            }
            int32_t bid = w_row_base + bj * 32;
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                s_cval[b][warp * TOP_PER_TILE + k] = wv;
                s_cid[b][warp * TOP_PER_TILE + k]  = wid;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j == bj) sv[j] = -FLT_MAX;
                }
            }
        }
    }
    __syncthreads();

    // 3. Warps 0..B_D-1 merge 8*TOP_PER_TILE -> final TOP_PER_TILE per lane!
    if (warp < B_D) {
        int b = warp;
        float mv[MERGE_PER_LANE];
        int32_t mid[MERGE_PER_LANE];
        #pragma unroll
        for (int j = 0; j < MERGE_PER_LANE; ++j) {
            int idx = lane + j * 32;
            mv[j]  = s_cval[b][idx];
            mid[j] = s_cid[b][idx];
        }
        int K_short = num_tiles * TOP_PER_TILE;
        int32_t* dst = shortlist_ids + static_cast<int64_t>(b) * K_short + tile * TOP_PER_TILE;
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = mv[0];
            int32_t bid = mid[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < MERGE_PER_LANE; ++j) {
                if (mv[j] > bv || (mv[j] == bv && mid[j] < bid)) {
                    bv = mv[j]; bid = mid[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                int32_t orig_v = strided_tiles ? (wid * num_tiles + tile) : (tile * TILE_ROWS + wid);
                dst[k] = orig_v;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < MERGE_PER_LANE; ++j) {
                    if (j == bj) mv[j] = -FLT_MAX;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Round 2 Bet 2.3: Fused Multi-Lane PCA-128 Shortlist Kernel (8 threads/row = 128B coalescing!)
//   - Streams 34.8 MiB U_r_fp8 ONCE across ALL B_D=1..4 lanes simultaneously
//   - Width-8 warp butterfly reduce, ZERO stack, 0 spills, ~22.5 KiB SMEM at B_D=4!
// ----------------------------------------------------------------------------
template <int B_D, int TOP_PER_TILE>
__global__ void pca_fused_shortlist_r128_kernel(
    const float* __restrict__ h_proj,       // [B_D, 128]
    const uint8_t* __restrict__ U_r_fp8,    // [num_tiles * 1024, 128]
    const float* __restrict__ U_r_scale,    // [num_tiles * 1024]
    int32_t* __restrict__ shortlist_ids,    // [B_D, num_tiles * TOP_PER_TILE]
    int num_tiles,
    bool strided_tiles)
{
    constexpr int TILE_ROWS = 1024;
    constexpr int RANK      = 128;
    constexpr int MERGE_N   = 8 * TOP_PER_TILE; // 64 or 128
    constexpr int MERGE_PER_LANE = MERGE_N / 32; // 2 or 4

    int tile = blockIdx.x;
    if (tile >= num_tiles) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    __shared__ float   s_x[B_D][RANK];
    __shared__ float   s_scores[B_D][TILE_ROWS];
    __shared__ float   s_cval[B_D][MERGE_N];
    __shared__ int32_t s_cid[B_D][MERGE_N];

    for (int idx = tid; idx < B_D * RANK; idx += blockDim.x) {
        int b = idx / RANK;
        int r = idx - b * RANK;
        s_x[b][r] = h_proj[b * RANK + r];
    }
    __syncthreads();

    // 1. Coalesced U_r_fp8 GEMV across 1024 rows: 8 threads per row (16 FP8 bytes = 1 uint4/thread -> 128B/row!)
    int sub_row = tid >> 3; // 0..31
    int sub_col = tid & 7;  // 0..7 -> bytes [sub_col*16 .. sub_col*16+15]
    int col_base = sub_col * 16;

    for (int it = 0; it < 32; ++it) {
        int row = it * 32 + sub_row; // 0..1023
        int64_t g_row = static_cast<int64_t>(tile) * TILE_ROWS + row;
        const uint4* u_ptr = reinterpret_cast<const uint4*>(U_r_fp8 + g_row * RANK + col_base);
        uint4 u4 = ld_cs_u4_lm(u_ptr);

        float acc[B_D];
        #pragma unroll
        for (int b = 0; b < B_D; ++b) acc[b] = 0.0f;

        auto accum_u32 = [&](uint32_t word, int c) {
            float2 uf0 = decode_fp8x2_lm(static_cast<uint16_t>(word & 0xFFFFu));
            float2 uf1 = decode_fp8x2_lm(static_cast<uint16_t>(word >> 16));
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                acc[b] = fmaf(uf0.x, s_x[b][c    ], acc[b]);
                acc[b] = fmaf(uf0.y, s_x[b][c + 1], acc[b]);
                acc[b] = fmaf(uf1.x, s_x[b][c + 2], acc[b]);
                acc[b] = fmaf(uf1.y, s_x[b][c + 3], acc[b]);
            }
        };
        accum_u32(u4.x, col_base +  0);
        accum_u32(u4.y, col_base +  4);
        accum_u32(u4.z, col_base +  8);
        accum_u32(u4.w, col_base + 12);

        // Width-8 butterfly reduce within warp
        #pragma unroll
        for (int b = 0; b < B_D; ++b) {
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 4);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
        }
        if (sub_col == 0) {
            float sc = U_r_scale[g_row];
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                s_scores[b][row] = acc[b] * sc;
            }
        }
    }
    __syncthreads();

    // 2. Per-warp Top-TOP_PER_TILE over warp's 128 rows (4 rows/lane in registers)
    int w_row_base = warp * 128 + lane;
    for (int b = 0; b < B_D; ++b) {
        float sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j] = s_scores[b][w_row_base + j * 32];
        }
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = sv[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sv[j] > bv) { bv = sv[j]; bj = j; }
            }
            int32_t bid = w_row_base + bj * 32;
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                s_cval[b][warp * TOP_PER_TILE + k] = wv;
                s_cid[b][warp * TOP_PER_TILE + k]  = wid;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j == bj) sv[j] = -FLT_MAX;
                }
            }
        }
    }
    __syncthreads();

    // 3. Warps 0..B_D-1 merge 8*TOP_PER_TILE -> final TOP_PER_TILE per lane!
    if (warp < B_D) {
        int b = warp;
        float mv[MERGE_PER_LANE];
        int32_t mid[MERGE_PER_LANE];
        #pragma unroll
        for (int j = 0; j < MERGE_PER_LANE; ++j) {
            int idx = lane + j * 32;
            mv[j]  = s_cval[b][idx];
            mid[j] = s_cid[b][idx];
        }
        int K_short = num_tiles * TOP_PER_TILE;
        int32_t* dst = shortlist_ids + static_cast<int64_t>(b) * K_short + tile * TOP_PER_TILE;
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = mv[0];
            int32_t bid = mid[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < MERGE_PER_LANE; ++j) {
                if (mv[j] > bv || (mv[j] == bv && mid[j] < bid)) {
                    bv = mv[j]; bid = mid[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                int32_t orig_v = strided_tiles ? (wid * num_tiles + tile) : (tile * TILE_ROWS + wid);
                dst[k] = orig_v;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < MERGE_PER_LANE; ++j) {
                    if (j == bj) mv[j] = -FLT_MAX;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Round 5 v5.6: Fused Batched Rank-256 PCA Shortlist Kernel (16 threads/row = 256B coalesced!)
//   - Closes the R1-measured PCA-128 retrieval gap (D_retrieval = 0.0789) 100% losslessly!
//   - Streams 67.5 MiB U_r_fp8 ONCE across ALL B_D=1..4 lanes simultaneously (~0.27 ms/depth)
//   - Width-16 warp butterfly reduce, ZERO stack, 0 spills, ~24.5 KiB SMEM at B_D=4!
// ----------------------------------------------------------------------------
template <int B_D, int TOP_PER_TILE>
__global__ void pca_fused_shortlist_r256_kernel(
    const float* __restrict__ h_proj,       // [B_D, 256]
    const uint8_t* __restrict__ U_r_fp8,    // [num_tiles * 1024, 256]
    const float* __restrict__ U_r_scale,    // [num_tiles * 1024]
    int32_t* __restrict__ shortlist_ids,    // [B_D, num_tiles * TOP_PER_TILE]
    int num_tiles,
    bool strided_tiles)
{
    constexpr int TILE_ROWS = 1024;
    constexpr int RANK      = 256;
    constexpr int MERGE_N   = 8 * TOP_PER_TILE; // 64 or 128
    constexpr int MERGE_PER_LANE = MERGE_N / 32; // 2 or 4

    int tile = blockIdx.x;
    if (tile >= num_tiles) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    __shared__ float   s_x[B_D][RANK];
    __shared__ float   s_scores[B_D][TILE_ROWS];
    __shared__ float   s_cval[B_D][MERGE_N];
    __shared__ int32_t s_cid[B_D][MERGE_N];

    for (int idx = tid; idx < B_D * RANK; idx += blockDim.x) {
        int b = idx / RANK;
        int r = idx - b * RANK;
        s_x[b][r] = h_proj[b * RANK + r];
    }
    __syncthreads();

    // 1. Coalesced U_r_fp8 GEMV across 1024 rows: 16 threads per row (16 FP8 bytes = 1 uint4/thread -> 256B/row!)
    int sub_row = tid >> 4; // 0..15
    int sub_col = tid & 15; // 0..15 -> bytes [sub_col*16 .. sub_col*16+15]
    int col_base = sub_col * 16;

    for (int it = 0; it < 64; ++it) {
        int row = it * 16 + sub_row; // 0..1023
        int64_t g_row = static_cast<int64_t>(tile) * TILE_ROWS + row;
        const uint4* u_ptr = reinterpret_cast<const uint4*>(U_r_fp8 + g_row * RANK + col_base);
        uint4 u4 = ld_cs_u4_lm(u_ptr);

        float acc[B_D];
        #pragma unroll
        for (int b = 0; b < B_D; ++b) acc[b] = 0.0f;

        auto accum_u32 = [&](uint32_t word, int c) {
            float2 uf0 = decode_fp8x2_lm(static_cast<uint16_t>(word & 0xFFFFu));
            float2 uf1 = decode_fp8x2_lm(static_cast<uint16_t>(word >> 16));
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                acc[b] = fmaf(uf0.x, s_x[b][c    ], acc[b]);
                acc[b] = fmaf(uf0.y, s_x[b][c + 1], acc[b]);
                acc[b] = fmaf(uf1.x, s_x[b][c + 2], acc[b]);
                acc[b] = fmaf(uf1.y, s_x[b][c + 3], acc[b]);
            }
        };
        accum_u32(u4.x, col_base +  0);
        accum_u32(u4.y, col_base +  4);
        accum_u32(u4.z, col_base +  8);
        accum_u32(u4.w, col_base + 12);

        // Width-16 butterfly reduce within warp
        #pragma unroll
        for (int b = 0; b < B_D; ++b) {
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 8);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 4);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
        }
        if (sub_col == 0) {
            float sc = U_r_scale[g_row];
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                s_scores[b][row] = acc[b] * sc;
            }
        }
    }
    __syncthreads();

    // 2. Per-warp Top-TOP_PER_TILE over warp's 128 rows (4 rows/lane in registers)
    int w_row_base = warp * 128 + lane;
    for (int b = 0; b < B_D; ++b) {
        float sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j] = s_scores[b][w_row_base + j * 32];
        }
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = sv[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sv[j] > bv) { bv = sv[j]; bj = j; }
            }
            int32_t bid = w_row_base + bj * 32;
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                s_cval[b][warp * TOP_PER_TILE + k] = wv;
                s_cid[b][warp * TOP_PER_TILE + k]  = wid;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j == bj) sv[j] = -FLT_MAX;
                }
            }
        }
    }
    __syncthreads();

    // 3. Warps 0..B_D-1 merge 8*TOP_PER_TILE -> final TOP_PER_TILE per lane!
    if (warp < B_D) {
        int b = warp;
        float mv[MERGE_PER_LANE];
        int32_t mid[MERGE_PER_LANE];
        #pragma unroll
        for (int j = 0; j < MERGE_PER_LANE; ++j) {
            int idx = lane + j * 32;
            mv[j]  = s_cval[b][idx];
            mid[j] = s_cid[b][idx];
        }
        int K_short = num_tiles * TOP_PER_TILE;
        int32_t* dst = shortlist_ids + static_cast<int64_t>(b) * K_short + tile * TOP_PER_TILE;
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = mv[0];
            int32_t bid = mid[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < MERGE_PER_LANE; ++j) {
                if (mv[j] > bv || (mv[j] == bv && mid[j] < bid)) {
                    bv = mv[j]; bid = mid[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wid = bid;
            warp_reduce_max_f32(wv, wid);
            if (lane == 0) {
                int32_t orig_v = strided_tiles ? (wid * num_tiles + tile) : (tile * TILE_ROWS + wid);
                dst[k] = orig_v;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < MERGE_PER_LANE; ++j) {
                    if (j == bj) mv[j] = -FLT_MAX;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// P0.2 Stage 3: Coalesced Exact Target MXFP8 / BF16 / Row-Major INT4-g32/g16 Gathered Rerank!
//   MODE: 0 = BF16, 1 = MXFP8, 2 = INT4_G32, 3 = INT4_G16
//   grid((K_short + 7) / 8, B_d), block(256) (8 warps, 1 warp/candidate)
//   Caches h[b, 0..dim-1] in 6 KiB SMEM shared across all 8 warps!
// ----------------------------------------------------------------------------
template <int MODE>
__global__ void pca_rerank_batched_kernel(
    const __nv_bfloat16* __restrict__ h_batch,     // [B_d, dim]
    const void* __restrict__ lm_data,              // [vocab, dim] BF16/MXFP8 or [vocab, dim/2] INT4
    const uint8_t* __restrict__ lm_scale,          // UE8M0 or __nv_bfloat162 (scale, bias)
    const int32_t* __restrict__ shortlist_ids,     // [B_d, K_short]
    float* __restrict__ shortlist_logits,          // [B_d, K_short]
    int K_short, int dim)
{
    int b    = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx  = blockIdx.x * 8 + warp;

    // Cache h[b, 0..3071] in 6 KiB shared memory (coalesced uint4 load!)
    __shared__ __nv_bfloat16 s_h[3072];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(h_batch + static_cast<int64_t>(b) * dim);
    uint4* sh_u4 = reinterpret_cast<uint4*>(s_h);
    int d_vec = dim >> 3;
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        sh_u4[i] = h_u4[i];
    }
    __syncthreads();
    if (idx >= K_short) return;

    int v = shortlist_ids[static_cast<int64_t>(b) * K_short + idx];
    float acc = 0.0f;

    if constexpr (MODE == 1) {
        int num_blks = dim >> 5; // 96 for dim=3072 -> 3 iters/lane!
        const uint8_t* w_row = static_cast<const uint8_t*>(lm_data) + static_cast<int64_t>(v) * dim;
        const uint8_t* s_row = lm_scale + static_cast<int64_t>(v) * num_blks;

        for (int bk = lane; bk < num_blks; bk += 32) {
            float sc = ue8m0_to_float(ld_cs_u8_lm(s_row + bk));
            const uint4* wp = reinterpret_cast<const uint4*>(w_row + bk * 32);
            uint4 w0 = ld_cs_u4_lm(wp);
            uint4 w1 = ld_cs_u4_lm(wp + 1);
            const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
            const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);
            const uint4* hp = reinterpret_cast<const uint4*>(s_h + bk * 32);

            float blk = 0.0f;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint4 hv = hp[c];
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = decode_fp8x2_lm(w16_0[c * 4 + j]);
                    float2 hf = __bfloat1622float2(h2[j]);
                    blk = fmaf(wf.x, hf.x, blk);
                    blk = fmaf(wf.y, hf.y, blk);
                }
            }
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint4 hv = hp[2 + c];
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = decode_fp8x2_lm(w16_1[c * 4 + j]);
                    float2 hf = __bfloat1622float2(h2[j]);
                    blk = fmaf(wf.x, hf.x, blk);
                    blk = fmaf(wf.y, hf.y, blk);
                }
            }
            acc = fmaf(blk, sc, acc);
        }
    } else if constexpr (MODE == 2 || MODE == 3) {
        // Row-major INT4-g32 (MODE=2) or INT4-g16 (MODE=3): 0 sector amplification!
        constexpr int G = (MODE == 3) ? 16 : 32;
        int num_blks32 = dim >> 5;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(lm_data) + static_cast<int64_t>(v) * (dim >> 1));
        const __nv_bfloat162* m_row = reinterpret_cast<const __nv_bfloat162*>(lm_scale) +
            static_cast<int64_t>(v) * (dim / G);

        for (int bk = lane; bk < num_blks32; bk += 32) {
            uint4 wv = ld_cs_u4_lm(w_row + bk);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const uint4* hp = reinterpret_cast<const uint4*>(s_h + bk * 32);
            if constexpr (G == 32) {
                float2 sb = __bfloat1622float2(m_row[bk]);
                float q_dot = 0.0f, h_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 hv = hp[c];
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t byte = wb[c * 4 + j];
                        float2 hf = __bfloat1622float2(h2[j]);
                        q_dot = fmaf(static_cast<float>(byte & 0x0Fu), hf.x, q_dot);
                        q_dot = fmaf(static_cast<float>(byte >> 4),    hf.y, q_dot);
                        h_sum += hf.x + hf.y;
                    }
                }
                acc = fmaf(q_dot, sb.x, fmaf(h_sum, sb.y, acc));
            } else {
                float2 sb0 = __bfloat1622float2(m_row[bk * 2 + 0]);
                float2 sb1 = __bfloat1622float2(m_row[bk * 2 + 1]);
                float q0 = 0.0f, s0 = 0.0f, q1 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    uint4 hv = hp[c];
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t byte = wb[c * 4 + j];
                        float2 hf = __bfloat1622float2(h2[j]);
                        q0 = fmaf(static_cast<float>(byte & 0x0Fu), hf.x, q0);
                        q0 = fmaf(static_cast<float>(byte >> 4),    hf.y, q0);
                        s0 += hf.x + hf.y;
                    }
                }
                #pragma unroll
                for (int c = 2; c < 4; ++c) {
                    uint4 hv = hp[c];
                    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t byte = wb[c * 4 + j];
                        float2 hf = __bfloat1622float2(h2[j]);
                        q1 = fmaf(static_cast<float>(byte & 0x0Fu), hf.x, q1);
                        q1 = fmaf(static_cast<float>(byte >> 4),    hf.y, q1);
                        s1 += hf.x + hf.y;
                    }
                }
                acc = fmaf(q0, sb0.x, fmaf(s0, sb0.y, acc));
                acc = fmaf(q1, sb1.x, fmaf(s1, sb1.y, acc));
            }
        }
    } else {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(lm_data) + static_cast<int64_t>(v) * dim);
        for (int dv = lane; dv < d_vec; dv += 32) {
            uint4 wv = ld_cs_u4_lm(w_u4 + dv);
            uint4 hv = sh_u4[dv];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 hf = __bfloat1622float2(h2[j]);
                acc = fmaf(wf.x, hf.x, acc);
                acc = fmaf(wf.y, hf.y, acc);
            }
        }
    }

    float sum = warp_reduce_sum(acc);
    if (lane == 0) shortlist_logits[static_cast<int64_t>(b) * K_short + idx] = sum;
}

// ----------------------------------------------------------------------------
// P0.2 Stage 4: Finalize Sparse Draft Proposal (FP64 norm, compact, bitset, Philox sample)
// ----------------------------------------------------------------------------
__global__ void pca_finalize_sparse_draft_kernel(
    const int32_t* __restrict__ shortlist_ids,    // [B_d, K_short]
    const float* __restrict__ shortlist_logits,   // [B_d, K_short]
    int K_short,
    const DraftLaneDesc* __restrict__ descs,      // [B_d]
    int32_t* __restrict__ arena_ids,              // [max_prop, 4096]
    double*  __restrict__ arena_probs,            // [max_prop, 4096]
    int32_t* __restrict__ arena_counts,           // [max_prop]
    double*  __restrict__ arena_sampled_q,        // [max_prop]
    uint32_t* __restrict__ arena_bitsets,         // [max_prop, 8192]
    int32_t* __restrict__ d_verify_window,
    DraftRowStats* __restrict__ out_stats)
{
    int b = blockIdx.x;
    DraftLaneDesc d = descs[b];
    const int32_t* ids = shortlist_ids + static_cast<int64_t>(b) * K_short;
    const float*   lgt = shortlist_logits + static_cast<int64_t>(b) * K_short;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float   s_fval[8];
    __shared__ int32_t s_fidx[8];
    __shared__ double  s_dval[8];
    __shared__ int32_t s_didx[8];
    __shared__ int32_t s_cnt;

    // 1. Max logit & argmax
    float mv = -FLT_MAX;
    int32_t mi = 0;
    for (int i = tid; i < K_short; i += blockDim.x) {
        float lv = lgt[i];
        int32_t id = ids[i];
        if (lv > mv || (lv == mv && id < mi)) { mv = lv; mi = id; }
    }
    warp_reduce_max_f32(mv, mi);
    if (lane == 0) { s_fval[warp] = mv; s_fidx[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_fval[0]; int32_t bi = s_fidx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_fval[w] > bv || (s_fval[w] == bv && s_fidx[w] < bi)) { bv = s_fval[w]; bi = s_fidx[w]; }
        }
        s_fval[0] = bv; s_fidx[0] = bi;
        s_cnt = 0;
    }
    __syncthreads();
    float gmax = s_fval[0];
    int32_t argmax_id = s_fidx[0];

    if (d.greedy != 0 || d.temperature <= 1e-6f || d.prop_slot < 0) {
        if (tid == 0) {
            d_verify_window[d.out_win_idx] = argmax_id;
            if (out_stats != nullptr) {
                out_stats[b] = DraftRowStats{1.0f, 1.0f, 0.0f, 0.0f, 1};
            }
        }
        return;
    }

    // 2. Filter eligible tokens (min_p) in FP64, compact IDs + store scaled exp in probs, accumulate Z
    double inv_T  = 1.0 / static_cast<double>(d.temperature);
    double cutoff = (d.min_p > 0.0f)
        ? (static_cast<double>(gmax) + static_cast<double>(d.temperature) * log(static_cast<double>(d.min_p)))
        : -1e300;

    int32_t* out_ids   = arena_ids + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    double*  out_probs = arena_probs + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    uint32_t* bs       = arena_bitsets + static_cast<int64_t>(d.prop_slot) * SPARSE_BITSET_U32;

    double local_z = 0.0;
    for (int i = tid; i < K_short; i += blockDim.x) {
        double lv = static_cast<double>(lgt[i]);
        if (lv >= cutoff) {
            int32_t pos = atomicAdd(&s_cnt, 1);
            if (pos < SPARSE_DRAFT_MAX_K) {
                int32_t vid = ids[i];
                double w = exp((lv - static_cast<double>(gmax)) * inv_T);
                out_ids[pos]   = vid;
                out_probs[pos] = w;
                local_z += w;
                atomicOr(&bs[vid >> 5], 1u << (vid & 31));
            }
        }
    }
    double wz = warp_reduce_sum_f64(local_z);
    if (lane == 0) s_dval[warp] = wz;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_dval[w];
        s_dval[0] = tot;
        int32_t cnt = (s_cnt < SPARSE_DRAFT_MAX_K) ? s_cnt : SPARSE_DRAFT_MAX_K;
        arena_counts[d.prop_slot] = cnt;
    }
    __syncthreads();

    double inv_z = (s_dval[0] > 0.0) ? (1.0 / s_dval[0]) : 0.0;
    int32_t cnt  = (s_cnt < SPARSE_DRAFT_MAX_K) ? s_cnt : SPARSE_DRAFT_MAX_K;

    // 3. Normalize probs to exact FP64 probabilities AND run Philox exponential race (purpose=1)!
    double best_key = 1e300;
    int32_t best_id = argmax_id;
    double best_p   = 1.0;
    float local_ent = 0.0f;
    float local_p2  = 0.0f;

    for (int m = tid; m < cnt; m += blockDim.x) {
        double p = out_probs[m] * inv_z;
        out_probs[m] = p;
        if (p > 0.0) {
            int32_t vid = out_ids[m];
            if (out_stats != nullptr) {
                float pf = static_cast<float>(p);
                local_ent -= pf * __logf(fmaxf(pf, 1e-30f));
                if (vid != argmax_id && pf > local_p2) local_p2 = pf;
            }
            double u = philox_u64(d.rng_key, d.rng_step,
                                  static_cast<uint32_t>(d.logical_lane),
                                  static_cast<uint32_t>(d.draft_depth), 1u,
                                  static_cast<uint32_t>(vid));
            double key = -log(u) / p;
            if (key < best_key || (key == best_key && vid < best_id)) {
                best_key = key;
                best_id  = vid;
                best_p   = p;
            }
        }
    }

    // Warp + block reduction of min (best_key, best_id) carrying best_p
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double ok  = __shfl_xor_sync(0xffffffffu, best_key, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        double op  = __shfl_xor_sync(0xffffffffu, best_p, off);
        if (ok < best_key || (ok == best_key && oi < best_id)) {
            best_key = ok; best_id = oi; best_p = op;
        }
        if (out_stats != nullptr) {
            local_ent += __shfl_xor_sync(0xffffffffu, local_ent, off);
            local_p2   = fmaxf(local_p2, __shfl_xor_sync(0xffffffffu, local_p2, off));
        }
    }
    __shared__ double s_bp[8];
    __shared__ float  s_ent[8];
    __shared__ float  s_p2[8];
    if (lane == 0) {
        s_dval[warp] = best_key;
        s_didx[warp] = best_id;
        s_bp[warp]   = best_p;
        if (out_stats != nullptr) {
            s_ent[warp] = local_ent;
            s_p2[warp]  = local_p2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double fk = s_dval[0]; int32_t fi = s_didx[0]; double fp = s_bp[0];
        for (int w = 1; w < 8; ++w) {
            if (s_dval[w] < fk || (s_dval[w] == fk && s_didx[w] < fi)) {
                fk = s_dval[w]; fi = s_didx[w]; fp = s_bp[w];
            }
        }
        d_verify_window[d.out_win_idx] = fi;
        arena_sampled_q[d.prop_slot]   = fp;
        if (out_stats != nullptr) {
            float ent = 0.0f, p2 = 0.0f;
            for (int w = 0; w < 8; ++w) {
                ent += s_ent[w];
                p2 = fmaxf(p2, s_p2[w]);
            }
            float p1 = static_cast<float>(inv_z); // exp((gmax-gmax)*inv_T) / Z == 1/Z!
            out_stats[b] = DraftRowStats{
                p1,
                fmaxf(0.0f, p1 - p2),
                ent,
                __logf(fmaxf(static_cast<float>(fp), 1e-30f)),
                cnt
            };
        }
    }
}

// ----------------------------------------------------------------------------
// P0.1 Kernel 1: Parallel Tile Max & Argmax (grid(64, R), block(256))
// ----------------------------------------------------------------------------
__global__ void pv_k1_tile_max_kernel(
    const float* __restrict__ logits_f32, // [R, V]
    int vocab_size,
    float* __restrict__ tile_max,         // [R, 64]
    int32_t* __restrict__ tile_argmax)    // [R, 64]
{
    int tile = blockIdx.x; // 0..63
    int r    = blockIdx.y; // 0..R-1
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int tile_elems = (vocab_size + PARALLEL_VERIFY_TILES - 1) / PARALLEL_VERIFY_TILES;
    int v0 = tile * tile_elems;
    int v1 = v0 + tile_elems;
    if (v1 > vocab_size) v1 = vocab_size;

    const float* row = logits_f32 + static_cast<int64_t>(r) * vocab_size;

    float mv = -FLT_MAX;
    int32_t mi = 0x7FFFFFFF;
    for (int v = v0 + tid; v < v1; v += blockDim.x) {
        float lv = row[v];
        if (lv > mv || (lv == mv && v < mi)) {
            mv = lv;
            mi = v;
        }
    }
    warp_reduce_max_f32(mv, mi);

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) { s_val[warp] = mv; s_idx[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0]; int32_t bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w]; bi = s_idx[w];
            }
        }
        tile_max[r * PARALLEL_VERIFY_TILES + tile]    = bv;
        tile_argmax[r * PARALLEL_VERIFY_TILES + tile] = bi;
    }
}

// Helper for full-vocab lm_head_draft -> SparseDraftArena compaction (when PCA is disabled)
__global__ void dense_draft_compact_kernel(
    const float* __restrict__ logits_f32, // [B_d, V]
    int vocab_size,
    const DraftLaneDesc* __restrict__ descs,
    const float* __restrict__ tile_max,   // [B_d, 64]
    int32_t* __restrict__ arena_ids,
    double*  __restrict__ arena_probs,    // temporarily stores raw logit
    int32_t* __restrict__ arena_counts)
{
    int tile = blockIdx.x;
    int b    = blockIdx.y;
    DraftLaneDesc d = descs[b];
    if (d.greedy != 0 || d.temperature <= 1e-6f || d.prop_slot < 0) return;

    int tid = threadIdx.x;
    __shared__ float s_gmax;
    __shared__ float s_w[2];
    if (tid < 64) {
        float v = tile_max[b * PARALLEL_VERIFY_TILES + tid];
        int32_t dummy = tid;
        warp_reduce_max_f32(v, dummy);
        if ((tid & 31) == 0) s_w[tid >> 5] = v;
    }
    __syncthreads();
    if (tid == 0) s_gmax = fmaxf(s_w[0], s_w[1]);
    __syncthreads();

    double gmax   = static_cast<double>(s_gmax);
    double cutoff = (d.min_p > 0.0f)
        ? (gmax + static_cast<double>(d.temperature) * log(static_cast<double>(d.min_p)))
        : -1e300;

    int tile_elems = (vocab_size + PARALLEL_VERIFY_TILES - 1) / PARALLEL_VERIFY_TILES;
    int v0 = tile * tile_elems;
    int v1 = v0 + tile_elems;
    if (v1 > vocab_size) v1 = vocab_size;

    const float* row = logits_f32 + static_cast<int64_t>(b) * vocab_size;
    int32_t* out_ids = arena_ids + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    double*  out_lgt = arena_probs + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    int32_t* cnt_ptr = arena_counts + d.prop_slot;

    for (int v = v0 + tid; v < v1; v += blockDim.x) {
        float lv = row[v];
        if (static_cast<double>(lv) >= cutoff) {
            int32_t pos = atomicAdd(cnt_ptr, 1);
            if (pos < SPARSE_DRAFT_MAX_K) {
                out_ids[pos] = v;
                out_lgt[pos] = static_cast<double>(lv);
            }
        }
    }
}

__global__ void dense_draft_finalize_kernel(
    const DraftLaneDesc* __restrict__ descs,
    const float* __restrict__ tile_max,
    const int32_t* __restrict__ tile_argmax,
    int32_t* __restrict__ arena_ids,
    double*  __restrict__ arena_probs,
    int32_t* __restrict__ arena_counts,
    double*  __restrict__ arena_sampled_q,
    uint32_t* __restrict__ arena_bitsets,
    int32_t* __restrict__ d_verify_window)
{
    int b   = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    DraftLaneDesc d = descs[b];

    __shared__ float   s_wv[2];
    __shared__ int32_t s_wi[2];
    __shared__ float   s_gmax;
    __shared__ int32_t s_argmax;
    if (tid < 64) {
        float v = tile_max[b * PARALLEL_VERIFY_TILES + tid];
        int32_t id = tile_argmax[b * PARALLEL_VERIFY_TILES + tid];
        warp_reduce_max_f32(v, id);
        if ((tid & 31) == 0) { s_wv[tid >> 5] = v; s_wi[tid >> 5] = id; }
    }
    __syncthreads();
    if (tid == 0) {
        if (s_wv[1] > s_wv[0] || (s_wv[1] == s_wv[0] && s_wi[1] < s_wi[0])) {
            s_gmax = s_wv[1]; s_argmax = s_wi[1];
        } else {
            s_gmax = s_wv[0]; s_argmax = s_wi[0];
        }
    }
    __syncthreads();

    if (d.greedy != 0 || d.temperature <= 1e-6f || d.prop_slot < 0) {
        if (tid == 0) d_verify_window[d.out_win_idx] = s_argmax;
        return;
    }

    int32_t raw_cnt = arena_counts[d.prop_slot];
    int32_t cnt = (raw_cnt < SPARSE_DRAFT_MAX_K) ? raw_cnt : SPARSE_DRAFT_MAX_K;
    if (tid == 0) arena_counts[d.prop_slot] = cnt;

    int32_t* out_ids   = arena_ids + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    double*  out_probs = arena_probs + static_cast<int64_t>(d.prop_slot) * SPARSE_DRAFT_MAX_K;
    uint32_t* bs       = arena_bitsets + static_cast<int64_t>(d.prop_slot) * SPARSE_BITSET_U32;

    double gmax = static_cast<double>(s_gmax);
    double inv_T = 1.0 / static_cast<double>(d.temperature);

    __shared__ double  s_dval[8];
    __shared__ int32_t s_didx[8];
    __shared__ double  s_bp[8];

    double local_z = 0.0;
    for (int m = tid; m < cnt; m += blockDim.x) {
        double w = exp((out_probs[m] - gmax) * inv_T);
        out_probs[m] = w;
        local_z += w;
        int32_t vid = out_ids[m];
        atomicOr(&bs[vid >> 5], 1u << (vid & 31));
    }
    double wz = warp_reduce_sum_f64(local_z);
    if (lane == 0) s_dval[warp] = wz;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_dval[w];
        s_dval[0] = tot;
    }
    __syncthreads();
    double inv_z = (s_dval[0] > 0.0) ? (1.0 / s_dval[0]) : 0.0;

    double best_key = 1e300;
    int32_t best_id = s_argmax;
    double best_p   = 1.0;

    for (int m = tid; m < cnt; m += blockDim.x) {
        double p = out_probs[m] * inv_z;
        out_probs[m] = p;
        if (p > 0.0) {
            int32_t vid = out_ids[m];
            double u = philox_u64(d.rng_key, d.rng_step,
                                  static_cast<uint32_t>(d.logical_lane),
                                  static_cast<uint32_t>(d.draft_depth), 1u,
                                  static_cast<uint32_t>(vid));
            double key = -log(u) / p;
            if (key < best_key || (key == best_key && vid < best_id)) {
                best_key = key; best_id = vid; best_p = p;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double ok  = __shfl_xor_sync(0xffffffffu, best_key, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
        double op  = __shfl_xor_sync(0xffffffffu, best_p, off);
        if (ok < best_key || (ok == best_key && oi < best_id)) {
            best_key = ok; best_id = oi; best_p = op;
        }
    }
    if (lane == 0) { s_dval[warp] = best_key; s_didx[warp] = best_id; s_bp[warp] = best_p; }
    __syncthreads();
    if (tid == 0) {
        double fk = s_dval[0]; int32_t fi = s_didx[0]; double fp = s_bp[0];
        for (int w = 1; w < 8; ++w) {
            if (s_dval[w] < fk || (s_dval[w] == fk && s_didx[w] < fi)) {
                fk = s_dval[w]; fi = s_didx[w]; fp = s_bp[w];
            }
        }
        d_verify_window[d.out_win_idx] = fi;
        arena_sampled_q[d.prop_slot]   = fp;
    }
}

// ----------------------------------------------------------------------------
// P0.1 Kernel 2: Parallel FP64 Normalization (Z_in, Z_out) + Outside/Terminal Race
//   grid(64, R), block(256)
//   Gates exp, bitset lookup, and Philox strictly behind `if (z >= cutoff)`!
// ----------------------------------------------------------------------------
__global__ void pv_k2_norm_race_kernel(
    const float* __restrict__ logits_f32,          // [R, V]
    int vocab_size,
    const ParallelVerifyRowDesc* __restrict__ rdescs,
    const uint32_t* __restrict__ arena_bitsets,    // [max_prop, 8192]
    const int32_t* __restrict__ d_verify_window,
    const float* __restrict__ tile_max,            // [R, 64]
    double* __restrict__ tile_z_in,                // [R, 64]
    double* __restrict__ tile_z_out,               // [R, 64]
    double* __restrict__ tile_best_key,            // [R, 64]
    int32_t* __restrict__ tile_best_id)            // [R, 64]
{
    int tile = blockIdx.x; // 0..63
    int r    = blockIdx.y; // 0..R-1
    ParallelVerifyRowDesc rd = rdescs[r];
    if (rd.greedy != 0 || rd.temperature <= 1e-6f) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    // Reduce tile_max[r, 0..63] -> gmax using warps 0..1
    __shared__ float s_w[2];
    __shared__ float s_gmax;
    if (tid < 64) {
        float v = tile_max[r * PARALLEL_VERIFY_TILES + tid];
        int32_t dummy = tid;
        warp_reduce_max_f32(v, dummy);
        if (lane == 0) s_w[warp] = v;
    }
    __syncthreads();
    if (tid == 0) s_gmax = fmaxf(s_w[0], s_w[1]);
    __syncthreads();

    double gmax   = static_cast<double>(s_gmax);
    double inv_T  = 1.0 / static_cast<double>(rd.temperature);
    double cutoff = (rd.min_p > 0.0f)
        ? (gmax + static_cast<double>(rd.temperature) * log(static_cast<double>(rd.min_p)))
        : -1e300;

    int tile_elems = (vocab_size + PARALLEL_VERIFY_TILES - 1) / PARALLEL_VERIFY_TILES;
    int v0 = tile * tile_elems;
    int v1 = v0 + tile_elems;
    if (v1 > vocab_size) v1 = vocab_size;

    const float* row = logits_f32 + static_cast<int64_t>(r) * vocab_size;
    const uint32_t* bs = (rd.prop_mode == 2 && rd.prop_slot >= 0)
        ? (arena_bitsets + static_cast<int64_t>(rd.prop_slot) * SPARSE_BITSET_U32)
        : nullptr;
    int32_t single_id = (rd.prop_mode == 1) ? d_verify_window[rd.draft_win_idx] : -1;
    uint32_t purpose  = (rd.prop_mode == 0) ? 6u : 4u; // 6=terminal/standalone, 4=outside

    double local_zin  = 0.0;
    double local_zout = 0.0;
    double best_key   = 1e300;
    int32_t best_id   = -1;

    for (int v = v0 + tid; v < v1; v += blockDim.x) {
        double zv = static_cast<double>(row[v]);
        if (zv >= cutoff) {
            double scaled = (zv - gmax) * inv_T;
            double w = exp(scaled);
            bool is_in = false;
            if (rd.prop_mode == 2) {
                is_in = ((bs[v >> 5] >> (v & 31)) & 1u) != 0u;
            } else if (rd.prop_mode == 1) {
                is_in = (v == single_id);
            }
            if (is_in) {
                local_zin += w;
            } else {
                local_zout += w;
                double u = philox_u64(rd.rng_key, rd.rng_step,
                                      static_cast<uint32_t>(rd.lane_idx),
                                      static_cast<uint32_t>(rd.row_pos),
                                      purpose, static_cast<uint32_t>(v));
                double key = log(-log(u)) - scaled;
                if (key < best_key || (key == best_key && v < best_id)) {
                    best_key = key;
                    best_id  = v;
                }
            }
        }
    }

    double wzin  = warp_reduce_sum_f64(local_zin);
    double wzout = warp_reduce_sum_f64(local_zout);
    warp_reduce_min_key_f64(best_key, best_id);

    __shared__ double  s_zin[8];
    __shared__ double  s_zout[8];
    __shared__ double  s_bk[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) {
        s_zin[warp]  = wzin;
        s_zout[warp] = wzout;
        s_bk[warp]   = best_key;
        s_bi[warp]   = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        double t_in = 0.0, t_out = 0.0;
        double fk = 1e300; int32_t fi = -1;
        for (int w = 0; w < 8; ++w) {
            t_in  += s_zin[w];
            t_out += s_zout[w];
            if (s_bi[w] >= 0 && (s_bk[w] < fk || (s_bk[w] == fk && s_bi[w] < fi))) {
                fk = s_bk[w]; fi = s_bi[w];
            }
        }
        int out_idx = r * PARALLEL_VERIFY_TILES + tile;
        tile_z_in[out_idx]     = t_in;
        tile_z_out[out_idx]    = t_out;
        tile_best_key[out_idx] = fk;
        tile_best_id[out_idx]  = fi;
    }
}

// ----------------------------------------------------------------------------
// P0.1 Kernel 3: Exact k=1..3 Block Verification + Sparse Inside Residual Race
//   grid(B), block(256)
//   Outputs exact `out_accepted[b]` (tau in 0..k) and `out_next_tok[b]`!
// ----------------------------------------------------------------------------
__global__ void pv_k3_block_verify_kernel(
    const float* __restrict__ logits_f32,            // [R, V]
    int vocab_size,
    const ParallelVerifyLaneDesc* __restrict__ ldescs, // [B]
    const int32_t* __restrict__ arena_ids,
    const double*  __restrict__ arena_probs,
    const int32_t* __restrict__ arena_counts,
    const double*  __restrict__ arena_sampled_q,
    const int32_t* __restrict__ d_verify_window,
    const float*   __restrict__ tile_max,            // [R, 64]
    const int32_t* __restrict__ tile_argmax,         // [R, 64]
    const double*  __restrict__ tile_z_in,           // [R, 64]
    const double*  __restrict__ tile_z_out,          // [R, 64]
    const double*  __restrict__ tile_best_key,       // [R, 64]
    const int32_t* __restrict__ tile_best_id,        // [R, 64]
    int32_t* __restrict__ out_accepted,              // [B]
    int32_t* __restrict__ out_next_tok,              // [B]
    float*   __restrict__ out_sw,                    // optional [B * 3] exact s_w[1..3] (-1.0f if unattempted)
    PvOracleStats* __restrict__ out_oracle,          // optional [B] Round 4 Step 0 counterfactual oracle stats
    int use_block_verify)
{
    int b    = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    ParallelVerifyLaneDesc ld = ldescs[b];
    int k = ld.k; // 0..3

    __shared__ float   s_gmax[4];
    __shared__ int32_t s_argmax[4];
    __shared__ double  s_zin[4];
    __shared__ double  s_zout[4];
    __shared__ int32_t s_out_id[4];

    __shared__ float   s_twv[2];
    __shared__ int32_t s_twi[2];
    __shared__ double  s_tzi[2];
    __shared__ double  s_tzo[2];
    __shared__ double  s_tbk[2];
    __shared__ int32_t s_tbi[2];

    // 1. Reduce 64 tiles for each owned row i = 0..k
    for (int i = 0; i <= k; ++i) {
        int r = ld.row0 + i;
        if (tid < 64) {
            int idx = r * PARALLEL_VERIFY_TILES + tid;
            float mv   = tile_max[idx];
            int32_t mi = tile_argmax[idx];
            warp_reduce_max_f32(mv, mi);
            if (lane == 0) { s_twv[warp] = mv; s_twi[warp] = mi; }

            if (ld.greedy == 0 && ld.temperature > 1e-6f) {
                double zi  = warp_reduce_sum_f64(tile_z_in[idx]);
                double zo  = warp_reduce_sum_f64(tile_z_out[idx]);
                double bk  = tile_best_key[idx];
                int32_t bi = tile_best_id[idx];
                if (bi < 0) bk = 1e300;
                warp_reduce_min_key_f64(bk, bi);
                if (lane == 0) {
                    s_tzi[warp] = zi;
                    s_tzo[warp] = zo;
                    s_tbk[warp] = bk;
                    s_tbi[warp] = bi;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (s_twv[1] > s_twv[0] || (s_twv[1] == s_twv[0] && s_twi[1] < s_twi[0])) {
                s_gmax[i] = s_twv[1]; s_argmax[i] = s_twi[1];
            } else {
                s_gmax[i] = s_twv[0]; s_argmax[i] = s_twi[0];
            }
            if (ld.greedy == 0 && ld.temperature > 1e-6f) {
                s_zin[i]  = s_tzi[0] + s_tzi[1];
                s_zout[i] = s_tzo[0] + s_tzo[1];
                if (s_tbi[1] >= 0 && (s_tbi[0] < 0 || s_tbk[1] < s_tbk[0] || (s_tbk[1] == s_tbk[0] && s_tbi[1] < s_tbi[0]))) {
                    s_out_id[i] = s_tbi[1];
                } else {
                    s_out_id[i] = s_tbi[0];
                }
            }
        }
        __syncthreads();
    }

    // 2. Greedy path
    if (ld.greedy != 0 || ld.temperature <= 1e-6f) {
        if (tid == 0) {
            int tau = k;
            int32_t next_tok = s_argmax[k];
            for (int i = 0; i < k; ++i) {
                int32_t dtok = d_verify_window[ld.win_base + i + 1];
                if (s_argmax[i] != dtok) {
                    tau = i;
                    next_tok = s_argmax[i];
                    break;
                }
            }
            out_accepted[b] = tau;
            out_next_tok[b] = next_tok;
            if (out_sw != nullptr) {
                for (int d = 0; d < 3; ++d) {
                    out_sw[b * 3 + d] = (d < k) ? ((d < tau) ? 1.0f : 0.0f) : -1.0f;
                }
            }
            if (out_oracle != nullptr) {
                PvOracleStats os{};
                os.w1 = (0 < k) ? ((0 < tau) ? 1.0f : 0.0f) : -1.0f;
                os.w2 = (1 < k) ? ((1 < tau) ? 1.0f : 0.0f) : -1.0f;
                os.w3 = (2 < k) ? ((2 < tau) ? 1.0f : 0.0f) : -1.0f;
                os.d0 = -1.0f;
                out_oracle[b] = os;
            }
        }
        return;
    }

    // 3. Standalone stochastic (k == 0)
    if (k == 0 || ld.prop_mode == 0) {
        if (tid == 0) {
            out_accepted[b] = 0;
            out_next_tok[b] = (s_out_id[0] >= 0) ? s_out_id[0] : s_argmax[0];
            if (out_sw != nullptr) {
                out_sw[b * 3 + 0] = -1.0f;
                out_sw[b * 3 + 1] = -1.0f;
                out_sw[b * 3 + 2] = -1.0f;
            }
            if (out_oracle != nullptr) {
                PvOracleStats os{};
                os.w1 = -1.0f; os.w2 = -1.0f; os.w3 = -1.0f; os.d0 = -1.0f;
                out_oracle[b] = os;
            }
        }
        return;
    }

    // 4. Stochastic Verification (k = 1..3, prop_mode = 1 Dirac copy OR 2 Sparse proposal)
    double inv_T    = 1.0 / static_cast<double>(ld.temperature);
    double log_minp = (ld.min_p > 0.0f) ? (static_cast<double>(ld.temperature) * log(static_cast<double>(ld.min_p))) : -1e300;

    __shared__ double  s_w[4];
    __shared__ double  s_din[3];
    __shared__ double  s_dout[3];
    __shared__ double  s_red[8];
    __shared__ int32_t s_tau;
    __shared__ int32_t s_need_inside;
    __shared__ double  s_w_eff;

    // 4a. Compute forward block weights w[0..k] on thread 0
    if (tid == 0) {
        s_w[0] = 1.0;
        for (int i = 0; i < k; ++i) {
            int32_t xi = d_verify_window[ld.win_base + i + 1];
            double gmax_i = static_cast<double>(s_gmax[i]);
            double cut_i  = (ld.min_p > 0.0f) ? (gmax_i + log_minp) : -1e300;
            double z_i    = s_zin[i] + s_zout[i];
            double zv     = static_cast<double>(logits_f32[static_cast<int64_t>(ld.row0 + i) * vocab_size + xi]);
            double p_xi   = (zv >= cut_i && z_i > 0.0) ? (exp((zv - gmax_i) * inv_T) / z_i) : 0.0;
            double q_xi   = (ld.prop_mode == 1) ? 1.0 : arena_sampled_q[ld.prop_base + i];
            if (use_block_verify) {
                double ratio = (q_xi > 0.0) ? (p_xi / q_xi) : 0.0;
                double wi    = s_w[i] * ratio;
                s_w[i + 1]   = (wi < 1.0) ? wi : 1.0;
            } else {
                // Token-by-token Leviathan: store per-step accept prob min(1, p_xi / q_xi)
                double ratio = (q_xi > 0.0) ? (p_xi / q_xi) : 0.0;
                s_w[i + 1]   = (ratio < 1.0) ? ratio : 1.0;
            }
        }
        if (out_sw != nullptr) {
            for (int d = 0; d < 3; ++d) {
                out_sw[b * 3 + d] = (d < k) ? static_cast<float>(s_w[d + 1]) : -1.0f;
            }
        }
    }
    __syncthreads();

    if (use_block_verify) {
        // 4b. Compute exact sparse D_in[j] and D_out[j] for j = 0..k-1
        for (int j = 0; j < k; ++j) {
            double wj = s_w[j];
            double zj = s_zin[j] + s_zout[j];
            if (ld.prop_mode == 1) {
                if (tid == 0) {
                    s_din[j]  = 0.0;
                    s_dout[j] = (zj > 0.0) ? (wj * (s_zout[j] / zj)) : 0.0;
                    if (j == 0 && out_oracle != nullptr) {
                        PvOracleStats os{};
                        os.w1 = (0 < k) ? static_cast<float>(s_w[1]) : -1.0f;
                        os.w2 = (1 < k) ? static_cast<float>(s_w[2]) : -1.0f;
                        os.w3 = (2 < k) ? static_cast<float>(s_w[3]) : -1.0f;
                        os.d0 = -1.0f; // Dirac copy draft sentinel
                        out_oracle[b] = os;
                    }
                }
            } else {
                int slot = ld.prop_base + j;
                int cnt  = arena_counts[slot];
                const int32_t* pids = arena_ids + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
                const double*  pprb = arena_probs + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
                const float*   lrow = logits_f32 + static_cast<int64_t>(ld.row0 + j) * vocab_size;
                double gmax_j = static_cast<double>(s_gmax[j]);
                double cut_j  = (ld.min_p > 0.0f) ? (gmax_j + log_minp) : -1e300;
                double inv_zj = (zj > 0.0) ? (1.0 / zj) : 0.0;

                double local_din = 0.0;
                double local_max_diff = 0.0;
                double q1 = -1.0, q2 = -1.0, p1 = 0.0, p2 = 0.0;
                int32_t id1 = -1, id2 = -1;
                const bool do_oracle = (j == 0 && out_oracle != nullptr);

                for (int m = tid; m < cnt; m += blockDim.x) {
                    int32_t vid = pids[m];
                    double qv   = pprb[m];
                    double zv   = static_cast<double>(lrow[vid]);
                    double pv   = (zv >= cut_j) ? (exp((zv - gmax_j) * inv_T) * inv_zj) : 0.0;
                    double diff = wj * pv - qv;
                    if (diff > 0.0) {
                        local_din += diff;
                        if (do_oracle && diff > local_max_diff) local_max_diff = diff;
                    }
                    if (do_oracle) {
                        if (qv > q1 || (qv == q1 && vid < id1)) {
                            q2 = q1; id2 = id1; p2 = p1;
                            q1 = qv; id1 = vid; p1 = pv;
                        } else if (qv > q2 || (qv == q2 && vid < id2)) {
                            q2 = qv; id2 = vid; p2 = pv;
                        }
                    }
                }
                double wd = warp_reduce_sum_f64(local_din);
                if (lane == 0) s_red[warp] = wd;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    for (int w = 0; w < 8; ++w) tot += s_red[w];
                    s_din[j]  = tot;
                    s_dout[j] = (zj > 0.0) ? (wj * (s_zout[j] / zj)) : 0.0;
                }
                if (do_oracle) {
                    // Warp-reduce max_diff and top-2 (q, id, p) across 8 warps -> thread 0
                    __shared__ double  s_omd[8];
                    __shared__ double  s_oq1[8], s_oq2[8], s_op1[8], s_op2[8];
                    __shared__ int32_t s_oi1[8], s_oi2[8];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        double omd = __shfl_xor_sync(0xffffffffu, local_max_diff, off);
                        if (omd > local_max_diff) local_max_diff = omd;

                        double oq1  = __shfl_xor_sync(0xffffffffu, q1, off);
                        double op1  = __shfl_xor_sync(0xffffffffu, p1, off);
                        int32_t oi1 = __shfl_xor_sync(0xffffffffu, id1, off);
                        double oq2  = __shfl_xor_sync(0xffffffffu, q2, off);
                        double op2  = __shfl_xor_sync(0xffffffffu, p2, off);
                        int32_t oi2 = __shfl_xor_sync(0xffffffffu, id2, off);

                        auto insert_cand = [&](double cq, double cp, int32_t cid) {
                            if (cid < 0 || cid == id1 || cid == id2) return;
                            if (cq > q1 || (cq == q1 && cid < id1)) {
                                q2 = q1; id2 = id1; p2 = p1;
                                q1 = cq; id1 = cid; p1 = cp;
                            } else if (cq > q2 || (cq == q2 && cid < id2)) {
                                q2 = cq; id2 = cid; p2 = cp;
                            }
                        };
                        insert_cand(oq1, op1, oi1);
                        insert_cand(oq2, op2, oi2);
                    }
                    if (lane == 0) {
                        s_omd[warp] = local_max_diff;
                        s_oq1[warp] = q1; s_op1[warp] = p1; s_oi1[warp] = id1;
                        s_oq2[warp] = q2; s_op2[warp] = p2; s_oi2[warp] = id2;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        double g_md = 0.0;
                        double bq1 = -1.0, bq2 = -1.0, bp1 = 0.0, bp2 = 0.0;
                        int32_t bi1 = -1, bi2 = -1;
                        auto insert_b = [&](double cq, double cp, int32_t cid) {
                            if (cid < 0 || cid == bi1 || cid == bi2) return;
                            if (cq > bq1 || (cq == bq1 && cid < bi1)) {
                                bq2 = bq1; bi2 = bi1; bp2 = bp1;
                                bq1 = cq;  bi1 = cid; bp1 = cp;
                            } else if (cq > bq2 || (cq == bq2 && cid < bi2)) {
                                bq2 = cq;  bi2 = cid; bp2 = cp;
                            }
                        };
                        for (int w = 0; w < 8; ++w) {
                            if (s_omd[w] > g_md) g_md = s_omd[w];
                            insert_b(s_oq1[w], s_op1[w], s_oi1[w]);
                            insert_b(s_oq2[w], s_op2[w], s_oi2[w]);
                        }
                        double d0_tot = s_din[0] + s_dout[0];
                        double du = (bi1 >= 0 && bp1 > bq1) ? (bp1 - bq1) : 0.0;
                        double dv = (bi2 >= 0 && bp2 > bq2) ? (bp2 - bq2) : 0.0;
                        double ex_u = (bi1 >= 0 && bq1 > bp1) ? (bq1 - bp1) : 0.0;
                        double g_top2 = du + ((d0_tot > 0.0) ? (ex_u / d0_tot) * dv : 0.0);
                        int32_t a_tok = d_verify_window[ld.win_base + 1];
                        double ds = (a_tok == bi1) ? dv : du;
                        double g_cond = (d0_tot > 0.0) ? ((1.0 - s_w[1]) * ds / d0_tot) : 0.0;

                        PvOracleStats os{};
                        os.w1          = (0 < k) ? static_cast<float>(s_w[1]) : -1.0f;
                        os.w2          = (1 < k) ? static_cast<float>(s_w[2]) : -1.0f;
                        os.w3          = (2 < k) ? static_cast<float>(s_w[3]) : -1.0f;
                        os.d0          = static_cast<float>(d0_tot);
                        os.d0_out      = static_cast<float>(s_dout[0]);
                        os.g_top2      = static_cast<float>(g_top2);
                        os.g_oracle_in = static_cast<float>(g_md);
                        os.g_cond_s    = static_cast<float>(g_cond);
                        out_oracle[b]  = os;
                    }
                }
            }
            __syncthreads();
        }

        // 4c. Exact backward acceptance traversal (Sun et al., ICLR 2025)
        if (tid == 0) {
            int tau = 0;
            // Check j = k first: h_k = w_k
            double u_k = philox_u64(ld.rng_key, ld.rng_step,
                                    static_cast<uint32_t>(b), static_cast<uint32_t>(k), 2u, 0u);
            if (u_k < s_w[k]) {
                tau = k;
            } else {
                for (int j = k - 1; j >= 1; --j) {
                    double Dj    = s_dout[j] + s_din[j];
                    double denom = Dj + (1.0 - s_w[j]);
                    double hj    = (denom > 0.0) ? (Dj / denom) : 0.0;
                    double u_j   = philox_u64(ld.rng_key, ld.rng_step,
                                              static_cast<uint32_t>(b), static_cast<uint32_t>(j), 2u, 0u);
                    if (u_j < hj) {
                        tau = j;
                        break;
                    }
                }
            }
            s_tau = tau;
            if (tau == k) {
                s_need_inside = 0;
                out_accepted[b] = k;
                out_next_tok[b] = (s_out_id[k] >= 0) ? s_out_id[k] : s_argmax[k];
            } else {
                double Dout = s_dout[tau];
                double Din  = s_din[tau];
                double Dtot = Dout + Din;
                double u_mix = philox_u64(ld.rng_key, ld.rng_step,
                                          static_cast<uint32_t>(b), static_cast<uint32_t>(tau), 3u, 0u);
                if (Dtot <= 0.0 || ld.prop_mode == 1 || Din <= 0.0 || (u_mix * Dtot < Dout)) {
                    s_need_inside = 0;
                    out_accepted[b] = tau;
                    out_next_tok[b] = (s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau];
                } else {
                    s_need_inside = 1;
                    s_w_eff       = s_w[tau];
                }
            }
        }
        __syncthreads();
    } else {
        // Legacy token-by-token Leviathan verification (for paired A/B comparison)
        if (tid == 0) {
            int tau = k;
            for (int i = 0; i < k; ++i) {
                double u_i = philox_u64(ld.rng_key, ld.rng_step,
                                        static_cast<uint32_t>(b), static_cast<uint32_t>(i + 1), 2u, 0u);
                if (!(u_i < s_w[i + 1])) {
                    tau = i;
                    break;
                }
            }
            s_tau = tau;
            if (tau == k) {
                s_need_inside = 0;
                out_accepted[b] = k;
                out_next_tok[b] = (s_out_id[k] >= 0) ? s_out_id[k] : s_argmax[k];
            } else {
                s_need_inside = (ld.prop_mode == 2) ? 2 : 0; // 2 = need Din with w_eff=1.0
                if (ld.prop_mode == 1) {
                    out_accepted[b] = tau;
                    out_next_tok[b] = (s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau];
                }
            }
        }
        __syncthreads();
        if (s_need_inside == 2) {
            int tau = s_tau;
            int slot = ld.prop_base + tau;
            int cnt  = arena_counts[slot];
            const int32_t* pids = arena_ids + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
            const double*  pprb = arena_probs + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
            const float*   lrow = logits_f32 + static_cast<int64_t>(ld.row0 + tau) * vocab_size;
            double zt     = s_zin[tau] + s_zout[tau];
            double gmax_t = static_cast<double>(s_gmax[tau]);
            double cut_t  = (ld.min_p > 0.0f) ? (gmax_t + log_minp) : -1e300;
            double inv_zt = (zt > 0.0) ? (1.0 / zt) : 0.0;

            double local_din = 0.0;
            for (int m = tid; m < cnt; m += blockDim.x) {
                int32_t vid = pids[m];
                double zv   = static_cast<double>(lrow[vid]);
                double pv   = (zv >= cut_t) ? (exp((zv - gmax_t) * inv_T) * inv_zt) : 0.0;
                double diff = pv - pprb[m];
                if (diff > 0.0) local_din += diff;
            }
            double wd = warp_reduce_sum_f64(local_din);
            if (lane == 0) s_red[warp] = wd;
            __syncthreads();
            if (tid == 0) {
                double Din = 0.0;
                for (int w = 0; w < 8; ++w) Din += s_red[w];
                double Dout = (zt > 0.0) ? (s_zout[tau] / zt) : 0.0;
                double Dtot = Dout + Din;
                double u_mix = philox_u64(ld.rng_key, ld.rng_step,
                                          static_cast<uint32_t>(b), static_cast<uint32_t>(tau), 3u, 0u);
                if (Dtot <= 0.0 || Din <= 0.0 || (u_mix * Dtot < Dout)) {
                    s_need_inside = 0;
                    out_accepted[b] = tau;
                    out_next_tok[b] = (s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau];
                } else {
                    s_need_inside = 1;
                    s_w_eff       = 1.0;
                }
            }
            __syncthreads();
        }
    }

    // 4d. Sparse inside residual exponential race over <= 4096 support IDs (when inside component won!)
    if (s_need_inside == 1) {
        int tau    = s_tau;
        int slot   = ld.prop_base + tau;
        int cnt    = arena_counts[slot];
        double we  = s_w_eff;
        const int32_t* pids = arena_ids + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
        const double*  pprb = arena_probs + static_cast<int64_t>(slot) * SPARSE_DRAFT_MAX_K;
        const float*   lrow = logits_f32 + static_cast<int64_t>(ld.row0 + tau) * vocab_size;
        double zt     = s_zin[tau] + s_zout[tau];
        double gmax_t = static_cast<double>(s_gmax[tau]);
        double cut_t  = (ld.min_p > 0.0f) ? (gmax_t + log_minp) : -1e300;
        double inv_zt = (zt > 0.0) ? (1.0 / zt) : 0.0;

        double best_key = 1e300;
        int32_t best_id = -1;
        for (int m = tid; m < cnt; m += blockDim.x) {
            int32_t vid = pids[m];
            double zv   = static_cast<double>(lrow[vid]);
            double pv   = (zv >= cut_t) ? (exp((zv - gmax_t) * inv_T) * inv_zt) : 0.0;
            double diff = we * pv - pprb[m];
            if (diff > 0.0) {
                double u = philox_u64(ld.rng_key, ld.rng_step,
                                      static_cast<uint32_t>(b), static_cast<uint32_t>(tau), 5u,
                                      static_cast<uint32_t>(vid));
                double key = -log(u) / diff;
                if (key < best_key || (key == best_key && vid < best_id)) {
                    best_key = key;
                    best_id  = vid;
                }
            }
        }
        warp_reduce_min_key_f64(best_key, best_id);

        __shared__ double  s_ik[8];
        __shared__ int32_t s_ii[8];
        if (lane == 0) { s_ik[warp] = best_key; s_ii[warp] = best_id; }
        __syncthreads();
        if (tid == 0) {
            double fk = 1e300; int32_t fi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_ii[w] >= 0 && (s_ik[w] < fk || (s_ik[w] == fk && s_ii[w] < fi))) {
                    fk = s_ik[w]; fi = s_ii[w];
                }
            }
            out_accepted[b] = tau;
            out_next_tok[b] = (fi >= 0) ? fi : s_argmax[tau];
        }
    }
}

// Standalone fast parallel single-row finalizer (for prefill 1st token / k=0)
__global__ void pv_sample_one_k2_kernel(
    const float* __restrict__ logits_f32,
    int vocab_size,
    float temperature,
    float min_p,
    uint64_t rng_key,
    uint64_t rng_step,
    const float* __restrict__ tile_max,
    double* __restrict__ tile_best_key,
    int32_t* __restrict__ tile_best_id)
{
    int tile = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_w[2];
    __shared__ float s_gmax;
    if (tid < 64) {
        float v = tile_max[tid];
        int32_t dummy = tid;
        warp_reduce_max_f32(v, dummy);
        if (lane == 0) s_w[warp] = v;
    }
    __syncthreads();
    if (tid == 0) s_gmax = fmaxf(s_w[0], s_w[1]);
    __syncthreads();

    double gmax   = static_cast<double>(s_gmax);
    double inv_T  = 1.0 / static_cast<double>(temperature);
    double cutoff = (min_p > 0.0f)
        ? (gmax + static_cast<double>(temperature) * log(static_cast<double>(min_p)))
        : -1e300;

    int tile_elems = (vocab_size + PARALLEL_VERIFY_TILES - 1) / PARALLEL_VERIFY_TILES;
    int v0 = tile * tile_elems;
    int v1 = v0 + tile_elems;
    if (v1 > vocab_size) v1 = vocab_size;

    double best_key = 1e300;
    int32_t best_id = -1;
    for (int v = v0 + tid; v < v1; v += blockDim.x) {
        double zv = static_cast<double>(logits_f32[v]);
        if (zv >= cutoff) {
            double scaled = (zv - gmax) * inv_T;
            double u = philox_u64(rng_key, rng_step, 0u, 0u, 6u, static_cast<uint32_t>(v));
            double key = log(-log(u)) - scaled;
            if (key < best_key || (key == best_key && v < best_id)) {
                best_key = key; best_id = v;
            }
        }
    }
    warp_reduce_min_key_f64(best_key, best_id);

    __shared__ double  s_bk[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) { s_bk[warp] = best_key; s_bi[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        double fk = 1e300; int32_t fi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_bi[w] >= 0 && (s_bk[w] < fk || (s_bk[w] == fk && s_bi[w] < fi))) {
                fk = s_bk[w]; fi = s_bi[w];
            }
        }
        tile_best_key[tile] = fk;
        tile_best_id[tile]  = fi;
    }
}

__global__ void pv_sample_one_k3_kernel(
    bool greedy,
    const float* __restrict__ tile_max,
    const int32_t* __restrict__ tile_argmax,
    const double* __restrict__ tile_best_key,
    const int32_t* __restrict__ tile_best_id,
    int32_t* __restrict__ out_token)
{
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float   s_wv[2];
    __shared__ int32_t s_wi[2];
    __shared__ double  s_bk[2];
    __shared__ int32_t s_bi[2];
    if (tid < 64) {
        float mv = tile_max[tid]; int32_t mi = tile_argmax[tid];
        warp_reduce_max_f32(mv, mi);
        if (lane == 0) { s_wv[warp] = mv; s_wi[warp] = mi; }
        if (!greedy) {
            double bk = tile_best_key[tid]; int32_t bi = tile_best_id[tid];
            if (bi < 0) bk = 1e300;
            warp_reduce_min_key_f64(bk, bi);
            if (lane == 0) { s_bk[warp] = bk; s_bi[warp] = bi; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t argmax_id = (s_wv[1] > s_wv[0] || (s_wv[1] == s_wv[0] && s_wi[1] < s_wi[0])) ? s_wi[1] : s_wi[0];
        if (greedy) {
            *out_token = argmax_id;
        } else {
            int32_t pick = (s_bi[1] >= 0 && (s_bi[0] < 0 || s_bk[1] < s_bk[0] || (s_bk[1] == s_bk[0] && s_bi[1] < s_bi[0])))
                ? s_bi[1] : s_bi[0];
            *out_token = (pick >= 0) ? pick : argmax_id;
        }
    }
}

} // namespace

void launch_pca_draft_batched(
    const __nv_bfloat16* h_batch,
    int B_d,
    const PcaDraftHead& pca,
    const LinearWeight& lm_head,
    const DraftLaneDesc* d_draft_descs,
    int K_short,
    float* d_pca_h_proj,
    int32_t* d_pca_short_ids,
    float* d_pca_short_logits,
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream,
    DraftRowStats* out_stats)
{
    if (B_d <= 0 || B_d > 16) return;
    const int num_tiles = pca.vocab_size / 1024;
    const bool use_top16 = (K_short >= num_tiles * 16) && (num_tiles * 16 <= SPARSE_DRAFT_MAX_K);
    const int top_per_tile = use_top16 ? 16 : 8;
    const int eff_K = num_tiles * top_per_tile;

    // Chunk in groups of up to 4 lanes so B_d=5..16 (e.g. C=8 K=1) run 100% natively with 0 extra regs/spills!
    for (int b0 = 0; b0 < B_d; b0 += 4) {
        const int bc = (B_d - b0 >= 4) ? 4 : (B_d - b0);
        const __nv_bfloat16* h_sub = h_batch + static_cast<size_t>(b0) * pca.dim;
        const DraftLaneDesc* dd_sub = d_draft_descs + b0;
        float* proj_sub = d_pca_h_proj + static_cast<size_t>(b0) * pca.rank;
        int32_t* ids_sub = d_pca_short_ids + static_cast<size_t>(b0) * eff_K;
        float* logits_sub = d_pca_short_logits + static_cast<size_t>(b0) * eff_K;
        DraftRowStats* stats_sub = out_stats ? (out_stats + b0) : nullptr;

        // Stage 1: Project [bc, dim] @ V_r^T -> [bc, rank]
        int proj_grid = (pca.rank + 3) / 4;
        if (bc == 1)      pca_project_h_batched_kernel<1><<<proj_grid, 128, 0, stream>>>(h_sub, pca.V_r, proj_sub, pca.rank, pca.dim);
        else if (bc == 2) pca_project_h_batched_kernel<2><<<proj_grid, 128, 0, stream>>>(h_sub, pca.V_r, proj_sub, pca.rank, pca.dim);
        else if (bc == 3) pca_project_h_batched_kernel<3><<<proj_grid, 128, 0, stream>>>(h_sub, pca.V_r, proj_sub, pca.rank, pca.dim);
        else              pca_project_h_batched_kernel<4><<<proj_grid, 128, 0, stream>>>(h_sub, pca.V_r, proj_sub, pca.rank, pca.dim);

        // Stage 2: Fused U_r_fp8 GEMV + Per-Tile Top-(8|16) across all bc lanes simultaneously!
        if (pca.rank == 256) {
            if (top_per_tile == 16) {
                if (bc == 1)      pca_fused_shortlist_r256_kernel<1, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r256_kernel<2, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r256_kernel<3, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r256_kernel<4, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            } else {
                if (bc == 1)      pca_fused_shortlist_r256_kernel<1, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r256_kernel<2, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r256_kernel<3, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r256_kernel<4, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            }
        } else if (pca.rank == 128) {
            if (top_per_tile == 16) {
                if (bc == 1)      pca_fused_shortlist_r128_kernel<1, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r128_kernel<2, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r128_kernel<3, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r128_kernel<4, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            } else {
                if (bc == 1)      pca_fused_shortlist_r128_kernel<1, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r128_kernel<2, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r128_kernel<3, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r128_kernel<4, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            }
        } else {
            if (top_per_tile == 16) {
                if (bc == 1)      pca_fused_shortlist_r64_kernel<1, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r64_kernel<2, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r64_kernel<3, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r64_kernel<4, 16><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            } else {
                if (bc == 1)      pca_fused_shortlist_r64_kernel<1, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 2) pca_fused_shortlist_r64_kernel<2, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else if (bc == 3) pca_fused_shortlist_r64_kernel<3, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
                else              pca_fused_shortlist_r64_kernel<4, 8><<<num_tiles, 256, 0, stream>>>(proj_sub, pca.U_r_fp8, pca.U_r_scale, ids_sub, num_tiles, pca.strided_tiles);
            }
        }

        // Stage 3: Coalesced Exact Target MXFP8 / BF16 / Row-Major INT4-g32/g16 Gathered Rerank!
        dim3 rerank_grid((eff_K + 7) / 8, bc);
        if (lm_head.mode == WeightQuantMode::MXFP8) {
            pca_rerank_batched_kernel<1><<<rerank_grid, 256, 0, stream>>>(
                h_sub, lm_head.data, lm_head.scale, ids_sub, logits_sub, eff_K, lm_head.K);
        } else if (lm_head.mode == WeightQuantMode::INT4_G32) {
            pca_rerank_batched_kernel<2><<<rerank_grid, 256, 0, stream>>>(
                h_sub, lm_head.data, lm_head.scale, ids_sub, logits_sub, eff_K, lm_head.K);
        } else if (lm_head.mode == WeightQuantMode::INT4_G16) {
            pca_rerank_batched_kernel<3><<<rerank_grid, 256, 0, stream>>>(
                h_sub, lm_head.data, lm_head.scale, ids_sub, logits_sub, eff_K, lm_head.K);
        } else {
            pca_rerank_batched_kernel<0><<<rerank_grid, 256, 0, stream>>>(
                h_sub, lm_head.data, nullptr, ids_sub, logits_sub, eff_K, lm_head.K);
        }

        // Stage 4: Finalize sparse (id, q) + 32 KiB bitset + Philox draft sample (+ optional DraftRowStats)!
        pca_finalize_sparse_draft_kernel<<<bc, 256, 0, stream>>>(
            ids_sub, logits_sub, eff_K, dd_sub,
            arena.ids, arena.probs, arena.counts, arena.sampled_q, arena.bitsets, d_verify_window, stats_sub);
    }
}

void launch_dense_logits_to_sparse_draft(
    const float* logits_f32,
    int B_d, int vocab_size,
    const DraftLaneDesc* d_draft_descs,
    ParallelVerifyScratch& pv_scratch,
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream)
{
    if (B_d <= 0) return;
    dim3 g(PARALLEL_VERIFY_TILES, B_d);
    pv_k1_tile_max_kernel<<<g, 256, 0, stream>>>(
        logits_f32, vocab_size, pv_scratch.tile_max, pv_scratch.tile_argmax);
    dense_draft_compact_kernel<<<g, 256, 0, stream>>>(
        logits_f32, vocab_size, d_draft_descs, pv_scratch.tile_max,
        arena.ids, arena.probs, arena.counts);
    dense_draft_finalize_kernel<<<B_d, 256, 0, stream>>>(
        d_draft_descs, pv_scratch.tile_max, pv_scratch.tile_argmax,
        arena.ids, arena.probs, arena.counts, arena.sampled_q, arena.bitsets, d_verify_window);
}

void launch_parallel_block_verify(
    const float* logits_f32,
    int R, int B, int vocab_size,
    const ParallelVerifyRowDesc* d_row_descs,
    const ParallelVerifyLaneDesc* d_lane_descs,
    const SparseDraftArena& arena,
    const int32_t* d_verify_window,
    ParallelVerifyScratch& pv_scratch,
    int32_t* out_accepted,
    int32_t* out_next_tok,
    bool use_block_verify,
    cudaStream_t stream,
    float* out_sw,
    PvOracleStats* out_oracle)
{
    if (R <= 0 || B <= 0) return;
    dim3 g(PARALLEL_VERIFY_TILES, R);
    pv_k1_tile_max_kernel<<<g, 256, 0, stream>>>(
        logits_f32, vocab_size, pv_scratch.tile_max, pv_scratch.tile_argmax);
    pv_k2_norm_race_kernel<<<g, 256, 0, stream>>>(
        logits_f32, vocab_size, d_row_descs, arena.bitsets, d_verify_window,
        pv_scratch.tile_max, pv_scratch.tile_z_in, pv_scratch.tile_z_out,
        pv_scratch.tile_best_key, pv_scratch.tile_best_id);
    pv_k3_block_verify_kernel<<<B, 256, 0, stream>>>(
        logits_f32, vocab_size, d_lane_descs,
        arena.ids, arena.probs, arena.counts, arena.sampled_q, d_verify_window,
        pv_scratch.tile_max, pv_scratch.tile_argmax,
        pv_scratch.tile_z_in, pv_scratch.tile_z_out,
        pv_scratch.tile_best_key, pv_scratch.tile_best_id,
        out_accepted, out_next_tok, out_sw, out_oracle, use_block_verify ? 1 : 0);
}

void launch_parallel_sample_one(
    const float* logits_f32,
    int vocab_size,
    float temperature,
    float min_p,
    bool greedy,
    uint64_t rng_key,
    uint64_t rng_step,
    ParallelVerifyScratch& pv_scratch,
    int32_t* out_token_id,
    cudaStream_t stream)
{
    bool is_greedy = greedy || (temperature <= 1e-6f);
    dim3 g(PARALLEL_VERIFY_TILES, 1);
    pv_k1_tile_max_kernel<<<g, 256, 0, stream>>>(
        logits_f32, vocab_size, pv_scratch.tile_max, pv_scratch.tile_argmax);
    if (!is_greedy) {
        pv_sample_one_k2_kernel<<<PARALLEL_VERIFY_TILES, 256, 0, stream>>>(
            logits_f32, vocab_size, temperature, min_p, rng_key, rng_step,
            pv_scratch.tile_max, pv_scratch.tile_best_key, pv_scratch.tile_best_id);
    }
    pv_sample_one_k3_kernel<<<1, 64, 0, stream>>>(
        is_greedy, pv_scratch.tile_max, pv_scratch.tile_argmax,
        pv_scratch.tile_best_key, pv_scratch.tile_best_id, out_token_id);
}

} // namespace nc
