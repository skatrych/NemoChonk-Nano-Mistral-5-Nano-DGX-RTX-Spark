#include "nc_kernels.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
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

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t out;
    asm volatile("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Causal depthwise Conv1d (kernel_size = 4, no bias) + SiLU
// conv_w     : [conv_dim, 4] (w[0] oldest .. w[3] current)
// conv_state : [conv_dim, 3] (history of last 3 inputs: [t-3, t-2, t-1])
// Updates conv_state in-place and optionally writes snapshots[t, conv_dim, 3] after each token t.
__global__ void gdp_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ qkv_out,
    int T, int conv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(qkv_in[static_cast<int64_t>(t) * in_row_stride + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[static_cast<int64_t>(t) * conv_dim + c] = __float2bfloat16(siluf_fast(y));

        // Shift window: [s1, s2, x]
        s0 = s1;
        s1 = s2;
        s2 = x;

        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<int64_t>(t) * conv_dim + c) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }

    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// ============================================================================
// Fused Single-Pass Register-Resident Rank-3 Householder GDP Kernel!
//
// Exact NemoChonk-Nano geometry:
//   n_qk_heads = n_v_heads = 24, K = 128, V = 64, num_householder = 3
//
// Launch geometry:
//   Grid  : (24 heads, 4 v-tiles) = 96 blocks -> saturates BOTH GB10 (SM121) & RTX PRO 6000 (SM120)
//   Block : 8 warps = 256 threads
//   Each warp owns 2 V-rows (16 V-rows per block), each thread owns 4 K-cols (32 * 4 = 128 = K).
//   State per thread: ONLY 8 FP32 registers (S0[0..3], S1[0..3])!
//
// Zero global state reloads across all 3 Householder updates AND across all T tokens!
// ============================================================================
__global__ void gdp_householder3_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,   // [T, 16896] = [q(3072) | k(9216) | v(4608)]
    const __nv_bfloat16* __restrict__ decay_beta, // [T, 96]    = [decay(24) | beta(72)]
    const __nv_bfloat16* __restrict__ A_log,      // [24]
    const __nv_bfloat16* __restrict__ dt_bias,    // [24]
    float* __restrict__ ssm_state,                // [24, 64, 128] FP32
    float* __restrict__ ssm_snapshots,            // nullable: [T, 24, 64, 128] FP32
    __nv_bfloat16* __restrict__ out,              // [T, 24, 64]
    int T)
{
    constexpr int N_HEADS   = 24;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int CONV_DIM  = 3072 + 9216 + 4608; // 16896
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = 3072;
    constexpr int V_OFF     = 3072 + 9216;
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float L2_EPS  = 1e-6f;

    int head   = blockIdx.x;  // 0..23
    int v_tile = blockIdx.y;  // 0..3 (16 V-rows per tile)
    int warp   = threadIdx.x >> 5; // 0..7
    int lane   = threadIdx.x & 31; // 0..31

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    float a_neg_exp = -expf(__bfloat162float(A_log[head]));
    float dt_b      = __bfloat162float(dt_bias[head]);

    // Load 2 V-rows of state [V=64, K=128] into 8 registers via float4!
    float4* s_ptr0 = reinterpret_cast<float4*>(ssm_state + ((head * V_DIM + v0) * K_DIM + k_base));
    float4* s_ptr1 = reinterpret_cast<float4*>(ssm_state + ((head * V_DIM + v1) * K_DIM + k_base));
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* tok_qkv = qkv_conv + static_cast<int64_t>(t) * CONV_DIM;
        const __nv_bfloat16* tok_db  = decay_beta + static_cast<int64_t>(t) * 96;

        // 1. Decay applied ONCE at the beginning of each token (step 0 of Householder)
        float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_exp = expf(a_neg_exp * sp);

        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

        // 2. Rank-3 Householder delta-rule updates (r = 0, 1, 2)
        // Layout in checkpoint/vLLM:
        //   k: [T, 24, 3, 128]
        //   v: [T, 24, 3, 64]
        //   beta: [T, 24, 3] at tok_db + 24
        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            const __nv_bfloat16* k_ptr = tok_qkv + K_OFF + ((head * H_STEPS + r) * K_DIM + k_base);
            float k0 = __bfloat162float(k_ptr[0]);
            float k1 = __bfloat162float(k_ptr[1]);
            float k2 = __bfloat162float(k_ptr[2]);
            float k3 = __bfloat162float(k_ptr[3]);

            // L2-normalize k across K=128
            float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float k_inv = rsqrtf(k_ss + L2_EPS);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float beta_r = sigmoidf_fast(__bfloat162float(tok_db[N_HEADS + head * H_STEPS + r]));
            const __nv_bfloat16* v_ptr = tok_qkv + V_OFF + (head * H_STEPS + r) * V_DIM;
            float target_v0 = __bfloat162float(v_ptr[v0]);
            float target_v1 = __bfloat162float(v_ptr[v1]);

            float pred0 = warp_reduce_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float pred1 = warp_reduce_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));

            float d0 = beta_r * (target_v0 - pred0);
            float d1 = beta_r * (target_v1 - pred1);

            st0.x = fmaf(d0, k0, st0.x);
            st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z);
            st0.w = fmaf(d0, k3, st0.w);

            st1.x = fmaf(d1, k0, st1.x);
            st1.y = fmaf(d1, k1, st1.y);
            st1.z = fmaf(d1, k2, st1.z);
            st1.w = fmaf(d1, k3, st1.w);
        }

        // 3. Read output with L2-normalized & scaled q AFTER the final Householder step
        const __nv_bfloat16* q_ptr = tok_qkv + Q_OFF + head * K_DIM + k_base;
        float q0 = __bfloat162float(q_ptr[0]);
        float q1 = __bfloat162float(q_ptr[1]);
        float q2 = __bfloat162float(q_ptr[2]);
        float q3 = __bfloat162float(q_ptr[3]);

        float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

        float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

        if (lane == 0) {
            __nv_bfloat16* o_row = out + static_cast<int64_t>(t) * (N_HEADS * V_DIM) + head * V_DIM;
            o_row[v0] = __float2bfloat16(o0);
            o_row[v1] = __float2bfloat16(o1);
        }

        // Optional MTP verify snapshot
        if (ssm_snapshots != nullptr) {
            int64_t snap_base = static_cast<int64_t>(t) * (N_HEADS * V_DIM * K_DIM);
            *reinterpret_cast<float4*>(ssm_snapshots + snap_base + (head * V_DIM + v0) * K_DIM + k_base) = st0;
            *reinterpret_cast<float4*>(ssm_snapshots + snap_base + (head * V_DIM + v1) * K_DIM + k_base) = st1;
        }
    }

    // Store final state back to global memory ONCE
    *s_ptr0 = st0;
    *s_ptr1 = st1;
}

// ============================================================================
// P1.3 / P2: Exact Chunkwise Rank-3 Householder WY TF32 Tensor Core GDP Prefill!
//   Chunk size B = 16 tokens -> M = 48 elementary rank-1 Householder updates.
//   Stage 1 (gdp_wy_prep_chunk16_kernel): 100% parallel across (num_chunks x 24 heads)!
//     Computes exact L2-normalized Q/K, decay prefix Gamma, strictly-lower L[48,48],
//     exact T = (I + L)^-1, W = T * K_tilde, U_bar^T = (T * V_tilde)^T, K_end^T, Q_dec, M_attn.
//   Stage 2 (gdp_wy_scan_chunk16_kernel): 96 CTAs (24 heads x 4 v-tiles), S[16,128] on-chip!
//     16x fewer sequential steps + TF32 Tensor Core GEMMs for U, O, and S_next!
// ============================================================================
template <int INV_MODE, bool VEC_IO, bool UBAR_BLK>
__launch_bounds__(128, 2)
__global__ void gdp_wy_prep_chunk16_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,   // [T_macro, 16896]
    const __nv_bfloat16* __restrict__ decay_beta, // [T_macro, 96]
    const __nv_bfloat16* __restrict__ A_log,      // [24]
    const __nv_bfloat16* __restrict__ dt_bias,    // [24]
    float* __restrict__ d_W,                      // [24 * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,                // [24 * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,                // !UBAR_BLK: [24*nc, 64, 48] | UBAR_BLK: [24*nc, 4, 48, 16]
    float* __restrict__ d_Q_dec,                  // [24 * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,                 // [24 * num_chunks, 16, 48]
    float* __restrict__ d_g_end,                  // [24 * num_chunks]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS   = 24;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int CONV_DIM  = 16896;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = 3072;
    constexpr int V_OFF     = 12288;
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    int t0    = c * B;
    int b_act = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ float s_K[M][132];   // 25,344 B (reused for V_tilde[48][68] at end!)
    __shared__ float s_T[M][52];    //  9,984 B (L -> in-place T = (I+L)^-1)
    __shared__ union {
        float Q[B][132];            //  8,448 B (dead after Step 4!)
        float L_pack[M * (M - 1) / 2]; // 4,512 B (1,128 floats: packed strict lower L for barrier-free col solve!)
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        float acc = 0.0f;
        for (int tau = 0; tau < B; ++tau) {
            if (tau < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                acc += a_neg_exp * sp;
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        int tau = tid / 3;
        int hr  = tid - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + N_HEADS + head * H_STEPS + hr]);
            s_beta[tid] = sigmoidf_fast(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Load & L2-normalize K[48, 128] -> s_K[48][132]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i   = warp * 12 + ri;
        int tau = i / 3;
        int hr  = i - tau * 3;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (tau < b_act) {
            const __nv_bfloat16* kp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                      K_OFF + (head * H_STEPS + hr) * K_DIM + lane * 4;
            if constexpr (VEC_IO) {
                uint2 kv = *reinterpret_cast<const uint2*>(kp);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                k0 = f01.x; k1 = f01.y; k2 = f23.x; k3 = f23.y;
            } else {
                k0 = __bfloat162float(kp[0]);
                k1 = __bfloat162float(kp[1]);
                k2 = __bfloat162float(kp[2]);
                k3 = __bfloat162float(kp[3]);
            }
            float ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float inv = rsqrtf(ss + L2_EPS);
            k0 *= inv; k1 *= inv; k2 *= inv; k3 *= inv;
        }
        s_K[i][lane * 4 + 0] = k0;
        s_K[i][lane * 4 + 1] = k1;
        s_K[i][lane * 4 + 2] = k2;
        s_K[i][lane * 4 + 3] = k3;
    }

    // 3. Load & L2-normalize Q[16, 128] -> s_Q[16][132], and write out_Q_dec[16, 128]
    float* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int tau = warp * 4 + ri;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float dec = 0.0f;
        if (tau < b_act) {
            const __nv_bfloat16* qp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                      Q_OFF + head * K_DIM + lane * 4;
            if constexpr (VEC_IO) {
                uint2 qv = *reinterpret_cast<const uint2*>(qp);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
                q0 = f01.x; q1 = f01.y; q2 = f23.x; q3 = f23.y;
            } else {
                q0 = __bfloat162float(qp[0]);
                q1 = __bfloat162float(qp[1]);
                q2 = __bfloat162float(qp[2]);
                q3 = __bfloat162float(qp[3]);
            }
            float ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float inv = rsqrtf(ss + L2_EPS) * Q_SCALE;
            q0 *= inv; q1 *= inv; q2 *= inv; q3 *= inv;
            dec = expf(s_gamma[tau]);
        }
        s_QL.Q[tau][lane * 4 + 0] = q0;
        s_QL.Q[tau][lane * 4 + 1] = q1;
        s_QL.Q[tau][lane * 4 + 2] = q2;
        s_QL.Q[tau][lane * 4 + 3] = q3;
        float4 qd4 = make_float4(q0 * dec, q1 * dec, q2 * dec, q3 * dec);
        *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) = qd4;
    }
    __syncthreads();

    // 4. Compute M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T))
    float* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
    for (int nt = warp; nt < 6; nt += 4) {
        int n0 = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_QL.Q[g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_QL.Q[g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_QL.Q[g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_QL.Q[g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int col0 = n0 + 2 * r;
        int col1 = col0 + 1;
        int row0 = g;
        int row1 = g + 8;
        float g_c0 = s_gamma[col0 / 3];
        float g_c1 = s_gamma[col1 / 3];
        float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        if constexpr (VEC_IO) {
            *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
            *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
        } else {
            m_attn_out[row0 * M + col0] = m00;
            m_attn_out[row0 * M + col1] = m01;
            m_attn_out[row1 * M + col0] = m10;
            m_attn_out[row1 * M + col1] = m11;
        }
    }

    // 5. Compute strictly lower L[48, 48] + identity diagonal in s_T[48][52]
    //    12 lower-triangular 16x8 tiles -> 3 tiles per warp!
    //    Zero upper-right tiles first
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        int t_idx = warp * 3 + ti;
        int m0 = LT_MT[t_idx] * 16;
        int n0 = LT_NT[t_idx] * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_K[m0 + g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_K[m0 + g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_K[m0 + g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_K[m0 + g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g    ][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g    ][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int row0 = m0 + g, row1 = m0 + g + 8;
        int col0 = n0 + 2 * r, col1 = col0 + 1;
        float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact in-place unit-lower-triangular inversion: s_T <- (I + L)^-1
    if constexpr (INV_MODE == 2) {
        // Round 4 Bet 1A: Column-packed L_pack (0 extra SMEM, 0 bank conflicts) + 1-warp-per-column
        // right-looking solve with exact 282/282/282/282 snake load balance! Bitwise IEEE-754 exact (incl. -0.0f).
        for (int idx = tid; idx < M * M; idx += 128) {
            int i = idx / M;
            int p = idx - i * M;
            if (p < i) {
                int col_base = (p * (95 - p)) >> 1;
                s_QL.L_pack[col_base + (i - p - 1)] = s_T[i][p];
            }
        }
        __syncthreads();
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 12; ++ci) {
            int j = (ci & 1) ? (ci * 4 + (3 - warp)) : (ci * 4 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
        __syncthreads();
    } else if constexpr (INV_MODE == 1) {
        // Round 3 Bet 2B: Reuse dead s_Q slab (1,128 floats) for read-only strict lower L,
        // then let each thread j=tid compute its entire inverse column independently in exact
        // original FMA order (eliminates 94 block barriers/chunk -> 2 barriers/chunk, 0 extra SMEM!).
        for (int idx = tid; idx < M * M; idx += 128) {
            int i = idx / M;
            int p = idx - i * M;
            if (p < i) {
                s_QL.L_pack[((i * (i - 1)) >> 1) + p] = s_T[i][p];
            }
        }
        __syncthreads();
        if (tid < M - 1) {
            int j = tid;
            for (int i = j + 1; i < M; ++i) {
                int row_base = (i * (i - 1)) >> 1;
                float acc = 0.0f;
                for (int p = j; p < i; ++p) {
                    acc = fmaf(s_QL.L_pack[row_base + p], s_T[p][j], acc);
                }
                s_T[i][j] = -acc;
            }
        }
        __syncthreads();
    } else {
        for (int i = 1; i < M; ++i) {
            float val = 0.0f;
            if (tid < i) {
                float acc = 0.0f;
                for (int p = tid; p < i; ++p) {
                    acc = fmaf(s_T[i][p], s_T[p][tid], acc);
                }
                val = -acc;
            }
            __syncthreads();
            if (tid < i) {
                s_T[i][tid] = val;
            }
            __syncthreads();
        }
    }

    // 7. Write out_K_end_T[128, 48] = exp(Gamma[15] - Gamma[i/3]) * s_K[i, k] (coalesced!)
    float* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
    float gamma_end = s_gamma[B - 1];
    float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
    float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
        int k = warp * 32 + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16) {
            dst[lane + 32] = s_K[lane + 32][k] * k_end_sc1;
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128] = (beta[i] * exp(Gamma[i/3])) * s_K[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i = warp * 12 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        s_K[i][lane * 4 + 0] *= sc;
        s_K[i][lane * 4 + 1] *= sc;
        s_K[i][lane * 4 + 2] *= sc;
        s_K[i][lane * 4 + 3] *= sc;
    }
    __syncthreads();

    // 9. Compute out_W[48, 128] = s_T[48, 48] x K_tilde[48, 128] (48 tiles -> 12/warp!)
    float* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            if constexpr (VEC_IO) {
                *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
                *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
            } else {
                w_out[(m0 + g    ) * K_DIM + col0    ] = c0;
                w_out[(m0 + g    ) * K_DIM + col0 + 1] = c1;
                w_out[(m0 + g + 8) * K_DIM + col0    ] = c2;
                w_out[(m0 + g + 8) * K_DIM + col0 + 1] = c3;
            }
        }
    }
    __syncthreads();

    // 10. Reuse s_K to load V_tilde[48, 64] = beta[i] * V[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i   = warp * 12 + ri;
        int tau = i / 3;
        int hr  = i - tau * 3;
        float sc = s_beta[i];
        float v0 = 0.0f, v1 = 0.0f;
        if constexpr (VEC_IO) {
            if (tau < b_act) {
                const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(
                    qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                    V_OFF + (head * H_STEPS + hr) * V_DIM);
                float2 vf = __bfloat1622float2(vp2[lane]);
                v0 = vf.x * sc;
                v1 = vf.y * sc;
            }
            *reinterpret_cast<float2*>(&s_K[i][lane * 2]) = make_float2(v0, v1);
        } else {
            if (tau < b_act) {
                const __nv_bfloat16* vp = qkv_conv + static_cast<int64_t>(t0 + tau) * CONV_DIM +
                                          V_OFF + (head * H_STEPS + hr) * V_DIM;
                v0 = __bfloat162float(vp[lane]) * sc;
                v1 = __bfloat162float(vp[lane + 32]) * sc;
            }
            s_K[i][lane]      = v0;
            s_K[i][lane + 32] = v1;
        }
    }
    __syncthreads();

    // 11. Compute out_U_bar_T[64, 48] = (s_T[48, 48] x V_tilde[48, 64])^T (24 tiles -> 6/warp!)
    float* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (UBAR_BLK) {
                // U2: Blocked [chunk_id, v_tile(4), m(48), vl(16)] -> aligned coalesced float2 stores!
                int vl0 = ni * 8 + 2 * r;
                float* tile_dst = u_bar_t_out + warp * (M * 16);
                *reinterpret_cast<float2*>(tile_dst + (m0 + g    ) * 16 + vl0) = make_float2(c0, c1);
                *reinterpret_cast<float2*>(tile_dst + (m0 + g + 8) * 16 + vl0) = make_float2(c2, c3);
            } else {
                int v0 = n0 + 2 * r;
                int v1 = v0 + 1;
                u_bar_t_out[v0 * M + (m0 + g    )] = c0;
                u_bar_t_out[v1 * M + (m0 + g    )] = c1;
                u_bar_t_out[v0 * M + (m0 + g + 8)] = c2;
                u_bar_t_out[v1 * M + (m0 + g + 8)] = c3;
            }
        }
    }
}

// ============================================================================
// Round 5 Bet 1: Fused Causal Conv1d (k=4) + SiLU -> WY Chunk-16 Prep Kernel!
//   - Eliminates 8.474 GB/4K DRAM round-trip of gdp_qkv_conv + 66-CTA serial conv1d!
//   - Same 45,056 B SMEM (0 extra SMEM -> 2 CTAs/SM), exact FMA + BF16 rounding (0 bit diffs!)
//   - Phase Q/K: Warp 0 = Q (128 ch), Warps 1..3 = K ranks 0..2 (128 ch each, uint2 loads)
//   - Phase V:   Warps 0..2 = V ranks 0..2 (64 ch each, uint32_t loads) into reused s_K
// ============================================================================
__launch_bounds__(128, 2)
__global__ void gdp_wy_prep_chunk16_fused_conv_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,     // [T_total, in_row_stride]
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,     // [16896, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [16896, 3] (read-only!)
    int t_off,                                    // macro-chunk global token offset
    const __nv_bfloat16* __restrict__ decay_beta, // [T_macro, 96]
    const __nv_bfloat16* __restrict__ A_log,      // [24]
    const __nv_bfloat16* __restrict__ dt_bias,    // [24]
    float* __restrict__ d_W,                      // [24 * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,                // [24 * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,                // [24 * num_chunks, 64, 48]
    float* __restrict__ d_Q_dec,                  // [24 * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,                 // [24 * num_chunks, 16, 48]
    float* __restrict__ d_g_end,                  // [24 * num_chunks]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS   = 24;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int B         = 16;
    constexpr int M         = 48;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = 3072;
    constexpr int V_OFF     = 12288;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;

    int c    = blockIdx.x;
    int head = blockIdx.y;
    if (c >= num_chunks || head >= N_HEADS) return;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    int t0      = c * B;
    int t_start = t_off + t0;
    int b_act   = T_macro - t0;
    if (b_act > B) b_act = B;
    const int chunk_id = head * num_chunks + c;

    __shared__ float s_K[M][132];   // 25,344 B (reused for V_tilde[48][68] in Phase V!)
    __shared__ float s_T[M][52];    //  9,984 B
    __shared__ union {
        float Q[B][132];            //  8,448 B
        float L_pack[M * (M - 1) / 2]; // 4,512 B
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0) {
        float a_neg_exp = -expf(__bfloat162float(A_log[head]));
        float dt_b      = __bfloat162float(dt_bias[head]);
        float acc = 0.0f;
        for (int tau = 0; tau < B; ++tau) {
            if (tau < b_act) {
                float d_raw = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + head]) + dt_b;
                float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                acc += a_neg_exp * sp;
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        int tau = tid / 3;
        int hr  = tid - tau * 3;
        if (tau < b_act) {
            float br = __bfloat162float(decay_beta[static_cast<int64_t>(t0 + tau) * 96 + N_HEADS + head * H_STEPS + hr]);
            s_beta[tid] = sigmoidf_fast(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2+3 Fused: Causal Conv1d (k=4) + SiLU + BF16 round + L2-Norm for Q (warp 0) & K[0..2] (warps 1..3)!
    {
        const int ch_base = (warp == 0)
            ? (Q_OFF + head * K_DIM)
            : (K_OFF + (head * H_STEPS + (warp - 1)) * K_DIM);
        const int ch4 = ch_base + lane * 4;

        // Load 4-tap conv weights for 4 contiguous channels (packed BF16 uint2 per channel)
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch4) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];
        uint2 cw2 = cw_ptr[2];
        uint2 cw3 = cw_ptr[3];

        auto load_qkv4 = [&](int t_abs) -> uint2 {
            if (t_abs < 0) {
                int hi = t_abs + 3; // 0, 1, or 2
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 1) * 3 + hi]);
                __nv_bfloat162 p23 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch4 + 2) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch4 + 3) * 3 + hi]);
                uint2 res;
                res.x = *reinterpret_cast<uint32_t*>(&p01);
                res.y = *reinterpret_cast<uint32_t*>(&p23);
                return res;
            }
            return *reinterpret_cast<const uint2*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch4);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint2 h0 = load_qkv4(t_start - 3);
        uint2 h1 = load_qkv4(t_start - 2);
        uint2 h2 = load_qkv4(t_start - 1);

        float* q_dec_out = d_Q_dec + static_cast<int64_t>(chunk_id) * (B * K_DIM);

        #pragma unroll 1
        for (int tau = 0; tau < B; ++tau) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                uint2 xr = *reinterpret_cast<const uint2*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch4);
                float2 s0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                float2 s0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                float2 s1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                float2 s1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                float2 s2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                float2 s2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                float2 x_01  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x_23  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));

                v0 = eval_conv_ch(s0_01.x, s1_01.x, s2_01.x, x_01.x, cw0);
                v1 = eval_conv_ch(s0_01.y, s1_01.y, s2_01.y, x_01.y, cw1);
                v2 = eval_conv_ch(s0_23.x, s1_23.x, s2_23.x, x_23.x, cw2);
                v3 = eval_conv_ch(s0_23.y, s1_23.y, s2_23.y, x_23.y, cw3);

                h0 = h1; h1 = h2; h2 = xr;

                float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + L2_EPS);
                if (warp == 0) {
                    inv *= Q_SCALE;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (warp == 0) {
                s_QL.Q[tau][lane * 4 + 0] = v0;
                s_QL.Q[tau][lane * 4 + 1] = v1;
                s_QL.Q[tau][lane * 4 + 2] = v2;
                s_QL.Q[tau][lane * 4 + 3] = v3;
                *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4) =
                    make_float4(v0 * dec, v1 * dec, v2 * dec, v3 * dec);
            } else {
                int i = tau * 3 + (warp - 1);
                s_K[i][lane * 4 + 0] = v0;
                s_K[i][lane * 4 + 1] = v1;
                s_K[i][lane * 4 + 2] = v2;
                s_K[i][lane * 4 + 3] = v3;
            }
        }
    }
    __syncthreads();

    // 4. Compute M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T))
    float* m_attn_out = d_M_attn + static_cast<int64_t>(chunk_id) * (B * M);
    for (int nt = warp; nt < 6; nt += 4) {
        int n0 = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_QL.Q[g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_QL.Q[g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_QL.Q[g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_QL.Q[g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int col0 = n0 + 2 * r;
        int col1 = col0 + 1;
        int row0 = g;
        int row1 = g + 8;
        float g_c0 = s_gamma[col0 / 3];
        float g_c1 = s_gamma[col1 / 3];
        float m00 = (col0 <= 3 * row0 + 2) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        float m01 = (col1 <= 3 * row0 + 2) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        float m10 = (col0 <= 3 * row1 + 2) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        float m11 = (col1 <= 3 * row1 + 2) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
        *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
    }

    // 5. Compute strictly lower L[48, 48] + identity diagonal in s_T[48][52]
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr int8_t LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int8_t LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
        int t_idx = warp * 3 + ti;
        int m0 = LT_MT[t_idx] * 16;
        int n0 = LT_NT[t_idx] * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int k0 = ks * 8;
            uint32_t a0 = f32_to_tf32(s_K[m0 + g    ][k0 + r    ]);
            uint32_t a1 = f32_to_tf32(s_K[m0 + g + 8][k0 + r    ]);
            uint32_t a2 = f32_to_tf32(s_K[m0 + g    ][k0 + r + 4]);
            uint32_t a3 = f32_to_tf32(s_K[m0 + g + 8][k0 + r + 4]);
            uint32_t b0 = f32_to_tf32(s_K[n0 + g    ][k0 + r    ]);
            uint32_t b1 = f32_to_tf32(s_K[n0 + g    ][k0 + r + 4]);
            mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        int row0 = m0 + g, row1 = m0 + g + 8;
        int col0 = n0 + 2 * r, col1 = col0 + 1;
        float gc0 = s_gamma[col0 / 3], gc1 = s_gamma[col1 / 3];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact column-packed 1-warp/column right-looking inverse: s_T <- (I + L)^-1
    for (int idx = tid; idx < M * M; idx += 128) {
        int i = idx / M;
        int p = idx - i * M;
        if (p < i) {
            int col_base = (p * (95 - p)) >> 1;
            s_QL.L_pack[col_base + (i - p - 1)] = s_T[i][p];
        }
    }
    __syncthreads();
    {
        const int i0 = lane;
        const int i1 = lane + 32;
        for (int ci = 0; ci < 12; ++ci) {
            int j = (ci & 1) ? (ci * 4 + (3 - warp)) : (ci * 4 + warp);
            if (j < M - 1) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int col_base = (j * (95 - j)) >> 1;
                for (int p = j; p < M - 1; ++p) {
                    float own = (p < 32) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xffffffffu, own, p & 31);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1 - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
    }
    __syncthreads();

    // 7. Write out_K_end_T[128, 48] = exp(Gamma[15] - Gamma[i/3]) * s_K[i, k]
    float* k_end_t_out = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
    float gamma_end = s_gamma[B - 1];
    float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3]);
    float k_end_sc1 = (lane < 16) ? expf(gamma_end - s_gamma[(lane + 32) / 3]) : 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
        int k = warp * 32 + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16) {
            dst[lane + 32] = s_K[lane + 32][k] * k_end_sc1;
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128] = (beta[i] * exp(Gamma[i/3])) * s_K[i, :]
    #pragma unroll
    for (int ri = 0; ri < 12; ++ri) {
        int i = warp * 12 + ri;
        float sc = s_beta[i] * expf(s_gamma[i / 3]);
        s_K[i][lane * 4 + 0] *= sc;
        s_K[i][lane * 4 + 1] *= sc;
        s_K[i][lane * 4 + 2] *= sc;
        s_K[i][lane * 4 + 3] *= sc;
    }
    __syncthreads();

    // 9. Compute out_W[48, 128] = s_T[48, 48] x K_tilde[48, 128]
    float* w_out = d_W + static_cast<int64_t>(chunk_id) * (M * K_DIM);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            *reinterpret_cast<float2*>(w_out + (m0 + g    ) * K_DIM + col0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(w_out + (m0 + g + 8) * K_DIM + col0) = make_float2(c2, c3);
        }
    }
    __syncthreads();

    // 10 Fused: Causal Conv1d + SiLU + BF16 round + beta scaling for V[0..2] (warps 0..2) -> reused s_K!
    if (warp < 3) {
        const int hr  = warp;
        const int ch2 = V_OFF + (head * H_STEPS + hr) * V_DIM + lane * 2;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch2) * 4);
        uint2 cw0 = cw_ptr[0];
        uint2 cw1 = cw_ptr[1];

        auto load_v2 = [&](int t_abs) -> uint32_t {
            if (t_abs < 0) {
                int hi = t_abs + 3;
                __nv_bfloat162 p01 = __halves2bfloat162(
                    conv_state[static_cast<int64_t>(ch2 + 0) * 3 + hi],
                    conv_state[static_cast<int64_t>(ch2 + 1) * 3 + hi]);
                return *reinterpret_cast<uint32_t*>(&p01);
            }
            return *reinterpret_cast<const uint32_t*>(qkv_in + static_cast<int64_t>(t_abs) * in_row_stride + ch2);
        };

        auto eval_conv_ch = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return __bfloat162float(__float2bfloat16(siluf_fast(y)));
        };

        uint32_t h0 = load_v2(t_start - 3);
        uint32_t h1 = load_v2(t_start - 2);
        uint32_t h2 = load_v2(t_start - 1);

        #pragma unroll 1
        for (int tau = 0; tau < B; ++tau) {
            int i = tau * 3 + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                uint32_t xr = *reinterpret_cast<const uint32_t*>(
                    qkv_in + static_cast<int64_t>(t_start + tau) * in_row_stride + ch2);
                float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
                float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1));
                float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2));
                float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                float sc = s_beta[i];
                v0 = eval_conv_ch(s0.x, s1.x, s2.x, xf.x, cw0) * sc;
                v1 = eval_conv_ch(s0.y, s1.y, s2.y, xf.y, cw1) * sc;
                h0 = h1; h1 = h2; h2 = xr;
            }
            *reinterpret_cast<float2*>(&s_K[i][lane * 2]) = make_float2(v0, v1);
        }
    }
    __syncthreads();

    // 11. Compute out_U_bar_T[64, 48] = (s_T[48, 48] x V_tilde[48, 64])^T
    float* u_bar_t_out = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M);
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        int m0 = mt * 16;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_T[m0 + g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_T[m0 + g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_T[m0 + g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_T[m0 + g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_K[k0 + r    ][n0 + g]);
                uint32_t b1 = f32_to_tf32(s_K[k0 + r + 4][n0 + g]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int v0 = n0 + 2 * r;
            int v1 = v0 + 1;
            u_bar_t_out[v0 * M + (m0 + g    )] = c0;
            u_bar_t_out[v1 * M + (m0 + g    )] = c1;
            u_bar_t_out[v0 * M + (m0 + g + 8)] = c2;
            u_bar_t_out[v1 * M + (m0 + g + 8)] = c3;
        }
    }
}

// 66-CTA epilogue writing final conv_state[:, 0..2] = qkv_in[T-3..T-1, :] after all WY macro-chunks finish!
__global__ void gdp_update_conv_state_epilogue_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    __nv_bfloat16* __restrict__ conv_state,
    int T, int conv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    st[0] = qkv_in[static_cast<int64_t>(T - 3) * in_row_stride + c];
    st[1] = qkv_in[static_cast<int64_t>(T - 2) * in_row_stride + c];
    st[2] = qkv_in[static_cast<int64_t>(T - 1) * in_row_stride + c];
}

__global__ void gdp_wy_scan_chunk16_kernel(
    const float* __restrict__ d_W,        // [24 * num_chunks, 48, 128]
    const float* __restrict__ d_K_end_T,  // [24 * num_chunks, 128, 48]
    const float* __restrict__ d_U_bar_T,  // [24 * num_chunks, 64, 48]
    const float* __restrict__ d_Q_dec,    // [24 * num_chunks, 16, 128]
    const float* __restrict__ d_M_attn,   // [24 * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,    // [24 * num_chunks]
    float* __restrict__ ssm_state,        // [24, 64, 128]
    __nv_bfloat16* __restrict__ out,      // [T_macro, 24, 64]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS = 24;
    constexpr int K_DIM   = 128;
    constexpr int V_DIM   = 64;
    constexpr int B       = 16;
    constexpr int M       = 48;

    int head   = blockIdx.x; // 0..23
    int v_tile = blockIdx.y; // 0..3
    if (head >= N_HEADS || v_tile >= 4) return;

    int tid  = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 16;

    __shared__ float s_S[16][132];        //  8,448 B (resident FP32 state S_tile[16, 128]!)
    __shared__ float s_U[16][52];         //  3,328 B (U_T[16, 48])
    __shared__ float s_M[16][52];         //  3,328 B (M_attn[16, 48])
    __shared__ float s_O[16][20];         //  1,280 B (O_T[16, 16] partial merge)
    __shared__ union {
        float W[M][132];                  // 25,344 B (also holds Q_dec[16][132])
        float K_end_T[K_DIM][52];         // 26,624 B
    } s_B;

    // Load initial S_tile[16, 128] into SMEM ONCE via coalesced float4!
    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
        s_S[vr][lane * 4 + 0] = sv.x;
        s_S[vr][lane * 4 + 1] = sv.y;
        s_S[vr][lane * 4 + 2] = sv.z;
        s_S[vr][lane * 4 + 3] = sv.w;
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const float* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const float* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const float* u_bar_ptr = d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M;
        const float* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const float* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float  g_end     = d_g_end[chunk_id];

        // ── Step A: U_T[16, 48] = U_bar_T[16, 48] - S_tile[16, 128] x W^T[128, 48] ──
        // Load W[48, 128] -> s_B.W[48][132] (100% coalesced float4!)
        #pragma unroll
        for (int ri = 0; ri < 12; ++ri) {
            int i = warp * 12 + ri;
            float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4);
            s_B.W[i][lane * 4 + 0] = wv.x;
            s_B.W[i][lane * 4 + 1] = wv.y;
            s_B.W[i][lane * 4 + 2] = wv.z;
            s_B.W[i][lane * 4 + 3] = wv.w;
        }
        // Load M_attn[16, 48] -> s_M[16][52] (16*48 = 768 floats = 6 floats/thread)
        for (int idx = tid; idx < B * M; idx += 128) {
            int mr = idx / M;
            int mc = idx - mr * M;
            s_M[mr][mc] = m_ptr[idx];
        }
        __syncthreads();

        for (int nt = warp; nt < 6; nt += 4) {
            int n0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            s_U[g    ][col0] = u_bar_ptr[(g    ) * M + col0] - c0;
            s_U[g    ][col1] = u_bar_ptr[(g    ) * M + col1] - c1;
            s_U[g + 8][col0] = u_bar_ptr[(g + 8) * M + col0] - c2;
            s_U[g + 8][col1] = u_bar_ptr[(g + 8) * M + col1] - c3;
        }
        __syncthreads();

        // ── Step B: O_T[16, 16] = S_tile[16, 128] x Q_dec^T + U_T[16, 48] x M_attn^T ──
        // Load Q_dec[16, 128] -> s_B.W[0..15][132]
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int tau = warp * 4 + ri;
            float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4);
            s_B.W[tau][lane * 4 + 0] = qv.x;
            s_B.W[tau][lane * 4 + 1] = qv.y;
            s_B.W[tau][lane * 4 + 2] = qv.z;
            s_B.W[tau][lane * 4 + 3] = qv.w;
        }
        __syncthreads();

        // Warps 0..1 compute S_tile x Q_dec^T (tokens 0..7 and 8..15);
        // Warps 2..3 compute U_T x M_attn^T (tokens 0..7 and 8..15) in parallel!
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (warp < 2) {
            int n0 = warp * 8;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g    ][col0    ] = o0;
            s_O[g    ][col0 + 1] = o1;
            s_O[g + 8][col0    ] = o2;
            s_O[g + 8][col0 + 1] = o3;
        } else {
            int n0 = (warp - 2) * 8;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_M[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_M[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // Merge & write final BF16 outputs out[c*16 + tau, head, v_base + vr]!
        if (warp >= 2) {
            int n0 = (warp - 2) * 8;
            int tau0 = c * B + n0 + 2 * r;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            int col0 = n0 + 2 * r;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0] + o2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0 + 1] + o3);
            }
        }
        __syncthreads();

        // ── Step C: S_tile[16, 128] = g_end * S_tile + U_T[16, 48] x K_end[48, 128] ──
        // Load K_end_T[128, 48] -> s_B.K_end_T[128][52] via coalesced 16B float4 (128*12 = 1536 float4s)!
        #pragma unroll
        for (int idx = tid; idx < 128 * 12; idx += 128) {
            int k = idx / 12;
            int c4 = idx - k * 12; // 0..11 -> cols [c4*4 .. c4*4+3]
            float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4);
            s_B.K_end_T[k][c4 * 4 + 0] = kv.x;
            s_B.K_end_T[k][c4 * 4 + 1] = kv.y;
            s_B.K_end_T[k][c4 * 4 + 2] = kv.z;
            s_B.K_end_T[k][c4 * 4 + 3] = kv.w;
        }
        __syncthreads();

        // 16 N-tiles of 8 -> 4 tiles per warp (100% balanced!), decay fused into accumulator init!
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = (warp * 4 + ni) * 8;
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            float c0 = g_end * s_S[g    ][col0];
            float c1 = g_end * s_S[g    ][col1];
            float c2 = g_end * s_S[g + 8][col0];
            float c3 = g_end * s_S[g + 8][col1];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.K_end_T[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.K_end_T[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g    ][col0] = c0;
            s_S[g    ][col1] = c1;
            s_S[g + 8][col0] = c2;
            s_S[g + 8][col1] = c3;
        }
        __syncthreads();
    }

    // Store final S_tile[16, 128] back to global memory ONCE via coalesced float4!
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int vr = warp * 4 + ri;
        float4 sv = make_float4(
            s_S[vr][lane * 4 + 0], s_S[vr][lane * 4 + 1],
            s_S[vr][lane * 4 + 2], s_S[vr][lane * 4 + 3]);
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) = sv;
    }
}

// Round 3 Bet 2A: 8-Warp Fused GDP WY Scan (256 threads, 46,848 B SMEM, REG~50, 2 CTAs/SM!)
// Phase 1: Warps 0..5 run Step A (U_T = U_bar_T - S x W^T, 16 K-steps) while Warps 6..7 run Step B1 (S x Q_dec^T, 16 K-steps)
// Phase 2: All 8 warps run Step C (2 tiles/warp = 12 K-steps) while Warps 6..7 run Step B2 (U_T x M_attn^T + s_O -> BF16 out)
// Bitwise-identical per-MMA accumulation order for BOTH BF16 output and persistent FP32 ssm_state!
template <int UBAR_MODE>
__launch_bounds__(256, 2)
__global__ void gdp_wy_scan_chunk16_8w_kernel(
    const float* __restrict__ d_W,        // [24 * num_chunks, 48, 128]
    const float* __restrict__ d_K_end_T,  // [24 * num_chunks, 128, 48]
    const float* __restrict__ d_U_bar_T,  // U0/U1: [24*nc, 64, 48] | U2: [24*nc, 4, 48, 16]
    const float* __restrict__ d_Q_dec,    // [24 * num_chunks, 16, 128]
    const float* __restrict__ d_M_attn,   // [24 * num_chunks, 16, 48]
    const float* __restrict__ d_g_end,    // [24 * num_chunks]
    float* __restrict__ ssm_state,        // [24, 64, 128]
    __nv_bfloat16* __restrict__ out,      // [T_macro, 24, 64]
    int T_macro, int num_chunks)
{
    constexpr int N_HEADS = 24;
    constexpr int K_DIM   = 128;
    constexpr int V_DIM   = 64;
    constexpr int B       = 16;
    constexpr int M       = 48;

    int head   = blockIdx.x; // 0..23
    int v_tile = blockIdx.y; // 0..3
    if (head >= N_HEADS || v_tile >= 4) return;

    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0..7
    int r    = lane & 3;    // 0..3

    const int v_base = v_tile * 16;

    __shared__ float s_S[16][132];        //  8,448 B
    __shared__ float s_U[16][52];         //  3,328 B
    __shared__ float s_O[16][20];         //  1,280 B
    __shared__ union {
        struct {
            float W[M][132];              // 25,344 B
            float Q_dec[B][132];          //  8,448 B
        } a;                              // 33,792 B
        struct {
            float K_end_T[K_DIM][52];     // 26,624 B
            float M_attn[B][52];          //  3,328 B
        } bc;                             // 29,952 B
    } s_B;                                // Total SMEM = 46,848 B -> 2 CTAs/SM!

    float* s_gmem = ssm_state + (static_cast<int64_t>(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int vr = warp * 2 + ri;
        float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4);
        s_S[vr][lane * 4 + 0] = sv.x;
        s_S[vr][lane * 4 + 1] = sv.y;
        s_S[vr][lane * 4 + 2] = sv.z;
        s_S[vr][lane * 4 + 3] = sv.w;
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_id = head * num_chunks + c;
        const float* w_ptr     = d_W       + static_cast<int64_t>(chunk_id) * (M * K_DIM);
        const float* k_end_ptr = d_K_end_T + static_cast<int64_t>(chunk_id) * (K_DIM * M);
        const float* u_bar_ptr = (UBAR_MODE == 2)
            ? (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_tile * (M * 16))
            : (d_U_bar_T + static_cast<int64_t>(chunk_id) * (V_DIM * M) + v_base * M);
        const float* q_dec_ptr = d_Q_dec   + static_cast<int64_t>(chunk_id) * (B * K_DIM);
        const float* m_ptr     = d_M_attn  + static_cast<int64_t>(chunk_id) * (B * M);
        const float  g_end     = d_g_end[chunk_id];

        // ── Phase 1 Load: W[48,128] (6 rows/warp) + Q_dec[16,128] (2 rows/warp) (+ U2 blocked U_bar!) ──
        #pragma unroll
        for (int ri = 0; ri < 6; ++ri) {
            int i = warp * 6 + ri;
            float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4);
            s_B.a.W[i][lane * 4 + 0] = wv.x;
            s_B.a.W[i][lane * 4 + 1] = wv.y;
            s_B.a.W[i][lane * 4 + 2] = wv.z;
            s_B.a.W[i][lane * 4 + 3] = wv.w;
        }
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int tau = warp * 2 + ri;
            float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4);
            s_B.a.Q_dec[tau][lane * 4 + 0] = qv.x;
            s_B.a.Q_dec[tau][lane * 4 + 1] = qv.y;
            s_B.a.Q_dec[tau][lane * 4 + 2] = qv.z;
            s_B.a.Q_dec[tau][lane * 4 + 3] = qv.w;
        }
        if constexpr (UBAR_MODE == 2) {
            // Conflict-free 6-warp float4 load of [48, 16] -> transposed s_U[16][52] (0 bank conflicts!)
            if (warp < 6) {
                int m  = (warp >> 1) * 16 + (lane >> 1);
                int vl = ((warp & 1) * 2 + (lane & 1)) * 4;
                float4 uv = *reinterpret_cast<const float4*>(u_bar_ptr + m * 16 + vl);
                s_U[vl + 0][m] = uv.x;
                s_U[vl + 1][m] = uv.y;
                s_U[vl + 2][m] = uv.z;
                s_U[vl + 3][m] = uv.w;
            }
        }
        __syncthreads();

        // ── Phase 1 Compute (100% balanced 16 K-steps across all 8 warps!) ──
        if (warp < 6) {
            // Step A: U_T[16, 48] = U_bar_T - S x W^T (warps 0..5 -> 1 N-tile each!)
            int n0 = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.W[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            if constexpr (UBAR_MODE == 2) {
                s_U[g    ][col0] = s_U[g    ][col0] - c0;
                s_U[g    ][col1] = s_U[g    ][col1] - c1;
                s_U[g + 8][col0] = s_U[g + 8][col0] - c2;
                s_U[g + 8][col1] = s_U[g + 8][col1] - c3;
            } else if constexpr (UBAR_MODE == 1) {
                float2 u0 = *reinterpret_cast<const float2*>(u_bar_ptr + (g    ) * M + col0);
                float2 u1 = *reinterpret_cast<const float2*>(u_bar_ptr + (g + 8) * M + col0);
                s_U[g    ][col0] = u0.x - c0;
                s_U[g    ][col1] = u0.y - c1;
                s_U[g + 8][col0] = u1.x - c2;
                s_U[g + 8][col1] = u1.y - c3;
            } else {
                s_U[g    ][col0] = u_bar_ptr[(g    ) * M + col0] - c0;
                s_U[g    ][col1] = u_bar_ptr[(g    ) * M + col1] - c1;
                s_U[g + 8][col0] = u_bar_ptr[(g + 8) * M + col0] - c2;
                s_U[g + 8][col1] = u_bar_ptr[(g + 8) * M + col1] - c3;
            }
        } else {
            // Step B1: s_O[16, 16] = S x Q_dec^T (warps 6..7 -> 1 N-tile each!)
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_S[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_S[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_S[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_S[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            s_O[g    ][col0    ] = o0;
            s_O[g    ][col0 + 1] = o1;
            s_O[g + 8][col0    ] = o2;
            s_O[g + 8][col0 + 1] = o3;
        }
        __syncthreads();

        // ── Phase 2 Load: K_end_T[128,48] (6 float4/thread) + M_attn[16,48] (192 float4s) ──
        #pragma unroll
        for (int idx = tid; idx < 128 * 12; idx += 256) {
            int k = idx / 12;
            int c4 = idx - k * 12;
            float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4);
            s_B.bc.K_end_T[k][c4 * 4 + 0] = kv.x;
            s_B.bc.K_end_T[k][c4 * 4 + 1] = kv.y;
            s_B.bc.K_end_T[k][c4 * 4 + 2] = kv.z;
            s_B.bc.K_end_T[k][c4 * 4 + 3] = kv.w;
        }
        if (tid < 16 * 12) {
            int mr = tid / 12;
            int mc4 = tid - mr * 12;
            float4 mv = *reinterpret_cast<const float4*>(m_ptr + mr * M + mc4 * 4);
            s_B.bc.M_attn[mr][mc4 * 4 + 0] = mv.x;
            s_B.bc.M_attn[mr][mc4 * 4 + 1] = mv.y;
            s_B.bc.M_attn[mr][mc4 * 4 + 2] = mv.z;
            s_B.bc.M_attn[mr][mc4 * 4 + 3] = mv.w;
        }
        __syncthreads();

        // ── Phase 2 Compute: Step C (all 8 warps, 2 tiles/warp) + Step B2 (warps 6..7) ──
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = (warp * 2 + ni) * 8;
            int col0 = n0 + 2 * r;
            int col1 = col0 + 1;
            float c0 = g_end * s_S[g    ][col0];
            float c1 = g_end * s_S[g    ][col1];
            float c2 = g_end * s_S[g + 8][col0];
            float c3 = g_end * s_S[g + 8][col1];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g    ][col0] = c0;
            s_S[g    ][col1] = c1;
            s_S[g + 8][col0] = c2;
            s_S[g + 8][col1] = c3;
        }

        if (warp >= 6) {
            int n0 = (warp - 6) * 8;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                int k0 = ks * 8;
                uint32_t a0 = f32_to_tf32(s_U[g    ][k0 + r    ]);
                uint32_t a1 = f32_to_tf32(s_U[g + 8][k0 + r    ]);
                uint32_t a2 = f32_to_tf32(s_U[g    ][k0 + r + 4]);
                uint32_t a3 = f32_to_tf32(s_U[g + 8][k0 + r + 4]);
                uint32_t b0 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r    ]);
                uint32_t b1 = f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r + 4]);
                mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = n0 + 2 * r;
            int tau0 = c * B + col0;
            int tau1 = tau0 + 1;
            int vr0  = v_base + g;
            int vr1  = v_base + g + 8;
            if (tau0 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau0) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0] + o0);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0] + o2);
            }
            if (tau1 < T_macro) {
                __nv_bfloat16* row = out + static_cast<int64_t>(tau1) * (N_HEADS * V_DIM) + head * V_DIM;
                row[vr0] = __float2bfloat16(s_O[g    ][col0 + 1] + o1);
                row[vr1] = __float2bfloat16(s_O[g + 8][col0 + 1] + o3);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int vr = warp * 2 + ri;
        float4 sv = make_float4(
            s_S[vr][lane * 4 + 0], s_S[vr][lane * 4 + 1],
            s_S[vr][lane * 4 + 2], s_S[vr][lane * 4 + 3]);
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4) = sv;
    }
}

// Fused RMSNormGated with norm_before_gate = False (exact match to Mistral5!):
//   z[d]   = x[d] * silu(gate[d])
//   out[d] = (z[d] * rsqrt(mean(z^2) + eps)) * weight[d]
// Each warp handles 1 value head (head_dim = 64 -> 2 elements per lane!).
__global__ void gdp_gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int head_dim, float eps)
{
    int total_groups = T * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) return;

    int t = warp_global / n_heads;
    int h = warp_global % n_heads;

    const __nv_bfloat16* x_ptr = x + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;
    const __nv_bfloat16* g_ptr = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const __nv_bfloat16* w_ptr = weight + h * head_dim;
    __nv_bfloat16* o_ptr       = out + static_cast<int64_t>(t) * (n_heads * head_dim) + h * head_dim;

    // head_dim = 64 -> 2 elements per lane
    float z0 = 0.0f, z1 = 0.0f;
    if (lane < head_dim) {
        z0 = __bfloat162float(x_ptr[lane]) * siluf_fast(__bfloat162float(g_ptr[lane]));
    }
    if (lane + 32 < head_dim) {
        z1 = __bfloat162float(x_ptr[lane + 32]) * siluf_fast(__bfloat162float(g_ptr[lane + 32]));
    }
    float ss = warp_reduce_sum(z0 * z0 + z1 * z1);
    float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    if (lane < head_dim) {
        o_ptr[lane] = __float2bfloat16(z0 * inv_rms * __bfloat162float(w_ptr[lane]));
    }
    if (lane + 32 < head_dim) {
        o_ptr[lane + 32] = __float2bfloat16(z1 * inv_rms * __bfloat162float(w_ptr[lane + 32]));
    }
}

__device__ __forceinline__ uint8_t gdp_float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ size_t gdp_mxfp8_lt_offset(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

// Round 3 Bet 1B Producer Fusion #3: RMSNormGated -> exact BF16 round -> E4M3 + 128x4 UE8M0 scales!
// Head dim = 64 -> lane 0..31 naturally spans block (h*2 + 0) and block (h*2 + 1)!
__global__ void gdp_gated_rmsnorm_to_mxfp8_lt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int T, int sf_rows, int n_heads, int head_dim, float eps)
{
    int total_groups = sf_rows * n_heads;
    int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) return;

    int t = warp_global / n_heads;
    int h = warp_global % n_heads;
    int K = n_heads * head_dim; // 24 * 64 = 1536 (divisible by 128)

    if (t >= T) {
        if (lane == 0) {
            dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 0, K)] = 0u;
            dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 1, K)] = 0u;
        }
        return;
    }

    const __nv_bfloat16* x_ptr = x + static_cast<int64_t>(t) * K + h * head_dim;
    const __nv_bfloat16* g_ptr = gate + static_cast<int64_t>(t) * gate_stride + h * head_dim;
    const __nv_bfloat16* w_ptr = weight + h * head_dim;
    uint8_t* o_fp8 = dst_fp8 + static_cast<int64_t>(t) * K + h * head_dim;

    float z0 = __bfloat162float(x_ptr[lane])      * siluf_fast(__bfloat162float(g_ptr[lane]));
    float z1 = __bfloat162float(x_ptr[lane + 32]) * siluf_fast(__bfloat162float(g_ptr[lane + 32]));
    float ss = warp_reduce_sum(z0 * z0 + z1 * z1);
    float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);

    // Exact BF16 rounding point before amax/E4M3 quantization
    float y0 = __bfloat162float(__float2bfloat16(z0 * inv_rms * __bfloat162float(w_ptr[lane])));
    float y1 = __bfloat162float(__float2bfloat16(z1 * inv_rms * __bfloat162float(w_ptr[lane + 32])));

    float amax0 = fabsf(y0);
    float amax1 = fabsf(y1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, off));
    }
    uint8_t e0 = gdp_float_to_ue8m0_ceil(amax0 * (1.0f / 448.0f));
    uint8_t e1 = gdp_float_to_ue8m0_ceil(amax1 * (1.0f / 448.0f));
    float inv0 = (e0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e0)) << 23);
    float inv1 = (e1 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e1)) << 23);

    __nv_fp8_e4m3 q0(fminf(fmaxf(y0 * inv0, -448.0f), 448.0f));
    __nv_fp8_e4m3 q1(fminf(fmaxf(y1 * inv1, -448.0f), 448.0f));
    o_fp8[lane]      = q0.__x;
    o_fp8[lane + 32] = q1.__x;
    if (lane == 0) {
        dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 0, K)] = e0;
        dst_scale_lt[gdp_mxfp8_lt_offset(t, h * 2 + 1, K)] = e1;
    }
}

} // namespace

void launch_gdp_causal_conv1d_silu(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* qkv_out,
    int T, int conv_dim,
    cudaStream_t stream)
{
    if (T <= 0) return;
    int threads = 256;
    int grid = (conv_dim + threads - 1) / threads;
    gdp_causal_conv1d_silu_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, conv_state, conv_snapshots, qkv_out, T, conv_dim);
}

namespace {
struct GdpWyWorkspaceV4 {
    static constexpr int N_HEADS = 24;
    static constexpr int K_DIM   = 128;
    static constexpr int V_DIM   = 64;
    static constexpr int B       = 16;
    static constexpr int M       = 48;
    static constexpr int MAX_CHUNKS_MACRO = 8;
    static constexpr int MAX_TOTAL_CHUNKS = N_HEADS * MAX_CHUNKS_MACRO;

    uint8_t* slab      = nullptr;
    size_t   slab_bytes = 0;
    float* d_W         = nullptr;
    float* d_K_end_T   = nullptr;
    float* d_U_bar_T   = nullptr;
    float* d_Q_dec     = nullptr;
    float* d_M_attn    = nullptr;
    float* d_g_end     = nullptr;
    int    sm_count    = 48;
    bool   has_persist = false;

    void ensure() {
        if (!slab) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                sm_count = prop.multiProcessorCount;
                has_persist = (prop.persistingL2CacheMaxSize >= (16 << 20));
            }
            auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
            size_t sz_W = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * M * K_DIM * sizeof(float));
            size_t sz_K = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * K_DIM * M * sizeof(float));
            size_t sz_U = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * V_DIM * M * sizeof(float));
            size_t sz_Q = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * B * K_DIM * sizeof(float));
            size_t sz_M = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * B * M * sizeof(float));
            size_t sz_g = align256(static_cast<size_t>(MAX_TOTAL_CHUNKS) * sizeof(float));
            slab_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
            NC_CUDA_CHECK(cudaMalloc(&slab, slab_bytes));
            size_t off = 0;
            d_W       = reinterpret_cast<float*>(slab + off); off += sz_W;
            d_K_end_T = reinterpret_cast<float*>(slab + off); off += sz_K;
            d_U_bar_T = reinterpret_cast<float*>(slab + off); off += sz_U;
            d_Q_dec   = reinterpret_cast<float*>(slab + off); off += sz_Q;
            d_M_attn  = reinterpret_cast<float*>(slab + off); off += sz_M;
            d_g_end   = reinterpret_cast<float*>(slab + off); off += sz_g;
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<0, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<1, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_kernel<2, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_prep_chunk16_fused_conv_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_kernel,                  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<0>,            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gdp_wy_scan_chunk16_8w_kernel<1>,            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    }
};
static GdpWyWorkspaceV4 g_wy_v4;

} // namespace

void warmup_gdp_wy_workspace() {
    g_wy_v4.ensure();
}

void launch_gdp_fused_conv_wy(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    int macro_chunks_override,
    int persist_l2_override)
{
    if (T <= 0) return;
    g_wy_v4.ensure();

    static const int env_macro_chunks = []() {
        const char* e = std::getenv("NC_GDP_WY_MACRO");
        return e ? std::atoi(e) : 0;
    }();
    static const bool env_persist_l2 = []() {
        const char* e = std::getenv("NC_GDP_WY_PERSIST");
        if (e) return std::atoi(e) != 0;
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (prop.l2CacheSize >= (48 << 20)) return true;
        }
        const char* emx = std::getenv("NC_DENSE_PREFILL_MX8");
        const char* eqm = std::getenv("NC_MOE_PREFILL_QMMA");
        return (emx && std::atoi(emx) != 0) || (eqm && std::atoi(eqm) != 0);
    }();

    const bool use_persist_l2 = (persist_l2_override >= 0) ? (persist_l2_override != 0) : env_persist_l2;
    int macro_chunks = (macro_chunks_override > 0) ? macro_chunks_override : env_macro_chunks;
    if (macro_chunks <= 0) {
        macro_chunks = (use_persist_l2 && g_wy_v4.has_persist) ? GdpWyWorkspaceV4::MAX_CHUNKS_MACRO : 4;
    }
    if (macro_chunks > GdpWyWorkspaceV4::MAX_CHUNKS_MACRO) macro_chunks = GdpWyWorkspaceV4::MAX_CHUNKS_MACRO;

    constexpr int N_HEADS = GdpWyWorkspaceV4::N_HEADS;
    constexpr int V_DIM   = GdpWyWorkspaceV4::V_DIM;
    constexpr int B       = GdpWyWorkspaceV4::B;
    const int T_MACRO_MAX = macro_chunks * B;

    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const int act_chunks = N_HEADS * macro_chunks;
    size_t sz_W = align256(static_cast<size_t>(act_chunks) * 48 * 128 * sizeof(float));
    size_t sz_K = align256(static_cast<size_t>(act_chunks) * 128 * 48 * sizeof(float));
    size_t sz_U = align256(static_cast<size_t>(act_chunks) * 64 * 48 * sizeof(float));
    size_t sz_Q = align256(static_cast<size_t>(act_chunks) * 16 * 128 * sizeof(float));
    size_t sz_M = align256(static_cast<size_t>(act_chunks) * 16 * 48 * sizeof(float));
    size_t sz_g = align256(static_cast<size_t>(act_chunks) * sizeof(float));
    size_t act_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
    size_t off = 0;
    float* p_W = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_W;
    float* p_K = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_K;
    float* p_U = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_U;
    float* p_Q = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_Q;
    float* p_M = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_M;
    float* p_g = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_g;

    bool set_persist = false;
    if (use_persist_l2 && g_wy_v4.has_persist && T >= T_MACRO_MAX * 2) {
        size_t cur_lim = 0;
        if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < (16ULL << 20)) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16ULL << 20);
        }
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = g_wy_v4.slab;
        attr.accessPolicyWindow.num_bytes = act_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            set_persist = true;
        }
    }

    for (int t_off = 0; t_off < T; t_off += T_MACRO_MAX) {
        int t_macro = (T - t_off < T_MACRO_MAX) ? (T - t_off) : T_MACRO_MAX;
        int n_chunks = (t_macro + B - 1) / B;
        const __nv_bfloat16* db_sub = decay_beta + static_cast<int64_t>(t_off) * 96;
        __nv_bfloat16* out_sub      = out + static_cast<int64_t>(t_off) * (N_HEADS * V_DIM);

        gdp_wy_prep_chunk16_fused_conv_kernel<<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
            qkv_in, in_row_stride, conv_w, conv_state, t_off,
            db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);

        gdp_wy_scan_chunk16_8w_kernel<1><<<dim3(N_HEADS, 4), 256, 0, stream>>>(
            p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
    }

    // Update persistent conv_state[:, 0..2] AFTER all macro-chunks have finished reading it (zero R/W hazard!)
    constexpr int CONV_DIM = SequenceState::CONV_DIM;
    gdp_update_conv_state_epilogue_kernel<<<(CONV_DIM + 255) / 256, 256, 0, stream>>>(
        qkv_in, in_row_stride, conv_state, T, CONV_DIM);

    if (set_persist) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
}

namespace {

void dispatch_gdp_wy_impl(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    bool use_8w_scan,
    int inv_mode,
    bool vec_io,
    int ubar_mode,
    cudaStream_t stream,
    int macro_chunks_override = 0,
    bool use_persist_l2 = false)
{
    g_wy_v4.ensure();
    constexpr int N_HEADS = GdpWyWorkspaceV4::N_HEADS;
    constexpr int V_DIM   = GdpWyWorkspaceV4::V_DIM;
    constexpr int B       = GdpWyWorkspaceV4::B;
    int macro_chunks = macro_chunks_override;
    if (macro_chunks <= 0) {
        // M8 (13.31 MiB) fits 16 MiB persisting L2; without persisting L2, M4 (6.66 MiB) stays naturally L2-resident.
        macro_chunks = (use_persist_l2 && g_wy_v4.has_persist) ? GdpWyWorkspaceV4::MAX_CHUNKS_MACRO : 4;
    }
    if (macro_chunks > GdpWyWorkspaceV4::MAX_CHUNKS_MACRO) macro_chunks = GdpWyWorkspaceV4::MAX_CHUNKS_MACRO;
    const int T_MACRO_MAX = macro_chunks * B;

    // Pack buffers tightly for active macro_chunks so persisting window covers 100% of active bytes!
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    const int act_chunks = N_HEADS * macro_chunks;
    size_t sz_W = align256(static_cast<size_t>(act_chunks) * 48 * 128 * sizeof(float));
    size_t sz_K = align256(static_cast<size_t>(act_chunks) * 128 * 48 * sizeof(float));
    size_t sz_U = align256(static_cast<size_t>(act_chunks) * 64 * 48 * sizeof(float));
    size_t sz_Q = align256(static_cast<size_t>(act_chunks) * 16 * 128 * sizeof(float));
    size_t sz_M = align256(static_cast<size_t>(act_chunks) * 16 * 48 * sizeof(float));
    size_t sz_g = align256(static_cast<size_t>(act_chunks) * sizeof(float));
    size_t act_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
    size_t off = 0;
    float* p_W = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_W;
    float* p_K = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_K;
    float* p_U = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_U;
    float* p_Q = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_Q;
    float* p_M = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_M;
    float* p_g = reinterpret_cast<float*>(g_wy_v4.slab + off); off += sz_g;

    bool set_persist = false;
    if (use_persist_l2 && g_wy_v4.has_persist && T >= T_MACRO_MAX * 2) {
        size_t cur_lim = 0;
        if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < (16ULL << 20)) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 16ULL << 20);
        }
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = g_wy_v4.slab;
        attr.accessPolicyWindow.num_bytes = act_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            set_persist = true;
        }
    }

    const int eff_ubar = use_8w_scan ? (ubar_mode > 1 ? 1 : ubar_mode) : 0;

    for (int t_off = 0; t_off < T; t_off += T_MACRO_MAX) {
        int t_macro = (T - t_off < T_MACRO_MAX) ? (T - t_off) : T_MACRO_MAX;
        int n_chunks = (t_macro + B - 1) / B;

        const __nv_bfloat16* qkv_sub = qkv_conv + static_cast<int64_t>(t_off) * 16896;
        const __nv_bfloat16* db_sub  = decay_beta + static_cast<int64_t>(t_off) * 96;
        __nv_bfloat16* out_sub       = out + static_cast<int64_t>(t_off) * (N_HEADS * V_DIM);

        if (inv_mode == 2) {
            if (vec_io) {
                gdp_wy_prep_chunk16_kernel<2, true, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            } else {
                gdp_wy_prep_chunk16_kernel<2, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            }
        } else if (inv_mode == 1) {
            if (vec_io) {
                gdp_wy_prep_chunk16_kernel<1, true, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            } else {
                gdp_wy_prep_chunk16_kernel<1, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                    qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
            }
        } else {
            gdp_wy_prep_chunk16_kernel<0, false, false><<<dim3(n_chunks, N_HEADS), 128, 0, stream>>>(
                qkv_sub, db_sub, A_log, dt_bias, p_W, p_K, p_U, p_Q, p_M, p_g, t_macro, n_chunks);
        }

        if (!use_8w_scan) {
            gdp_wy_scan_chunk16_kernel<<<dim3(N_HEADS, 4), 128, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else if (eff_ubar == 1) {
            gdp_wy_scan_chunk16_8w_kernel<1><<<dim3(N_HEADS, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        } else {
            gdp_wy_scan_chunk16_8w_kernel<0><<<dim3(N_HEADS, 4), 256, 0, stream>>>(
                p_W, p_K, p_U, p_Q, p_M, p_g, ssm_state, out_sub, t_macro, n_chunks);
        }
    }

    if (set_persist) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
}
} // namespace

void launch_gdp_householder3_recurrent(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream)
{
    if (T <= 0) return;

    // P1.3 / P2 / Round 4 Bet 1: Exact Chunkwise Rank-3 Householder WY TF32 Tensor Core prefill path!
    if (T >= 32 && ssm_snapshots == nullptr) {
        static const bool env_use_8w_scan = []() {
            const char* e = std::getenv("NC_GDP_WY_SCAN");
            if (!e) return true;
            return std::strcmp(e, "4w") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_inv_mode = []() {
            const char* e = std::getenv("NC_GDP_WY_INV");
            if (e) {
                if (std::strcmp(e, "ref") == 0 || std::strcmp(e, "0") == 0) return 0;
                if (std::strcmp(e, "col") == 0 || std::strcmp(e, "1") == 0) return 1;
                return 2;
            }
            const char* ep = std::getenv("NC_GDP_WY_PREP");
            if (ep) {
                if (std::strcmp(ep, "reference") == 0 || std::strcmp(ep, "0") == 0) return 0;
                if (std::strcmp(ep, "columns") == 0) return 1;
            }
            return 2; // Round 4 Bet 1A: column-packed 1-warp/col right-looking exact inverse
        }();
        static const bool env_vec_io = []() {
            const char* e = std::getenv("NC_GDP_WY_IO");
            if (!e) return true;
            return std::strcmp(e, "scalar") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_ubar_mode = []() {
            const char* e = std::getenv("NC_GDP_WY_UBAR");
            if (!e) return 1; // U1 float2 scan loads (strictly beat U2 on GB10!)
            if (std::strcmp(e, "legacy") == 0 || std::strcmp(e, "0") == 0) return 0;
            return 1;
        }();
        static const int env_macro_chunks = []() {
            const char* e = std::getenv("NC_GDP_WY_MACRO");
            return e ? std::atoi(e) : 0; // 0 = auto (M4 on GB10 6.65 MiB L2-hot, M8 on RTX PRO 6000)
        }();
        static const bool env_persist_l2 = []() {
            const char* e = std::getenv("NC_GDP_WY_PERSIST");
            if (e) return std::atoi(e) != 0;
            // On 24 MiB L2 (GB10), reserving 16 MiB persisting L2 wins hugely on Track B (MXFP8+QMMA)
            // but starves Track A BF16 dense/MoE GEMMs. Only auto-enable on Track B or >=48 MiB L2 GPUs!
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                if (prop.l2CacheSize >= (48 << 20)) return true;
            }
            const char* emx = std::getenv("NC_DENSE_PREFILL_MX8");
            const char* eqm = std::getenv("NC_MOE_PREFILL_QMMA");
            bool track_b = (emx && std::atoi(emx) != 0) || (eqm && std::atoi(eqm) != 0);
            return track_b;
        }();

        dispatch_gdp_wy_impl(
            qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
            env_use_8w_scan, env_inv_mode, env_vec_io, env_ubar_mode, stream,
            env_macro_chunks, env_persist_l2);
        return;
    }

    dim3 grid(24, 4);
    gdp_householder3_recurrent_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, ssm_snapshots, out, T);
}

void launch_gdp_householder3_wy_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    bool use_8w_scan,
    bool use_col_prep,
    cudaStream_t stream)
{
    if (T <= 0) return;
    dispatch_gdp_wy_impl(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
        use_8w_scan, use_col_prep ? 1 : 0, false, 0, stream);
}

void launch_gdp_householder3_wy_v4_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    int inv_mode,
    bool vec_io,
    int ubar_mode,
    cudaStream_t stream)
{
    if (T <= 0) return;
    // Encoding in ubar_mode for clean bench sweeps:
    //   0..1: M8 normal | 10..11: M4 normal | 20..21: M2 normal | 30..31: M6 normal
    //   110..111: M4 persist | 100..101: M8 persist | 120..121: M2 persist
    bool persist = (ubar_mode >= 100);
    int code = persist ? (ubar_mode - 100) : ubar_mode;
    int mc = 8;
    if (code >= 30)      { mc = 6; code -= 30; }
    else if (code >= 20) { mc = 2; code -= 20; }
    else if (code >= 10) { mc = 4; code -= 10; }
    dispatch_gdp_wy_impl(
        qkv_conv, decay_beta, A_log, dt_bias, ssm_state, out, T,
        true, inv_mode, vec_io, code, stream, mc, persist);
}

void launch_gdp_gated_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    int total_groups = T * n_heads;
    int warps_per_blk = 4;
    int grid = (total_groups + warps_per_blk - 1) / warps_per_blk;
    gdp_gated_rmsnorm_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        x, gate, gate_stride, weight, out, T, n_heads, head_dim, eps);
}

void launch_gdp_gated_rmsnorm_to_mxfp8_lt(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* weight,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream)
{
    if (T <= 0 || head_dim != 64 || ((n_heads * head_dim) % 128) != 0) return;
    int sf_rows = ((T + 127) / 128) * 128;
    int total_groups = sf_rows * n_heads;
    int warps_per_blk = 4;
    int grid = (total_groups + warps_per_blk - 1) / warps_per_blk;
    gdp_gated_rmsnorm_to_mxfp8_lt_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
        x, gate, gate_stride, weight, dst_fp8, dst_scale_lt, T, sf_rows, n_heads, head_dim, eps);
}

namespace {

__global__ void gdp_commit_snapshot_kernel(
    uint8_t* __restrict__ conv_state,
    const uint8_t* __restrict__ conv_snaps,
    uint8_t* __restrict__ ssm_state,
    const uint8_t* __restrict__ ssm_snaps,
    size_t conv_layer_bytes,
    size_t ssm_layer_bytes,
    int accepted_idx)
{
    int g = blockIdx.y; // 0 .. num_layers - 1
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 1. Copy SSM state (768 KiB per layer, 16-byte aligned uint4)
    size_t ssm_u4 = ssm_layer_bytes >> 4;
    const uint4* s_src = reinterpret_cast<const uint4*>(
        ssm_snaps + (static_cast<size_t>(g) * 4 + accepted_idx) * ssm_layer_bytes);
    uint4* s_dst = reinterpret_cast<uint4*>(
        ssm_state + static_cast<size_t>(g) * ssm_layer_bytes);
    for (size_t i = tid; i < ssm_u4; i += stride) {
        s_dst[i] = s_src[i];
    }

    // 2. Copy Conv1d state (~101 KiB per layer, 16-byte aligned uint4)
    size_t conv_u4 = conv_layer_bytes >> 4;
    const uint4* c_src = reinterpret_cast<const uint4*>(
        conv_snaps + (static_cast<size_t>(g) * 4 + accepted_idx) * conv_layer_bytes);
    uint4* c_dst = reinterpret_cast<uint4*>(
        conv_state + static_cast<size_t>(g) * conv_layer_bytes);
    for (size_t i = tid; i < conv_u4; i += stride) {
        c_dst[i] = c_src[i];
    }
}

} // namespace

void launch_gdp_commit_snapshot(
    __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_snaps,
    float* ssm_state,
    const float* ssm_snaps,
    int num_layers,
    size_t conv_layer_bytes,
    size_t ssm_layer_bytes,
    int accepted_idx,
    cudaStream_t stream)
{
    if (num_layers <= 0) return;
    // 8 blocks per layer * 32 layers = 256 blocks (saturates all 48 SMs on GB10 & 188 SMs on Pro 6000!)
    dim3 grid(8, num_layers);
    gdp_commit_snapshot_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(conv_state),
        reinterpret_cast<const uint8_t*>(conv_snaps),
        reinterpret_cast<uint8_t*>(ssm_state),
        reinterpret_cast<const uint8_t*>(ssm_snaps),
        conv_layer_bytes, ssm_layer_bytes, accepted_idx);
}

namespace {

// P1.1: Batched Multi-Lane GDP Conv1d+SiLU with Zero-Copy 5-Slot Ring Rotation
__device__ __forceinline__ void gdp_causal_conv1d_silu_lanes_impl(
    const __nv_bfloat16* __restrict__ qkv_in,
    int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* __restrict__ qkv_out,
    int conv_dim)
{
    int l = blockIdx.y;
    if (l >= batch.num_lanes) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int row0 = batch.row0[l];
    int T    = batch.rows[l];
    int cbuf = batch.committed_buf[l];
    int wr   = batch.write_ring[l];
    __nv_bfloat16* ring = batch.conv_ring[l];

    constexpr size_t SLAB_STRIDE = 32ULL * SequenceState::CONV_LAYER_ELEMS;
    const size_t layer_off = static_cast<size_t>(gdp_idx) * SequenceState::CONV_LAYER_ELEMS + static_cast<size_t>(c) * 3;

    const __nv_bfloat16* w = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    __nv_bfloat16* st_in = ring + static_cast<size_t>(cbuf) * SLAB_STRIDE + layer_off;
    float s0 = __bfloat162float(st_in[0]);
    float s1 = __bfloat162float(st_in[1]);
    float s2 = __bfloat162float(st_in[2]);

    for (int t = 0; t < T; ++t) {
        int r = row0 + t;
        float x = __bfloat162float(qkv_in[static_cast<int64_t>(r) * in_row_stride + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[static_cast<int64_t>(r) * conv_dim + c] = __float2bfloat16(siluf_fast(y));

        s0 = s1;
        s1 = s2;
        s2 = x;

        if (wr) {
            int dst_buf = (cbuf + 1 + t) % SequenceState::GDP_RING_SLOTS;
            __nv_bfloat16* st_out = ring + static_cast<size_t>(dst_buf) * SLAB_STRIDE + layer_off;
            st_out[0] = __float2bfloat16(s0);
            st_out[1] = __float2bfloat16(s1);
            st_out[2] = __float2bfloat16(s2);
        }
    }

    if (!wr) {
        st_in[0] = __float2bfloat16(s0);
        st_in[1] = __float2bfloat16(s1);
        st_in[2] = __float2bfloat16(s2);
    }
}

__global__ void gdp_causal_conv1d_silu_lanes_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w, GdpRingLaneBatch batch,
    int gdp_idx, __nv_bfloat16* __restrict__ qkv_out, int conv_dim)
{
    gdp_causal_conv1d_silu_lanes_impl(qkv_in, in_row_stride, conv_w, batch, gdp_idx, qkv_out, conv_dim);
}

__global__ void gdp_causal_conv1d_silu_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, int in_row_stride,
    const __nv_bfloat16* __restrict__ conv_w, const GdpRingLaneBatch* __restrict__ d_batch,
    int gdp_idx, __nv_bfloat16* __restrict__ qkv_out, int conv_dim)
{
    gdp_causal_conv1d_silu_lanes_impl(qkv_in, in_row_stride, conv_w, *d_batch, gdp_idx, qkv_out, conv_dim);
}

// P1.1 + Round 5 Bet 3 (Variant B1): Batched Multi-Lane Rank-3 Householder GDP with
// Anchored Deferred Exact FP32 Rank-One Replay!
//   - Row t=0 is ALWAYS committed (proven invariant): anchor-write FP32 ssm_anchor ONCE after t=0!
//   - Speculative rows t=1..T-1 write compact B1 records (g_exp[24], k_norm[24,3,128], d_v[24,3,64]
//     = 55,392 B/L) into ping-pong bank (rb ^ 1) with single-writer ownership (0 redundant writes)!
//   - Next step replays ONLY pending_tau = committed_count - 1 (0..3, E=0.836 at C=4!) via exact
//     zero-reduction FP32 rank-one FMA (0 bit diffs vs full 5-slot ring, saves 173-262 MiB/step
//     and 343.4 MiB VRAM across 4 slots)!
__device__ __forceinline__ void gdp_householder3_recurrent_lanes_impl(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* __restrict__ out)
{
    constexpr int N_HEADS   = 24;
    constexpr int K_DIM     = 128;
    constexpr int V_DIM     = 64;
    constexpr int H_STEPS   = 3;
    constexpr int CONV_DIM  = 3072 + 9216 + 4608;
    constexpr int Q_OFF     = 0;
    constexpr int K_OFF     = 3072;
    constexpr int V_OFF     = 3072 + 9216;
    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;
    constexpr size_t REPLAY_LAYER = SequenceState::SSM_REPLAY_LAYER_FLOATS;
    constexpr size_t REPLAY_BANK  = SequenceState::SSM_REPLAY_BANK_FLOATS;
    constexpr size_t DV_OFF       = 24ULL + 24ULL * 3ULL * 128ULL; // 9240

    int l = blockIdx.z;
    if (l >= batch.num_lanes) return;
    int head   = blockIdx.x;
    int v_tile = blockIdx.y;
    int warp   = threadIdx.x >> 5;
    int lane   = threadIdx.x & 31;

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    int row0    = batch.row0[l];
    int T       = batch.rows[l];
    int wr      = batch.write_ring[l];
    int p_tau   = batch.pending_tau[l];
    int rb      = batch.read_bank[l];
    float* anchor = batch.ssm_anchor[l];
    float* replay = batch.ssm_replay[l];

    float a_neg_exp = -expf(__bfloat162float(A_log[head]));
    float dt_b      = __bfloat162float(dt_bias[head]);

    size_t layer_base = static_cast<size_t>(gdp_idx) * SequenceState::SSM_LAYER_ELEMS;
    size_t off0 = layer_base + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base);
    size_t off1 = layer_base + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base);

    float4* s_ptr0 = reinterpret_cast<float4*>(anchor + off0);
    float4* s_ptr1 = reinterpret_cast<float4*>(anchor + off1);
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    // Step A: Deferred exact zero-reduction FP32 rank-one replay of pending_tau (0..3) accepted spec rows!
    if (p_tau > 0 && replay != nullptr) {
        const float* rbank = replay + static_cast<size_t>(rb) * REPLAY_BANK;
        for (int p = 0; p < p_tau; ++p) {
            const float* rec = rbank + (static_cast<size_t>(p) * 32ULL + gdp_idx) * REPLAY_LAYER;
            float g_exp = rec[head];
            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
            #pragma unroll
            for (int r = 0; r < H_STEPS; ++r) {
                float4 kv = *reinterpret_cast<const float4*>(rec + 24ULL + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base);
                float2 dv = *reinterpret_cast<const float2*>(rec + DV_OFF + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0);
                st0.x = fmaf(dv.x, kv.x, st0.x);
                st0.y = fmaf(dv.x, kv.y, st0.y);
                st0.z = fmaf(dv.x, kv.z, st0.z);
                st0.w = fmaf(dv.x, kv.w, st0.w);
                st1.x = fmaf(dv.y, kv.x, st1.x);
                st1.y = fmaf(dv.y, kv.y, st1.y);
                st1.z = fmaf(dv.y, kv.z, st1.z);
                st1.w = fmaf(dv.y, kv.w, st1.w);
            }
        }
    }

    const bool write_k_owner = (v_tile == 0 && warp == 0);
    float* wbank = (wr && replay != nullptr) ? (replay + static_cast<size_t>(rb ^ 1) * REPLAY_BANK) : nullptr;

    // Step B: Main token loop (t = 0..T-1)
    for (int t = 0; t < T; ++t) {
        int r_abs = row0 + t;
        const __nv_bfloat16* tok_qkv = qkv_conv + static_cast<int64_t>(r_abs) * CONV_DIM;
        const __nv_bfloat16* tok_db  = decay_beta + static_cast<int64_t>(r_abs) * 96;

        float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
        float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
        float g_exp = expf(a_neg_exp * sp);

        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

        float* wrec = (wbank != nullptr && t >= 1)
            ? (wbank + (static_cast<size_t>(t - 1) * 32ULL + gdp_idx) * REPLAY_LAYER)
            : nullptr;
        if (wrec != nullptr && write_k_owner && lane == 0) {
            wrec[head] = g_exp;
        }

        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            const __nv_bfloat16* k_ptr = tok_qkv + K_OFF + ((head * H_STEPS + r) * K_DIM + k_base);
            uint2 kv_raw = *reinterpret_cast<const uint2*>(k_ptr);
            float2 kf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_raw.x));
            float2 kf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_raw.y));
            float k0 = kf01.x, k1 = kf01.y, k2 = kf23.x, k3 = kf23.y;

            float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float k_inv = rsqrtf(k_ss + L2_EPS);
            k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

            float beta_r = sigmoidf_fast(__bfloat162float(tok_db[N_HEADS + head * H_STEPS + r]));
            const __nv_bfloat16* v_ptr = tok_qkv + V_OFF + (head * H_STEPS + r) * V_DIM;
            float target_v0 = __bfloat162float(v_ptr[v0]);
            float target_v1 = __bfloat162float(v_ptr[v1]);

            float pred0 = warp_reduce_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
            float pred1 = warp_reduce_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));

            float d0 = beta_r * (target_v0 - pred0);
            float d1 = beta_r * (target_v1 - pred1);

            st0.x = fmaf(d0, k0, st0.x);
            st0.y = fmaf(d0, k1, st0.y);
            st0.z = fmaf(d0, k2, st0.z);
            st0.w = fmaf(d0, k3, st0.w);

            st1.x = fmaf(d1, k0, st1.x);
            st1.y = fmaf(d1, k1, st1.y);
            st1.z = fmaf(d1, k2, st1.z);
            st1.w = fmaf(d1, k3, st1.w);

            if (wrec != nullptr) {
                if (write_k_owner) {
                    *reinterpret_cast<float4*>(wrec + 24ULL + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base) =
                        make_float4(k0, k1, k2, k3);
                }
                if (lane == 0) {
                    *reinterpret_cast<float2*>(wrec + DV_OFF + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0) =
                        make_float2(d0, d1);
                }
            }
        }

        const __nv_bfloat16* q_ptr = tok_qkv + Q_OFF + head * K_DIM + k_base;
        uint2 qv_raw = *reinterpret_cast<const uint2*>(q_ptr);
        float2 qf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_raw.x));
        float2 qf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_raw.y));
        float q0 = qf01.x, q1 = qf01.y, q2 = qf23.x, q3 = qf23.y;

        float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
        q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

        float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
        float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

        if (lane == 0) {
            __nv_bfloat16* o_row = out + static_cast<int64_t>(r_abs) * (N_HEADS * V_DIM) + head * V_DIM;
            o_row[v0] = __float2bfloat16(o0);
            o_row[v1] = __float2bfloat16(o1);
        }

        // Anchor-write ONCE immediately after row t=0 (proven always committed!)
        if (wr && t == 0) {
            *s_ptr0 = st0;
            *s_ptr1 = st1;
        }
    }

    if (!wr) {
        *s_ptr0 = st0;
        *s_ptr1 = st1;
    }
}

// All-32-layer canonical SSM flush kernel: folds pending_tau (1..3) B1 records into ssm_anchor
// strictly before save_checkpoint() or any non-lanes forward_trunk() transition!
__global__ void gdp_flush_pending_ssm_kernel(
    float* __restrict__ ssm_anchor,
    const float* __restrict__ ssm_replay,
    int read_bank,
    int pending_tau)
{
    constexpr int V_DIM   = 64;
    constexpr int K_DIM   = 128;
    constexpr int H_STEPS = 3;
    constexpr size_t REPLAY_LAYER = SequenceState::SSM_REPLAY_LAYER_FLOATS;
    constexpr size_t REPLAY_BANK  = SequenceState::SSM_REPLAY_BANK_FLOATS;
    constexpr size_t DV_OFF       = 24ULL + 24ULL * 3ULL * 128ULL;

    int head    = blockIdx.x;
    int v_tile  = blockIdx.y;
    int gdp_idx = blockIdx.z;
    int warp    = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;

    int v0 = v_tile * 16 + warp * 2;
    int v1 = v0 + 1;
    int k_base = lane * 4;

    size_t layer_base = static_cast<size_t>(gdp_idx) * SequenceState::SSM_LAYER_ELEMS;
    size_t off0 = layer_base + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base);
    size_t off1 = layer_base + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base);

    float4* s_ptr0 = reinterpret_cast<float4*>(ssm_anchor + off0);
    float4* s_ptr1 = reinterpret_cast<float4*>(ssm_anchor + off1);
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    const float* rbank = ssm_replay + static_cast<size_t>(read_bank) * REPLAY_BANK;
    for (int p = 0; p < pending_tau; ++p) {
        const float* rec = rbank + (static_cast<size_t>(p) * 32ULL + gdp_idx) * REPLAY_LAYER;
        float g_exp = rec[head];
        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
        #pragma unroll
        for (int r = 0; r < H_STEPS; ++r) {
            float4 kv = *reinterpret_cast<const float4*>(rec + 24ULL + static_cast<size_t>(head * H_STEPS + r) * K_DIM + k_base);
            float2 dv = *reinterpret_cast<const float2*>(rec + DV_OFF + static_cast<size_t>(head * H_STEPS + r) * V_DIM + v0);
            st0.x = fmaf(dv.x, kv.x, st0.x);
            st0.y = fmaf(dv.x, kv.y, st0.y);
            st0.z = fmaf(dv.x, kv.z, st0.z);
            st0.w = fmaf(dv.x, kv.w, st0.w);
            st1.x = fmaf(dv.y, kv.x, st1.x);
            st1.y = fmaf(dv.y, kv.y, st1.y);
            st1.z = fmaf(dv.y, kv.z, st1.z);
            st1.w = fmaf(dv.y, kv.w, st1.w);
        }
    }

    *s_ptr0 = st0;
    *s_ptr1 = st1;
}

__global__ void gdp_householder3_recurrent_lanes_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    GdpRingLaneBatch batch, int gdp_idx, __nv_bfloat16* __restrict__ out)
{
    gdp_householder3_recurrent_lanes_impl(qkv_conv, decay_beta, A_log, dt_bias, batch, gdp_idx, out);
}

__global__ void gdp_householder3_recurrent_lanes_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, const __nv_bfloat16* __restrict__ decay_beta,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    const GdpRingLaneBatch* __restrict__ d_batch, int gdp_idx, __nv_bfloat16* __restrict__ out)
{
    gdp_householder3_recurrent_lanes_impl(qkv_conv, decay_beta, A_log, dt_bias, *d_batch, gdp_idx, out);
}

} // namespace

void launch_gdp_causal_conv1d_silu_lanes(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* qkv_out,
    int conv_dim,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0) return;
    int threads = 256;
    dim3 grid((conv_dim + threads - 1) / threads, batch.num_lanes);
    gdp_causal_conv1d_silu_lanes_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, batch, gdp_idx, qkv_out, conv_dim);
}

void launch_gdp_householder3_recurrent_lanes(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* out,
    cudaStream_t stream)
{
    if (batch.num_lanes <= 0) return;
    dim3 grid(24, 4, batch.num_lanes);
    gdp_householder3_recurrent_lanes_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, batch, gdp_idx, out);
}

void launch_gdp_causal_conv1d_silu_lanes_dev(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* qkv_out,
    int conv_dim,
    cudaStream_t stream)
{
    if (num_lanes <= 0) return;
    int threads = 256;
    dim3 grid((conv_dim + threads - 1) / threads, num_lanes);
    gdp_causal_conv1d_silu_lanes_dev_kernel<<<grid, threads, 0, stream>>>(
        qkv_in, in_row_stride, conv_w, d_batch, gdp_idx, qkv_out, conv_dim);
}

void launch_gdp_householder3_recurrent_lanes_dev(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* out,
    cudaStream_t stream)
{
    if (num_lanes <= 0) return;
    dim3 grid(24, 4, num_lanes);
    gdp_householder3_recurrent_lanes_dev_kernel<<<grid, 256, 0, stream>>>(
        qkv_conv, decay_beta, A_log, dt_bias, d_batch, gdp_idx, out);
}

void launch_gdp_flush_pending_ssm(
    float* ssm_anchor,
    const float* ssm_replay,
    int read_bank,
    int pending_tau,
    cudaStream_t stream)
{
    if (pending_tau <= 0 || ssm_anchor == nullptr || ssm_replay == nullptr) return;
    dim3 grid(24, 4, 32);
    gdp_flush_pending_ssm_kernel<<<grid, 256, 0, stream>>>(ssm_anchor, ssm_replay, read_bank, pending_tau);
}

} // namespace nc
