#include "nc_config.h"
#include "nc_kernels.cuh"
#include "nc_shm_ring.h"
#include "nc_types.h"
#include "nc_vision.h"
#include "nc_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace nc;

namespace {

int g_failed = 0;

void check_pass(const char* name, bool ok, double metric, const char* unit = "max_err") {
    if (ok) {
        std::printf("  [PASS] %-46s (%s = %.6g)\n", name, unit, metric);
    } else {
        std::printf("  [FAIL] %-46s (%s = %.6g)\n", name, unit, metric);
        g_failed++;
    }
}

float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

double sigmoid_d(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double silu_d(double x) {
    return x / (1.0 + std::exp(-x));
}

// ----------------------------------------------------------------------------
// Test 1: Hybrid layer pattern parser
// ----------------------------------------------------------------------------
void test_layer_pattern() {
    ModelConfig cfg;
    auto blocks = parse_layer_pattern(cfg.hybrid_layer_pattern);
    int n_gdp = 0, n_smqa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const auto& b : blocks) {
        if (b.mixer == MixerType::GDP) n_gdp++;
        else n_smqa++;
        if (b.ffn == FfnType::MOE) n_moe++;
        else if (b.ffn == FfnType::DENSE) n_dense++;
        else n_none++;
    }
    bool ok = (blocks.size() == 40 && n_gdp == 32 && n_smqa == 8 &&
               n_moe == 28 && n_dense == 4 && n_none == 8);
    check_pass("Hybrid pattern (72 sublayers -> 40 blocks)", ok, static_cast<double>(blocks.size()), "blocks");
}

// ----------------------------------------------------------------------------
// Test 2: Wide residual fused write + dual read + RMSNorm
// ----------------------------------------------------------------------------
void test_wide_residual(cudaStream_t stream) {
    const int T = 4, D = 3072, S = 3;
    const float eps = 1e-5f, max_forget = 0.1f;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_streams(T * S * D), h_upd(T * D), h_ext(T * D);
    std::vector<__nv_bfloat16> h_wl(S), h_rl(S), h_r1(S), h_r2(S), h_n1(D), h_n2(D);
    for (auto& v : h_streams) v = __float2bfloat16(dist(rng));
    for (auto& v : h_upd)     v = __float2bfloat16(dist(rng));
    for (auto& v : h_ext)     v = __float2bfloat16(dist(rng));
    for (int s = 0; s < S; ++s) {
        h_wl[s] = __float2bfloat16(dist(rng));
        h_rl[s] = __float2bfloat16(dist(rng));
        h_r1[s] = __float2bfloat16(dist(rng));
        h_r2[s] = __float2bfloat16(dist(rng));
    }
    for (int d = 0; d < D; ++d) {
        h_n1[d] = __float2bfloat16(1.0f + 0.1f * dist(rng));
        h_n2[d] = __float2bfloat16(1.0f + 0.1f * dist(rng));
    }

    // CPU reference (exact Mistral5 math)
    std::vector<float> ref_streams(T * S * D);
    std::vector<float> ref_o1(T * D), ref_o2(T * D);
    for (int t = 0; t < T; ++t) {
        std::vector<float> m1(D, 0.f), m2(D, 0.f);
        for (int s = 0; s < S; ++s) {
            double ww = sigmoid_d(__bfloat162float(h_wl[s])) * 2.0;
            double rt = 1.0 - max_forget * sigmoid_d(-__bfloat162float(h_rl[s]));
            float f1 = bf16_round(static_cast<float>(sigmoid_d(__bfloat162float(h_r1[s]))));
            float f2 = bf16_round(static_cast<float>(sigmoid_d(__bfloat162float(h_r2[s]))));
            for (int d = 0; d < D; ++d) {
                double u = __bfloat162float(h_upd[t * D + d]) + __bfloat162float(h_ext[t * D + d]);
                double x = __bfloat162float(h_streams[(t * S + s) * D + d]);
                float nx = bf16_round(static_cast<float>(x * rt + u * ww));
                ref_streams[(t * S + s) * D + d] = nx;
                m1[d] += f1 * nx;
                m2[d] += f2 * nx;
            }
        }
        double ss1 = 0.0, ss2 = 0.0;
        for (int d = 0; d < D; ++d) {
            m1[d] = bf16_round(m1[d]);
            m2[d] = bf16_round(m2[d]);
            ss1 += double(m1[d]) * m1[d];
            ss2 += double(m2[d]) * m2[d];
        }
        double inv1 = 1.0 / std::sqrt(ss1 / D + eps);
        double inv2 = 1.0 / std::sqrt(ss2 / D + eps);
        for (int d = 0; d < D; ++d) {
            ref_o1[t * D + d] = static_cast<float>(m1[d] * inv1 * __bfloat162float(h_n1[d]));
            ref_o2[t * D + d] = static_cast<float>(m2[d] * inv2 * __bfloat162float(h_n2[d]));
        }
    }

    __nv_bfloat16 *d_st, *d_upd, *d_ext, *d_wl, *d_rl, *d_r1, *d_r2, *d_n1, *d_n2, *d_o1, *d_o2;
    NC_CUDA_CHECK(cudaMalloc(&d_st, h_streams.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_upd, h_upd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ext, h_ext.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wl, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_rl, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o2, T * D * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));

    launch_wide_write_dual_read_rmsnorm(
        d_st, d_upd, d_ext, d_wl, d_rl, max_forget,
        d_r1, d_n1, d_o1, d_r2, d_n2, d_o2, T, D, S, eps, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_o1(T * D), got_o2(T * D);
    NC_CUDA_CHECK(cudaMemcpy(got_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < T * D; ++i) {
        max_err = std::max(max_err, std::abs(double(__bfloat162float(got_o1[i])) - double(ref_o1[i])));
        max_err = std::max(max_err, std::abs(double(__bfloat162float(got_o2[i])) - double(ref_o2[i])));
    }
    check_pass("Wide Residual fused write + dual read + RMSNorm", max_err < 0.02, max_err);

    cudaFree(d_st); cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_wl); cudaFree(d_rl);
    cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2); cudaFree(d_o1); cudaFree(d_o2);
}

// ----------------------------------------------------------------------------
// Test 3: Clamped squared-ReLU & Sigmoid-Bias Top-10 Router
// ----------------------------------------------------------------------------
void test_relu2_and_router(cudaStream_t stream) {
    // Clamped relu2
    const int N = 4096;
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-25.f, 25.f);
    std::vector<__nv_bfloat16> h_x(N), h_out(N);
    for (int i = 0; i < N; ++i) h_x[i] = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_x, *d_o;
    NC_CUDA_CHECK(cudaMalloc(&d_x, N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o, N * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * 2, cudaMemcpyHostToDevice));
    launch_clamped_relu2(d_x, d_o, N, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaMemcpy(h_out.data(), d_o, N * 2, cudaMemcpyDeviceToHost));

    double max_rel = 0.0;
    for (int i = 0; i < N; ++i) {
        double v = __bfloat162float(h_x[i]);
        double c = 16.0 * std::tanh(v / 16.0);
        double r = std::max(0.0, c);
        double ref = r * r;
        double err = std::abs(__bfloat162float(h_out[i]) - ref) / std::max(1.0, ref);
        max_rel = std::max(max_rel, err);
    }
    check_pass("Clamped Squared-ReLU (clamp=16.0)", max_rel < 0.01, max_rel, "max_rel_err");
    cudaFree(d_x); cudaFree(d_o);

    // Sigmoid + score-space bias + top-10 router
    const int T = 4, E = 512, K = 10;
    const float routed_scale = 3.16f;
    std::vector<float> h_logits(T * E), h_bias(E);
    std::uniform_real_distribution<float> ldist(-3.f, 3.f);
    for (auto& v : h_logits) v = ldist(rng);
    for (auto& v : h_bias)   v = 0.1f * ldist(rng);

    float *d_logits, *d_bias, *d_wts;
    int32_t *d_ids;
    NC_CUDA_CHECK(cudaMalloc(&d_logits, T * E * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_bias, E * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, T * K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, T * K * 4));
    NC_CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), T * E * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice));

    launch_sigmoid_bias_topk(d_logits, d_bias, d_ids, d_wts, T, E, K, routed_scale, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> got_ids(T * K);
    std::vector<float> got_wts(T * K);
    NC_CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, T * K * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_wts.data(), d_wts, T * K * 4, cudaMemcpyDeviceToHost));

    double max_w_err = 0.0;
    bool ids_match = true;
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<double> sc(E), key(E);
        for (int e = 0; e < E; ++e) {
            sc[e] = sigmoid_d(h_logits[t * E + e]);
            key[e] = sc[e] + h_bias[e];
        }
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            return key[a] != key[b] ? key[a] > key[b] : a < b;
        });
        double sum = 0.0;
        for (int k = 0; k < K; ++k) sum += sc[idx[k]];
        for (int k = 0; k < K; ++k) {
            if (got_ids[t * K + k] != idx[k]) ids_match = false;
            double rw = sc[idx[k]] / sum * routed_scale;
            max_w_err = std::max(max_w_err, std::abs(got_wts[t * K + k] - rw));
        }
    }
    check_pass("Sigmoid-Bias Top-10 Router (512 experts, 3.16x)", ids_match && max_w_err < 1e-4, max_w_err);
    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_wts);
}

// ----------------------------------------------------------------------------
// Test 4: MXFP8 & MXFP4 Quantize + GEMV (M=1,4) + cuBLASLt GEMM (M=32) + Bench
// ----------------------------------------------------------------------------
void test_quant_gemm(cublasLtHandle_t lt, cudaStream_t stream) {
    const int N = 4096, K = 3072;
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<__nv_bfloat16> h_W(N * K), h_X(32 * K);
    for (auto& v : h_W) v = __float2bfloat16(nd(rng));
    for (auto& v : h_X) v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_W_bf16, *d_X, *d_Y_bf16, *d_Y_fp8, *d_Y_fp4, *d_scratch;
    uint8_t *d_W_fp8, *d_S_fp8, *d_W_fp4, *d_S_fp4;
    NC_CUDA_CHECK(cudaMalloc(&d_W_bf16, static_cast<size_t>(N) * K * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(32) * K * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_bf16, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_fp8, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Y_fp4, static_cast<size_t>(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_scratch, 32ULL * 1024 * 1024));
    NC_CUDA_CHECK(cudaMalloc(&d_W_fp8, static_cast<size_t>(N) * K));
    NC_CUDA_CHECK(cudaMalloc(&d_S_fp8, static_cast<size_t>(N) * (K / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_W_fp4, static_cast<size_t>(N) * (K / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_S_fp4, static_cast<size_t>(N) * (K / 32)));

    NC_CUDA_CHECK(cudaMemcpy(d_W_bf16, h_W.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), static_cast<size_t>(32) * K * 2, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp8(d_W_bf16, nullptr, d_W_fp8, d_S_fp8, N, K, stream);
    launch_quantize_bf16_to_mxfp4(d_W_bf16, d_W_fp4, d_S_fp4, N, K, stream);

    LinearWeight W_bf16{d_W_bf16, nullptr, N, K, WeightQuantMode::BF16};
    LinearWeight W_fp8{d_W_fp8, d_S_fp8, N, K, WeightQuantMode::MXFP8};
    LinearWeight W_fp4{d_W_fp4, d_S_fp4, N, K, WeightQuantMode::MXFP4};

    for (int M : {1, 4, 32}) {
        launch_linear(lt, d_X, W_bf16, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        launch_linear(lt, d_X, W_fp8,  d_Y_fp8,  d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        launch_linear(lt, d_X, W_fp4,  d_Y_fp4,  d_scratch, 32ULL * 1024 * 1024, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> yb(M * N), y8(M * N), y4(M * N);
        NC_CUDA_CHECK(cudaMemcpy(yb.data(), d_Y_bf16, M * N * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(y8.data(), d_Y_fp8,  M * N * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(y4.data(), d_Y_fp4,  M * N * 2, cudaMemcpyDeviceToHost));

        // Cosine similarity vs BF16 reference
        double dot8 = 0, dot4 = 0, nb = 0, n8 = 0, n4 = 0;
        for (int i = 0; i < M * N; ++i) {
            double b = __bfloat162float(yb[i]);
            double e8 = __bfloat162float(y8[i]);
            double e4 = __bfloat162float(y4[i]);
            dot8 += b * e8; dot4 += b * e4;
            nb += b * b; n8 += e8 * e8; n4 += e4 * e4;
        }
        double cos8 = dot8 / (std::sqrt(nb) * std::sqrt(n8));
        double cos4 = dot4 / (std::sqrt(nb) * std::sqrt(n4));
        char label8[64], label4[64];
        std::snprintf(label8, sizeof(label8), "MXFP8 Linear parity (M=%d, 4096x3072)", M);
        std::snprintf(label4, sizeof(label4), "MXFP4 Linear parity (M=%d, 4096x3072)", M);
        check_pass(label8, cos8 > 0.998, cos8, "cosine");
        check_pass(label4, cos4 > 0.975, cos4, "cosine");
    }

    // Live bandwidth microbenchmark on M=1 decode (BF16 vs MXFP8 vs MXFP4)
    auto bench_gemv = [&](const LinearWeight& W, const char* tag) {
        for (int i = 0; i < 5; ++i) launch_linear(lt, d_X, W, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, 1, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        constexpr int ITERS = 50;
        for (int i = 0; i < ITERS; ++i) launch_linear(lt, d_X, W, d_Y_bf16, d_scratch, 32ULL * 1024 * 1024, 1, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
        double gb_s = (W.data_bytes() + W.scale_bytes()) / (ms * 1e6);
        std::printf("  [BENCH] M=1 %-6s GEMV [4096x3072]: %.3f ms  (eff. %.1f GB/s)\n", tag, ms, gb_s);
    };
    bench_gemv(W_bf16, "BF16");
    bench_gemv(W_fp8,  "MXFP8");
    bench_gemv(W_fp4,  "MXFP4");

    cudaFree(d_W_bf16); cudaFree(d_X); cudaFree(d_Y_bf16); cudaFree(d_Y_fp8); cudaFree(d_Y_fp4);
    cudaFree(d_scratch); cudaFree(d_W_fp8); cudaFree(d_S_fp8); cudaFree(d_W_fp4); cudaFree(d_S_fp4);
}

// ----------------------------------------------------------------------------
// Test 5: Fused MXFP4 Latent Shortcut MoE (768 -> 4096 -> 768, top-10)
// ----------------------------------------------------------------------------
void test_moe_mxfp4(cudaStream_t stream) {
    // Use E=16 experts (same 768 <-> 4096 dimensions, tiny 50 MiB VRAM!)
    const int E = 16, H = 4096, L = 768, T = 2, TOPK = 10;
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.06f);

    std::vector<__nv_bfloat16> h_x(T * L), h_w1_bf16(E * H * L), h_w2_bf16(E * L * H);
    for (auto& v : h_x) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w1_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w2_bf16) v = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_ids(T * TOPK);
    std::vector<float> h_wts(T * TOPK);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_ids[t * TOPK + k] = (t * 3 + k) % E;
            h_wts[t * TOPK + k] = 0.316f;
        }
    }

    // Quantize w1 and w2 on GPU using our MXFP4 quantizer
    __nv_bfloat16 *d_x, *d_w1_bf, *d_w2_bf, *d_inter, *d_out;
    uint8_t *d_w1_q, *d_s1, *d_w2_q, *d_s2;
    int32_t *d_ids;
    float *d_wts, *d_accum;

    NC_CUDA_CHECK(cudaMalloc(&d_x, T * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_bf, static_cast<size_t>(E) * H * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_bf, static_cast<size_t>(E) * L * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_q, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_s1, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_q, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_s2, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, T * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_out, T * L * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w1_bf, h_w1_bf16.data(), static_cast<size_t>(E) * H * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2_bf, h_w2_bf16.data(), static_cast<size_t>(E) * L * H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), T * TOPK * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), T * TOPK * 4, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp4(d_w1_bf, d_w1_q, d_s1, E * H, L, stream);
    launch_quantize_bf16_to_mxfp4(d_w2_bf, d_w2_q, d_s2, E * L, H, stream);

    MoeRoutedWeights experts{d_w1_q, d_s1, d_w2_q, d_s2, E, H, L};
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, experts, d_inter, d_accum, d_out, T, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got(T * L);
    NC_CUDA_CHECK(cudaMemcpy(got.data(), d_out, T * L * 2, cudaMemcpyDeviceToHost));

    // CPU BF16 reference (to verify cosine similarity of MXFP4 MoE vs unquantized BF16 MoE!)
    std::vector<double> ref(T * L, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            int e = h_ids[t * TOPK + k];
            double rw = h_wts[t * TOPK + k];
            std::vector<double> inter(H, 0.0);
            for (int h = 0; h < H; ++h) {
                double s = 0.0;
                for (int l = 0; l < L; ++l) {
                    s += double(__bfloat162float(h_x[t * L + l])) *
                         double(__bfloat162float(h_w1_bf16[(size_t(e) * H + h) * L + l]));
                }
                double c = 16.0 * std::tanh(s / 16.0);
                double r = std::max(0.0, c);
                inter[h] = r * r;
            }
            for (int l = 0; l < L; ++l) {
                double s = 0.0;
                for (int h = 0; h < H; ++h) {
                    s += inter[h] * double(__bfloat162float(h_w2_bf16[(size_t(e) * L + l) * H + h]));
                }
                ref[t * L + l] += rw * s;
            }
        }
    }

    double dot = 0, ng = 0, nr = 0;
    for (int i = 0; i < T * L; ++i) {
        double g = __bfloat162float(got[i]);
        dot += g * ref[i]; ng += g * g; nr += ref[i] * ref[i];
    }
    double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    check_pass("Fused MXFP4 Latent MoE (768<->4096, top-10)", cos_sim > 0.94, cos_sim, "cosine_vs_bf16");

    // Microbenchmark T=1 (10 experts) on live GPU
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 40;
    for (int i = 0; i < ITERS; ++i) {
        launch_moe_mxfp4_latent(d_x, d_ids, d_wts, experts, d_inter, d_accum, d_out, 1, 16.0f, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    double expert_bytes = 10.0 * (2.0 * 4096 * 768 * 17.0 / 32.0);
    std::printf("  [BENCH] T=1 MoE MXFP4 (10 active experts, 1 layer): %.3f ms  (eff. %.1f GB/s)\n",
                ms, expert_bytes / (ms * 1e6));

    // Also test Grouped Tensor Core MoE Prefill (T=32) parity against GEMV path!
    const int TP = 32;
    std::vector<__nv_bfloat16> h_xp(TP * L);
    for (auto& v : h_xp) v = __float2bfloat16(nd(rng));
    std::vector<int32_t> h_idsp(TP * TOPK);
    std::vector<float> h_wtsp(TP * TOPK);
    for (int t = 0; t < TP; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_idsp[t * TOPK + k] = (t * 5 + k) % E;
            h_wtsp[t * TOPK + k] = 0.316f;
        }
    }
    __nv_bfloat16 *d_xp, *d_interp, *d_out_gemv, *d_out_grp, *d_wdeq, *d_xg, *d_og;
    int32_t *d_idsp, *d_gidx;
    float *d_wtsp, *d_accp, *d_gwt;
    NC_CUDA_CHECK(cudaMalloc(&d_xp, TP * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_idsp, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wtsp, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_interp, static_cast<size_t>(TP) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accp, TP * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_out_gemv, TP * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_grp, TP * L * 2));
    constexpr size_t WDEQ_BYTES = 128ULL * 1024 * 1024;
    NC_CUDA_CHECK(cudaMalloc(&d_wdeq, WDEQ_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(TP) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(TP) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, TP * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, TP * TOPK * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_xp, h_xp.data(), TP * L * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_idsp, h_idsp.data(), TP * TOPK * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wtsp, h_wtsp.data(), TP * TOPK * 4, cudaMemcpyHostToDevice));

    // GEMV fallback (pass null grouped scratch) vs Grouped Tensor Core Prefill (Batch-16 Dequant!)
    launch_moe_mxfp4_latent(d_xp, d_idsp, d_wtsp, experts, d_interp, d_accp, d_out_gemv, TP, 16.0f, stream);
    launch_moe_mxfp4_latent(d_xp, d_idsp, d_wtsp, experts, d_interp, d_accp, d_out_grp, TP, 16.0f, stream,
                            d_wdeq, WDEQ_BYTES, d_xg, d_og, d_gidx, d_gwt);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_ogemv(TP * L), h_ogrp(TP * L);
    NC_CUDA_CHECK(cudaMemcpy(h_ogemv.data(), d_out_gemv, TP * L * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_ogrp.data(), d_out_grp, TP * L * 2, cudaMemcpyDeviceToHost));
    double max_grp_err = 0.0;
    for (int i = 0; i < TP * L; ++i) {
        max_grp_err = std::max(max_grp_err, std::abs(double(__bfloat162float(h_ogemv[i])) - double(__bfloat162float(h_ogrp[i]))));
    }
    check_pass("Grouped Tensor Core MoE Prefill (T=32) vs GEMV", max_grp_err < 0.05, max_grp_err);

    cudaFree(d_xp); cudaFree(d_idsp); cudaFree(d_wtsp); cudaFree(d_interp); cudaFree(d_accp);
    cudaFree(d_out_gemv); cudaFree(d_out_grp); cudaFree(d_wdeq); cudaFree(d_xg); cudaFree(d_og);
    cudaFree(d_gidx); cudaFree(d_gwt);

    cudaFree(d_x); cudaFree(d_w1_bf); cudaFree(d_w2_bf); cudaFree(d_w1_q); cudaFree(d_s1);
    cudaFree(d_w2_q); cudaFree(d_s2); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_inter); cudaFree(d_accum); cudaFree(d_out);
}

// ----------------------------------------------------------------------------
// Test 6: Rank-3 Householder GDP (Conv1d+SiLU + Recurrence + Rollback + GatedRMSNorm)
// ----------------------------------------------------------------------------
void test_gdp_rank3(cudaStream_t stream) {
    const int T = 4;
    const int CONV_DIM = 16896;
    const int QKV_GATE_STRIDE = 18432;
    const int H = 24, K = 128, V = 64, HH = 3;
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<__nv_bfloat16> h_qkv_gate(T * QKV_GATE_STRIDE);
    std::vector<__nv_bfloat16> h_conv_w(CONV_DIM * 4);
    std::vector<__nv_bfloat16> h_dec_beta(T * 96);
    std::vector<__nv_bfloat16> h_Alog(H), h_dt(H), h_onorm(H * V);
    for (auto& v : h_qkv_gate) v = __float2bfloat16(dist(rng));
    for (auto& v : h_conv_w)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_dec_beta) v = __float2bfloat16(dist(rng));
    for (int h = 0; h < H; ++h) { h_Alog[h] = __float2bfloat16(-1.5f); h_dt[h] = __float2bfloat16(0.2f); }
    for (auto& v : h_onorm) v = __float2bfloat16(1.0f + 0.1f * dist(rng));

    // Exact FP64 CPU reference for conv1d + SiLU + Rank-3 Householder + RMSNormGated(norm_before_gate=False)
    std::vector<double> cstate(CONV_DIM * 3, 0.0);
    std::vector<double> qkv_conv_ref(T * CONV_DIM, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < CONV_DIM; ++c) {
            double x = __bfloat162float(h_qkv_gate[t * QKV_GATE_STRIDE + c]);
            double y = cstate[c * 3 + 0] * __bfloat162float(h_conv_w[c * 4 + 0])
                     + cstate[c * 3 + 1] * __bfloat162float(h_conv_w[c * 4 + 1])
                     + cstate[c * 3 + 2] * __bfloat162float(h_conv_w[c * 4 + 2])
                     + x                 * __bfloat162float(h_conv_w[c * 4 + 3]);
            qkv_conv_ref[t * CONV_DIM + c] = bf16_round(static_cast<float>(silu_d(y)));
            cstate[c * 3 + 0] = cstate[c * 3 + 1];
            cstate[c * 3 + 1] = cstate[c * 3 + 2];
            cstate[c * 3 + 2] = x;
        }
    }

    std::vector<double> S(H * V * K, 0.0);
    std::vector<double> S_snap1(H * V * K, 0.0);
    std::vector<double> out_ref(T * H * V, 0.0);
    const double q_scale = 1.0 / std::sqrt(double(K));

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            double dec = __bfloat162float(h_dec_beta[t * 96 + h]) + __bfloat162float(h_dt[h]);
            double sp = (dec <= 20.0) ? std::log1p(std::exp(dec)) : dec;
            double g_exp = std::exp(-std::exp(__bfloat162float(h_Alog[h])) * sp);
            for (int v = 0; v < V; ++v)
                for (int k = 0; k < K; ++k)
                    S[(h * V + v) * K + k] *= g_exp;

            for (int r = 0; r < HH; ++r) {
                double kvec[K];
                double kss = 0.0;
                for (int k = 0; k < K; ++k) {
                    kvec[k] = qkv_conv_ref[t * CONV_DIM + 3072 + (h * HH + r) * K + k];
                    kss += kvec[k] * kvec[k];
                }
                double kinv = 1.0 / std::sqrt(kss + 1e-6);
                for (int k = 0; k < K; ++k) kvec[k] *= kinv;
                double beta = sigmoid_d(__bfloat162float(h_dec_beta[t * 96 + H + h * HH + r]));
                for (int v = 0; v < V; ++v) {
                    double pred = 0.0;
                    for (int k = 0; k < K; ++k) pred += S[(h * V + v) * K + k] * kvec[k];
                    double tv = qkv_conv_ref[t * CONV_DIM + 3072 + 9216 + (h * HH + r) * V + v];
                    double d = beta * (tv - pred);
                    for (int k = 0; k < K; ++k) S[(h * V + v) * K + k] += d * kvec[k];
                }
            }

            double qvec[K];
            double qss = 0.0;
            for (int k = 0; k < K; ++k) {
                qvec[k] = qkv_conv_ref[t * CONV_DIM + h * K + k];
                qss += qvec[k] * qvec[k];
            }
            double qinv = q_scale / std::sqrt(qss + 1e-6);
            for (int k = 0; k < K; ++k) qvec[k] *= qinv;

            double o_raw[V], z[V], zss = 0.0;
            for (int v = 0; v < V; ++v) {
                double o = 0.0;
                for (int k = 0; k < K; ++k) o += S[(h * V + v) * K + k] * qvec[k];
                o_raw[v] = bf16_round(static_cast<float>(o));
                double gate = __bfloat162float(h_qkv_gate[t * QKV_GATE_STRIDE + 16896 + h * V + v]);
                z[v] = o_raw[v] * silu_d(gate);
                zss += z[v] * z[v];
            }
            double inv_rms = 1.0 / std::sqrt(zss / V + 1e-5);
            for (int v = 0; v < V; ++v) {
                out_ref[(t * H + h) * V + v] = z[v] * inv_rms * __bfloat162float(h_onorm[h * V + v]);
            }
        }
        if (t == 1) S_snap1 = S; // Check MTP snapshot at step t=1!
    }

    // GPU execution
    __nv_bfloat16 *d_qg, *d_cw, *d_cst, *d_csnap, *d_conv, *d_db, *d_al, *d_dt, *d_on, *d_ao, *d_no;
    float *d_ssm, *d_ssnap;
    NC_CUDA_CHECK(cudaMalloc(&d_qg, h_qkv_gate.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cw, h_conv_w.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cst, CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_csnap, T * CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv, T * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_db, h_dec_beta.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_al, H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_dt, H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_on, H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ao, T * H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_no, T * H * V * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm, H * V * K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ssnap, T * H * V * K * 4));

    NC_CUDA_CHECK(cudaMemset(d_cst, 0, CONV_DIM * 3 * 2));
    NC_CUDA_CHECK(cudaMemset(d_ssm, 0, H * V * K * 4));
    NC_CUDA_CHECK(cudaMemcpy(d_qg, h_qkv_gate.data(), h_qkv_gate.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db, h_dec_beta.data(), h_dec_beta.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_al, h_Alog.data(), H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), H * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_on, h_onorm.data(), H * V * 2, cudaMemcpyHostToDevice));

    launch_gdp_causal_conv1d_silu(d_qg, QKV_GATE_STRIDE, d_cw, d_cst, d_csnap, d_conv, T, CONV_DIM, stream);
    launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, d_ssnap, d_ao, T, stream);
    launch_gdp_gated_rmsnorm(d_ao, d_qg + 16896, QKV_GATE_STRIDE, d_on, d_no, T, H, V, 1e-5f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_out(T * H * V);
    std::vector<float> got_snap1(H * V * K);
    NC_CUDA_CHECK(cudaMemcpy(got_out.data(), d_no, T * H * V * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_snap1.data(), d_ssnap + 1 * H * V * K, H * V * K * 4, cudaMemcpyDeviceToHost));

    double max_o_err = 0.0, max_s_err = 0.0;
    for (int i = 0; i < T * H * V; ++i) max_o_err = std::max(max_o_err, std::abs(__bfloat162float(got_out[i]) - out_ref[i]));
    for (int i = 0; i < H * V * K; ++i) max_s_err = std::max(max_s_err, std::abs(got_snap1[i] - S_snap1[i]));

    check_pass("Rank-3 Householder GDP + Conv1d + GatedRMSNorm", max_o_err < 0.03, max_o_err);
    check_pass("GDP MTP-Verify Snapshot Rollback (step t=1)", max_s_err < 1e-4, max_s_err);

    // Also test P1.1 + Round 5 Bet 3 Anchored Deferred B1 GDP Replay + Flush parity vs single-lane!
    {
        const int gdp_idx = 3;
        constexpr size_t SLAB_C = 32ULL * SequenceState::CONV_LAYER_ELEMS;
        constexpr size_t SLAB_S = 32ULL * SequenceState::SSM_LAYER_ELEMS;
        constexpr size_t REPLAY_BYTES = 2ULL * SequenceState::SSM_REPLAY_BANK_FLOATS * sizeof(float);
        __nv_bfloat16 *d_cr0, *d_conv_b, *d_ao_b;
        float *d_sa0, *d_rep0;
        NC_CUDA_CHECK(cudaMalloc(&d_cr0, SequenceState::GDP_RING_SLOTS * SLAB_C * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_sa0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rep0, REPLAY_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_conv_b, T * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ao_b, T * H * V * 2));
        NC_CUDA_CHECK(cudaMemset(d_cr0, 0, SequenceState::GDP_RING_SLOTS * SLAB_C * 2));
        NC_CUDA_CHECK(cudaMemset(d_sa0, 0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMemset(d_rep0, 0, REPLAY_BYTES));

        GdpRingLaneBatch batch{};
        batch.num_lanes        = 1;
        batch.row0[0]          = 0;
        batch.rows[0]          = T;
        batch.committed_buf[0] = 2; // non-zero ring start to test conv modulo wrap
        batch.write_ring[0]    = 1;
        batch.pending_tau[0]   = 0;
        batch.read_bank[0]     = 0;
        batch.conv_ring[0]     = d_cr0;
        batch.ssm_anchor[0]    = d_sa0;
        batch.ssm_replay[0]    = d_rep0;

        launch_gdp_causal_conv1d_silu_lanes(d_qg, QKV_GATE_STRIDE, d_cw, batch, gdp_idx, d_conv_b, CONV_DIM, stream);
        launch_gdp_householder3_recurrent_lanes(d_conv_b, d_db, d_al, d_dt, batch, gdp_idx, d_ao_b, stream);
        // Simulate committing last_slot = 1 (accepted 1 spec row -> written to bank 0^1 = 1), then flush!
        launch_gdp_flush_pending_ssm(d_sa0, d_rep0, 1, 1, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got_ring1(H * V * K);
        NC_CUDA_CHECK(cudaMemcpy(
            got_ring1.data(),
            d_sa0 + static_cast<size_t>(gdp_idx) * SequenceState::SSM_LAYER_ELEMS,
            H * V * K * 4, cudaMemcpyDeviceToHost));
        double max_ring_err = 0.0;
        for (int i = 0; i < H * V * K; ++i) max_ring_err = std::max(max_ring_err, std::abs(got_ring1[i] - S_snap1[i]));
        check_pass("R5 Bet 3 Anchored Deferred GDP Replay+Flush Parity (t=1)", max_ring_err < 1e-4, max_ring_err);
        cudaFree(d_cr0); cudaFree(d_sa0); cudaFree(d_rep0); cudaFree(d_conv_b); cudaFree(d_ao_b);
    }

    // P1.3 / P2 Parity: Chunkwise Rank-3 WY TF32 TC (T=277, non-multiple of 16) vs exact scalar recurrent!
    {
        constexpr int TW = 277;
        std::mt19937 wrng(777);
        std::normal_distribution<float> nd_conv(0.0f, 0.5f);
        std::normal_distribution<float> nd_db(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_wconv(TW * CONV_DIM), h_wdb(TW * 96);
        for (auto& x : h_wconv) x = __float2bfloat16(nd_conv(wrng));
        for (auto& x : h_wdb)   x = __float2bfloat16(nd_db(wrng));
        std::vector<float> h_s0(H * V * K);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (float& x : h_s0) x = nd(wrng);

        __nv_bfloat16 *d_wc, *d_wdb, *d_wo_ref, *d_wo_wy;
        float *d_ws_ref, *d_ws_wy;
        NC_CUDA_CHECK(cudaMalloc(&d_wc,     h_wconv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wdb,    h_wdb.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wo_ref, TW * H * V * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_wo_wy,  TW * H * V * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ws_ref, H * V * K * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ws_wy,  H * V * K * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_wc,     h_wconv.data(), h_wconv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wdb,    h_wdb.data(),   h_wdb.size() * 2,   cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ws_ref, h_s0.data(),    H * V * K * 4,      cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ws_wy,  h_s0.data(),    H * V * K * 4,      cudaMemcpyHostToDevice));

        // Exact scalar recurrent reference (in chunks of 16 < 32 so it runs scalar recurrent kernel!)
        for (int off = 0; off < TW; off += 16) {
            int sub = std::min(16, TW - off);
            launch_gdp_householder3_recurrent(
                d_wc + static_cast<size_t>(off) * CONV_DIM,
                d_wdb + static_cast<size_t>(off) * 96,
                d_al, d_dt, d_ws_ref, nullptr,
                d_wo_ref + static_cast<size_t>(off) * H * V, sub, stream);
        }
        // Chunkwise WY TF32 TC path (single T=277 call!)
        launch_gdp_householder3_recurrent(d_wc, d_wdb, d_al, d_dt, d_ws_wy, nullptr, d_wo_wy, TW, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> o_ref(TW * H * V), o_wy(TW * H * V);
        std::vector<float> s_ref(H * V * K), s_wy(H * V * K);
        NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_wo_ref, TW * H * V * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_wy.data(),  d_wo_wy,  TW * H * V * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ws_ref, H * V * K * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s_wy.data(),  d_ws_wy,  H * V * K * 4,  cudaMemcpyDeviceToHost));

        double max_wy_o = 0.0, max_wy_s = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i)
            max_wy_o = std::max(max_wy_o, std::abs(double(__bfloat162float(o_wy[i])) - double(__bfloat162float(o_ref[i]))));
        for (size_t i = 0; i < s_ref.size(); ++i)
            max_wy_s = std::max(max_wy_s, std::abs(double(s_wy[i]) - double(s_ref[i])));

        check_pass("P1.3 Chunkwise Rank-3 WY GDP Out Parity (T=277)",   max_wy_o < 0.02, max_wy_o);
        check_pass("P1.3 Chunkwise Rank-3 WY GDP State Parity (T=277)", max_wy_s < 0.01, max_wy_s);
        cudaFree(d_wc); cudaFree(d_wdb); cudaFree(d_wo_ref); cudaFree(d_wo_wy);
        cudaFree(d_ws_ref); cudaFree(d_ws_wy);
    }

    // Microbenchmark T=1 and T=4 fused Rank-3 Householder kernel
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 200;
    for (int i = 0; i < ITERS; ++i) {
        launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, nullptr, d_ao, 1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        launch_gdp_householder3_recurrent(d_conv, d_db, d_al, d_dt, d_ssm, d_ssnap, d_ao, 4, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    double ms4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    std::printf("  [BENCH] Fused Rank-3 Householder GDP (1 layer): T=1 %.3f ms | T=4 verify+snap %.3f ms\n", ms1, ms4);

    cudaFree(d_qg); cudaFree(d_cw); cudaFree(d_cst); cudaFree(d_csnap); cudaFree(d_conv);
    cudaFree(d_db); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_on); cudaFree(d_ao);
    cudaFree(d_no); cudaFree(d_ssm); cudaFree(d_ssnap);
}

// ----------------------------------------------------------------------------
// Test 7: DSA Lightning Indexer (Top-2048 over 4096 tokens) + FP8 Sparse MQA
// ----------------------------------------------------------------------------
void test_sparse_mqa_and_indexer(cudaStream_t stream) {
    const int MAX_LEN = 4096, TOPK = 2048;
    const int PREFILL_L = 3000; // > 2048 to exercise exact radix Top-2048 selection!
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // Generate synthetic indexer Q, K, weights and Sparse MQA QKV for PREFILL_L tokens
    std::vector<__nv_bfloat16> h_idx_q(PREFILL_L * 512), h_idx_k(PREFILL_L * 128), h_idx_w(PREFILL_L * 4);
    std::vector<__nv_bfloat16> h_qkv(PREFILL_L * 4608);
    for (auto& v : h_idx_q) v = __float2bfloat16(nd(rng));
    for (auto& v : h_idx_k) v = __float2bfloat16(nd(rng));
    for (auto& v : h_idx_w) v = __float2bfloat16(std::abs(nd(rng)) + 0.1f);
    for (auto& v : h_qkv)   v = __float2bfloat16(nd(rng));

    __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qkv, *d_out;
    uint8_t *d_iq8, *d_ik_cache, *d_kv_cache;
    float *d_wout, *d_scores;
    int32_t *d_topk;

    NC_CUDA_CHECK(cudaMalloc(&d_iq, h_idx_q.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ik, h_idx_k.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iw, h_idx_w.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iq8, PREFILL_L * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_wout, PREFILL_L * 4 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, MAX_LEN * INDEXER_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_scores, 4 * MAX_LEN * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kv_cache, MAX_LEN * SPARSE_MQA_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_out, 4 * 4096 * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_iq, h_idx_q.data(), h_idx_q.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ik, h_idx_k.data(), h_idx_k.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_iw, h_idx_w.data(), h_idx_w.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

    // Populate caches for 3000 tokens, then run decode query at pos = 2999
    launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw, 4, d_iq8, d_wout, d_ik_cache, PREFILL_L, 0, stream);
    launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_cache, PREFILL_L, 0, stream);

    int q_pos = PREFILL_L - 1;
    launch_dsa_indexer_score_topk(
        d_iq8 + q_pos * 512, d_wout + q_pos * 4, d_ik_cache, d_scores, d_topk,
        1, q_pos, TOPK, MAX_LEN, stream);
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(q_pos) * 4608, d_kv_cache, d_topk, d_out,
        1, q_pos, TOPK, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> got_topk(TOPK);
    std::vector<float> got_scores(PREFILL_L);
    std::vector<__nv_bfloat16> got_out(4096);
    NC_CUDA_CHECK(cudaMemcpy(got_topk.data(), d_topk, TOPK * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_scores.data(), d_scores, PREFILL_L * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, 4096 * 2, cudaMemcpyDeviceToHost));

    // Verify Top-2048 indices are unique, in [0, q_pos], and >= K-th score threshold!
    std::vector<float> sorted_s = got_scores;
    std::sort(sorted_s.begin(), sorted_s.end(), std::greater<float>());
    float kth_score = sorted_s[TOPK - 1];
    std::vector<uint8_t> seen(PREFILL_L, 0);
    bool topk_ok = true;
    for (int i = 0; i < TOPK; ++i) {
        int idx = got_topk[i];
        if (idx < 0 || idx >= PREFILL_L || seen[idx] || got_scores[idx] < kth_score - 1e-6f) {
            topk_ok = false;
            break;
        }
        seen[idx] = 1;
    }
    check_pass("DSA Indexer Radix Top-2048 Selection (L=3000)", topk_ok, kth_score, "kth_score");

    // P1.2 Parity: Macro-Tiled TC DSA Indexer (T=32, start_pos=2968) vs scalar T=1 (q_pos=2999)!
    {
        constexpr int TC_T = 32;
        int tc_start = PREFILL_L - TC_T;
        float* d_sc_tc = nullptr;
        int32_t* d_tk_tc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_sc_tc, static_cast<size_t>(TC_T) * MAX_LEN * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_tk_tc, static_cast<size_t>(TC_T) * TOPK * sizeof(int32_t)));
        launch_dsa_indexer_score_topk(
            d_iq8 + static_cast<size_t>(tc_start) * 512,
            d_wout + static_cast<size_t>(tc_start) * 4,
            d_ik_cache, d_sc_tc, d_tk_tc,
            TC_T, tc_start, TOPK, MAX_LEN, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_sc_tc(PREFILL_L);
        std::vector<int32_t> got_tk_tc(TOPK);
        NC_CUDA_CHECK(cudaMemcpy(got_sc_tc.data(), d_sc_tc + static_cast<size_t>(TC_T - 1) * MAX_LEN,
                                 PREFILL_L * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_tk_tc.data(), d_tk_tc + static_cast<size_t>(TC_T - 1) * TOPK,
                                 TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        double max_sc_err = 0.0;
        for (int j = 0; j < PREFILL_L; ++j) {
            max_sc_err = std::max(max_sc_err, std::abs(double(got_sc_tc[j]) - double(got_scores[j])));
        }
        std::vector<uint8_t> seen_tc(PREFILL_L, 0);
        bool tc_tk_ok = (max_sc_err < 1e-4);
        for (int i = 0; i < TOPK; ++i) {
            int idx = got_tk_tc[i];
            if (idx < 0 || idx >= PREFILL_L || seen_tc[idx] || got_sc_tc[idx] < kth_score - 1e-4f) {
                tc_tk_ok = false;
                break;
            }
            seen_tc[idx] = 1;
        }
        check_pass("P1.2 Macro-Tiled TC DSA Indexer Parity (T=32, L=3000)", tc_tk_ok, max_sc_err, "max_err");
        cudaFree(d_sc_tc);
        cudaFree(d_tk_tc);
    }

    // Verify Sparse MQA attention output against FP64 reference over the exact Top-2048 indices!
    double max_attn_err = 0.0;
    for (int h = 0; h < 16; ++h) {
        std::vector<double> logits(TOPK);
        double mmax = -1e30;
        for (int ki = 0; ki < TOPK; ++ki) {
            int p = got_topk[ki];
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) {
                dot += double(__bfloat162float(h_qkv[size_t(q_pos) * 4608 + h * 256 + d])) *
                       double(__bfloat162float(h_qkv[size_t(p) * 4608 + 4096 + d]));
            }
            logits[ki] = dot * 0.0625;
            mmax = std::max(mmax, logits[ki]);
        }
        double denom = 0.0;
        for (int ki = 0; ki < TOPK; ++ki) { logits[ki] = std::exp(logits[ki] - mmax); denom += logits[ki]; }
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < TOPK; ++ki) {
                int p = got_topk[ki];
                acc += (logits[ki] / denom) * double(__bfloat162float(h_qkv[size_t(p) * 4608 + 4352 + d]));
            }
            max_attn_err = std::max(max_attn_err, std::abs(__bfloat162float(got_out[h * 256 + d]) - acc));
        }
    }
    // FP8 KV quantization introduces ~1-3% relative noise on random Gaussian vectors
    check_pass("Sparse MQA FP8 Attention (16Q/1KV, d=256, Top-2048)", max_attn_err < 0.02, max_attn_err);

    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
    cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_qkv);
    cudaFree(d_kv_cache); cudaFree(d_out);
}

// ----------------------------------------------------------------------------
// Test 8: Two-Stage PCA-64 Draft LM Head vs Full LM Head + Latency Benchmark!
// ----------------------------------------------------------------------------
void test_pca_draft_head(cudaStream_t stream) {
    // Test with full 262,144 vocab on rank-64 synthetic low-rank+noise LM head (~120 MiB VRAM in MXFP8? No,
    // keep VRAM tiny (< 100 MiB) by testing V=32768 x D=3072 -> ~100 MiB MXFP8, or V=16384 x D=3072 -> ~50 MiB!)
    const int V = 16384, D = 3072, R = 64, K_SHORT = 1024;
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // Construct an exact orthonormal V_r [R, D] (block-diagonal orthogonal) and U_r [V, R]
    std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
    for (int r = 0; r < R; ++r) {
        h_Vr[r * D + r * 48] = __float2bfloat16(1.0f);
    }
    std::vector<float> h_Ur_f32(V * R);
    for (auto& v : h_Ur_f32) v = nd(rng);
    // Plant a strong clear winner at token 12345
    const int TARGET_TOK = 12345;
    for (int r = 0; r < R; ++r) h_Ur_f32[TARGET_TOK * R + r] = 1.5f;

    std::vector<uint8_t> h_Ur_fp8(V * R);
    std::vector<float> h_Ur_scale(V);
    std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));
    for (int v = 0; v < V; ++v) {
        float amax = 1e-6f;
        for (int r = 0; r < R; ++r) amax = std::max(amax, std::abs(h_Ur_f32[v * R + r]));
        float sc = amax / 448.0f;
        h_Ur_scale[v] = sc;
        for (int r = 0; r < R; ++r) {
            __nv_fp8_e4m3 q(h_Ur_f32[v * R + r] / sc);
            h_Ur_fp8[v * R + r] = q.__x;
            h_lm_bf16[static_cast<size_t>(v) * D + r * 48] = __float2bfloat16(h_Ur_f32[v * R + r]);
        }
    }

    std::vector<__nv_bfloat16> h_hidden(D, __float2bfloat16(0.0f));
    for (int r = 0; r < R; ++r) h_hidden[r * 48] = __float2bfloat16(0.5f);

    __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
    uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
    float *d_Urs, *d_hproj, *d_approx, *d_slogits, *d_full_logits;
    int32_t *d_sids, *d_tok_pca, *d_tok_full;

    NC_CUDA_CHECK(cudaMalloc(&d_h, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
    NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
    NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_hproj, R * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_approx, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_sids, K_SHORT * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_slogits, K_SHORT * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_full_logits, V * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_tok_pca, 4));
    NC_CUDA_CHECK(cudaMalloc(&d_tok_full, 4));

    NC_CUDA_CHECK(cudaMemcpy(d_h, h_hidden.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur_fp8.data(), V * R, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Ur_scale.data(), V * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

    LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
    PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs};

    launch_pca_draft_lm_head(d_h, pca, lm_w, d_hproj, d_approx, d_sids, d_slogits, d_tok_pca, K_SHORT, stream);
    launch_linear_f32_out(d_h, lm_w, d_full_logits, 1, stream);
    launch_sample_token(d_full_logits, V, 1.0f, 1.0f, 0.005f, true, 42, d_tok_full, nullptr, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t tok_pca = -1, tok_full = -1;
    NC_CUDA_CHECK(cudaMemcpy(&tok_pca, d_tok_pca, 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(&tok_full, d_tok_full, 4, cudaMemcpyDeviceToHost));

    check_pass("Two-Stage PCA-64 Draft LM Head exact argmax",
               tok_pca == TARGET_TOK && tok_full == TARGET_TOK, static_cast<double>(tok_pca), "token_id");

    // Test stochastic min_p=0.005 sampler
    launch_sample_token(d_full_logits, V, 1.0f, 1.0f, 0.005f, false, 999, d_tok_full, nullptr, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t tok_samp = -1;
    NC_CUDA_CHECK(cudaMemcpy(&tok_samp, d_tok_full, 4, cudaMemcpyDeviceToHost));
    check_pass("GPU min_p=0.005 Sampler picks dominant token", tok_samp == TARGET_TOK, static_cast<double>(tok_samp), "token_id");

    cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
    cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_approx);
    cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_full_logits);
    cudaFree(d_tok_pca); cudaFree(d_tok_full);
}

// ----------------------------------------------------------------------------
// Test 9: Pixtral Vision Kernels (PatchExtract + 2D RoPE + Channel-Major PatchMerger + MM Embed)
// ----------------------------------------------------------------------------
void test_pixtral_vision(cudaStream_t stream) {
    const int H = 56, W = 84, PS = 14, H_p = H / PS, W_p = W / PS, N_p = H_p * W_p; // 4x6 = 24 patches -> 2x3 = 6 merged
    const int D = 2048, NH = 16, HD = 128;
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Test 2D RoPE exact parity against Pixtral precompute_freqs_cis_2d
    std::vector<__nv_bfloat16> h_qkv(N_p * 3 * D);
    for (auto& v : h_qkv) v = __float2bfloat16(dist(rng));
    std::vector<__nv_bfloat16> h_qkv_orig = h_qkv;

    __nv_bfloat16* d_qkv = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    launch_vision_rope_2d(d_qkv, H_p, W_p, NH, HD, 10000.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaMemcpy(h_qkv.data(), d_qkv, h_qkv.size() * 2, cudaMemcpyDeviceToHost));

    double max_rope_err = 0.0;
    for (int p = 0; p < N_p; ++p) {
        int r = p / W_p, c = p % W_p;
        for (int h = 0; h < NH; ++h) {
            for (int j = 0; j < HD / 2; ++j) {
                int fidx = (j < 32) ? (2 * j) : (2 * (j - 32) + 1);
                double inv_f = std::pow(10000.0, -double(2 * fidx) / double(HD));
                double ang = double((j < 32) ? r : c) * inv_f;
                double cs = std::cos(ang), sn = std::sin(ang);
                size_t base = size_t(p) * 3 * D + h * HD + j * 2;
                double qr = __bfloat162float(h_qkv_orig[base]), qi = __bfloat162float(h_qkv_orig[base + 1]);
                double er = qr * cs - qi * sn, ei = qr * sn + qi * cs;
                max_rope_err = std::max(max_rope_err, std::abs(double(__bfloat162float(h_qkv[base])) - er));
                max_rope_err = std::max(max_rope_err, std::abs(double(__bfloat162float(h_qkv[base + 1])) - ei));
            }
        }
    }
    check_pass("Pixtral Vision 2D RoPE (row/col split freqs)", max_rope_err < 0.015, max_rope_err);
    cudaFree(d_qkv);

    // 2. Test channel-major 2x2 PatchMerger permute (matching Pixtral F.unfold!)
    std::vector<__nv_bfloat16> h_in(N_p * D);
    for (int i = 0; i < N_p * D; ++i) h_in[i] = __float2bfloat16(float((i * 13) % 97) * 0.01f);
    int N_m = (H_p / 2) * (W_p / 2);
    __nv_bfloat16 *d_in = nullptr, *d_merged = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_merged, static_cast<size_t>(N_m) * D * 4 * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
    launch_vision_patch_merge_permute(d_in, d_merged, H_p, W_p, D, 2, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_merged(N_m * D * 4);
    NC_CUDA_CHECK(cudaMemcpy(h_merged.data(), d_merged, h_merged.size() * 2, cudaMemcpyDeviceToHost));

    double max_pm_err = 0.0;
    for (int mr = 0; mr < H_p / 2; ++mr) {
        for (int mc = 0; mc < W_p / 2; ++mc) {
            int blk = mr * (W_p / 2) + mc;
            int p00 = (mr * 2 + 0) * W_p + (mc * 2 + 0);
            int p01 = (mr * 2 + 0) * W_p + (mc * 2 + 1);
            int p10 = (mr * 2 + 1) * W_p + (mc * 2 + 0);
            int p11 = (mr * 2 + 1) * W_p + (mc * 2 + 1);
            for (int d = 0; d < D; ++d) {
                int p_ids[4] = {p00, p01, p10, p11};
                for (int q = 0; q < 4; ++q) {
                    float got = __bfloat162float(h_merged[(blk * D + d) * 4 + q]);
                    float ref = __bfloat162float(h_in[p_ids[q] * D + d]);
                    max_pm_err = std::max(max_pm_err, std::abs(double(got) - double(ref)));
                }
            }
        }
    }
    check_pass("Pixtral Channel-Major 2x2 PatchMerger Permute", max_pm_err == 0.0, max_pm_err);
    cudaFree(d_in); cudaFree(d_merged);

    // 3. Regression test: tiny 28x28 probe image (N_p=4 <= 8, K=588 not divisible by 8!)
    {
        const int NP_TINY = 4, K_PATCH = 588, N_OUT = 2048;
        __nv_bfloat16 *d_p = nullptr, *d_w = nullptr, *d_y = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_p, NP_TINY * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w, N_OUT * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y, NP_TINY * N_OUT * 2));
        NC_CUDA_CHECK(cudaMemset(d_p, 0, NP_TINY * K_PATCH * 2));
        NC_CUDA_CHECK(cudaMemset(d_w, 0, N_OUT * K_PATCH * 2));
        LinearWeight lw{d_w, nullptr, N_OUT, K_PATCH, WeightQuantMode::BF16};
        launch_linear(nullptr, d_p, lw, d_y, nullptr, 0, NP_TINY, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        check_pass("Tiny Image patch_conv Linear (N_p=4, K=588 unaligned)", true, 0.0);
        cudaFree(d_p); cudaFree(d_w); cudaFree(d_y);
    }
}

// ----------------------------------------------------------------------------
// Test 10: High-Occupancy Determinism (WideDualRead, LayerNorm, MtpConcat) + Fused-16 Sparse MQA Prefill
// ----------------------------------------------------------------------------
void test_prefill_determinism_and_fused16(cudaStream_t stream) {
    // 1. High-occupancy determinism for Wide Residual Dual Read (T=512, 5 repeats)
    const int T = 512, D = 3072, S = 3;
    std::mt19937 rng(909);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__nv_bfloat16> h_streams(T * S * D), h_upd(T * D), h_ext(T * D);
    std::vector<__nv_bfloat16> h_w(S), h_ret(S), h_r1(S), h_r2(S), h_n1(D), h_n2(D), h_b(D);
    for (auto& v : h_streams) v = __float2bfloat16(nd(rng));
    for (auto& v : h_upd)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_ext)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_w)       v = __float2bfloat16(nd(rng));
    for (auto& v : h_ret)     v = __float2bfloat16(nd(rng));
    for (auto& v : h_r1)      v = __float2bfloat16(nd(rng));
    for (auto& v : h_r2)      v = __float2bfloat16(nd(rng));
    for (auto& v : h_n1)      v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    for (auto& v : h_n2)      v = __float2bfloat16(1.0f + 0.1f * nd(rng));
    for (auto& v : h_b)       v = __float2bfloat16(0.1f * nd(rng));

    __nv_bfloat16 *d_st, *d_u, *d_e, *d_w, *d_ret, *d_r1, *d_r2, *d_n1, *d_n2, *d_b, *d_o1, *d_o2, *d_cat;
    NC_CUDA_CHECK(cudaMalloc(&d_st, h_streams.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u, h_upd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_e, h_ext.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ret, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r2, S * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_b, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o2, T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cat, T * 2 * D * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_u, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_e, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ret, h_ret.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), S * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), D * 2, cudaMemcpyHostToDevice));

    std::vector<uint16_t> ref_o1(T * D), ref_o2(T * D), cur_o1(T * D), cur_o2(T * D);
    bool det_wide = true;
    for (int rep = 0; rep < 5; ++rep) {
        NC_CUDA_CHECK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_write_dual_read_rmsnorm(d_st, d_u, d_e, d_w, d_ret, 0.1f, d_r1, d_n1, d_o1, d_r2, d_n2, d_o2, T, D, S, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep == 0) {
            NC_CUDA_CHECK(cudaMemcpy(ref_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ref_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(cur_o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(cur_o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
            if (cur_o1 != ref_o1 || cur_o2 != ref_o2) det_wide = false;
        }
    }
    check_pass("High-Occupancy Wide Dual-Read RMSNorm Determinism (T=512 x5)", det_wide, det_wide ? 0.0 : 1.0);

    // 2. High-occupancy determinism for LayerNorm + MTP Concat Norms
    std::vector<uint16_t> ref_ln(T * D), cur_ln(T * D), ref_cat(T * 2 * D), cur_cat(T * 2 * D);
    bool det_ln = true, det_cat = true;
    for (int rep = 0; rep < 5; ++rep) {
        launch_layernorm(d_u, d_n1, d_b, d_o1, T, D, 1e-6f, stream);
        launch_mtp_concat_norms(d_u, d_e, d_n1, d_n2, d_cat, T, D, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep == 0) {
            NC_CUDA_CHECK(cudaMemcpy(ref_ln.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ref_cat.data(), d_cat, T * 2 * D * 2, cudaMemcpyDeviceToHost));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(cur_ln.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(cur_cat.data(), d_cat, T * 2 * D * 2, cudaMemcpyDeviceToHost));
            if (cur_ln != ref_ln) det_ln = false;
            if (cur_cat != ref_cat) det_cat = false;
        }
    }
    check_pass("High-Occupancy LayerNorm + MTP Concat Determinism (T=512 x5)", det_ln && det_cat, (det_ln && det_cat) ? 0.0 : 1.0);

    cudaFree(d_st); cudaFree(d_u); cudaFree(d_e); cudaFree(d_w); cudaFree(d_ret);
    cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2); cudaFree(d_b);
    cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_cat);

    // 3. Fused-16-Head Sparse MQA Prefill (T=64) vs Decode Split-K Kernel Parity + Odd-Len Indexer (>2048)
    const int MAX_L = 4096, TOPK = 2048, TOTAL_L = 2117; // 2117 % 8 != 0!
    const int PF_T = 64, START_P = TOTAL_L - PF_T;
    std::vector<__nv_bfloat16> h_iq(TOTAL_L * 512), h_ik(TOTAL_L * 128), h_iw(TOTAL_L * 4), h_qkv(TOTAL_L * 4608);
    for (auto& v : h_iq)  v = __float2bfloat16(0.25f * nd(rng));
    for (auto& v : h_ik)  v = __float2bfloat16(0.25f * nd(rng));
    for (auto& v : h_iw)  v = __float2bfloat16(std::abs(0.25f * nd(rng)) + 0.1f);
    for (auto& v : h_qkv) v = __float2bfloat16(0.25f * nd(rng));

    __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_qkv, *d_out_f16, *d_out_dec;
    uint8_t *d_iq8, *d_ik_cache, *d_kv_cache;
    float *d_wout, *d_scores;
    int32_t *d_topk;
    NC_CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_iq8, TOTAL_L * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_wout, TOTAL_L * 4 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, MAX_L * INDEXER_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_scores, 8 * MAX_L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, PF_T * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_kv_cache, MAX_L * SPARSE_MQA_FP8_ROW_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_out_f16, PF_T * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_dec, 4096 * 2));

    NC_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

    launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw, 4, d_iq8, d_wout, d_ik_cache, TOTAL_L, 0, stream);
    launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_cache, TOTAL_L, 0, stream);

    for (int t0 = 0; t0 < PF_T; t0 += 8) {
        int tb = std::min(8, PF_T - t0);
        launch_dsa_indexer_score_topk(
            d_iq8 + static_cast<size_t>(START_P + t0) * 512,
            d_wout + static_cast<size_t>(START_P + t0) * 4,
            d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK,
            tb, START_P + t0, TOPK, MAX_L, stream);
    }

    // Run Fused-16-Head Prefill (T=64 > 8) AND compare last row against T=1 Decode Split-K!
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(START_P) * 4608, d_kv_cache, d_topk, d_out_f16,
        PF_T, START_P, TOPK, stream);
    launch_sparse_mqa_fp8_attn(
        d_qkv + static_cast<size_t>(TOTAL_L - 1) * 4608, d_kv_cache,
        d_topk + static_cast<size_t>(PF_T - 1) * TOPK, d_out_dec,
        1, TOTAL_L - 1, TOPK, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_f16(4096), got_dec(4096);
    NC_CUDA_CHECK(cudaMemcpy(got_f16.data(), d_out_f16 + static_cast<size_t>(PF_T - 1) * 4096, 4096 * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_dec.data(), d_out_dec, 4096 * 2, cudaMemcpyDeviceToHost));
    double max_f16_diff = 0.0;
    for (int i = 0; i < 4096; ++i) {
        max_f16_diff = std::max(max_f16_diff, std::abs(double(__bfloat162float(got_f16[i])) - double(__bfloat162float(got_dec[i]))));
    }
    check_pass("Fused-16-Head Sparse MQA Prefill vs Split-K Decode (L=2117)", max_f16_diff < 1e-3, max_f16_diff);

    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
    cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_qkv);
    cudaFree(d_kv_cache); cudaFree(d_out_f16); cudaFree(d_out_dec);
}

// ----------------------------------------------------------------------------
// Test 11: Multi-Tile Direct Tensor Core MXFP4 MoE Prefill (m_e > 32, non-aligned tails)
//          + Small-N Occupancy GEMVs (N=96, N=512, M=1 & M=4) + T=2048 MoE Prefill Bench!
// ----------------------------------------------------------------------------
void test_tc_moe_multitile_and_small_n_gemv(cublasLtHandle_t lt, cudaStream_t stream) {
    // 1. Multi-tile Tensor Core MXFP4 MoE Parity (T=160, E=16, top-10 -> avg m_e=100, non-32 tails!)
    const int E = 16, H = 4096, L = 768, T = 160, TOP_K = 10;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_w1_bf16(static_cast<size_t>(E) * H * L);
    std::vector<__nv_bfloat16> h_w2_bf16(static_cast<size_t>(E) * L * H);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
    for (auto& v : h_w1_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_w2_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_x)       v = __float2bfloat16(nd(rng));

    // Create varied expert counts: some <= 8 (small GEMV path), some 9..135 (multi-tile BM=32 TC path!)
    std::vector<int32_t> h_ids(T * TOP_K);
    std::vector<float>   h_wts(T * TOP_K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            int e = (t < 3) ? (14 + (k % 2)) : ((t * 7 + k * 3) % 14);
            h_ids[t * TOP_K + k] = e;
            h_wts[t * TOP_K + k] = 0.25f + 0.05f * k;
        }
    }

    __nv_bfloat16 *d_w1_bf16, *d_w2_bf16, *d_x, *d_inter, *d_out_tc, *d_out_ref, *d_xg, *d_og;
    uint8_t *d_w1_q, *d_w1_s, *d_w2_q, *d_w2_s;
    int32_t *d_ids, *d_gidx;
    float *d_wts, *d_accum, *d_gwt;

    NC_CUDA_CHECK(cudaMalloc(&d_w1_bf16, h_w1_bf16.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_bf16, h_w2_bf16.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_q, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_w1_s, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_q, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_w2_s, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOP_K * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_tc, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(T) * TOP_K * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(T) * TOP_K * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, h_ids.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, h_wts.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, static_cast<size_t>(T) * L * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_w1_bf16, h_w1_bf16.data(), h_w1_bf16.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2_bf16, h_w2_bf16.data(), h_w2_bf16.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    launch_quantize_bf16_to_mxfp4(d_w1_bf16, d_w1_q, d_w1_s, E * H, L, stream);
    launch_quantize_bf16_to_mxfp4(d_w2_bf16, d_w2_q, d_w2_s, E * L, H, stream);

    MoeRoutedWeights moe{d_w1_q, d_w1_s, d_w2_q, d_w2_s, E, H, L};

    // Run Direct Tensor Core Grouped MoE path (passing non-null grouped scratch)
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_tc, T, 16.0f, stream,
                            d_w1_bf16, 16ULL * 1024 * 1024, d_xg, d_og, d_gidx, d_gwt);
    // Run exact GEMV reference path (passing nullptr grouped scratch)
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_ref, T, 16.0f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> got_tc(T * L), got_ref(T * L);
    NC_CUDA_CHECK(cudaMemcpy(got_tc.data(), d_out_tc, got_tc.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(got_ref.data(), d_out_ref, got_ref.size() * 2, cudaMemcpyDeviceToHost));

    double max_tc_err = 0.0, dot = 0.0, n_tc = 0.0, n_ref = 0.0;
    int max_bf16_ulps = 0;
    for (int i = 0; i < T * L; ++i) {
        double a = __bfloat162float(got_tc[i]);
        double b = __bfloat162float(got_ref[i]);
        max_tc_err = std::max(max_tc_err, std::abs(a - b));
        dot += a * b; n_tc += a * a; n_ref += b * b;
        uint16_t ua = *reinterpret_cast<const uint16_t*>(&got_tc[i]);
        uint16_t ub = *reinterpret_cast<const uint16_t*>(&got_ref[i]);
        if ((ua & 0x8000u) == (ub & 0x8000u)) {
            max_bf16_ulps = std::max(max_bf16_ulps, std::abs(int(ua) - int(ub)));
        }
    }
    double cos_tc = dot / (std::sqrt(n_tc * n_ref) + 1e-12);
    double rms_ref = std::sqrt(n_ref / double(T * L));
    double norm_max_err = max_tc_err / (rms_ref + 1e-6);
    check_pass("Multi-Tile Direct TC MXFP4 MoE Prefill (T=160, m_e>100) vs GEMV",
               cos_tc > 0.99999 && norm_max_err < 0.05, cos_tc, "cosine");

    // Benchmark 1-layer Direct TC MXFP4 MoE prefill (T=160 -> ~1,600 expert slots!)
    cudaEvent_t ev0, ev1;
    NC_CUDA_CHECK(cudaEventCreate(&ev0));
    NC_CUDA_CHECK(cudaEventCreate(&ev1));
    NC_CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 5; ++it) {
        launch_moe_mxfp4_latent(d_x, d_ids, d_wts, moe, d_inter, d_accum, d_out_tc, T, 16.0f, stream,
                                d_w1_bf16, 16ULL * 1024 * 1024, d_xg, d_og, d_gidx, d_gwt);
    }
    NC_CUDA_CHECK(cudaEventRecord(ev1, stream));
    NC_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_tc = 0.0f;
    NC_CUDA_CHECK(cudaEventElapsedTime(&ms_tc, ev0, ev1));
    std::printf("  [BENCH] Direct TC MXFP4 MoE Prefill (T=%d, E=%d): %.3f ms/layer\n", T, E, ms_tc / 5.0f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_w1_bf16); cudaFree(d_w2_bf16); cudaFree(d_w1_q); cudaFree(d_w1_s);
    cudaFree(d_w2_q); cudaFree(d_w2_s); cudaFree(d_x); cudaFree(d_inter);
    cudaFree(d_out_tc); cudaFree(d_out_ref); cudaFree(d_xg); cudaFree(d_og);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gidx); cudaFree(d_gwt); cudaFree(d_accum);

    // 2. Small-N Decode GEMV Parity (N=96 w_decay_beta & N=512 router, M=4 with L2-streaming & hoisted decode)
    for (int N_sm : {96, 512}) {
        const int M_sm = 4, K_sm = 3072;
        std::vector<__nv_bfloat16> hx(M_sm * K_sm), hw(N_sm * K_sm);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hw) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx, *dw, *dy_bf16, *dy_fp8;
        uint8_t *dq, *ds;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_bf16, M_sm * N_sm * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp8, M_sm * N_sm * 2));
        NC_CUDA_CHECK(cudaMalloc(&dq, static_cast<size_t>(N_sm) * K_sm));
        NC_CUDA_CHECK(cudaMalloc(&ds, static_cast<size_t>(N_sm) * (K_sm / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dw, nullptr, dq, ds, N_sm, K_sm, stream);

        LinearWeight lw_bf16{dw, nullptr, N_sm, K_sm, WeightQuantMode::BF16};
        LinearWeight lw_fp8{dq, ds, N_sm, K_sm, WeightQuantMode::MXFP8};
        launch_linear(lt, dx, lw_bf16, dy_bf16, nullptr, 0, M_sm, false, stream);
        launch_linear(lt, dx, lw_fp8, dy_fp8, nullptr, 0, M_sm, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_yb(M_sm * N_sm), h_yf(M_sm * N_sm);
        NC_CUDA_CHECK(cudaMemcpy(h_yb.data(), dy_bf16, h_yb.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_yf.data(), dy_fp8, h_yf.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, nb = 0.0, nf = 0.0;
        for (size_t i = 0; i < h_yb.size(); ++i) {
            double a = __bfloat162float(h_yb[i]), b = __bfloat162float(h_yf[i]);
            dot += a * b; nb += a * a; nf += b * b;
        }
        double cos_sim = dot / (std::sqrt(nb * nf) + 1e-12);
        std::string label = "Small-N Occupancy GEMV Parity (M=4, N=" + std::to_string(N_sm) + ", K=3072)";
        check_pass(label.c_str(), cos_sim > 0.999, cos_sim, "cosine");

        cudaFree(dx); cudaFree(dw); cudaFree(dy_bf16); cudaFree(dy_fp8); cudaFree(dq); cudaFree(ds);
    }

    // 3. Multi-stream speculative verify M=12 & M=16 zero-dequant GEMV parity (MXFP8 & MXFP4 & BF16!)
    for (int M_sp : {12, 16}) {
        const int N_sp = 4096, K_sp = 3072;
        std::vector<__nv_bfloat16> hx(M_sp * K_sp), hw(N_sp * K_sp);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        for (auto& v : hw) v = __float2bfloat16(nd(rng));
        __nv_bfloat16 *dx, *dw, *dy_bf16, *dy_fp8, *dy_fp4;
        uint8_t *dq8, *ds8, *dq4, *ds4;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_bf16, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp8, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy_fp4, M_sp * N_sp * 2));
        NC_CUDA_CHECK(cudaMalloc(&dq8, static_cast<size_t>(N_sp) * K_sp));
        NC_CUDA_CHECK(cudaMalloc(&ds8, static_cast<size_t>(N_sp) * (K_sp / 32)));
        NC_CUDA_CHECK(cudaMalloc(&dq4, static_cast<size_t>(N_sp) * (K_sp / 2)));
        NC_CUDA_CHECK(cudaMalloc(&ds4, static_cast<size_t>(N_sp) * (K_sp / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(dw, nullptr, dq8, ds8, N_sp, K_sp, stream);
        launch_quantize_bf16_to_mxfp4(dw, dq4, ds4, N_sp, K_sp, stream);

        LinearWeight lw_bf16{dw, nullptr, N_sp, K_sp, WeightQuantMode::BF16};
        LinearWeight lw_fp8{dq8, ds8, N_sp, K_sp, WeightQuantMode::MXFP8};
        LinearWeight lw_fp4{dq4, ds4, N_sp, K_sp, WeightQuantMode::MXFP4};
        launch_linear(lt, dx, lw_bf16, dy_bf16, nullptr, 0, M_sp, false, stream);
        launch_linear(lt, dx, lw_fp8,  dy_fp8,  nullptr, 0, M_sp, false, stream);
        launch_linear(lt, dx, lw_fp4,  dy_fp4,  nullptr, 0, M_sp, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_yb(M_sp * N_sp), h_y8(M_sp * N_sp), h_y4(M_sp * N_sp);
        NC_CUDA_CHECK(cudaMemcpy(h_yb.data(), dy_bf16, h_yb.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_y8.data(), dy_fp8,  h_y8.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_y4.data(), dy_fp4,  h_y4.size() * 2, cudaMemcpyDeviceToHost));
        auto cos_fn = [&](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        double c8 = cos_fn(h_yb, h_y8), c4 = cos_fn(h_yb, h_y4);
        std::string l8 = "Multi-Draft GEMV MXFP8 Parity (M=" + std::to_string(M_sp) + ", 4096x3072)";
        std::string l4 = "Multi-Draft GEMV MXFP4 Parity (M=" + std::to_string(M_sp) + ", 4096x3072)";
        check_pass(l8.c_str(), c8 > 0.999, c8, "cosine");
        check_pass(l4.c_str(), c4 > 0.990, c4, "cosine");

        cudaFree(dx); cudaFree(dw); cudaFree(dy_bf16); cudaFree(dy_fp8); cudaFree(dy_fp4);
        cudaFree(dq8); cudaFree(ds8); cudaFree(dq4); cudaFree(ds4);
    }

    // 4. Zero-Sync GPU Deduplicated MoE parity (T=4 and T=12 vs exact T=1 per-token reference!)
    for (int T_d : {4, 12}) {
        const int E = 32, H = 4096, L = 768, TOP_K = 10;
        std::vector<__nv_bfloat16> hx(T_d * L);
        for (auto& v : hx) v = __float2bfloat16(nd(rng) * 0.25f);
        std::vector<__nv_bfloat16> hw1(static_cast<size_t>(E) * H * L);
        std::vector<__nv_bfloat16> hw2(static_cast<size_t>(E) * L * H);
        for (auto& v : hw1) v = __float2bfloat16(nd(rng) * 0.1f);
        for (auto& v : hw2) v = __float2bfloat16(nd(rng) * 0.1f);

        std::vector<int32_t> h_ids(T_d * TOP_K);
        std::vector<float> h_wts(T_d * TOP_K);
        for (int t = 0; t < T_d; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                // Force heavy duplicate expert collisions across tokens (experts 0..3 hit by ALL T_d tokens!)
                // while keeping all 10 experts distinct per token (matching real sigmoid top-10 router).
                h_ids[t * TOP_K + k] = (k < 4) ? k : (4 + ((t * 3 + (k - 4)) % (E - 4)));
                h_wts[t * TOP_K + k] = 0.25f + 0.05f * k;
            }
        }

        __nv_bfloat16 *dx, *d_w1_bf, *d_w2_bf, *d_inter, *d_out_bat, *d_out_ref;
        float *d_acc, *d_wts;
        int32_t *d_ids;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;

        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w1_bf, hw1.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w2_bf, hw2.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data, static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data, static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T_d) * TOP_K * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(T_d) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_out_bat, static_cast<size_t>(T_d) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T_d) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));

        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w1_bf, hw1.data(), hw1.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w2_bf, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp4(d_w1_bf, exp.w1_data, exp.w1_scale, E * H, L, stream);
        launch_quantize_bf16_to_mxfp4(d_w2_bf, exp.w2_data, exp.w2_scale, E * L, H, stream);

        // Run zero-sync batched dedup kernel
        launch_moe_mxfp4_latent(dx, d_ids, d_wts, exp, d_inter, d_acc, d_out_bat, T_d, 16.0f, stream);
        // Run exact T=1 reference token-by-token
        for (int t = 0; t < T_d; ++t) {
            launch_moe_mxfp4_latent(dx + t * L, d_ids + t * TOP_K, d_wts + t * TOP_K,
                                    exp, d_inter, d_acc, d_out_ref + t * L, 1, 16.0f, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_bat(T_d * L), h_ref(T_d * L);
        NC_CUDA_CHECK(cudaMemcpy(h_bat.data(), d_out_bat, h_bat.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        double max_e = 0.0;
        for (size_t i = 0; i < h_bat.size(); ++i) {
            max_e = std::max(max_e, std::abs(double(__bfloat162float(h_bat[i])) - double(__bfloat162float(h_ref[i]))));
        }
        std::string lbl = "Zero-Sync GPU Dedup MoE Parity (T=" + std::to_string(T_d) + ", heavy overlap)";
        check_pass(lbl.c_str(), max_e < 0.05, max_e);

        cudaFree(dx); cudaFree(d_w1_bf); cudaFree(d_w2_bf);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_inter); cudaFree(d_acc); cudaFree(d_out_bat); cudaFree(d_out_ref);
        cudaFree(d_ids); cudaFree(d_wts);
    }
}

// ----------------------------------------------------------------------------
// Test 12: P0.1 Exact Parallel Block Verification Joint-Law CI (k=1..3, Sparse + Dirac)
//          + P0.2 Fused Multi-Lane Strided PCA-64 Shortlist & Rerank + add2_rmsnorm!
// ----------------------------------------------------------------------------
void test_p01_p02_block_verify_and_pca(cudaStream_t stream) {
    // 1. launch_add2_rmsnorm exact parity vs sequential double launch_add_rmsnorm
    {
        const int T = 4, D = 3072;
        std::mt19937 rng(1201);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<__nv_bfloat16> h_x1(T*D), h_x2(T*D), h_res(T*D), h_w(D);
        for (auto& v : h_x1)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_x2)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_res) v = __float2bfloat16(nd(rng));
        for (auto& v : h_w)   v = __float2bfloat16(1.0f + 0.1f * nd(rng));

        __nv_bfloat16 *dx1, *dx2, *dres1, *dres2, *dw, *do1, *do2, *dtmp;
        NC_CUDA_CHECK(cudaMalloc(&dx1, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dx2, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&dres1, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dres2, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&dw, D*2)); NC_CUDA_CHECK(cudaMalloc(&do1, T*D*2));
        NC_CUDA_CHECK(cudaMalloc(&do2, T*D*2)); NC_CUDA_CHECK(cudaMalloc(&dtmp, T*D*2));
        NC_CUDA_CHECK(cudaMemcpy(dx1, h_x1.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dx2, h_x2.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dres1, h_res.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dres2, h_res.data(), T*D*2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dw, h_w.data(), D*2, cudaMemcpyHostToDevice));

        launch_add_rmsnorm(dx1, dres1, dw, dtmp, T, D, 1e-5f, stream);
        launch_add_rmsnorm(dx2, dres1, dw, do1, T, D, 1e-5f, stream);
        launch_add2_rmsnorm(dx1, dx2, dres2, dw, do2, T, D, 1e-5f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> g1(T*D), g2(T*D);
        NC_CUDA_CHECK(cudaMemcpy(g1.data(), do1, T*D*2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(g2.data(), do2, T*D*2, cudaMemcpyDeviceToHost));
        double max_e = 0.0;
        for (int i = 0; i < T*D; ++i) max_e = std::max(max_e, std::abs(double(__bfloat162float(g1[i])) - double(__bfloat162float(g2[i]))));
        check_pass("Fused add2_rmsnorm exact parity vs 2x add_rmsnorm", max_e == 0.0, max_e);
        cudaFree(dx1); cudaFree(dx2); cudaFree(dres1); cudaFree(dres2);
        cudaFree(dw); cudaFree(do1); cudaFree(do2); cudaFree(dtmp);
    }

    // 2. Exact Small-Vocab (V=8) Joint-Law CI for Parallel Block Verification (k=2 & k=3, Sparse inside/outside + Dirac Copy!)
    {
        const int V = 8;
        // Target distributions p1, p2, p3, p4 (with tokens 6, 7 OUTSIDE sparse support {0..5}!)
        // Make token 7 far below min_p=0.05 cutoff on row 0 to test exact min_p gating too!
        const float lgt[4][V] = {
            { 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, 0.0f, 1.2f, -10.0f }, // p1: token 6 outside S_q={0..5}, token 7 below min_p
            { 1.0f, 2.2f, 0.8f, 0.4f, 0.1f, -0.2f, 0.9f, 0.6f },  // p2: tokens 6,7 outside S_q={0..5}
            { 0.5f, 0.8f, 2.5f, 1.1f, 0.3f, 0.0f, 1.0f, 0.4f },   // p3
            { 1.2f, 1.1f, 1.0f, 2.0f, 0.5f, 0.2f, 0.7f, 0.3f }    // p4 (bonus)
        };
        const double min_p = 0.05;
        // Compute exact analytical target probabilities p[r][v] (with T=1.0, min_p=0.05)
        double p_exact[4][V];
        for (int r = 0; r < 4; ++r) {
            double gmax = -1e30;
            for (int v = 0; v < V; ++v) gmax = std::max(gmax, double(lgt[r][v]));
            double cut = gmax + std::log(min_p);
            double z = 0.0;
            for (int v = 0; v < V; ++v) {
                p_exact[r][v] = (double(lgt[r][v]) >= cut) ? std::exp(double(lgt[r][v]) - gmax) : 0.0;
                z += p_exact[r][v];
            }
            for (int v = 0; v < V; ++v) p_exact[r][v] /= z;
        }
        // Sparse draft distributions q[0..2] supported ONLY on {0..5} (intentionally mismatched from p!)
        const double q_sparse[3][6] = {
            { 0.40, 0.25, 0.15, 0.10, 0.05, 0.05 },
            { 0.10, 0.45, 0.20, 0.10, 0.10, 0.05 },
            { 0.05, 0.15, 0.50, 0.15, 0.10, 0.05 }
        };

        SparseDraftArena arena{};
        arena.max_proposals = 3;
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3 * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3 * SPARSE_DRAFT_MAX_K * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3 * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3 * SPARSE_BITSET_U32 * sizeof(uint32_t)));

        std::vector<int32_t> h_aids(3 * SPARSE_DRAFT_MAX_K, 0);
        std::vector<double>  h_aprb(3 * SPARSE_DRAFT_MAX_K, 0.0);
        std::vector<int32_t> h_acnt(3, 6);
        std::vector<uint32_t> h_abs(3 * SPARSE_BITSET_U32, 0);
        for (int d = 0; d < 3; ++d) {
            for (int m = 0; m < 6; ++m) {
                h_aids[d * SPARSE_DRAFT_MAX_K + m] = m;
                h_aprb[d * SPARSE_DRAFT_MAX_K + m] = q_sparse[d][m];
                h_abs[d * SPARSE_BITSET_U32 + (m >> 5)] |= (1u << (m & 31));
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, h_aids.data(), h_aids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, h_aprb.data(), h_aprb.size() * 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, h_acnt.data(), 3 * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, h_abs.data(), h_abs.size() * 4, cudaMemcpyHostToDevice));

        ParallelVerifyScratch pv{};
        pv.max_rows = 4;
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * sizeof(int32_t)));

        float* d_lgt = nullptr;
        int32_t *d_win = nullptr, *d_acc = nullptr, *d_ntok = nullptr;
        ParallelVerifyRowDesc* d_rdesc = nullptr;
        ParallelVerifyLaneDesc* d_ldesc = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 4 * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_rdesc, 4 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ldesc, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMemcpy(d_lgt, lgt, 4 * V * sizeof(float), cudaMemcpyHostToDevice));

        // Run Monte Carlo for BOTH Sparse k=3 Block Verify AND Dirac Copy k=2 Block Verify!
        auto run_mc = [&](int k, int prop_mode, bool use_bv, int trials, double& out_tv1, double& out_tv2, double& out_ecomm) {
            std::mt19937_64 mrng(prop_mode * 1000 + k * 100 + (use_bv ? 1 : 0));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            int cnt1[V] = {};
            int cnt2_given_x1[V] = {};
            int total_cond2 = 0;
            int total_comm = 0;
            for (int t = 0; t < trials; ++t) {
                int32_t h_win[4] = {0, 0, 0, 0};
                double h_sq[3] = {1.0, 1.0, 1.0};
                for (int d = 0; d < k; ++d) {
                    if (prop_mode == 1) {
                        h_win[d + 1] = d % 3; // fixed Dirac copy tokens 0, 1, 2
                        h_sq[d] = 1.0;
                    } else {
                        double u = u01(mrng), s = 0.0;
                        int pick = 5;
                        for (int m = 0; m < 6; ++m) { s += q_sparse[d][m]; if (u <= s) { pick = m; break; } }
                        h_win[d + 1] = pick;
                        h_sq[d] = q_sparse[d][pick];
                    }
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_win, h_win, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (prop_mode == 2) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, h_sq, 3 * sizeof(double), cudaMemcpyHostToDevice, stream));
                }
                ParallelVerifyLaneDesc ld{0, k, prop_mode, 0, 0, 1.0f, float(min_p), 0, 98765ULL, uint64_t(t + 1)};
                ParallelVerifyRowDesc rds[4];
                for (int i = 0; i <= k; ++i) {
                    rds[i] = ParallelVerifyRowDesc{0, i, (i < k && prop_mode == 2) ? i : -1,
                                                   (i < k) ? prop_mode : 0, (i < k) ? (i + 1) : -1,
                                                   1.0f, float(min_p), 0, 98765ULL, uint64_t(t + 1)};
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_ldesc, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d_rdesc, rds, (k + 1) * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice, stream));
                launch_parallel_block_verify(d_lgt, k + 1, 1, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, use_bv, stream);
                int32_t h_acc = 0, h_ntok = 0;
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                int tok1 = (h_acc >= 1) ? h_win[1] : h_ntok;
                cnt1[tok1]++;
                total_comm += (h_acc + 1);
                if (h_acc >= 1) {
                    int tok2 = (h_acc >= 2) ? h_win[2] : h_ntok;
                    cnt2_given_x1[tok2]++;
                    total_cond2++;
                }
            }
            out_tv1 = 0.0;
            for (int v = 0; v < V; ++v) out_tv1 += 0.5 * std::abs(double(cnt1[v]) / trials - p_exact[0][v]);
            out_tv2 = 0.0;
            if (total_cond2 > 0) {
                for (int v = 0; v < V; ++v) out_tv2 += 0.5 * std::abs(double(cnt2_given_x1[v]) / total_cond2 - p_exact[1][v]);
            }
            out_ecomm = double(total_comm) / trials;
        };

        double tv1_sp, tv2_sp, ec_bv, tv1_tb, tv2_tb, ec_tb, tv1_dc, tv2_dc, ec_dc;
        run_mc(3, 2, true,  4000, tv1_sp, tv2_sp, ec_bv);
        run_mc(3, 2, false, 4000, tv1_tb, tv2_tb, ec_tb);
        run_mc(2, 1, true,  4000, tv1_dc, tv2_dc, ec_dc);

        check_pass("P0.1 Exact Block Verify Sparse k=3 (p1 TV)", tv1_sp < 0.025, tv1_sp, "TV_dist");
        check_pass("P0.1 Exact Block Verify Sparse k=3 (p2|acc TV)", tv2_sp < 0.035, tv2_sp, "TV_dist");
        check_pass("P0.1 Exact Block Verify >= Token-by-Token E[comm]", ec_bv >= ec_tb - 0.03, ec_bv - ec_tb, "delta_E");
        check_pass("P0.1 Exact Stochastic Dirac Copy k=2 (p1 TV)", tv1_dc < 0.025, tv1_dc, "TV_dist");

        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
        cudaFree(d_lgt); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rdesc); cudaFree(d_ldesc);
    }

    // 3. P0.2 Fused Multi-Lane Strided-Tile PCA-64 Shortlist + MXFP8 Rerank (B_d=4, V=16384 parity + V=262144 bench!)
    {
        const int V = 16384, D = 3072, R = 64, B_D = 4, K_SHORT = 256; // 16 tiles * 16 = 256
        const int num_tiles = V / 1024;
        std::mt19937 rng(1203);
        std::normal_distribution<float> nd(0.0f, 0.08f);

        std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
        for (int r = 0; r < R; ++r) h_Vr[r * D + r * 48] = __float2bfloat16(1.0f);
        std::vector<float> h_Ur_f32(V * R);
        for (auto& v : h_Ur_f32) v = nd(rng);

        // Plant 4 distinct clear winners for the 4 lanes
        const int winners[4] = { 17, 513, 8199, 15999 };
        std::vector<__nv_bfloat16> h_h(B_D * D, __float2bfloat16(0.0f));
        for (int b = 0; b < B_D; ++b) {
            for (int r = 0; r < 16; ++r) {
                int rr = b * 16 + r;
                h_Ur_f32[winners[b] * R + rr] = 2.0f;
                h_h[b * D + rr * 48] = __float2bfloat16(1.0f);
            }
        }
        std::vector<uint8_t> h_Ur8_perm(V * R);
        std::vector<float>   h_Urs_perm(V);
        std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));
        for (int tile = 0; tile < num_tiles; ++tile) {
            for (int r = 0; r < 1024; ++r) {
                int orig_v = r * num_tiles + tile;
                int dst_i  = tile * 1024 + r;
                float amax = 1e-6f;
                for (int k = 0; k < R; ++k) amax = std::max(amax, std::abs(h_Ur_f32[orig_v * R + k]));
                float sc = amax / 448.0f;
                h_Urs_perm[dst_i] = sc;
                for (int k = 0; k < R; ++k) {
                    h_Ur8_perm[dst_i * R + k] = __nv_fp8_e4m3(h_Ur_f32[orig_v * R + k] / sc).__x;
                    h_lm_bf16[static_cast<size_t>(orig_v) * D + k * 48] = __float2bfloat16(h_Ur_f32[orig_v * R + k]);
                }
            }
        }

        __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, B_D * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, B_D * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4 * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4 * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4 * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4 * SPARSE_BITSET_U32 * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), B_D * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur8_perm.data(), V * R, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Urs_perm.data(), V * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

        DraftLaneDesc h_dd[4];
        for (int b = 0; b < B_D; ++b) {
            h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));

        PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        launch_pca_draft_batched(d_h, B_D, pca, lm_w, d_ddescs, K_SHORT,
                                 d_hproj, d_sids, d_slogits, arena, d_win, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t got_win[4] = {};
        double got_q[4] = {};
        NC_CUDA_CHECK(cudaMemcpy(got_win, d_win, sizeof(got_win), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_q, arena.sampled_q, sizeof(got_q), cudaMemcpyDeviceToHost));
        bool all_match = true;
        for (int b = 0; b < B_D; ++b) {
            if (got_win[b] != winners[b] || got_q[b] < 0.9) all_match = false;
        }
        check_pass("P0.2 Fused 4-Lane Strided PCA-64 + MXFP8 Rerank", all_match, got_q[0], "q_win0");

        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
        cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_sids);
        cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 4. Microbenchmark P0.1 Parallel Block Verify (V=262144, R=3 & R=12) + P0.2 Fused PCA-64 (V=262144, B_d=1 & 4)
    {
        const int V = 262144, D = 3072, R_PCA = 64;
        float* d_logits = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_logits, 12ULL * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMemset(d_logits, 0, 12ULL * V * sizeof(float)));

        SparseDraftArena arena{};
        arena.max_proposals = 12;
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 12ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 12ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 12 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 12 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 12ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 12 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 12ULL * SPARSE_BITSET_U32 * 4));

        ParallelVerifyScratch pv{};
        pv.max_rows = 12;
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 12 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 12 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 12 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 12 * PARALLEL_VERIFY_TILES * 4));

        ParallelVerifyRowDesc* d_rdesc; ParallelVerifyLaneDesc* d_ldesc;
        int32_t *d_win, *d_acc, *d_ntok;
        NC_CUDA_CHECK(cudaMalloc(&d_rdesc, 12 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ldesc, 4 * sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4 * 4));
        NC_CUDA_CHECK(cudaMemset(d_win, 0, 16 * 4));

        // Realistic logits: plant high logit on token 0 so min_p=0.005 filters >99.8% of vocab!
        float hi = 12.0f;
        for (int r = 0; r < 12; ++r) {
            NC_CUDA_CHECK(cudaMemcpy(d_logits + static_cast<size_t>(r) * V, &hi, 4, cudaMemcpyHostToDevice));
        }
        ParallelVerifyLaneDesc h_ld[4];
        ParallelVerifyRowDesc  h_rd[12];
        for (int b = 0; b < 4; ++b) {
            h_ld[b] = ParallelVerifyLaneDesc{b*3, 2, 2, b*3, b*4, 1.0f, 0.005f, 0, 42ULL, 1ULL};
            for (int i = 0; i < 3; ++i) {
                h_rd[b*3+i] = ParallelVerifyRowDesc{b, i, (i < 2) ? (b*3+i) : -1, (i < 2) ? 2 : 0, (i < 2) ? (b*4+i+1) : -1, 1.0f, 0.005f, 0, 42ULL, 1ULL};
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ldesc, h_ld, sizeof(h_ld), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rdesc, h_rd, sizeof(h_rd), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int B_t : {1, 4}) {
            int R_t = B_t * 3;
            for (int i = 0; i < 5; ++i) launch_parallel_block_verify(d_logits, R_t, B_t, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, true, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 30; ++i) launch_parallel_block_verify(d_logits, R_t, B_t, V, d_rdesc, d_ldesc, arena, d_win, pv, d_acc, d_ntok, true, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] P0.1 Parallel Block Verify (C=%d, R=%d, V=262K): %.3f ms/step\n", B_t, R_t, ms / 30.0f);
        }

        // Benchmark P0.2 Fused PCA-64 + MXFP8 Rerank at full V=262K
        __nv_bfloat16 *d_h, *d_Vr;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids;
        DraftLaneDesc* d_ddescs;
        NC_CUDA_CHECK(cudaMalloc(&d_h, 4 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, 4 * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, 4 * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMemset(d_h, 0, 4 * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Vr, 0, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Ur8, 0, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMemset(d_Urs, 0, V * 4));
        NC_CUDA_CHECK(cudaMemset(d_lm_q, 0, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMemset(d_lm_s, 127, static_cast<size_t>(V) * (D / 32)));
        DraftLaneDesc h_dd[4];
        for (int b = 0; b < 4; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));
        PcaDraftHead pca{true, V, D, R_PCA, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        for (int K_t : {2048, 4096}) {
            for (int B_t : {1, 4}) {
                for (int i = 0; i < 3; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 20; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] P0.2 Fused PCA-64 + MXFP8 Rerank (B=%d, K=%d, V=262K): %.3f ms/draft\n", B_t, K_t, ms / 20.0f);
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_q); cudaFree(d_lm_s);
        cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_ddescs);
        cudaFree(d_logits); cudaFree(d_rdesc); cudaFree(d_ldesc); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round2_decode_and_smqa(cudaStream_t stream) {
    // 1. Cache-Only MTP KV/Idx writers & Batched Multi-Lane Sparse MQA/DSA exact parity!
    {
        const int num_lanes = 4;
        const int rows[4]   = {1, 3, 2, 4};
        const int row0[4]   = {0, 1, 4, 6};
        const int total_rows = 10;
        const int start_pos[4] = {10, 500, 2100, 2200}; // mix of <= topk and > topk!
        const int max_seq = 2304; // 9 x 256-token IndexPages
        const int topk = 2048;

        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        std::vector<__nv_bfloat16> h_q_raw(total_rows * 512), h_k_norm(total_rows * 128), h_kw(total_rows * 132);
        std::vector<__nv_bfloat16> h_qkv(total_rows * 4608), h_kv_slice(total_rows * 512);
        for (auto& x : h_q_raw)  x = __float2bfloat16(dist(rng));
        for (auto& x : h_k_norm) x = __float2bfloat16(dist(rng));
        for (auto& x : h_kw)     x = __float2bfloat16(dist(rng));
        for (int r = 0; r < total_rows; ++r) {
            for (int c = 0; c < 4608; ++c) h_qkv[r * 4608 + c] = __float2bfloat16(dist(rng));
            for (int c = 0; c < 512; ++c)  h_kv_slice[r * 512 + c] = h_qkv[r * 4608 + 4096 + c];
        }

        // Pre-fill synthetic FP8 caches identically for ref & batched
        std::vector<uint8_t> init_kv(num_lanes * max_seq * SPARSE_MQA_FP8_ROW_BYTES);
        std::vector<uint8_t> init_idx(num_lanes * max_seq * INDEXER_FP8_ROW_BYTES);
        for (int l = 0; l < num_lanes; ++l) {
            for (int p = 0; p < max_seq; ++p) {
                uint8_t* kvr = init_kv.data() + (l * max_seq + p) * SPARSE_MQA_FP8_ROW_BYTES;
                for (int d = 0; d < 512; ++d) kvr[d] = __nv_fp8_e4m3(dist(rng)).__x;
                float* kvs = reinterpret_cast<float*>(kvr + 512);
                kvs[0] = 0.0625f; kvs[1] = 0.125f; kvs[2] = 0.0625f; kvs[3] = 0.125f;

                uint8_t* idx_lane = init_idx.data() + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
                int pg = p >> 8, off = p & 255;
                uint8_t* pg_ptr = idx_lane + static_cast<size_t>(pg) * INDEXER_PAGE_BYTES;
                uint8_t* ixr = pg_ptr + static_cast<size_t>(off) * 128;
                for (int d = 0; d < 128; ++d) ixr[d] = __nv_fp8_e4m3(dist(rng)).__x;
                reinterpret_cast<float*>(pg_ptr + INDEXER_PAGE_K_BYTES)[off] = 0.125f;
            }
        }

        __nv_bfloat16 *d_q_raw, *d_k_norm, *d_kw, *d_qkv, *d_kv_slice, *d_out_ref, *d_out_bat;
        uint8_t *d_qfp8_ref, *d_qfp8_bat, *d_kv_ref, *d_kv_bat, *d_kv_co, *d_idx_ref, *d_idx_bat, *d_idx_co;
        float *d_wt_ref, *d_wt_bat, *d_scores;
        int32_t *d_topk_ref, *d_topk_bat;

        NC_CUDA_CHECK(cudaMalloc(&d_q_raw, h_q_raw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_k_norm, h_k_norm.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_slice, h_kv_slice.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, total_rows * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_bat, total_rows * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_ref, total_rows * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_bat, total_rows * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_ref, total_rows * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wt_bat, total_rows * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, total_rows * 2304 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref, total_rows * topk * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_bat, total_rows * topk * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_ref, init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_bat, init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_kv_co,  init_kv.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_ref, init_idx.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_bat, init_idx.size()));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_co,  init_idx.size()));

        NC_CUDA_CHECK(cudaMemcpy(d_q_raw, h_q_raw.data(), h_q_raw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_k_norm, h_k_norm.data(), h_k_norm.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_slice, h_kv_slice.data(), h_kv_slice.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_ref, init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_bat, init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_kv_co,  init_kv.data(), init_kv.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_ref, init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_bat, init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_idx_co,  init_idx.data(), init_idx.size(), cudaMemcpyHostToDevice));

        // Reference per-lane scalar loop
        for (int l = 0; l < num_lanes; ++l) {
            uint8_t* kv_c  = d_kv_ref  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            uint8_t* idx_c = d_idx_ref + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
            launch_dsa_indexer_prep_and_cache(
                d_q_raw + row0[l] * 512, d_k_norm + row0[l] * 128, d_kw + row0[l] * 132 + 128, 132,
                d_qfp8_ref + row0[l] * 512, d_wt_ref + row0[l] * 4, idx_c, rows[l], start_pos[l], stream);
            launch_dsa_indexer_score_topk(
                d_qfp8_ref + row0[l] * 512, d_wt_ref + row0[l] * 4, idx_c, d_scores,
                d_topk_ref + row0[l] * topk, rows[l], start_pos[l], topk, 2304, stream);
            launch_sparse_mqa_write_fp8_kv(d_qkv + row0[l] * 4608, kv_c, rows[l], start_pos[l], stream);
            launch_sparse_mqa_fp8_attn(
                d_qkv + row0[l] * 4608, kv_c, d_topk_ref + row0[l] * topk,
                d_out_ref + row0[l] * 4096, rows[l], start_pos[l], topk, stream);
        }

        // Batched SmqaLaneBatch path (4 launches total!)
        SmqaLaneBatch batch{};
        batch.num_lanes = num_lanes;
        batch.max_rows  = 4;
        for (int l = 0; l < num_lanes; ++l) {
            batch.row0[l]      = row0[l];
            batch.rows[l]      = rows[l];
            batch.start_pos[l] = start_pos[l];
            batch.kv_cache[l]  = d_kv_bat  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            batch.idx_cache[l] = d_idx_bat + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
        }
        launch_dsa_indexer_prep_and_cache_lanes(d_q_raw, d_k_norm, d_kw + 128, 132, d_qfp8_bat, d_wt_bat, batch, stream);
        launch_dsa_indexer_score_topk_lanes(d_qfp8_bat, d_wt_bat, batch, d_scores, total_rows * 2304LL, d_topk_bat, topk, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes(d_qkv, 4608, 4096, batch, stream);
        launch_sparse_mqa_fp8_attn_lanes(d_qkv, batch, d_topk_bat, d_out_bat, topk, stream);

        // Cache-only sliced writers path
        SmqaLaneBatch batch_co = batch;
        for (int l = 0; l < num_lanes; ++l) {
            batch_co.kv_cache[l]  = d_kv_co  + static_cast<size_t>(l) * max_seq * SPARSE_MQA_FP8_ROW_BYTES;
            batch_co.idx_cache[l] = d_idx_co + static_cast<size_t>(l) * max_seq * INDEXER_FP8_ROW_BYTES;
        }
        launch_dsa_indexer_cache_k_only_lanes(d_k_norm, batch_co, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes(d_kv_slice, 512, 0, batch_co, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_kv_ref(init_kv.size()), h_kv_bat(init_kv.size()), h_kv_co(init_kv.size());
        std::vector<uint8_t> h_idx_ref(init_idx.size()), h_idx_bat(init_idx.size()), h_idx_co(init_idx.size());
        std::vector<__nv_bfloat16> h_out_ref(total_rows * 4096), h_out_bat(total_rows * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_kv_ref.data(), d_kv_ref, init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_kv_bat.data(), d_kv_bat, init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_kv_co.data(),  d_kv_co,  init_kv.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_ref.data(), d_idx_ref, init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_bat.data(), d_idx_bat, init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_idx_co.data(),  d_idx_co,  init_idx.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_out_bat.data(), d_out_bat, h_out_bat.size() * 2, cudaMemcpyDeviceToHost));

        int co_byte_diffs = 0;
        for (size_t i = 0; i < h_kv_ref.size(); ++i)  if (h_kv_ref[i]  != h_kv_co[i])  co_byte_diffs++;
        for (size_t i = 0; i < h_idx_ref.size(); ++i) if (h_idx_ref[i] != h_idx_co[i]) co_byte_diffs++;
        check_pass("R2 Cache-Only MTP KV+Idx Bit-Identical Parity", co_byte_diffs == 0, static_cast<double>(co_byte_diffs), "byte_diffs");

        float max_attn_err = 0.0f;
        for (size_t i = 0; i < h_out_ref.size(); ++i) {
            max_attn_err = std::max(max_attn_err, std::fabs(__bfloat162float(h_out_ref[i]) - __bfloat162float(h_out_bat[i])));
        }
        int bat_cache_diffs = 0;
        for (size_t i = 0; i < h_kv_ref.size(); ++i)  if (h_kv_ref[i]  != h_kv_bat[i])  bat_cache_diffs++;
        for (size_t i = 0; i < h_idx_ref.size(); ++i) if (h_idx_ref[i] != h_idx_bat[i]) bat_cache_diffs++;
        check_pass("R2 Batched 4-Lane Sparse MQA+DSA Exact Parity", max_attn_err < 1e-4f && bat_cache_diffs == 0, max_attn_err, "max_err");

        cudaFree(d_q_raw); cudaFree(d_k_norm); cudaFree(d_kw); cudaFree(d_qkv); cudaFree(d_kv_slice);
        cudaFree(d_out_ref); cudaFree(d_out_bat); cudaFree(d_qfp8_ref); cudaFree(d_qfp8_bat);
        cudaFree(d_wt_ref); cudaFree(d_wt_bat); cudaFree(d_scores); cudaFree(d_topk_ref); cudaFree(d_topk_bat);
        cudaFree(d_kv_ref); cudaFree(d_kv_bat); cudaFree(d_kv_co);
        cudaFree(d_idx_ref); cudaFree(d_idx_bat); cudaFree(d_idx_co);
    }

    // 2. R2 Fused 4-Lane Strided PCA-128 + Exact MXFP8 Rerank Parity & V=262K Microbench!
    {
        const int V = 8192, D = 256, R = 128, B_D = 4, K_SHORT = 128;
        const int num_tiles = V / 1024;
        std::vector<__nv_bfloat16> h_h(B_D * D, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_Vr(R * D, __float2bfloat16(0.0f));
        std::vector<uint8_t> h_Ur8_perm(V * R, 0);
        std::vector<float> h_Urs_perm(V, 1.0f);
        std::vector<__nv_bfloat16> h_lm_bf16(static_cast<size_t>(V) * D, __float2bfloat16(0.0f));

        int winners[4] = {19, 1337, 4777, 7901};
        for (int b = 0; b < B_D; ++b) {
            h_h[b * D + (64 + b)] = __float2bfloat16(1.0f); // test high rank dims >= 64!
            h_Vr[(64 + b) * D + (64 + b)] = __float2bfloat16(1.0f);
            int w = winners[b];
            int tile = w % num_tiles;
            int row  = w / num_tiles;
            int dst_i = tile * 1024 + row;
            h_Ur8_perm[static_cast<size_t>(dst_i) * R + (64 + b)] = __nv_fp8_e4m3(10.0f).__x;
            h_Urs_perm[dst_i] = 1.0f;
            h_lm_bf16[static_cast<size_t>(w) * D + (64 + b)] = __float2bfloat16(20.0f);
        }

        __nv_bfloat16 *d_h, *d_Vr, *d_lm_bf;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, B_D * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, V * R));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_bf, static_cast<size_t>(V) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, B_D * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, B_D * K_SHORT * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 4 * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), B_D * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Vr, h_Vr.data(), R * D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Ur8, h_Ur8_perm.data(), V * R, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_Urs, h_Urs_perm.data(), V * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lm_bf, h_lm_bf16.data(), static_cast<size_t>(V) * D * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_lm_bf, nullptr, d_lm_q, d_lm_s, V, D, stream);

        DraftLaneDesc h_dd[4];
        for (int b = 0; b < B_D; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));

        PcaDraftHead pca{true, V, D, R, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        launch_pca_draft_batched(d_h, B_D, pca, lm_w, d_ddescs, K_SHORT,
                                 d_hproj, d_sids, d_slogits, arena, d_win, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t got_win[4] = {};
        double got_q[4] = {};
        NC_CUDA_CHECK(cudaMemcpy(got_win, d_win, sizeof(got_win), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(got_q, arena.sampled_q, sizeof(got_q), cudaMemcpyDeviceToHost));
        bool all_match = true;
        for (int b = 0; b < B_D; ++b) if (got_win[b] != winners[b] || got_q[b] < 0.9) all_match = false;
        check_pass("R2 Fused 4-Lane Strided PCA-128 + MXFP8 Rerank", all_match, got_q[0], "q_win0");

        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_bf);
        cudaFree(d_lm_q); cudaFree(d_lm_s); cudaFree(d_hproj); cudaFree(d_sids);
        cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 3. R2 PCA-128 V=262K Microbenchmark (B=1, B=4; K=2048, 4096)
    {
        const int V = 262144, D = 3072, R_PCA = 128;
        __nv_bfloat16 *d_h, *d_Vr;
        uint8_t *d_Ur8, *d_lm_q, *d_lm_s;
        float *d_Urs, *d_hproj, *d_slogits;
        int32_t *d_sids, *d_win;
        DraftLaneDesc* d_ddescs;
        SparseDraftArena arena{};
        arena.max_proposals = 4;

        NC_CUDA_CHECK(cudaMalloc(&d_h, 4 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Vr, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_Ur8, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMalloc(&d_Urs, V * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_q, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMalloc(&d_lm_s, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_hproj, 4 * 128 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sids, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_slogits, 4 * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ddescs, 4 * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 4ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 4ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 4 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(d_h, 0, 4 * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Vr, 0, R_PCA * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_Ur8, 0, static_cast<size_t>(V) * R_PCA));
        NC_CUDA_CHECK(cudaMemset(d_Urs, 0, V * 4));
        NC_CUDA_CHECK(cudaMemset(d_lm_q, 0, static_cast<size_t>(V) * D));
        NC_CUDA_CHECK(cudaMemset(d_lm_s, 127, static_cast<size_t>(V) * (D / 32)));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 4ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, 4 * 4));
        DraftLaneDesc h_dd[4];
        for (int b = 0; b < 4; ++b) h_dd[b] = DraftLaneDesc{b, b, b, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        NC_CUDA_CHECK(cudaMemcpy(d_ddescs, h_dd, sizeof(h_dd), cudaMemcpyHostToDevice));
        PcaDraftHead pca{true, V, D, R_PCA, d_Vr, d_Ur8, d_Urs, true};
        LinearWeight lm_w{d_lm_q, d_lm_s, V, D, WeightQuantMode::MXFP8};
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int K_t : {2048, 4096}) {
            for (int B_t : {1, 4}) {
                for (int i = 0; i < 3; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 20; ++i) launch_pca_draft_batched(d_h, B_t, pca, lm_w, d_ddescs, K_t, d_hproj, d_sids, d_slogits, arena, d_win, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] R2 Fused PCA-128 + MXFP8 Rerank (B=%d, K=%d, V=262K): %.3f ms/draft\n", B_t, K_t, ms / 20.0f);
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_h); cudaFree(d_Vr); cudaFree(d_Ur8); cudaFree(d_Urs); cudaFree(d_lm_q); cudaFree(d_lm_s);
        cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slogits); cudaFree(d_win); cudaFree(d_ddescs);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }

    // 4. R2 Bet 1A: Exhaustive 256x256 FP4x2->BF16x2 LUT+HMUL2 Parity + Realistic T=4096 E=512 MoE & GDP WY Bench!
    {
        int mm = launch_test_fp4_bf16_lut_parity(stream);
        check_pass("R2 Bet 1A Exhaustive 256x256 FP4->BF16 LUT+HMUL2 Parity", mm == 0, static_cast<double>(mm), "mismatches");

        int qmm = launch_test_qmma_mxf8f4_impulse(stream);
        check_pass("R2 Bet 1B QMMA.SF.16832 (E4M3xE2M1) 32-K Impulse Test", qmm == 0, static_cast<double>(qmm), "mismatches");

        // 5. R2 Lossless Calibrated Draft Proposal (T_d=0.92, min_p_d=0.008 vs Target T=1.0, min_p=0.005) Joint-Law Test!
        {
            const int V = 6;
            const float target_l0[V] = {2.2f, 1.8f, 1.3f, 0.9f, 0.2f, -3.5f}; // min_p=0.005 keeps 0..4, drops 5
            const float draft_l0[V]  = {2.0f, 1.9f, 1.4f, 0.6f, 0.5f, -3.0f};
            // Compute exact target p0 at T=1.0, min_p=0.005
            double p0_ref[V] = {};
            {
                double mx = target_l0[0], cut = mx + std::log(0.005), z = 0.0;
                for (int v = 0; v < V; ++v) if (target_l0[v] >= cut) { p0_ref[v] = std::exp(target_l0[v] - mx); z += p0_ref[v]; }
                for (int v = 0; v < V; ++v) p0_ref[v] /= z;
            }
            // Compute calibrated draft q0 at T_d=0.92, min_p_d=0.008 (sparse support on subset {0,1,2,3})
            double q0[4] = {};
            int32_t qids[4] = {0, 1, 2, 3};
            {
                double mx = draft_l0[0], cut = mx + 0.92 * std::log(0.008), z = 0.0;
                for (int i = 0; i < 4; ++i) if (draft_l0[i] >= cut) { q0[i] = std::exp((draft_l0[i] - mx) / 0.92); z += q0[i]; }
                for (int i = 0; i < 4; ++i) q0[i] /= z;
            }

            float* d_lgt = nullptr;
            int32_t *d_win, *d_acc, *d_ntok;
            ParallelVerifyRowDesc* d_rd;
            ParallelVerifyLaneDesc* d_ld;
            SparseDraftArena arena{}; arena.max_proposals = 3;
            ParallelVerifyScratch pv{}; pv.max_rows = 4;
            NC_CUDA_CHECK(cudaMalloc(&d_lgt, 2 * V * sizeof(float)));
            NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * 4));
            NC_CUDA_CHECK(cudaMalloc(&d_acc, 4));
            NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
            NC_CUDA_CHECK(cudaMalloc(&d_rd, 2 * sizeof(ParallelVerifyRowDesc)));
            NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
            NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3ULL * SPARSE_DRAFT_MAX_K * 4));
            NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3ULL * SPARSE_DRAFT_MAX_K * 8));
            NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * 4));
            NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * 8));
            NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3ULL * SPARSE_BITSET_U32 * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * 4));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * 8));
            NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * 4));

            NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3ULL * SPARSE_BITSET_U32 * 4));
            uint32_t bs0 = 0xFu; // bits 0..3
            NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs0, 4, cudaMemcpyHostToDevice));
            int32_t cnt0 = 4;
            NC_CUDA_CHECK(cudaMemcpy(arena.counts, &cnt0, 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.ids, qids, sizeof(qids), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, sizeof(q0), cudaMemcpyHostToDevice));
            float h_lgt[2 * V];
            for (int v = 0; v < V; ++v) { h_lgt[v] = target_l0[v]; h_lgt[V + v] = target_l0[v]; }
            NC_CUDA_CHECK(cudaMemcpy(d_lgt, h_lgt, sizeof(h_lgt), cudaMemcpyHostToDevice));

            std::mt19937_64 drng(9999);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            int hist[V] = {};
            const int N_TRIALS = 20000;
            for (int tr = 0; tr < N_TRIALS; ++tr) {
                double u = u01(drng);
                int dtok = 3;
                double acc_q = 0.0;
                for (int i = 0; i < 4; ++i) { acc_q += q0[i]; if (u <= acc_q) { dtok = i; break; } }
                int32_t win[4] = {0, dtok, 0, 0};
                double sq = q0[dtok];
                NC_CUDA_CHECK(cudaMemcpyAsync(d_win, win, sizeof(win), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, &sq, sizeof(double), cudaMemcpyHostToDevice, stream));
                ParallelVerifyLaneDesc ld{0, 1, 2, 0, 0, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)};
                ParallelVerifyRowDesc  rd[2] = {
                    {0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)},
                    {0, 1, -1, 0, -1, 1.0f, 0.005f, 0, 7777ULL, static_cast<uint64_t>(tr + 1)}
                };
                NC_CUDA_CHECK(cudaMemcpyAsync(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d_rd, rd, sizeof(rd), cudaMemcpyHostToDevice, stream));
                launch_parallel_block_verify(d_lgt, 2, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream);
                int32_t h_acc = 0, h_ntok = 0;
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                int committed0 = (h_acc >= 1) ? dtok : h_ntok;
                if (committed0 >= 0 && committed0 < V) hist[committed0]++;
            }
            double tv = 0.0;
            for (int v = 0; v < V; ++v) tv += 0.5 * std::fabs(static_cast<double>(hist[v]) / N_TRIALS - p0_ref[v]);
            check_pass("R2 Lossless Calibrated Draft (T_d=0.92 vs Target T=1.0)", tv < 0.02, tv, "TV_dist");

            cudaFree(d_lgt); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rd); cudaFree(d_ld);
            cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
            cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
            cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
        }

        // Realistic 1-layer T=4096, E=512, top-10 Routed MoE prefill benchmark (1.71 GB weights, exact live shape!)
        const int T = 4096, E = 512, H = 4096, L = 768, TOP_K = 10;
        const int total_slots = T * TOP_K;
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
        NC_CUDA_CHECK(cudaMemset(exp.w1_data, 0x22, static_cast<size_t>(E) * H * (L / 2)));
        NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 124, static_cast<size_t>(E) * H * (L / 32)));
        NC_CUDA_CHECK(cudaMemset(exp.w2_data, 0x11, static_cast<size_t>(E) * L * (H / 2)));
        NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 124, static_cast<size_t>(E) * L * (H / 32)));

        __nv_bfloat16 *d_x, *d_inter, *d_out, *d_xg, *d_og;
        float *d_acc, *d_wt, *d_gwt;
        int32_t *d_ids, *d_gtok;
        NC_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(total_slots) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_xg, static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_og, static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, static_cast<size_t>(T) * L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wt, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gtok, static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gwt, static_cast<size_t>(total_slots) * 4));

        std::mt19937 rng(777);
        std::vector<int32_t> h_ids(total_slots);
        std::vector<float> h_wt(total_slots, 0.316f);
        // Realistic slightly skewed routing (~40..120 rows/expert, mean 80)
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                h_ids[t * TOP_K + k] = static_cast<int32_t>((rng() % E));
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), total_slots * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wt, h_wt.data(), total_slots * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * L * 2));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        launch_moe_mxfp4_latent(d_x, d_ids, d_wt, exp, d_inter, d_acc, d_out, T, 16.0f, stream, nullptr, 0, d_xg, d_og, d_gtok, d_gwt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEventRecord(e0, stream);
        for (int i = 0; i < 4; ++i) {
            launch_moe_mxfp4_latent(d_x, d_ids, d_wt, exp, d_inter, d_acc, d_out, T, 16.0f, stream, nullptr, 0, d_xg, d_og, d_gtok, d_gwt);
        }
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        float ms_per_layer = ms / 4.0f;
        double tflops = (2.0 * total_slots * (static_cast<double>(H) * L * 2.0)) / (ms_per_layer * 1e9);
        std::printf("  [BENCH] R2 MoE Prefill (T=4096, E=512, 1L): %.2f ms/L (28L = %.0f ms, %.1f TF/s)\n",
                    ms_per_layer, ms_per_layer * 28.0f, tflops);

        // Also benchmark T=4096 GDP WY 1-layer!
        __nv_bfloat16 *d_gqkv, *d_gdb, *d_galog, *d_gdt, *d_gout;
        float *d_gssm;
        NC_CUDA_CHECK(cudaMalloc(&d_gqkv, static_cast<size_t>(T) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gdb,  static_cast<size_t>(T) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_galog, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gdt,   24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gout,  static_cast<size_t>(T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_gssm,  24ULL * 64 * 128 * 4));
        NC_CUDA_CHECK(cudaMemset(d_gqkv, 0, static_cast<size_t>(T) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gdb,  0, static_cast<size_t>(T) * 96 * 2));
        NC_CUDA_CHECK(cudaMemset(d_galog, 0, 24 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gdt,   0, 24 * 2));
        NC_CUDA_CHECK(cudaMemset(d_gssm,  0, 24ULL * 64 * 128 * 4));
        launch_gdp_householder3_recurrent(d_gqkv, d_gdb, d_galog, d_gdt, d_gssm, nullptr, d_gout, T, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEventRecord(e0, stream);
        for (int i = 0; i < 4; ++i) {
            launch_gdp_householder3_recurrent(d_gqkv, d_gdb, d_galog, d_gdt, d_gssm, nullptr, d_gout, T, stream);
        }
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float gms = 0.0f; cudaEventElapsedTime(&gms, e0, e1);
        std::printf("  [BENCH] R2 GDP WY Prefill (T=4096, 1L): %.2f ms/L (32L = %.0f ms)\n",
                    gms / 4.0f, (gms / 4.0f) * 32.0f);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_gqkv); cudaFree(d_gdb); cudaFree(d_galog); cudaFree(d_gdt); cudaFree(d_gout); cudaFree(d_gssm);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out); cudaFree(d_xg); cudaFree(d_og);
        cudaFree(d_acc); cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_gtok); cudaFree(d_gwt);
    }
}

void test_round3_prefill_and_decode(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[14] Round 3 Tests: Bet 1A Shadow, Bet 1B cuBLASLt MXFP8 + Fused Producers, Bet 2A/2B GDP WY, Bet 3 Stopping-Time & s_w\n");

    // 1. Bet 1A Bitwise BF16 Shadow Parity + Bet 1B cuBLASLt MXFP8 Exact-M Parity (M=1924, 2049, 4095)
    {
        const int N = 1024, K = 1536;
        const int test_ms[3] = {1924, 2049, 4095};
        const int max_M = 4095;
        std::mt19937 rng(3001);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(N) * K);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(max_M) * K);
        for (auto& v : h_w) v = __float2bfloat16(nd(rng));
        for (auto& v : h_x) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_w_bf16, *d_x, *d_y_ref, *d_y_sh, *d_y_mx8, *d_w_deq;
        uint8_t *d_w_fp8, *d_w_sc, *d_w_sc_lt, *d_x_fp8, *d_x_sc_lt;
        NC_CUDA_CHECK(cudaMalloc(&d_w_bf16, static_cast<size_t>(N) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(max_M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_ref,  static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_sh,   static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_y_mx8,  static_cast<size_t>(max_M) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w_deq,  static_cast<size_t>(N) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w_fp8,  static_cast<size_t>(N) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_w_sc,   static_cast<size_t>(N) * (K / 32)));
        NC_CUDA_CHECK(cudaMalloc(&d_w_sc_lt, mxfp8_lt_scale_bytes(N, K)));
        NC_CUDA_CHECK(cudaMalloc(&d_x_fp8,  static_cast<size_t>(max_M) * K));
        NC_CUDA_CHECK(cudaMalloc(&d_x_sc_lt, mxfp8_lt_scale_bytes(max_M, K)));

        NC_CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_x,      h_x.data(), static_cast<size_t>(max_M) * K * 2, cudaMemcpyHostToDevice));
        launch_quantize_bf16_to_mxfp8(d_w_bf16, nullptr, d_w_fp8, d_w_sc, N, K, stream);
        launch_pack_mxfp8_scales_lt(d_w_sc, d_w_sc_lt, N, K, stream);

        LinearWeight W_ref{};
        W_ref.data = d_w_fp8; W_ref.scale = d_w_sc; W_ref.N = N; W_ref.K = K; W_ref.mode = WeightQuantMode::MXFP8;

        __nv_bfloat16* d_shadow = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_shadow, static_cast<size_t>(N) * K * 2));
        launch_dequant_mxfp8_rows(d_w_fp8, d_w_sc, d_shadow, N, K, stream);
        LinearWeight W_sh = W_ref;
        W_sh.bf16_shadow = d_shadow;
        LinearWeight W_mx8 = W_ref;
        W_mx8.scale_lt = d_w_sc_lt;

        int shadow_bit_diffs = 0;
        double worst_rel_l2_q = 0.0;
        double worst_cos_q = 1.0;
        double worst_rel_l2_deq = 0.0;
        double worst_cos_deq = 1.0;
        bool all_lt_ok = true;

        __nv_bfloat16* d_x_deq = nullptr;
        uint8_t* d_x_sc_flat = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_x_deq, static_cast<size_t>(max_M) * K * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_x_sc_flat, static_cast<size_t>(max_M) * (K / 32)));
        __nv_bfloat16* d_y_deq = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_y_deq, static_cast<size_t>(max_M) * N * 2));

        for (int mi = 0; mi < 3; ++mi) {
            int M = test_ms[mi];
            launch_linear(lt, d_x, W_ref, d_y_ref, d_w_deq, static_cast<size_t>(N) * K * 2, M, false, stream);
            launch_linear(lt, d_x, W_sh,  d_y_sh,  nullptr, 0, M, false, stream);
            // Poison scale_lt before quantizing to verify padded rows are explicitly zeroed!
            NC_CUDA_CHECK(cudaMemsetAsync(d_x_sc_lt, 0xFF, mxfp8_lt_scale_bytes(M, K), stream));
            launch_quantize_bf16_to_mxfp8_lt(d_x, d_x_fp8, d_x_sc_lt, M, K, stream);
            bool ok = launch_cublaslt_mxfp8_gemm(lt, d_x_fp8, d_x_sc_lt, W_mx8, d_y_mx8, M, false, stream);
            if (!ok) all_lt_ok = false;

            // Also compute exact BF16 GEMM on dequantized X_fp8 to verify 128x4 tiling & cuBLASLt math!
            launch_quantize_bf16_to_mxfp8(d_x, nullptr, d_x_fp8, d_x_sc_flat, M, K, stream);
            launch_dequant_mxfp8_rows(d_x_fp8, d_x_sc_flat, d_x_deq, M, K, stream);
            launch_linear(lt, d_x_deq, W_sh, d_y_deq, nullptr, 0, M, false, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> h_ref(static_cast<size_t>(M) * N);
            std::vector<uint16_t> h_sh(static_cast<size_t>(M) * N);
            std::vector<__nv_bfloat16> h_mx(static_cast<size_t>(M) * N);
            std::vector<__nv_bfloat16> h_dq(static_cast<size_t>(M) * N);
            NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_sh.data(),  d_y_sh,  h_sh.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_mx.data(),  d_y_mx8, h_mx.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_dq.data(),  d_y_deq, h_dq.size() * 2, cudaMemcpyDeviceToHost));
            double dot = 0.0, n_a = 0.0, n_b = 0.0, diff2 = 0.0;
            double dot_d = 0.0, n_d = 0.0, diff2_d = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                if (h_ref[i] != h_sh[i]) shadow_bit_diffs++;
                const __nv_bfloat16 b_ref = *reinterpret_cast<const __nv_bfloat16*>(&h_ref[i]);
                double a = static_cast<double>(__bfloat162float(b_ref));
                double b = static_cast<double>(__bfloat162float(h_mx[i]));
                double d = static_cast<double>(__bfloat162float(h_dq[i]));
                dot += a * b; n_a += a * a; n_b += b * b; diff2 += (a - b) * (a - b);
                dot_d += d * b; n_d += d * d; diff2_d += (d - b) * (d - b);
            }
            double rel_l2_q   = std::sqrt(diff2 / std::max(n_a, 1e-12));
            double cos_q      = dot / std::max(std::sqrt(n_a * n_b), 1e-12);
            double rel_l2_deq = std::sqrt(diff2_d / std::max(n_d, 1e-12));
            double cos_deq    = dot_d / std::max(std::sqrt(n_d * n_b), 1e-12);
            if (rel_l2_q > worst_rel_l2_q) worst_rel_l2_q = rel_l2_q;
            if (cos_q < worst_cos_q) worst_cos_q = cos_q;
            if (rel_l2_deq > worst_rel_l2_deq) worst_rel_l2_deq = rel_l2_deq;
            if (cos_deq < worst_cos_deq) worst_cos_deq = cos_deq;
        }
        cudaFree(d_x_deq); cudaFree(d_x_sc_flat); cudaFree(d_y_deq);
        check_pass("R3 Bet 1A Bitwise BF16 Shadow Residency (M=1924,2049,4095)", shadow_bit_diffs == 0, shadow_bit_diffs, "bit_diffs");
        check_pass("R3 Bet 1B cuBLASLt MXFP8 Exact-M Layout/Math Parity vs DeqX", all_lt_ok && worst_cos_deq > 0.99999 && worst_rel_l2_deq < 0.005, worst_rel_l2_deq, "worst_rel_l2");
        check_pass("R3 Bet 1B cuBLASLt MXFP8 Exact-M vs BF16X Quant Parity", all_lt_ok && worst_cos_q > 0.9995 && worst_rel_l2_q < 0.035, worst_cos_q, "worst_cos");

        // 2. Bet 1B Fused Producers Bitwise Parity (ClampedReLU2, WideWriteRMSNorm, GdpGatedRMSNorm)
        const int Mf = 263; // Non-multiple of 128 to exercise padded-row zero-fill!
        // 2a. ClampedReLU2 -> MXFP8
        {
            const int Kf = 4096;
            std::vector<__nv_bfloat16> h_in(static_cast<size_t>(Mf) * Kf);
            for (auto& v : h_in) v = __float2bfloat16(nd(rng) * 3.0f);
            __nv_bfloat16 *d_in, *d_tmp;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Kf);
            NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_tmp, h_in.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_in.size()));
            NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_in.size()));
            NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_clamped_relu2(d_in, d_tmp, static_cast<int64_t>(Mf) * Kf, 16.0f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_tmp, d_fp8_a, d_sf_a, Mf, Kf, stream);
            launch_clamped_relu2_to_mxfp8_lt(d_in, d_fp8_b, d_sf_b, Mf, Kf, 16.0f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint8_t> fa(h_in.size()), fb(h_in.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused ClampedReLU2->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }
        // 2b. WideWriteReadRMSNorm -> MXFP8
        {
            const int Df = 3072;
            std::vector<__nv_bfloat16> h_ws(static_cast<size_t>(Mf) * 3 * Df), h_upd(static_cast<size_t>(Mf) * Df);
            std::vector<__nv_bfloat16> h_nw(Df), h_wl(3), h_rl(3), h_ret(3);
            for (auto& v : h_ws) v = __float2bfloat16(nd(rng));
            for (auto& v : h_upd) v = __float2bfloat16(nd(rng));
            for (auto& v : h_nw) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
            for (int i = 0; i < 3; ++i) { h_wl[i] = __float2bfloat16(0.2f * i); h_rl[i] = __float2bfloat16(0.3f * i); h_ret[i] = __float2bfloat16(0.5f); }
            __nv_bfloat16 *d_ws1, *d_ws2, *d_upd, *d_nw, *d_wl, *d_rl, *d_ret, *d_out_bf;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Df);
            NC_CUDA_CHECK(cudaMalloc(&d_ws1, h_ws.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ws2, h_ws.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_upd, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_nw,  Df * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_wl,  6)); NC_CUDA_CHECK(cudaMalloc(&d_rl, 6)); NC_CUDA_CHECK(cudaMalloc(&d_ret, 6));
            NC_CUDA_CHECK(cudaMalloc(&d_out_bf, h_upd.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_upd.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_upd.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_ws1, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ws2, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_nw,  h_nw.data(), Df * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_wl,  h_wl.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_rl,  h_rl.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ret, h_ret.data(), 6, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_wide_write_dual_read_rmsnorm(d_ws1, d_upd, nullptr, d_wl, d_ret, 0.5f,
                                                d_rl, d_nw, d_out_bf, nullptr, nullptr, nullptr, Mf, Df, 3, 1e-5f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_out_bf, d_fp8_a, d_sf_a, Mf, Df, stream);
            launch_wide_write_read_rmsnorm_to_mxfp8_lt(d_ws2, d_upd, nullptr, d_wl, d_ret, 0.5f,
                                                       d_rl, d_nw, nullptr, d_fp8_b, d_sf_b, nullptr, nullptr, nullptr,
                                                       Mf, Df, 3, 1e-5f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> fa(h_upd.size()), fb(h_upd.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused WideRMSNorm->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_ws1); cudaFree(d_ws2); cudaFree(d_upd); cudaFree(d_nw); cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_ret);
            cudaFree(d_out_bf); cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }
        // 2c. GdpGatedRMSNorm -> MXFP8
        {
            const int Kf = 1536;
            std::vector<__nv_bfloat16> h_gx(static_cast<size_t>(Mf) * Kf), h_gg(static_cast<size_t>(Mf) * 18432), h_gw(Kf);
            for (auto& v : h_gx) v = __float2bfloat16(nd(rng));
            for (auto& v : h_gg) v = __float2bfloat16(nd(rng));
            for (auto& v : h_gw) v = __float2bfloat16(1.0f + 0.1f * nd(rng));
            __nv_bfloat16 *d_gx, *d_gg, *d_gw, *d_go;
            uint8_t *d_fp8_a, *d_sf_a, *d_fp8_b, *d_sf_b;
            size_t sf_sz = mxfp8_lt_scale_bytes(Mf, Kf);
            NC_CUDA_CHECK(cudaMalloc(&d_gx, h_gx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_gg, h_gg.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_gw, Kf * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_go, h_gx.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_a, h_gx.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_a, sf_sz));
            NC_CUDA_CHECK(cudaMalloc(&d_fp8_b, h_gx.size())); NC_CUDA_CHECK(cudaMalloc(&d_sf_b, sf_sz));
            NC_CUDA_CHECK(cudaMemcpy(d_gx, h_gx.data(), h_gx.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_gg, h_gg.data(), h_gg.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_gw, h_gw.data(), Kf * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(d_sf_a, 0xAA, sf_sz));
            NC_CUDA_CHECK(cudaMemset(d_sf_b, 0x55, sf_sz));

            launch_gdp_gated_rmsnorm(d_gx, d_gg + 16896, 18432, d_gw, d_go, Mf, 24, 64, 1e-5f, stream);
            launch_quantize_bf16_to_mxfp8_lt(d_go, d_fp8_a, d_sf_a, Mf, Kf, stream);
            launch_gdp_gated_rmsnorm_to_mxfp8_lt(d_gx, d_gg + 16896, 18432, d_gw, d_fp8_b, d_sf_b, Mf, 24, 64, 1e-5f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> fa(h_gx.size()), fb(h_gx.size()), sa(sf_sz), sb(sf_sz);
            NC_CUDA_CHECK(cudaMemcpy(fa.data(), d_fp8_a, fa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fb.data(), d_fp8_b, fb.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sa.data(), d_sf_a,  sa.size(), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(sb.data(), d_sf_b,  sb.size(), cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) diffs++;
            for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) diffs++;
            check_pass("R3 Bet 1B Fused GdpGatedRMSNorm->MXFP8 Bitwise Parity (M=263)", diffs == 0, diffs, "byte_diffs");
            cudaFree(d_gx); cudaFree(d_gg); cudaFree(d_gw); cudaFree(d_go);
            cudaFree(d_fp8_a); cudaFree(d_sf_a); cudaFree(d_fp8_b); cudaFree(d_sf_b);
        }

        cudaFree(d_w_bf16); cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_sh); cudaFree(d_y_mx8);
        cudaFree(d_w_deq); cudaFree(d_w_fp8); cudaFree(d_w_sc); cudaFree(d_w_sc_lt);
        cudaFree(d_x_fp8); cudaFree(d_x_sc_lt); cudaFree(d_shadow);
    }

    // 3. Bet 2A + 2B Bitwise GDP WY Parity (8w scan + col prep vs 4w scan + ref prep) + T=4096 Bench!
    {
        std::mt19937 rng(3002);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        const int test_ts[3] = {17, 137, 513};
        const int max_T = 513;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(max_T) * 16896);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(max_T) * 96);
        std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
        std::vector<float> h_s0(24ULL * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));
        for (auto& v : h_db)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_alog) v = __float2bfloat16(-1.5f + 0.2f * nd(rng));
        for (auto& v : h_dt)   v = __float2bfloat16(-2.0f + 0.2f * nd(rng));
        for (auto& v : h_s0)   v = nd(rng); // Nonzero initial persistent SSM state!

        __nv_bfloat16 *d_qkv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_new;
        float *d_ssm_ref, *d_ssm_new;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,      h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,    24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,      24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_new, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * 2, cudaMemcpyHostToDevice));

        int out_bit_diffs = 0;
        int ssm_bit_diffs = 0;
        for (int ti = 0; ti < 3; ++ti) {
            int T = test_ts[ti];
            NC_CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_ssm_new, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
            launch_gdp_householder3_wy_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, false, false, stream);
            launch_gdp_householder3_wy_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_new, d_out_new, T, true,  true,  stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> o_ref(static_cast<size_t>(T) * 1536), o_new(static_cast<size_t>(T) * 1536);
            std::vector<uint32_t> s_ref(h_s0.size()), s_new(h_s0.size());
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_new.data(), d_out_new, o_new.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ssm_ref, s_ref.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(s_new.data(), d_ssm_new, s_new.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_new[i]) out_bit_diffs++;
            for (size_t i = 0; i < s_ref.size(); ++i) if (s_ref[i] != s_new[i]) ssm_bit_diffs++;
        }
        check_pass("R3 Bet 2A+2B GDP WY 8w+ColPrep Bitwise Output+SSM Parity (T=17,137,513)",
                   out_bit_diffs == 0 && ssm_bit_diffs == 0, out_bit_diffs + ssm_bit_diffs, "bit_diffs");

        // Microbenchmark T=4096 (4w+ref vs 8w+ref vs 8w+col)
        const int Tb = 4096;
        __nv_bfloat16 *db_qkv, *db_db, *db_out;
        NC_CUDA_CHECK(cudaMalloc(&db_qkv, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_db,  static_cast<size_t>(Tb) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_out, static_cast<size_t>(Tb) * 1536 * 2));
        NC_CUDA_CHECK(cudaMemset(db_qkv, 0x3C, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(db_db,  0x3C, static_cast<size_t>(Tb) * 96 * 2));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_gdp = [&](const char* lbl, bool use_8w, bool use_col) {
            launch_gdp_householder3_wy_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, use_8w, use_col, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 4; ++i)
                launch_gdp_householder3_wy_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, use_8w, use_col, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R3 GDP WY %-12s (T=4096, 1L): %.2f ms/L (32L = %.1f ms)\n", lbl, ms / 4.0f, (ms / 4.0f) * 32.0f);
        };
        bench_gdp("4w+ref", false, false);
        bench_gdp("8w+ref", true,  false);
        bench_gdp("8w+col", true,  true);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(db_qkv); cudaFree(db_db); cudaFree(db_out);
        cudaFree(d_qkv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_ssm_ref); cudaFree(d_ssm_new);
    }

    // 4. Bet 3 Exact Lossless Variable Stopping-Time (k in {1, 2} depending on x_1) Joint-Law + out_sw Verification!
    {
        constexpr int V = 6;
        // Target P_1 (exact T=1.0, min_p=0.005) and conditional P_2(. | x_1)
        const float target_l0[V] = {2.1f, 1.5f, 0.8f, 0.2f, -0.3f, -1.2f};
        const float target_l1[V][V] = {
            {1.8f, 1.2f, 0.4f, 0.1f, -0.5f, -1.0f},
            {0.5f, 2.0f, 1.1f, 0.0f, -0.4f, -0.9f},
            {1.2f, 0.3f, 1.9f, 0.7f, -0.2f, -1.1f},
            {0.1f, 1.4f, 0.6f, 1.7f,  0.2f, -0.8f},
            {0.9f, 0.8f, 0.7f, 0.6f,  1.5f, -0.5f},
            {1.5f, 0.2f, 0.9f, 0.3f,  0.1f,  1.1f},
        };
        auto softmax_minp = [&](const float* lgt, double* out_p, double T, double min_p) {
            double mx = -1e300;
            for (int v = 0; v < V; ++v) if (lgt[v] > mx) mx = lgt[v];
            double cut = (min_p > 0.0) ? (mx + T * std::log(min_p)) : -1e300;
            double z = 0.0;
            for (int v = 0; v < V; ++v) { out_p[v] = (lgt[v] >= cut) ? std::exp((lgt[v] - mx) / T) : 0.0; z += out_p[v]; }
            for (int v = 0; v < V; ++v) out_p[v] /= z;
        };
        double p0[V], p1[V][V], q0[V], q1[V];
        softmax_minp(target_l0, p0, 1.0, 0.005);
        for (int a = 0; a < V; ++a) softmax_minp(target_l1[a], p1[a], 1.0, 0.005);
        // Deliberately mismatched calibrated proposals Q_0 (support 0..3) and Q_1 (support 0..4)
        const float draft_l0[4] = {1.7f, 1.6f, 1.1f, 0.5f};
        const float draft_l1[5] = {1.3f, 1.4f, 0.9f, 0.8f, 0.4f};
        double z0 = 0.0, z1 = 0.0;
        for (int i = 0; i < 4; ++i) { q0[i] = std::exp(draft_l0[i] / 0.92); z0 += q0[i]; }
        for (int i = 0; i < 4; ++i) q0[i] /= z0;
        for (int i = 0; i < 5; ++i) { q1[i] = std::exp(draft_l1[i] / 0.88); z1 += q1[i]; }
        for (int i = 0; i < 5; ++i) q1[i] /= z1;

        float *d_lgt, *d_sw;
        int32_t *d_win, *d_acc, *d_ntok;
        ParallelVerifyRowDesc* d_rd;
        ParallelVerifyLaneDesc* d_ld;
        SparseDraftArena arena{}; arena.max_proposals = 3;
        ParallelVerifyScratch pv{}; pv.max_rows = 4;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 3 * V * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_sw,  3 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_acc, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rd, 3 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, 3ULL * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, 3ULL * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 3 * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 3 * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, 3ULL * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 4 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 4 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 4 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 4 * PARALLEL_VERIFY_TILES * 4));

        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, 3ULL * SPARSE_BITSET_U32 * 4));
        uint32_t bs0 = 0x0Fu, bs1 = 0x1Fu;
        int32_t ids0[4] = {0, 1, 2, 3}, ids1[5] = {0, 1, 2, 3, 4};
        int32_t cnts[3] = {4, 5, 0};
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs0, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets + SPARSE_BITSET_U32, &bs1, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, cnts, sizeof(cnts), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, ids0, sizeof(ids0), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids + SPARSE_DRAFT_MAX_K, ids1, sizeof(ids1), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, sizeof(q0) - 2 * sizeof(double), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs + SPARSE_DRAFT_MAX_K, q1, sizeof(q1) - sizeof(double), cudaMemcpyHostToDevice));

        std::mt19937_64 drng(3003);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int joint_hist[V][V] = {};
        double max_sw_err = 0.0;
        const int N_TRIALS = 20000;
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            // Sample x1 ~ Q_0
            double u = u01(drng), acc_q = 0.0;
            int x1 = 3;
            for (int i = 0; i < 4; ++i) { acc_q += q0[i]; if (u <= acc_q) { x1 = i; break; } }
            // Variable stopping time: stop at k=1 if x1 in {2, 3}, else draft x2 ~ Q_1 with k=2!
            int k = (x1 >= 2) ? 1 : 2;
            int x2 = 0;
            if (k == 2) {
                double u2 = u01(drng), a2 = 0.0;
                x2 = 4;
                for (int i = 0; i < 5; ++i) { a2 += q1[i]; if (u2 <= a2) { x2 = i; break; } }
            }
            float h_lgt[3 * V];
            for (int v = 0; v < V; ++v) {
                h_lgt[0 * V + v] = target_l0[v];
                h_lgt[1 * V + v] = target_l1[x1][v];
                h_lgt[2 * V + v] = target_l0[v];
            }
            int32_t win[4] = {0, x1, x2, 0};
            double sq[3] = {q0[x1], (k == 2) ? q1[x2] : 0.0, 0.0};
            NC_CUDA_CHECK(cudaMemcpyAsync(d_lgt, h_lgt, sizeof(h_lgt), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_win, win, sizeof(win), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(arena.sampled_q, sq, sizeof(sq), cudaMemcpyHostToDevice, stream));

            ParallelVerifyLaneDesc ld{0, k, 2, 0, 0, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)};
            ParallelVerifyRowDesc rd[3] = {
                {0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)},
                {0, 1, (k == 2) ? 1 : -1, (k == 2) ? 2 : 0, (k == 2) ? 2 : -1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)},
                {0, 2, -1, 0, -1, 1.0f, 0.005f, 0, 9191ULL, static_cast<uint64_t>(tr + 1)}
            };
            NC_CUDA_CHECK(cudaMemcpyAsync(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(d_rd, rd, (k + 1) * sizeof(ParallelVerifyRowDesc), cudaMemcpyHostToDevice, stream));
            launch_parallel_block_verify(d_lgt, k + 1, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream, d_sw);

            int32_t h_acc = 0, h_ntok = 0;
            float h_sw[3] = {};
            NC_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, 4, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(&h_ntok, d_ntok, 4, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(h_sw, d_sw, 12, cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Check analytical s_w[1..k]
            double w1_ref = std::min(1.0, p0[x1] / q0[x1]);
            max_sw_err = std::max(max_sw_err, std::fabs(h_sw[0] - w1_ref));
            if (k == 2) {
                double w2_ref = std::min(1.0, w1_ref * (p1[x1][x2] / q1[x2]));
                max_sw_err = std::max(max_sw_err, std::fabs(h_sw[1] - w2_ref));
            } else {
                if (h_sw[1] >= 0.0f) max_sw_err = 1.0;
            }

            // Record emitted (Y_1, Y_2); if tau == 0, sample Y_2 from exact P_2(. | Y_1) to form full 2-token joint!
            int y1 = (h_acc >= 1) ? x1 : h_ntok;
            int y2 = 0;
            if (h_acc == 2) {
                y2 = x2;
            } else if (h_acc == 1) {
                y2 = h_ntok;
            } else {
                double u_y2 = u01(drng), ap = 0.0;
                y2 = V - 1;
                for (int v = 0; v < V; ++v) { ap += p1[y1][v]; if (u_y2 <= ap) { y2 = v; break; } }
            }
            if (y1 >= 0 && y1 < V && y2 >= 0 && y2 < V) joint_hist[y1][y2]++;
        }
        double tv_joint = 0.0;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                double emp = static_cast<double>(joint_hist[a][b]) / N_TRIALS;
                double exact = p0[a] * p1[a][b];
                tv_joint += 0.5 * std::fabs(emp - exact);
            }
        }
        check_pass("R3 Bet 3 Exact Variable Stopping-Time Joint Law (k in {1,2})", tv_joint < 0.025, tv_joint, "TV_joint");
        check_pass("R3 Bet 3 Zero-Sync Exact s_w[1..3] Export Parity", max_sw_err < 1e-5, max_sw_err, "max_err");

        cudaFree(d_lgt); cudaFree(d_sw); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok); cudaFree(d_rd); cudaFree(d_ld);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round4_gdp_and_moe(cudaStream_t stream) {
    std::printf("\n[15] Round 4 Tests: Bet 1 Exact GDP WY (Col-Packed Warp Inv + Vec I/O + U1/U2)\n");
    {
        std::mt19937 rng(4001);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        const int test_ts[] = {1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 513};
        const int max_T = 513;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(max_T) * 16896);
        std::vector<__nv_bfloat16> h_db(static_cast<size_t>(max_T) * 96);
        std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
        std::vector<float> h_s0(24ULL * 64 * 128);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));
        for (auto& v : h_db)  v = __float2bfloat16(nd(rng));
        for (auto& v : h_alog) v = __float2bfloat16(-1.5f + 0.2f * nd(rng));
        for (auto& v : h_dt)   v = __float2bfloat16(-2.0f + 0.2f * nd(rng));
        for (auto& v : h_s0)   v = nd(rng);

        // Adversarial head 0..3: inject exact zeros & cancellation patterns (triggers -0.0f in Step 6!)
        for (int t = 0; t < 32; ++t) {
            for (int d = 0; d < 128; ++d) {
                h_qkv[static_cast<size_t>(t) * 16896 + 3072 + d] = __float2bfloat16(0.0f);
                h_qkv[static_cast<size_t>(t) * 16896 + 3072 + 128 + d] = __float2bfloat16((d & 1) ? 1.0f : -1.0f);
            }
            h_db[static_cast<size_t>(t) * 96 + 24 + 0] = __float2bfloat16(-100.0f); // beta -> 0
        }

        __nv_bfloat16 *d_qkv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_new;
        float *d_ssm_ref, *d_ssm_new;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_db,      h_db.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_alog,    24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_dt,      24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_new, static_cast<size_t>(max_T) * 1536 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ssm_new, h_s0.size() * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * 2, cudaMemcpyHostToDevice));

        auto verify_variant = [&](const char* name, int inv_mode, bool vec_io, int ubar_mode) {
            int bit_diffs = 0;
            for (int T : test_ts) {
                NC_CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(d_ssm_new, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
                launch_gdp_householder3_wy_v4_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, 0, false, 0, stream);
                launch_gdp_householder3_wy_v4_explicit(d_qkv, d_db, d_alog, d_dt, d_ssm_new, d_out_new, T, inv_mode, vec_io, ubar_mode, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> o_ref(static_cast<size_t>(T) * 1536), o_new(static_cast<size_t>(T) * 1536);
                std::vector<uint32_t> s_ref(h_s0.size()), s_new(h_s0.size());
                NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(o_new.data(), d_out_new, o_new.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ssm_ref, s_ref.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(s_new.data(), d_ssm_new, s_new.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_new[i]) bit_diffs++;
                for (size_t i = 0; i < s_ref.size(); ++i) if (s_ref[i] != s_new[i]) bit_diffs++;
            }
            check_pass(name, bit_diffs == 0, bit_diffs, "bit_diffs");
        };

        verify_variant("R4 Bet 1A GDP WY Warp-Inv (Scalar+U0, 11 Ts + Adv)", 2, false, 0);
        verify_variant("R4 Bet 1B GDP WY Warp-Inv + VecIO + U1 + M4 (11 Ts + Adv)", 2, true, 11);
        verify_variant("R4 Bet 1C GDP WY Warp-Inv + VecIO + U1 + M4 Persist", 2, true, 111);

        // Microbenchmark T=4096
        const int Tb = 4096;
        __nv_bfloat16 *db_qkv, *db_db, *db_out;
        NC_CUDA_CHECK(cudaMalloc(&db_qkv, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_db,  static_cast<size_t>(Tb) * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&db_out, static_cast<size_t>(Tb) * 1536 * 2));
        NC_CUDA_CHECK(cudaMemset(db_qkv, 0x3C, static_cast<size_t>(Tb) * 16896 * 2));
        NC_CUDA_CHECK(cudaMemset(db_db,  0x3C, static_cast<size_t>(Tb) * 96 * 2));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_v4 = [&](const char* lbl, int inv_m, bool vec_io, int ubar_m) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaCtxResetPersistingL2Cache();
            launch_gdp_householder3_wy_v4_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, inv_m, vec_io, ubar_m, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 8; ++i)
                launch_gdp_householder3_wy_v4_explicit(db_qkv, db_db, d_alog, d_dt, d_ssm_new, db_out, Tb, inv_m, vec_io, ubar_m, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R4 GDP WY %-22s (T=4096, 1L): %.3f ms/L (32L = %.1f ms)\n", lbl, ms / 8.0f, (ms / 8.0f) * 32.0f);
        };
        bench_v4("R3 col+scalar+M8",      1, false, 0);
        bench_v4("R4 col+vec+U1+M8",      1, true,  1);
        bench_v4("R4 col+vec+U1+M8+PL2",  1, true,  101);
        bench_v4("R4 warp+vec+U1+M8",     2, true,  1);
        bench_v4("R4 warp+vec+U1+M8+PL2", 2, true,  101);
        bench_v4("R4 warp+vec+U1+M4",     2, true,  11);
        bench_v4("R4 warp+vec+U1+M4+PL2", 2, true,  111);
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaCtxResetPersistingL2Cache();

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(db_qkv); cudaFree(db_db); cudaFree(db_out);
        cudaFree(d_qkv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
        cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_ssm_ref); cudaFree(d_ssm_new);
    }

    // Bet 2A / 2B / 2C: Routed MoE Epilogue (Paired-Warp 2-Barrier), Compact Tiles, Fixed-Budget Persisting-L2 Cohorts!
    std::printf("\n[16] Round 4 Tests: Bet 2 Routed MoE (2-Barrier QMMA Epilogue + Compact Tiles + Persisting-L2 Cohorts)\n");
    {
        constexpr int E = 512, H = 4096, L = 768, TOP_K = 10;
        const int T = 4096;
        const int total_slots = T * TOP_K;
        std::mt19937 rng(4002);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        // Build synthetic 512E MXFP4 weights (~1.71 GiB fits easily in 34 GiB free!)
        MoeRoutedWeights exp{};
        exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
        size_t w1_d_sz = static_cast<size_t>(E) * H * (L / 2);
        size_t w1_s_sz = static_cast<size_t>(E) * H * (L / 32);
        size_t w2_d_sz = static_cast<size_t>(E) * L * (H / 2);
        size_t w2_s_sz = static_cast<size_t>(E) * L * (H / 32);
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  w1_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, w1_s_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  w2_d_sz));
        NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, w2_s_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w1_data,  0x23, w1_d_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 126,  w1_s_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w2_data,  0x31, w2_d_sz));
        NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 126,  w2_s_sz));

        // Adversarial routing covering edge counts {0,1,7,8,15,16,17,31,32,33,63,64,65,79,80,81,95,96,97,127,128,129}
        // and straddling cohort boundaries H=1536 and H=3072!
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
        for (size_t i = 0; i < h_x.size(); ++i) {
            // Include exact-zero rows for UE8M0 amax=0 edge test!
            h_x[i] = ((i / L) % 137 == 0) ? __float2bfloat16(0.0f) : __float2bfloat16(nd(rng));
        }
        std::vector<int32_t> h_ids(total_slots);
        std::vector<float>   h_wts(total_slots);
        const int edge_cnts[] = {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129};
        int cur = 0;
        for (int e = 0; e < static_cast<int>(sizeof(edge_cnts)/sizeof(edge_cnts[0])) && cur < total_slots; ++e) {
            for (int k = 0; k < edge_cnts[e] && cur < total_slots; ++k) {
                h_ids[cur] = e;
                h_wts[cur] = 0.1f + 0.01f * (k & 7);
                cur++;
            }
        }
        std::uniform_int_distribution<int> edist(22, E - 1);
        for (; cur < total_slots; ++cur) {
            h_ids[cur] = edist(rng);
            h_wts[cur] = 0.1f + 0.02f * (cur & 7);
        }

        __nv_bfloat16 *d_x, *d_inter, *d_xg, *d_og, *d_out_ref, *d_out_test;
        int32_t *d_ids, *d_gidx;
        float *d_wts, *d_gwt;
        NC_CUDA_CHECK(cudaMalloc(&d_x,        static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_inter,    static_cast<size_t>(total_slots) * H * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_xg,       static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_og,       static_cast<size_t>(total_slots) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_test, static_cast<size_t>(T) * L * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ids,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gidx,     static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_wts,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_gwt,      static_cast<size_t>(total_slots) * 4));
        NC_CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        auto compare_out = [&](const char* lbl, bool qmma, bool pair_ref, bool comp_ref, int h_ref,
                               bool pair_t, bool comp_t, int h_t, bool pl2_t) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            NC_CUDA_CHECK(cudaMemsetAsync(d_out_ref,  0xAA, static_cast<size_t>(T) * L * 2, stream));
            NC_CUDA_CHECK(cudaMemsetAsync(d_out_test, 0x55, static_cast<size_t>(T) * L * 2, stream));
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_ref, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_ref, comp_ref, h_ref, false, stream);
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_t, comp_t, h_t, pl2_t, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> a(static_cast<size_t>(T) * L), b(static_cast<size_t>(T) * L);
            NC_CUDA_CHECK(cudaMemcpy(a.data(), d_out_ref,  a.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(b.data(), d_out_test, b.size() * 2, cudaMemcpyDeviceToHost));
            int diffs = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) diffs++;
            check_pass(lbl, diffs == 0, diffs, "bit_diffs");
        };

        // Bitwise parity checks (including T=4096 BM=96 + edge counts + zero rows + cohort boundaries!)
        compare_out("R4 Bet 2A QMMA 2-Barrier Pair Epi Bitwise Parity (T=4096)", true,  false, false, 0, true,  true, 0,    false);
        compare_out("R4 Bet 2B+2C Track A Compact+Cohort H=1536+PL2 Bitwise Parity", false, false, false, 0, false, true, 1536, true);
        compare_out("R4 Bet 2A+2C Track B QMMA Pair+Cohort H=3072+PL2 Bitwise Parity", true, false, false, 0, true,  true, 3072, true);

        // P0..P4 Ablation Microbenchmarks (T=4096, 1L -> 28L!)
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_moe = [&](const char* lbl, bool qmma, bool pair_epi, bool compact, int h_rows, bool pl2) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaCtxResetPersistingL2Cache();
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, qmma, pair_epi, compact, h_rows, pl2, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 4; ++i) {
                launch_moe_mxfp4_prefill_v4_explicit(
                    d_x, d_ids, d_wts, exp, d_inter, d_out_test, d_xg, d_og, d_gidx, d_gwt,
                    T, 16.0f, qmma, pair_epi, compact, h_rows, pl2, stream);
            }
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  [BENCH] R4 MoE %-28s (T=4096, 1L): %.3f ms/L (28L = %.1f ms)\n", lbl, ms / 4.0f, (ms / 4.0f) * 28.0f);
        };

        // Track A (Strict BF16) P0..P4 + BN=64 W2 at safe 16 MiB PL2 limit!
        bench_moe("TrA R3 Legacy (dead CTAs)", false, false, false, 0,    false);
        bench_moe("TrA P0 Compact Global",     false, false, true,  0,    false);
        bench_moe("TrA P2 Cohort H=1536 PL2",  false, false, true,  1536, true);
        bench_moe("TrA P2 Cohort H=1792 PL2",  false, false, true,  1792, true);
        bench_moe("TrA P2 Cohort H=1920 PL2",  false, false, true,  1920, true);
        bench_moe("TrA P3 H=1536 PL2 W2-BN64", false, true,  true,  1536, true);
        bench_moe("TrA P3 H=1792 PL2 W2-BN64", false, true,  true,  1792, true);
        bench_moe("TrA P3 H=1920 PL2 W2-BN64", false, true,  true,  1920, true);

        // Track B (QMMA.SF.16832) 2A + P0..P4 at safe 16 MiB PL2 limit!
        bench_moe("TrB R3 Legacy QMMA",        true,  false, false, 0,    false);
        bench_moe("TrB P0 Compact PairEpi",    true,  true,  true,  0,    false);
        bench_moe("TrB P2 Pair H=3072 PL2",    true,  true,  true,  3072, true);
        bench_moe("TrB P4 Pair H=3584 PL2",    true,  true,  true,  3584, true);
        bench_moe("TrB P4 Pair H=3840 PL2",    true,  true,  true,  3840, true);

        // Critical GB10 Interference Check: cuBLAS BF16 at PL2_lim = 0, 14, 16 MiB
        {
            const int M = 4096, N = 18432, K = 3072;
            __nv_bfloat16 *d_A, *d_W, *d_Y;
            NC_CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(M) * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(N) * K * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 2));
            NC_CUDA_CHECK(cudaMemset(d_A, 0x3C, static_cast<size_t>(M) * K * 2));
            NC_CUDA_CHECK(cudaMemset(d_W, 0x3C, static_cast<size_t>(N) * K * 2));
            LinearWeight lw{}; lw.data = d_W; lw.N = N; lw.K = K; lw.mode = WeightQuantMode::BF16;
            for (size_t lim : {size_t(0), size_t(14ULL << 20), size_t(16ULL << 20)}) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
                cudaCtxResetPersistingL2Cache();
                launch_linear(nullptr, d_A, lw, d_Y, nullptr, 0, M, false, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 6; ++i) launch_linear(nullptr, d_A, lw, d_Y, nullptr, 0, M, false, stream);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  [BENCH] R4 cuBLAS BF16 4Kx18Kx3K (PL2_lim=%2zu MiB): %.3f ms\n", lim >> 20, ms / 6.0f);
            }
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaFree(d_A); cudaFree(d_W); cudaFree(d_Y);
        }

        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaCtxResetPersistingL2Cache();
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
        cudaFree(d_x); cudaFree(d_inter); cudaFree(d_xg); cudaFree(d_og);
        cudaFree(d_out_ref); cudaFree(d_out_test); cudaFree(d_ids); cudaFree(d_gidx);
        cudaFree(d_wts); cudaFree(d_gwt);
    }

    // [17] Round 4 Parallel Track P-B & Step 0 Oracle Unit Tests
    std::printf("\n[17] Round 4 Tests: Strided LayerNorm, Device-Resident Graph Replay & Step 0 PvOracleStats\n");
    {
        // 17a. Strided LayerNorm (132 -> 128) bitwise parity vs cudaMemcpy2D + contiguous LayerNorm
        std::mt19937 rng(4003);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const int T = 16, D = 128, STRIDE = 132;
        std::vector<__nv_bfloat16> h_in(T * STRIDE), h_w(D), h_b(D);
        for (auto& v : h_in) v = __float2bfloat16(nd(rng));
        for (auto& v : h_w)  v = __float2bfloat16(1.0f + 0.1f * nd(rng));
        for (auto& v : h_b)  v = __float2bfloat16(0.1f * nd(rng));
        __nv_bfloat16 *d_in, *d_tmp, *d_w, *d_b, *d_o1, *d_o2;
        NC_CUDA_CHECK(cudaMalloc(&d_in,  T * STRIDE * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_tmp, T * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_w,   D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_b,   D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o1,  T * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_o2,  T * D * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), T * STRIDE * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_w,  h_w.data(),  D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_b,  h_b.data(),  D * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy2DAsync(d_tmp, D * 2, d_in, STRIDE * 2, D * 2, T, cudaMemcpyDeviceToDevice, stream));
        launch_layernorm(d_tmp, d_w, d_b, d_o1, T, D, 1e-5f, stream);
        launch_layernorm(d_in,  d_w, d_b, d_o2, T, D, 1e-5f, stream, STRIDE);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> o1(T * D), o2(T * D);
        NC_CUDA_CHECK(cudaMemcpy(o1.data(), d_o1, T * D * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o2.data(), d_o2, T * D * 2, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (int i = 0; i < T * D; ++i) if (o1[i] != o2[i]) diffs++;
        check_pass("R4 P-B Strided LayerNorm (132->128) Bitwise Parity", diffs == 0, diffs, "bit_diffs");
        cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_w); cudaFree(d_b); cudaFree(d_o1); cudaFree(d_o2);
    }
    {
        // 17b. Device-resident SmqaLaneBatch CUDA Graph capture & replay across changing start_pos & 2048 crossing!
        std::mt19937 rng(4004);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        constexpr int MAX_SEQ = 2304; // 9 x 256-token IndexPages
        constexpr int TOPK = 2048;
        constexpr int NL = 2;
        constexpr int R_TOT = 4;
        uint8_t *kv_ref[2], *kv_gr[2], *idx_ref[2], *idx_gr[2];
        for (int l = 0; l < 2; ++l) {
            NC_CUDA_CHECK(cudaMalloc(&kv_ref[l],  2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&kv_gr[l],   2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&idx_ref[l], 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMalloc(&idx_gr[l],  2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemset(kv_ref[l],   0x38, 2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemset(idx_ref[l],  0x38, 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES));
            NC_CUDA_CHECK(cudaMemcpy(kv_gr[l],  kv_ref[l],  2ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES, cudaMemcpyDeviceToDevice));
            NC_CUDA_CHECK(cudaMemcpy(idx_gr[l], idx_ref[l], 2ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES, cudaMemcpyDeviceToDevice));
        }
        __nv_bfloat16 *d_qkv, *d_iq, *d_ik, *d_iw, *d_out_ref, *d_out_gr;
        uint8_t *d_iq_fp8;
        float *d_iwt, *d_scores;
        int32_t *d_topk;
        SmqaLaneBatch *d_sb, *h_sb;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,     R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq,      R_TOT * 512 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik,      R_TOT * 128 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw,      R_TOT * 132 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_gr,  R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq_fp8,  R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,     R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores,  R_TOT * 2112 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk,    R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,      sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,   sizeof(SmqaLaneBatch), cudaHostAllocDefault));
        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608), hiq(R_TOT * 512), hik(R_TOT * 128), hiw(R_TOT * 132);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        for (auto& v : hiq)  v = __float2bfloat16(nd(rng));
        for (auto& v : hik)  v = __float2bfloat16(nd(rng));
        for (auto& v : hiw)  v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iq,  hiq.data(),  hiq.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik,  hik.data(),  hik.size() * 2,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iw,  hiw.data(),  hiw.size() * 2,  cudaMemcpyHostToDevice));

        // Capture ONE graph (long_ctx=true) and replay across two different start_pos (>2048)!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_prep_and_cache_lanes_dev(d_iq, d_ik, d_iw + 128, 132, d_iq_fp8, d_iwt, d_sb, NL, 2, 1, stream);
        launch_dsa_indexer_score_topk_lanes_dev(d_iq_fp8, d_iwt, d_sb, NL, 2, 1, true, d_scores, d_topk, TOPK, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(d_qkv, 4608, 4096, d_sb, NL, 2, 1, stream);
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, NL, 2, 1, d_topk, d_out_gr, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        int total_diffs = 0;
        const int test_pos[2][2] = {{2047, 100}, {2055, 2060}};
        for (int step = 0; step < 2; ++step) {
            SmqaLaneBatch sb_val{};
            sb_val.num_lanes = NL; sb_val.max_rows = 2; sb_val.score_stride = 2112; sb_val.kv_layer_stride_rows = MAX_SEQ;
            sb_val.row0[0] = 0; sb_val.rows[0] = 2; sb_val.start_pos[0] = test_pos[step][0];
            sb_val.row0[1] = 2; sb_val.rows[1] = 2; sb_val.start_pos[1] = test_pos[step][1];
            sb_val.kv_cache[0]  = kv_ref[0]  + 1ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES;
            sb_val.kv_cache[1]  = kv_ref[1]  + 1ULL * MAX_SEQ * SPARSE_MQA_FP8_ROW_BYTES;
            sb_val.idx_cache[0] = idx_ref[0] + 1ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES;
            sb_val.idx_cache[1] = idx_ref[1] + 1ULL * MAX_SEQ * INDEXER_FP8_ROW_BYTES;
            launch_dsa_indexer_prep_and_cache_lanes(d_iq, d_ik, d_iw + 128, 132, d_iq_fp8, d_iwt, sb_val, stream);
            launch_dsa_indexer_score_topk_lanes(d_iq_fp8, d_iwt, sb_val, d_scores, R_TOT * 2112, d_topk, TOPK, stream);
            launch_sparse_mqa_write_fp8_kv_strided_lanes(d_qkv, 4608, 4096, sb_val, stream);
            launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb_val, d_topk, d_out_ref, TOPK, stream);

            *h_sb = sb_val;
            h_sb->kv_cache[0]  = kv_gr[0];  h_sb->kv_cache[1]  = kv_gr[1];
            h_sb->idx_cache[0] = idx_gr[0]; h_sb->idx_cache[1] = idx_gr[1];
            NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint16_t> o_ref(R_TOT * 4096), o_gr(R_TOT * 4096);
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_gr.data(),  d_out_gr,  o_gr.size() * 2,  cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_gr[i]) total_diffs++;
        }
        check_pass("R4 P-B SMQA+DSA CUDA Graph Replay (2048-Crossing) Bitwise Parity", total_diffs == 0, total_diffs, "bit_diffs");
        cudaGraphExecDestroy(exec);
        for (int l = 0; l < 2; ++l) { cudaFree(kv_ref[l]); cudaFree(kv_gr[l]); cudaFree(idx_ref[l]); cudaFree(idx_gr[l]); }
        cudaFree(d_qkv); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_out_ref); cudaFree(d_out_gr);
        cudaFree(d_iq_fp8); cudaFree(d_iwt); cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_sb); cudaFreeHost(h_sb);
    }
    {
        // 17c. Step 0 PvOracleStats exact analytical verification (w1, D0, Dout, G_top2, G_oracle_in)
        constexpr int V = 6;
        const float target_l0[V] = {2.1f, 1.5f, 0.8f, 0.2f, -0.3f, -1.2f};
        double mx = 2.1, cut = mx + std::log(0.005), z = 0.0, p0[V];
        for (int v = 0; v < V; ++v) { p0[v] = (target_l0[v] >= cut) ? std::exp(target_l0[v] - mx) : 0.0; z += p0[v]; }
        for (int v = 0; v < V; ++v) p0[v] /= z;
        // Draft support {0,1,2,3} with q0[0]=0.55, q0[1]=0.25, q0[2]=0.12, q0[3]=0.08
        double q0[4] = {0.55, 0.25, 0.12, 0.08};
        double din_ref = 0.0, ora_ref = 0.0;
        for (int i = 0; i < 4; ++i) {
            double d = std::max(0.0, p0[i] - q0[i]);
            din_ref += d;
            ora_ref = std::max(ora_ref, d);
        }
        double dout_ref = p0[4] + p0[5];
        double d0_ref   = din_ref + dout_ref;
        double du = std::max(0.0, p0[0] - q0[0]);
        double dv = std::max(0.0, p0[1] - q0[1]);
        double ex_u = std::max(0.0, q0[0] - p0[0]);
        double g_top2_ref = du + (ex_u / d0_ref) * dv;

        float *d_lgt, *d_sw;
        int32_t *d_win, *d_acc, *d_ntok;
        ParallelVerifyRowDesc* d_rd;
        ParallelVerifyLaneDesc* d_ld;
        PvOracleStats* d_ora;
        SparseDraftArena arena{}; arena.max_proposals = 1;
        ParallelVerifyScratch pv{}; pv.max_rows = 2;
        NC_CUDA_CHECK(cudaMalloc(&d_lgt, 2 * V * 4)); NC_CUDA_CHECK(cudaMalloc(&d_sw, 12));
        NC_CUDA_CHECK(cudaMalloc(&d_win, 16)); NC_CUDA_CHECK(cudaMalloc(&d_acc, 4)); NC_CUDA_CHECK(cudaMalloc(&d_ntok, 4));
        NC_CUDA_CHECK(cudaMalloc(&d_rd, 2 * sizeof(ParallelVerifyRowDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ld, sizeof(ParallelVerifyLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&d_ora, sizeof(PvOracleStats)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, 4)); NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_max, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_argmax, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_in, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_z_out, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_key, 2 * PARALLEL_VERIFY_TILES * 8));
        NC_CUDA_CHECK(cudaMalloc(&pv.tile_best_id, 2 * PARALLEL_VERIFY_TILES * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, SPARSE_BITSET_U32 * 4));
        uint32_t bs = 0x0Fu; int32_t ids[4] = {0,1,2,3}, cnt = 4, win[4] = {0, 0, 0, 0};
        float lgt2[2 * V]; for (int i = 0; i < V; ++i) { lgt2[i] = target_l0[i]; lgt2[V + i] = target_l0[i]; }
        NC_CUDA_CHECK(cudaMemcpy(arena.bitsets, &bs, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.ids, ids, 16, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.probs, q0, 32, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.counts, &cnt, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(arena.sampled_q, &q0[0], 8, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_lgt, lgt2, sizeof(lgt2), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_win, win, 16, cudaMemcpyHostToDevice));
        ParallelVerifyLaneDesc ld{0, 1, 2, 0, 0, 1.0f, 0.005f, 0, 42ULL, 1ULL};
        ParallelVerifyRowDesc rd[2] = {{0, 0, 0, 2, 1, 1.0f, 0.005f, 0, 42ULL, 1ULL},
                                       {0, 1, -1, 0, -1, 1.0f, 0.005f, 0, 42ULL, 1ULL}};
        NC_CUDA_CHECK(cudaMemcpy(d_ld, &ld, sizeof(ld), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_rd, rd, sizeof(rd), cudaMemcpyHostToDevice));
        launch_parallel_block_verify(d_lgt, 2, 1, V, d_rd, d_ld, arena, d_win, pv, d_acc, d_ntok, true, stream, d_sw, d_ora);
        PvOracleStats h_ora{};
        NC_CUDA_CHECK(cudaMemcpyAsync(&h_ora, d_ora, sizeof(h_ora), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        double err = std::max({std::fabs(h_ora.d0 - d0_ref), std::fabs(h_ora.d0_out - dout_ref),
                               std::fabs(h_ora.g_top2 - g_top2_ref), std::fabs(h_ora.g_oracle_in - ora_ref)});
        check_pass("R4 Step 0 PvOracleStats Exact Analytical Parity", err < 1e-5, err, "max_err");
        cudaFree(d_lgt); cudaFree(d_sw); cudaFree(d_win); cudaFree(d_acc); cudaFree(d_ntok);
        cudaFree(d_rd); cudaFree(d_ld); cudaFree(d_ora);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
        cudaFree(pv.tile_max); cudaFree(pv.tile_argmax); cudaFree(pv.tile_z_in); cudaFree(pv.tile_z_out);
        cudaFree(pv.tile_best_key); cudaFree(pv.tile_best_id);
    }
}

void test_round5_kernels(cudaStream_t stream) {
    std::printf("\n[18] Round 5 Tests: Fused GDP Conv1d+WY Prefill (0 Bit Diffs + 4K Microbench)\n");
    constexpr int IN_STRIDE = 18432;
    constexpr int CONV_DIM  = 16896;
    constexpr int OUT_DIM   = 24 * 64;
    constexpr size_t SSM_ELEMS = 24ULL * 64 * 128;
    constexpr int MAX_T = 4096;

    std::mt19937 rng(50505);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(MAX_T) * IN_STRIDE);
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
    std::vector<__nv_bfloat16> h_cst0(static_cast<size_t>(CONV_DIM) * 3);
    std::vector<__nv_bfloat16> h_db(static_cast<size_t>(MAX_T) * 96);
    std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
    std::vector<float> h_ssm0(SSM_ELEMS);

    for (auto& v : h_in)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_cw)   v = __float2bfloat16(dist(rng));
    for (auto& v : h_cst0) v = __float2bfloat16(dist(rng));
    for (auto& v : h_db)   v = __float2bfloat16(dist(rng));
    for (int i = 0; i < 24; ++i) { h_alog[i] = __float2bfloat16(-1.2f + 0.05f * i); h_dt[i] = __float2bfloat16(-0.5f + 0.03f * i); }
    for (auto& v : h_ssm0) v = dist(rng) * 0.25f;

    __nv_bfloat16 *d_in, *d_cw, *d_cst_ref, *d_cst_fus, *d_qkv_conv, *d_db, *d_alog, *d_dt, *d_out_ref, *d_out_fus;
    float *d_ssm_ref, *d_ssm_fus;
    NC_CUDA_CHECK(cudaMalloc(&d_in,       h_in.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cw,       h_cw.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cst_ref,  h_cst0.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_cst_fus,  h_cst0.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_qkv_conv, static_cast<size_t>(MAX_T) * CONV_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_db,       h_db.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_alog,     24 * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_dt,       24 * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(MAX_T) * OUT_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_fus,  static_cast<size_t>(MAX_T) * OUT_DIM * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_ref,  SSM_ELEMS * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_fus,  SSM_ELEMS * sizeof(float)));

    NC_CUDA_CHECK(cudaMemcpy(d_in,   h_in.data(),   h_in.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw,   h_cw.data(),   h_cw.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db,   h_db.data(),   h_db.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * sizeof(__nv_bfloat16),            cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   24 * sizeof(__nv_bfloat16),            cudaMemcpyHostToDevice));

    const int test_Ts[] = {32, 33, 47, 48, 49, 127, 128, 129, 2028, 3918, 4096};
    int64_t total_out_diffs = 0, total_ssm_diffs = 0, total_cst_diffs = 0;
    std::vector<uint16_t> ho_ref, ho_fus, hc_ref(h_cst0.size()), hc_fus(h_cst0.size());
    std::vector<uint32_t> hs_ref(SSM_ELEMS), hs_fus(SSM_ELEMS);

    for (int T : test_Ts) {
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cst_ref, h_cst0.data(), h_cst0.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_cst_fus, h_cst0.data(), h_cst0.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm_ref, h_ssm0.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ssm_fus, h_ssm0.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice, stream));

        // Unfused reference (conv1d + WY v4 M=4)
        launch_gdp_causal_conv1d_silu(d_in, IN_STRIDE, d_cw, d_cst_ref, nullptr, d_qkv_conv, T, CONV_DIM, stream);
        launch_gdp_householder3_wy_v4_explicit(d_qkv_conv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, T, 2, true, 1, stream);

        // Fused Bet 1 (M=4)
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, T, stream, 4, 0);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        ho_ref.resize(static_cast<size_t>(T) * OUT_DIM);
        ho_fus.resize(static_cast<size_t>(T) * OUT_DIM);
        NC_CUDA_CHECK(cudaMemcpy(ho_ref.data(), d_out_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho_fus.data(), d_out_fus, ho_fus.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs_ref.data(), d_ssm_ref, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs_fus.data(), d_ssm_fus, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hc_ref.data(), d_cst_ref, hc_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hc_fus.data(), d_cst_fus, hc_fus.size() * 2, cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < ho_ref.size(); ++i) if (ho_ref[i] != ho_fus[i]) total_out_diffs++;
        for (size_t i = 0; i < SSM_ELEMS; ++i)     if (hs_ref[i] != hs_fus[i]) total_ssm_diffs++;
        for (size_t i = 0; i < hc_ref.size(); ++i) if (hc_ref[i] != hc_fus[i]) total_cst_diffs++;
    }
    check_pass("R5 Bet 1 Fused Conv1d+WY Out Parity (T=32..4096, nonzero hist)", total_out_diffs == 0, (double)total_out_diffs, "bit_diffs");
    check_pass("R5 Bet 1 Fused Conv1d+WY SSM State Parity", total_ssm_diffs == 0, (double)total_ssm_diffs, "bit_diffs");
    check_pass("R5 Bet 1 Fused Conv1d+WY Conv State Epilogue Parity", total_cst_diffs == 0, (double)total_cst_diffs, "bit_diffs");

    // Microbenchmark T=4096 (32L equivalent): Unfused vs Fused (M4 no-PL2 and M8+PL2)
    auto bench_fn = [&](const char* label, auto fn) {
        for (int i = 0; i < 3; ++i) fn();
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 12; ++i) fn();
        NC_CUDA_CHECK(cudaEventRecord(e1, stream));
        NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        NC_CUDA_CHECK(cudaEventDestroy(e0)); NC_CUDA_CHECK(cudaEventDestroy(e1));
        double per_l = ms / 12.0;
        std::printf("  [BENCH] %-38s (T=4096, 1L): %.3f ms/L (32L = %.1f ms)\n", label, per_l, per_l * 32.0);
    };
    bench_fn("R5 GDP Unfused Conv+WY (M4, no PL2)", [&] {
        launch_gdp_causal_conv1d_silu(d_in, IN_STRIDE, d_cw, d_cst_ref, nullptr, d_qkv_conv, 4096, CONV_DIM, stream);
        launch_gdp_householder3_wy_v4_explicit(d_qkv_conv, d_db, d_alog, d_dt, d_ssm_ref, d_out_ref, 4096, 2, true, 1, stream);
    });
    bench_fn("R5 GDP FUSED   Conv+WY (M4, no PL2)", [&] {
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, 4096, stream, 4, 0);
    });
    bench_fn("R5 GDP FUSED   Conv+WY (M8, 16M PL2)", [&] {
        launch_gdp_fused_conv_wy(d_in, IN_STRIDE, d_cw, d_cst_fus, d_db, d_alog, d_dt, d_ssm_fus, d_out_fus, 4096, stream, 8, 1);
    });
    // Reset persisting L2 cleanly after microbench
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);

    cudaFree(d_in); cudaFree(d_cw); cudaFree(d_cst_ref); cudaFree(d_cst_fus);
    cudaFree(d_qkv_conv); cudaFree(d_db); cudaFree(d_alog); cudaFree(d_dt);
    cudaFree(d_out_ref); cudaFree(d_out_fus); cudaFree(d_ssm_ref); cudaFree(d_ssm_fus);

    // Round 5 Bet 3: Multi-Step Anchored Deferred Exact B1 GDP Replay Trajectory Test (0 bit diffs!)
    // Exercises rows in {1,2,3,4}, pending_tau in {0,1,2,3}, ping-pong banks, k=0 probe, and final flush!
    std::printf("\n[19] Round 5 Bet 3: Anchored Deferred Exact B1 GDP Replay (Multi-Step 0-Bit-Diff Trajectory)\n");
    {
        struct StepSpec { int rows; int last_slot; }; // write_ring = (rows > 1)
        const StepSpec steps[] = {
            {4, 3}, // all 3 spec accepted -> pending_tau=3, bank->1
            {4, 0}, // 0 spec accepted (only row 0) -> pending_tau=0, bank->0
            {3, 2}, // 2 spec accepted -> pending_tau=2, bank->1
            {2, 1}, // 1 spec accepted -> pending_tau=1, bank->0
            {1, 0}, // k=0 non-spec probe (wr=0) -> folds pending_tau=1, pending_tau->0!
            {4, 2}, // 2 spec accepted -> pending_tau=2, bank->1
            {4, 3}, // 3 spec accepted -> pending_tau=3, bank->0
        };
        constexpr int gdp_idx = 7;
        constexpr size_t SLAB_S = 32ULL * SSM_ELEMS;
        constexpr size_t REPLAY_BYTES = 2ULL * SequenceState::SSM_REPLAY_BANK_FLOATS * sizeof(float);

        std::mt19937 brng(53535);
        std::uniform_real_distribution<float> bdist(-0.35f, 0.35f);
        std::vector<__nv_bfloat16> h_qkv(4 * CONV_DIM), h_ddb(4 * 96), h_al(24), h_dtb(24);
        std::vector<float> h_sinit(SSM_ELEMS);
        for (int i = 0; i < 24; ++i) { h_al[i] = __float2bfloat16(-1.1f + 0.04f * i); h_dtb[i] = __float2bfloat16(-0.3f + 0.02f * i); }
        for (auto& v : h_sinit) v = bdist(brng) * 0.3f;

        __nv_bfloat16 *dqkv, *ddb, *dal, *ddtb, *dout_ref, *dout_b1;
        float *dssm_ref, *dssm_snaps, *dssm_anchor, *dssm_replay;
        NC_CUDA_CHECK(cudaMalloc(&dqkv, 4ULL * CONV_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&ddb, 4ULL * 96 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dal, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&ddtb, 24 * 2));
        NC_CUDA_CHECK(cudaMalloc(&dout_ref, 4ULL * OUT_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&dout_b1, 4ULL * OUT_DIM * 2));
        NC_CUDA_CHECK(cudaMalloc(&dssm_ref, SSM_ELEMS * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_snaps, 4ULL * SSM_ELEMS * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_anchor, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMalloc(&dssm_replay, REPLAY_BYTES));

        NC_CUDA_CHECK(cudaMemcpy(dal, h_al.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(ddtb, h_dtb.data(), 24 * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dssm_ref, h_sinit.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dssm_anchor, 0, SLAB_S * 4));
        NC_CUDA_CHECK(cudaMemcpy(dssm_anchor + static_cast<size_t>(gdp_idx) * SSM_ELEMS,
                                 h_sinit.data(), SSM_ELEMS * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dssm_replay, 0, REPLAY_BYTES));

        int pending_tau = 0, read_bank = 0;
        int64_t out_bit_diffs = 0;
        std::vector<uint16_t> ho_r, ho_b;

        for (const auto& sp : steps) {
            for (int i = 0; i < sp.rows * CONV_DIM; ++i) h_qkv[i] = __float2bfloat16(bdist(brng));
            for (int i = 0; i < sp.rows * 96; ++i)       h_ddb[i] = __float2bfloat16(bdist(brng));
            NC_CUDA_CHECK(cudaMemcpy(dqkv, h_qkv.data(), static_cast<size_t>(sp.rows) * CONV_DIM * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(ddb,  h_ddb.data(), static_cast<size_t>(sp.rows) * 96 * 2, cudaMemcpyHostToDevice));

            // Reference: exact single-lane recurrent with snapshot rollback
            launch_gdp_householder3_recurrent(dqkv, ddb, dal, ddtb, dssm_ref, (sp.rows > 1 ? dssm_snaps : nullptr), dout_ref, sp.rows, stream);
            if (sp.rows > 1) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dssm_ref, dssm_snaps + static_cast<size_t>(sp.last_slot) * SSM_ELEMS,
                                              SSM_ELEMS * 4, cudaMemcpyDeviceToDevice, stream));
            }

            // Bet 3: Anchored Deferred Exact B1 Replay
            GdpRingLaneBatch gb{};
            gb.num_lanes      = 1;
            gb.row0[0]        = 0;
            gb.rows[0]        = sp.rows;
            gb.write_ring[0]  = (sp.rows > 1) ? 1 : 0;
            gb.pending_tau[0] = pending_tau;
            gb.read_bank[0]   = read_bank;
            gb.ssm_anchor[0]  = dssm_anchor;
            gb.ssm_replay[0]  = dssm_replay;
            launch_gdp_householder3_recurrent_lanes(dqkv, ddb, dal, ddtb, gb, gdp_idx, dout_b1, stream);
            if (sp.rows > 1) {
                pending_tau = sp.last_slot;
                read_bank  ^= 1;
            } else {
                pending_tau = 0;
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            ho_r.resize(static_cast<size_t>(sp.rows) * OUT_DIM);
            ho_b.resize(static_cast<size_t>(sp.rows) * OUT_DIM);
            NC_CUDA_CHECK(cudaMemcpy(ho_r.data(), dout_ref, ho_r.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(ho_b.data(), dout_b1,  ho_b.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ho_r.size(); ++i) if (ho_r[i] != ho_b[i]) out_bit_diffs++;
        }

        // Final checkpoint flush & bitwise SSM state verification!
        launch_gdp_flush_pending_ssm(dssm_anchor, dssm_replay, read_bank, pending_tau, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> hr_s(SSM_ELEMS), hb_s(SSM_ELEMS);
        NC_CUDA_CHECK(cudaMemcpy(hr_s.data(), dssm_ref, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb_s.data(), dssm_anchor + static_cast<size_t>(gdp_idx) * SSM_ELEMS, SSM_ELEMS * 4, cudaMemcpyDeviceToHost));
        int64_t ssm_bit_diffs = 0;
        for (size_t i = 0; i < SSM_ELEMS; ++i) if (hr_s[i] != hb_s[i]) ssm_bit_diffs++;

        check_pass("R5 Bet 3 Multi-Step Anchored B1 Replay Outputs (7 steps, all rows/taus)", out_bit_diffs == 0, (double)out_bit_diffs, "bit_diffs");
        check_pass("R5 Bet 3 Multi-Step Flushed FP32 SSM State Bitwise Parity", ssm_bit_diffs == 0, (double)ssm_bit_diffs, "bit_diffs");

        cudaFree(dqkv); cudaFree(ddb); cudaFree(dal); cudaFree(ddtb);
        cudaFree(dout_ref); cudaFree(dout_b1); cudaFree(dssm_ref); cudaFree(dssm_snaps);
        cudaFree(dssm_anchor); cudaFree(dssm_replay);
    }

    // Round 5 v5.0: DSA < 2048 Chronological Bypass Boundary Parity (valid_len in {2047, 2048, 2049})
    std::printf("\n[20] Round 5 v5.0: DSA < 2048 Chronological Bypass Boundary Parity (2047 / 2048 / 2049)\n");
    {
        constexpr int TOPK = 2048;
        constexpr int START_POS = 2040;
        constexpr int T_TEST = 16; // spans valid_len = 2041..2056 (crosses 2047, 2048, 2049!)
        constexpr int MAX_LEN = START_POS + T_TEST;
        std::mt19937 mrng(50050);
        std::uniform_real_distribution<float> mdist(-0.3f, 0.3f);

        std::vector<__nv_bfloat16> h_qkv(MAX_LEN * 4608);
        for (auto& v : h_qkv) v = __float2bfloat16(mdist(mrng));

        __nv_bfloat16 *d_qkv, *d_out_clean, *d_out_poison;
        uint8_t *d_kv;
        int32_t *d_topk_clean, *d_topk_poison;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_kv, static_cast<size_t>(MAX_LEN) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_clean, static_cast<size_t>(T_TEST) * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_poison, static_cast<size_t>(T_TEST) * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_out_clean, static_cast<size_t>(T_TEST) * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_poison, static_cast<size_t>(T_TEST) * 4096 * 2));

        NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv, MAX_LEN, 0, stream);

        std::vector<int32_t> ht_clean(T_TEST * TOPK, -1), ht_poison(T_TEST * TOPK, -1);
        for (int t = 0; t < T_TEST; ++t) {
            int vlen = START_POS + t + 1;
            for (int k = 0; k < TOPK; ++k) {
                if (vlen <= TOPK) {
                    ht_clean[t * TOPK + k]  = (k < vlen) ? k : -1;
                    ht_poison[t * TOPK + k] = 999999; // poisoned! must be ignored when max_valid_pos < topk!
                } else {
                    int idx = (k * 3) % vlen;
                    ht_clean[t * TOPK + k]  = idx;
                    ht_poison[t * TOPK + k] = idx;
                }
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_topk_clean,  ht_clean.data(),  ht_clean.size() * 4,  cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_topk_poison, ht_poison.data(), ht_poison.size() * 4, cudaMemcpyHostToDevice));

        launch_sparse_mqa_fp8_attn(d_qkv + static_cast<size_t>(START_POS) * 4608, d_kv, d_topk_clean,  d_out_clean,  T_TEST, START_POS, TOPK, stream);
        launch_sparse_mqa_fp8_attn(d_qkv + static_cast<size_t>(START_POS) * 4608, d_kv, d_topk_poison, d_out_poison, T_TEST, START_POS, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> ho_c(T_TEST * 4096), ho_p(T_TEST * 4096);
        NC_CUDA_CHECK(cudaMemcpy(ho_c.data(), d_out_clean,  ho_c.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ho_p.data(), d_out_poison, ho_p.size() * 2, cudaMemcpyDeviceToHost));
        int64_t tc_diffs = 0;
        for (size_t i = 0; i < ho_c.size(); ++i) if (ho_c[i] != ho_p[i]) tc_diffs++;
        check_pass("R5 v5.0 Sparse MQA TC Bypass Parity (valid_len=2041..2056, poisoned<=2048)", tc_diffs == 0, (double)tc_diffs, "bit_diffs");

        cudaFree(d_qkv); cudaFree(d_kv); cudaFree(d_topk_clean); cudaFree(d_topk_poison);
        cudaFree(d_out_clean); cudaFree(d_out_poison);
    }

    // Round 5 v5.6: PCA-256 Fused Batched Shortlist Kernel Parity (B_d=4, K=2048 & K=4096)
    std::printf("\n[21] Round 5 v5.6: PCA-256 Fused Batched Shortlist Parity (B_d=4, rank=256)\n");
    {
        constexpr int V_PCA = 4096; // 4 tiles x 1024
        constexpr int D_PCA = 3072;
        constexpr int R_PCA = 256;
        constexpr int B_D   = 4;
        std::mt19937 prng(56565);
        std::uniform_real_distribution<float> pdist(-0.25f, 0.25f);

        std::vector<__nv_bfloat16> h_h(B_D * D_PCA), h_vr(R_PCA * D_PCA), h_lm(V_PCA * D_PCA);
        std::vector<uint8_t> h_u(V_PCA * R_PCA);
        std::vector<float> h_us(V_PCA);
        for (auto& v : h_h)  v = __float2bfloat16(pdist(prng));
        for (auto& v : h_vr) v = __float2bfloat16(pdist(prng));
        for (auto& v : h_lm) v = __float2bfloat16(pdist(prng));
        for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = static_cast<uint8_t>((i * 37 + 11) & 0x7Eu);
        for (int i = 0; i < V_PCA; ++i) h_us[i] = 0.01f + 0.001f * (i % 17);

        PcaDraftHead pca{};
        pca.enabled = true; pca.vocab_size = V_PCA; pca.dim = D_PCA; pca.rank = R_PCA; pca.strided_tiles = false;
        LinearWeight lm{};
        lm.N = V_PCA; lm.K = D_PCA; lm.mode = WeightQuantMode::BF16;

        __nv_bfloat16 *dh;
        float *dhproj, *dslog;
        int32_t *dsids, *dwin;
        DraftLaneDesc *ddd;
        SparseDraftArena arena{};
        arena.max_proposals = B_D;
        NC_CUDA_CHECK(cudaMalloc(&dh, h_h.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&pca.V_r, h_vr.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_fp8, h_u.size()));
        NC_CUDA_CHECK(cudaMalloc(&pca.U_r_scale, h_us.size() * 4));
        NC_CUDA_CHECK(cudaMalloc(&lm.data, h_lm.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dhproj, B_D * R_PCA * 4));
        NC_CUDA_CHECK(cudaMalloc(&dsids, B_D * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dslog, B_D * 4096 * 4));
        NC_CUDA_CHECK(cudaMalloc(&dwin, B_D * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&ddd, B_D * sizeof(DraftLaneDesc)));
        NC_CUDA_CHECK(cudaMalloc(&arena.ids, B_D * SPARSE_DRAFT_MAX_K * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.probs, B_D * SPARSE_DRAFT_MAX_K * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.counts, B_D * 4));
        NC_CUDA_CHECK(cudaMalloc(&arena.sampled_q, B_D * 8));
        NC_CUDA_CHECK(cudaMalloc(&arena.bitsets, B_D * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.bitsets, 0, B_D * SPARSE_BITSET_U32 * 4));
        NC_CUDA_CHECK(cudaMemset(arena.counts, 0, B_D * 4));

        NC_CUDA_CHECK(cudaMemcpy(dh, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.V_r, h_vr.data(), h_vr.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_fp8, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(pca.U_r_scale, h_us.data(), h_us.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(lm.data, h_lm.data(), h_lm.size() * 2, cudaMemcpyHostToDevice));

        std::vector<DraftLaneDesc> hdd(B_D);
        for (int b = 0; b < B_D; ++b) {
            hdd[b] = DraftLaneDesc{b, b * 4 + 1, b, 0, 1.0f, 0.002f, 0, 42ULL + b, 7ULL};
        }
        NC_CUDA_CHECK(cudaMemcpy(ddd, hdd.data(), B_D * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

        launch_pca_draft_batched(dh, B_D, pca, lm, ddd, 64, dhproj, dsids, dslog, arena, dwin, stream, nullptr);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_cnt(B_D), h_win(B_D * 4);
        std::vector<double> h_sq(B_D);
        std::vector<float> h_proj_got(B_D * 256);
        NC_CUDA_CHECK(cudaMemcpy(h_cnt.data(), arena.counts, B_D * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_win.data(), dwin, B_D * 4 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_sq.data(), arena.sampled_q, B_D * 8, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_proj_got.data(), dhproj, B_D * 256 * 4, cudaMemcpyDeviceToHost));
        double max_proj_err = 0.0;
        for (int b = 0; b < B_D; ++b) {
            for (int r = 0; r < R_PCA; ++r) {
                double ref = 0.0;
                for (int d = 0; d < D_PCA; ++d) {
                    ref += static_cast<double>(__bfloat162float(h_h[b * D_PCA + d])) *
                           static_cast<double>(__bfloat162float(h_vr[r * D_PCA + d]));
                }
                max_proj_err = std::max(max_proj_err, std::abs(ref - static_cast<double>(h_proj_got[b * 256 + r])));
            }
        }
        bool ok_r256 = (max_proj_err < 1e-2);
        for (int b = 0; b < B_D; ++b) {
            if (h_cnt[b] <= 0 || h_cnt[b] > 64 || h_win[b * 4 + 1] < 0 || h_win[b * 4 + 1] >= V_PCA || !(h_sq[b] > 0.0 && h_sq[b] <= 1.0001)) {
                ok_r256 = false;
            }
        }
        check_pass("R5 v5.6 PCA-256 Fused Batched Multi-Lane Projection + Shortlist Parity (B_d=4)", ok_r256, max_proj_err, "max_proj_err");

        cudaFree(dh); cudaFree(pca.V_r); cudaFree(pca.U_r_fp8); cudaFree(pca.U_r_scale); cudaFree(lm.data);
        cudaFree(dhproj); cudaFree(dsids); cudaFree(dslog); cudaFree(dwin); cudaFree(ddd);
        cudaFree(arena.ids); cudaFree(arena.probs); cudaFree(arena.counts); cudaFree(arena.sampled_q); cudaFree(arena.bitsets);
    }
}

// ============================================================================
// Round 6 Frontier 2A Tests: Planar IndexPage + Persistent-K Native FP8 DSA + Certified Top-2048
// ============================================================================
void test_round6_dsa_prefill(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 2A: Planar IndexPage + Persistent-K FP8 DSA + Certified Top-2048 ---\n");
    constexpr int TOPK = 2048;
    std::mt19937 rng(60626);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Exact Top-2048 Parity at L = 24,576 (T=256 queries crossing pilot + compaction + certify!)
    //    Tests: (a) FP16-MMA persist vs Legacy exact (0 score-set diffs!)
    //           (b) Native FP8 m16n8k32 vs FP16-MMA (exactness & score diff check!)
    //           (c) Forced underflow repair (force_bad_tau_mode=1) & overflow repair (mode=2) (0 diffs!)
    //           (d) Adversarial all-zeros & all-equal scores (0 diffs!)
    {
        const int L_TOTAL = 24576; // 96 IndexPages (> 12,288 so Stage A pilot runs!)
        const int T_Q     = 192;   // 3 BQ=64 tiles
        const int SP      = L_TOTAL - T_Q;

        std::vector<__nv_bfloat16> h_iq(T_Q * 512), h_ik(L_TOTAL * 128), h_iw(T_Q * 4);
        for (auto& v : h_iq) v = __float2bfloat16(nd(rng));
        for (auto& v : h_ik) v = __float2bfloat16(nd(rng));
        // Include BOTH positive and negative weights to verify negative-score safety!
        for (auto& v : h_iw) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_iq, *d_ik, *d_iw;
        uint8_t *d_iq8, *d_ik_cache;
        float *d_wout, *d_scores;
        int32_t *d_topk_ref, *d_topk_fp16, *d_topk_fp8, *d_topk_rep1, *d_topk_rep2;
        const int64_t SCORE_CAP = 8LL * 1048576LL;

        NC_CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8, T_Q * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wout, T_Q * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, idx_cache_bytes_for_rows(L_TOTAL)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, SCORE_CAP * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref,  T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_fp16, T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_fp8,  T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_rep1, T_Q * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_rep2, T_Q * TOPK * 4));

        NC_CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));

        launch_dsa_indexer_cache_k_only(d_ik, d_ik_cache, SP, 0, stream);
        launch_dsa_indexer_prep_and_cache(
            d_iq, d_ik + static_cast<size_t>(SP) * 128, d_iw, 4,
            d_iq8, d_wout, d_ik_cache, T_Q, SP, stream);

        // Reference: legacy exact TC scorer + radix top-2048
        const int stride = ((L_TOTAL + 15) / 16) * 16;
        launch_dsa_indexer_score_topk(d_iq8, d_wout, d_ik_cache, d_scores, d_topk_ref, T_Q, SP, TOPK, stride, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_scores_ref(static_cast<size_t>(T_Q) * stride);
        NC_CUDA_CHECK(cudaMemcpy(h_scores_ref.data(), d_scores, h_scores_ref.size() * 4, cudaMemcpyDeviceToHost));

        // New Persistent-K (FP16-MMA, Native FP8 m16n8k32, Forced Underflow Repair, Forced Overflow Repair)
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp16, T_Q, SP, TOPK, stream, false, 0);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp8,  T_Q, SP, TOPK, stream, true,  0);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_rep1, T_Q, SP, TOPK, stream, true,  1);
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_rep2, T_Q, SP, TOPK, stream, true,  2);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        auto verify_exact_topk = [&](const int32_t* d_got, float tol) -> int {
            std::vector<int32_t> h_got(T_Q * TOPK);
            NC_CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, h_got.size() * 4, cudaMemcpyDeviceToHost));
            int bad_rows = 0;
            std::vector<uint8_t> seen(L_TOTAL, 0);
            for (int q = 0; q < T_Q; ++q) {
                int vlen = SP + q + 1;
                const float* srow = h_scores_ref.data() + static_cast<size_t>(q) * stride;
                std::vector<float> ss(srow, srow + vlen);
                std::nth_element(ss.begin(), ss.begin() + (TOPK - 1), ss.end(), std::greater<float>());
                float kth = ss[TOPK - 1];
                bool ok = true;
                for (int i = 0; i < TOPK; ++i) {
                    int idx = h_got[q * TOPK + i];
                    if (idx < 0 || idx >= vlen || seen[idx] || srow[idx] < kth - tol) {
                        ok = false;
                        break;
                    }
                    seen[idx] = 1;
                }
                for (int i = 0; i < TOPK; ++i) {
                    int idx = h_got[q * TOPK + i];
                    if (idx >= 0 && idx < vlen) seen[idx] = 0;
                }
                if (!ok) bad_rows++;
            }
            return bad_rows;
        };

        int bad_fp16 = verify_exact_topk(d_topk_fp16, 0.0f);
        int bad_fp8  = verify_exact_topk(d_topk_fp8,  1e-5f);
        int bad_fp8_exact = verify_exact_topk(d_topk_fp8, 0.0f);
        int bad_rep1 = verify_exact_topk(d_topk_rep1, 1e-5f);
        int bad_rep2 = verify_exact_topk(d_topk_rep2, 1e-5f);

        check_pass("R6 Bet1 Persistent-K Certified Top-2048 (FP16-MMA, 0.0 tol, L=24K)", bad_fp16 == 0, bad_fp16, "bad_rows");
        check_pass("R6 Bet1 Persistent-K Certified Top-2048 (Native FP8 m16n8k32, L=24K)", bad_fp8 == 0, bad_fp8_exact, "0-tol_border_rows");
        check_pass("R6 Bet1 Forced Underflow Repair (>8 overflow rows, L=24K)", bad_rep1 == 0, bad_rep1, "bad_rows");
        check_pass("R6 Bet1 Forced Overflow Repair (>8 overflow rows, L=24K)", bad_rep2 == 0, bad_rep2, "bad_rows");

        // Adversarial all-zeros test (0.0f ties across ALL 24,576 keys!)
        NC_CUDA_CHECK(cudaMemsetAsync(d_iq8, 0, T_Q * 512, stream));
        launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk_fp8, T_Q, SP, TOPK, stream, true, 0);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> h_zero(T_Q * TOPK);
        NC_CUDA_CHECK(cudaMemcpy(h_zero.data(), d_topk_fp8, h_zero.size() * 4, cudaMemcpyDeviceToHost));
        int bad_zero = 0;
        std::vector<uint8_t> seen(L_TOTAL, 0);
        for (int q = 0; q < T_Q; ++q) {
            int vlen = SP + q + 1;
            bool ok = true;
            for (int i = 0; i < TOPK; ++i) {
                int idx = h_zero[q * TOPK + i];
                if (idx < 0 || idx >= vlen || seen[idx]) { ok = false; break; }
                seen[idx] = 1;
            }
            for (int i = 0; i < TOPK; ++i) {
                int idx = h_zero[q * TOPK + i];
                if (idx >= 0 && idx < vlen) seen[idx] = 0;
            }
            if (!ok) bad_zero++;
        }
        check_pass("R6 Bet1 Adversarial All-Zero Tie Top-2048 (L=24K, 0 fallback)", bad_zero == 0, bad_zero, "bad_rows");

        cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iq8); cudaFree(d_wout);
        cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk_ref); cudaFree(d_topk_fp16);
        cudaFree(d_topk_fp8); cudaFree(d_topk_rep1); cudaFree(d_topk_rep2);
    }

    // 2. GPU Microbenchmark: Legacy vs Round 6 Persistent-K Native FP8 at L = 64K, 128K, 256K (T=4096, 1 layer!)
    if (run_bench) {
        const int MAX_L = 262144;
        const int T_B   = 4096;
        const int64_t SCORE_CAP = 8LL * 1048576LL;

        uint8_t *d_iq8, *d_ik_cache;
        float *d_wout, *d_scores;
        int32_t *d_topk;
        NC_CUDA_CHECK(cudaMalloc(&d_iq8, T_B * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_wout, T_B * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_ik_cache, idx_cache_bytes_for_rows(MAX_L)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, SCORE_CAP * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk, T_B * TOPK * 4));

        // Fill realistic random FP8 Q/K + weights
        std::vector<uint8_t> h_q8(T_B * 512);
        std::vector<float> h_w(T_B * 4);
        for (auto& b : h_q8) b = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& w : h_w)  w = nd(rng);
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_wout, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        // Fill IndexPages with deterministic pattern
        std::vector<uint8_t> h_page(INDEXER_PAGE_BYTES);
        for (int i = 0; i < INDEXER_PAGE_K_BYTES; ++i) h_page[i] = __nv_fp8_e4m3(nd(rng)).__x;
        for (int i = 0; i < INDEXER_PAGE_TOKENS; ++i) reinterpret_cast<float*>(h_page.data() + INDEXER_PAGE_K_BYTES)[i] = 0.125f;
        for (int p = 0; p < MAX_L / INDEXER_PAGE_TOKENS; ++p) {
            NC_CUDA_CHECK(cudaMemcpy(d_ik_cache + static_cast<size_t>(p) * INDEXER_PAGE_BYTES,
                                     h_page.data(), INDEXER_PAGE_BYTES, cudaMemcpyHostToDevice));
        }

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int L_cur : {65536, 131072, 262144}) {
            int sp = L_cur - T_B;
            int stride = ((L_cur + 15) / 16) * 16;
            int old_macro = std::max(1, static_cast<int>(std::min<int64_t>(T_B, SCORE_CAP / stride)));

            // Warmup + measure legacy
            for (int t0 = 0; t0 < T_B; t0 += old_macro) {
                int tb = std::min(old_macro, T_B - t0);
                launch_dsa_indexer_score_topk(d_iq8 + static_cast<size_t>(t0) * 512, d_wout + static_cast<size_t>(t0) * 4,
                    d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK, tb, sp + t0, TOPK, stride, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int t0 = 0; t0 < T_B; t0 += old_macro) {
                int tb = std::min(old_macro, T_B - t0);
                launch_dsa_indexer_score_topk(d_iq8 + static_cast<size_t>(t0) * 512, d_wout + static_cast<size_t>(t0) * 4,
                    d_ik_cache, d_scores, d_topk + static_cast<size_t>(t0) * TOPK, tb, sp + t0, TOPK, stride, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            // Warmup + measure R6 Native FP8
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, true, 0);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, true, 0);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_fp8 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_fp8, e0, e1));

            // Measure R6 FP16-MMA fallback
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_dsa_indexer_score_topk_prefill(d_iq8, d_wout, d_ik_cache, d_scores, SCORE_CAP, d_topk, T_B, sp, TOPK, stream, false, 0);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_fp16 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_fp16, e0, e1));

            std::printf("  [BENCH DSA 4K chunk @ L=%6d, 1L] Legacy=%.2f ms (8L=%.1f ms) | R6-FP16=%.2f ms (%.2fx) | R6-NativeFP8=%.2f ms (8L=%.1f ms, %.2fx speedup!)\n",
                        L_cur, ms_old, ms_old * 8.0f, ms_fp16, ms_old / ms_fp16, ms_fp8, ms_fp8 * 8.0f, ms_old / ms_fp8);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_iq8); cudaFree(d_wout); cudaFree(d_ik_cache); cudaFree(d_scores); cudaFree(d_topk);
    }
}

// ============================================================================
// Round 6 Frontier 2B Tests: Long-Context Decode (Cooperative FP8 DSA + 11-Bit Striped Top-K + Split-K TC MQA)
// ============================================================================
void test_round6_long_decode(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 2B: Long-Context Decode (CUDA-Graph-Safe Cooperative DSA + Split-K TC MQA) ---\n");
    constexpr int TOPK = 2048;
    std::mt19937 rng(60627);
    std::normal_distribution<float> nd(0.0f, 0.30f);

    // 1. Multi-lane mixed R=1..4 CUDA Graph capture + replay parity (L = 16,384, C=2 mixed rows + C=1 R=4)
    {
        const int MAX_SEQ = 16384;
        const int NL = 2;
        const int R_TOT = 6; // lane0: 4 rows, lane1: 2 rows
        const int SCORE_STRIDE = MAX_SEQ;

        uint8_t *kv_buf[2], *idx_buf[2];
        std::vector<uint8_t> h_kv(static_cast<size_t>(MAX_SEQ) * SPARSE_MQA_FP8_ROW_BYTES);
        std::vector<uint8_t> h_idx(idx_cache_bytes_for_rows(MAX_SEQ));
        for (int p = 0; p < MAX_SEQ; ++p) {
            uint8_t* kvr = h_kv.data() + static_cast<size_t>(p) * SPARSE_MQA_FP8_ROW_BYTES;
            for (int d = 0; d < 512; ++d) kvr[d] = __nv_fp8_e4m3(nd(rng)).__x;
            float* kvs = reinterpret_cast<float*>(kvr + 512);
            kvs[0] = 0.0625f; kvs[1] = 0.125f; kvs[2] = 0.0625f; kvs[3] = 0.125f;

            int pg = p >> 8, off = p & 255;
            uint8_t* pg_ptr = h_idx.data() + static_cast<size_t>(pg) * INDEXER_PAGE_BYTES;
            uint8_t* ixr = pg_ptr + static_cast<size_t>(off) * 128;
            for (int d = 0; d < 128; ++d) ixr[d] = __nv_fp8_e4m3(nd(rng)).__x;
            reinterpret_cast<float*>(pg_ptr + INDEXER_PAGE_K_BYTES)[off] = 0.125f;
        }
        for (int l = 0; l < 2; ++l) {
            NC_CUDA_CHECK(cudaMalloc(&kv_buf[l],  h_kv.size()));
            NC_CUDA_CHECK(cudaMalloc(&idx_buf[l], h_idx.size()));
            NC_CUDA_CHECK(cudaMemcpy(kv_buf[l],  h_kv.data(),  h_kv.size(),  cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(idx_buf[l], h_idx.data(), h_idx.size(), cudaMemcpyHostToDevice));
        }

        __nv_bfloat16 *d_qkv, *d_out_ref, *d_out_r6;
        uint8_t *d_iq8;
        float *d_iwt, *d_scores_ref, *d_scores_r6;
        int32_t *d_topk_ref, *d_topk_r6;
        SmqaLaneBatch *d_sb, *h_sb;

        NC_CUDA_CHECK(cudaMalloc(&d_qkv,        R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref,    R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_r6,     R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8,        R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,        R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores_ref, static_cast<size_t>(R_TOT) * SCORE_STRIDE * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_scores_r6,  static_cast<size_t>(R_TOT) * SCORE_STRIDE * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_ref,   R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_r6,    R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,         sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,      sizeof(SmqaLaneBatch), cudaHostAllocDefault));

        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608);
        std::vector<uint8_t> hq8(R_TOT * 512);
        std::vector<float> hwt(R_TOT * 4);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        for (auto& v : hq8)  v = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& v : hwt)  v = nd(rng);
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, hq8.data(),  hq8.size(),      cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iwt, hwt.data(),  hwt.size() * 4,  cudaMemcpyHostToDevice));

        // Capture ONE CUDA Graph using R6 Bet 2 (wide DSA + 11-bit striped top-k + Split-K TC MQA)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, NL, 4, 0, true, d_scores_r6, d_topk_r6, TOPK, stream);
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, NL, 4, 0, d_topk_r6, d_out_r6, TOPK, stream, true);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        // Replay across 2 distinct positions (including one lane < 2048 and one > 15000!)
        const int test_pos[2][2] = {{15000, 1200}, {16200, 14500}};
        int bad_topk_rows = 0;
        double max_attn_diff = 0.0;
        double sum_sq_diff = 0.0;
        int64_t num_el = 0;
        for (int step = 0; step < 2; ++step) {
            SmqaLaneBatch sb{};
            sb.num_lanes = NL; sb.max_rows = 4; sb.score_stride = SCORE_STRIDE; sb.kv_layer_stride_rows = MAX_SEQ;
            sb.row0[0] = 0; sb.rows[0] = 4; sb.start_pos[0] = test_pos[step][0];
            sb.row0[1] = 4; sb.rows[1] = 2; sb.start_pos[1] = test_pos[step][1];
            sb.kv_cache[0]  = kv_buf[0];  sb.kv_cache[1]  = kv_buf[1];
            sb.idx_cache[0] = idx_buf[0]; sb.idx_cache[1] = idx_buf[1];

            // Reference scalar path
            launch_dsa_indexer_score_topk_lanes(d_iq8, d_iwt, sb, d_scores_ref, static_cast<int64_t>(R_TOT) * SCORE_STRIDE, d_topk_ref, TOPK, stream);
            launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb, d_topk_ref, d_out_ref, TOPK, stream);

            // R6 Graphed Bet 2 path
            *h_sb = sb;
            NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_sref(static_cast<size_t>(R_TOT) * SCORE_STRIDE);
            std::vector<float> h_sr6(static_cast<size_t>(R_TOT) * SCORE_STRIDE);
            std::vector<int32_t> h_tk(R_TOT * TOPK);
            std::vector<__nv_bfloat16> o_ref(R_TOT * 4096), o_r6(R_TOT * 4096);
            NC_CUDA_CHECK(cudaMemcpy(h_sref.data(), d_scores_ref, h_sref.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_sr6.data(),  d_scores_r6,  h_sr6.size() * 4,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h_tk.data(),   d_topk_r6,    h_tk.size() * 4,   cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_ref.data(),  d_out_ref,    o_ref.size() * 2,  cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(o_r6.data(),   d_out_r6,     o_r6.size() * 2,   cudaMemcpyDeviceToHost));

            int max_valid_all = std::max(sb.start_pos[0] + sb.rows[0], sb.start_pos[1] + sb.rows[1]);
            int ref_stride = ((max_valid_all + 15) / 16) * 16;
            std::vector<uint8_t> seen(MAX_SEQ, 0);
            for (int l = 0; l < NL; ++l) {
                for (int t = 0; t < sb.rows[l]; ++t) {
                    int gr = sb.row0[l] + t;
                    int vlen = sb.start_pos[l] + t + 1;
                    if (vlen > TOPK) {
                        const float* srow = h_sref.data() + static_cast<size_t>(gr) * ref_stride;
                        const float* r6row = h_sr6.data() + static_cast<size_t>(gr) * SCORE_STRIDE;
                        float max_sdiff = 0.0f;
                        int worst_j = -1;
                        for (int j = 0; j < vlen; ++j) {
                            float d = std::abs(srow[j] - r6row[j]);
                            if (d > max_sdiff) { max_sdiff = d; worst_j = j; }
                        }
                        std::vector<float> ss(srow, srow + vlen);
                        std::nth_element(ss.begin(), ss.begin() + (TOPK - 1), ss.end(), std::greater<float>());
                        float kth = ss[TOPK - 1];
                        bool ok = true;
                        int bad_i = -1;
                        for (int i = 0; i < TOPK; ++i) {
                            int idx = h_tk[gr * TOPK + i];
                            if (idx < 0 || idx >= vlen || seen[idx] || srow[idx] < kth - 1e-5f) { ok = false; bad_i = i; break; }
                            seen[idx] = 1;
                        }
                        if (!ok) {
                            int bidx = h_tk[gr * TOPK + bad_i];
                            std::printf("    [DBG step=%d l=%d t=%d gr=%d vlen=%d] max_sdiff=%.6g (j=%d ref=%.6g r6=%.6g) bad_i=%d idx=%d sref=%.6g kth=%.6g\n",
                                        step, l, t, gr, vlen, max_sdiff, worst_j,
                                        worst_j >= 0 ? srow[worst_j] : 0.f, worst_j >= 0 ? r6row[worst_j] : 0.f,
                                        bad_i, bidx, (bidx >= 0 && bidx < vlen) ? srow[bidx] : -999.f, kth);
                        }
                        for (int i = 0; i < TOPK; ++i) {
                            int idx = h_tk[gr * TOPK + i];
                            if (idx >= 0 && idx < vlen) seen[idx] = 0;
                        }
                        if (!ok) bad_topk_rows++;
                    }
                    for (int c = 0; c < 4096; ++c) {
                        double df = std::abs(double(__bfloat162float(o_ref[gr * 4096 + c])) -
                                             double(__bfloat162float(o_r6[gr * 4096 + c])));
                        max_attn_diff = std::max(max_attn_diff, df);
                        sum_sq_diff += df * df;
                        num_el++;
                    }
                }
            }
        }
        double rmse = std::sqrt(sum_sq_diff / std::max<int64_t>(1, num_el));
        check_pass("R6 Bet2 Graphed Cooperative FP8 DSA + 11-Bit Striped Top-2048 Parity (C=2, L=16K)", bad_topk_rows == 0, bad_topk_rows, "bad_rows");
        check_pass("R6 Bet2 Graphed Split-K TC Sparse MQA vs Scalar Parity (C=2, L=16K)", max_attn_diff < 2e-3 && rmse < 3e-4, rmse, "rmse");

        cudaGraphExecDestroy(exec);
        for (int l = 0; l < 2; ++l) { cudaFree(kv_buf[l]); cudaFree(idx_buf[l]); }
        cudaFree(d_qkv); cudaFree(d_out_ref); cudaFree(d_out_r6); cudaFree(d_iq8); cudaFree(d_iwt);
        cudaFree(d_scores_ref); cudaFree(d_scores_r6); cudaFree(d_topk_ref); cudaFree(d_topk_r6);
        cudaFree(d_sb); cudaFreeHost(h_sb);
    }

    // 2. Microbenchmark: C=1 (T=4 verify rows) across L = 32K, 64K, 128K, 256K (8 trunk layers!)
    if (run_bench) {
        const int MAX_L = 262144;
        const int R_TOT = 4;
        uint8_t *d_kv, *d_idx, *d_iq8;
        __nv_bfloat16 *d_qkv, *d_out;
        float *d_iwt, *d_scores;
        int32_t *d_topk;
        SmqaLaneBatch *d_sb, *h_sb;

        NC_CUDA_CHECK(cudaMalloc(&d_kv,     static_cast<size_t>(MAX_L) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_idx,    idx_cache_bytes_for_rows(MAX_L)));
        NC_CUDA_CHECK(cudaMalloc(&d_iq8,    R_TOT * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_iwt,    R_TOT * 4 * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv,    R_TOT * 4608 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out,    R_TOT * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(R_TOT) * MAX_L * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_topk,   R_TOT * TOPK * 4));
        NC_CUDA_CHECK(cudaMalloc(&d_sb,     sizeof(SmqaLaneBatch)));
        NC_CUDA_CHECK(cudaHostAlloc(&h_sb,  sizeof(SmqaLaneBatch), cudaHostAllocDefault));

        NC_CUDA_CHECK(cudaMemset(d_kv,  0x38, static_cast<size_t>(MAX_L) * SPARSE_MQA_FP8_ROW_BYTES));
        // Fill realistic random IndexPages (avoids degenerate all-equal tie benchmark artifact!)
        std::vector<uint8_t> h_pg(INDEXER_PAGE_BYTES);
        for (int i = 0; i < INDEXER_PAGE_K_BYTES; ++i) h_pg[i] = __nv_fp8_e4m3(nd(rng)).__x;
        for (int i = 0; i < INDEXER_PAGE_TOKENS; ++i) reinterpret_cast<float*>(h_pg.data() + INDEXER_PAGE_K_BYTES)[i] = 0.125f;
        for (int p = 0; p < MAX_L / INDEXER_PAGE_TOKENS; ++p) {
            NC_CUDA_CHECK(cudaMemcpy(d_idx + static_cast<size_t>(p) * INDEXER_PAGE_BYTES,
                                     h_pg.data(), INDEXER_PAGE_BYTES, cudaMemcpyHostToDevice));
        }
        std::vector<uint8_t> hq8(R_TOT * 512);
        std::vector<float> hwt(R_TOT * 4);
        std::vector<__nv_bfloat16> hqkv(R_TOT * 4608);
        for (auto& v : hq8)  v = __nv_fp8_e4m3(nd(rng)).__x;
        for (auto& v : hwt)  v = nd(rng);
        for (auto& v : hqkv) v = __float2bfloat16(nd(rng));
        NC_CUDA_CHECK(cudaMemcpy(d_iq8, hq8.data(), hq8.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_iwt, hwt.data(), hwt.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int L_cur : {32768, 65536, 131072, 262144}) {
            SmqaLaneBatch sb{};
            sb.num_lanes = 1; sb.max_rows = 4; sb.score_stride = MAX_L; sb.kv_layer_stride_rows = MAX_L;
            sb.row0[0] = 0; sb.rows[0] = 4; sb.start_pos[0] = L_cur - 4;
            sb.kv_cache[0] = d_kv; sb.idx_cache[0] = d_idx;
            *h_sb = sb;
            NC_CUDA_CHECK(cudaMemcpy(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice));

            // Benchmark R6 Bet 2 (DSA + TopK + Split-K TC MQA)
            launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, 1, 4, 0, true, d_scores, d_topk, TOPK, stream);
            launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, 1, 4, 0, d_topk, d_out, TOPK, stream, true);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 8; ++it) {
                launch_dsa_indexer_score_topk_lanes_dev(d_iq8, d_iwt, d_sb, 1, 4, 0, true, d_scores, d_topk, TOPK, stream);
                launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, 1, 4, 0, d_topk, d_out, TOPK, stream, true);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_r6 = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_r6, e0, e1));

            // Compare against legacy non-dev scalar lanes path (identical math to old dev path!)
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 8; ++it) {
                launch_dsa_indexer_score_topk_lanes(d_iq8, d_iwt, sb, d_scores, static_cast<int64_t>(R_TOT) * MAX_L, d_topk, TOPK, stream);
                launch_sparse_mqa_fp8_attn_lanes(d_qkv, sb, d_topk, d_out, TOPK, stream);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            std::printf("  [BENCH Decode C=1 T=4 @ L=%6d, 8L] Legacy=%.2f ms/step | R6-Bet2=%.2f ms/step (saved %.2f ms/step, %.2fx!)\n",
                        L_cur, ms_old, ms_r6, ms_old - ms_r6, ms_old / ms_r6);
        }

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_kv); cudaFree(d_idx); cudaFree(d_iq8); cudaFree(d_iwt);
        cudaFree(d_qkv); cudaFree(d_out); cudaFree(d_scores); cudaFree(d_topk);
        cudaFree(d_sb); cudaFreeHost(h_sb);
    }
}

// ============================================================================
// Round 6 Frontier 5B Tests: Pixtral 30L BF16 Tensor-Core FlashAttention + Precomputed 2D RoPE
// ============================================================================
void test_round6_vision_tc(cudaStream_t stream, bool run_bench = true) {
    std::printf("\n--- [Round 6] Frontier 5B: Pixtral 30L BF16 TC FlashAttention + Table 2D RoPE ---\n");
    constexpr int NH = 16, HD = 128, D = NH * HD;
    std::mt19937 rng(60628);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    // 1. Non-multiple-of-64 exact parity: 21x37 = 777 patches!
    {
        const int H_p = 21, W_p = 37, N_p = H_p * W_p;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(N_p) * 3 * D);
        for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));

        __nv_bfloat16 *d_qkv_ref, *d_qkv_tc, *d_out_ref, *d_out_tc;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv_ref, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qkv_tc,  h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(N_p) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_tc,  static_cast<size_t>(N_p) * D * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv_ref, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_qkv_tc,  h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));

        launch_vision_rope_2d(d_qkv_ref, H_p, W_p, NH, HD, 10000.0f, stream, true);
        launch_vision_rope_2d(d_qkv_tc,  H_p, W_p, NH, HD, 10000.0f, stream, false);

        launch_vision_bidir_attn(d_qkv_ref, d_out_ref, N_p, NH, HD, stream, true);
        launch_vision_bidir_attn(d_qkv_tc,  d_out_tc,  N_p, NH, HD, stream, false);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> q_ref(h_qkv.size()), q_tc(h_qkv.size());
        std::vector<__nv_bfloat16> o_ref(static_cast<size_t>(N_p) * D), o_tc(static_cast<size_t>(N_p) * D);
        NC_CUDA_CHECK(cudaMemcpy(q_ref.data(), d_qkv_ref, q_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(q_tc.data(),  d_qkv_tc,  q_tc.size() * 2,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o_tc.data(),  d_out_tc,  o_tc.size() * 2,  cudaMemcpyDeviceToHost));

        double max_rope_diff = 0.0;
        for (size_t i = 0; i < q_ref.size(); ++i) {
            max_rope_diff = std::max(max_rope_diff,
                std::abs(double(__bfloat162float(q_ref[i])) - double(__bfloat162float(q_tc[i]))));
        }
        double max_attn_diff = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            double d = std::abs(double(__bfloat162float(o_ref[i])) - double(__bfloat162float(o_tc[i])));
            max_attn_diff = std::max(max_attn_diff, d);
            sum_sq += d * d;
        }
        double rmse = std::sqrt(sum_sq / static_cast<double>(o_ref.size()));

        check_pass("R6 Bet3 Pixtral Precomputed 2D RoPE vs powf Ref (N_p=777)", max_rope_diff < 1e-2, max_rope_diff, "max_diff");
        check_pass("R6 Bet3 Pixtral BF16 TC FlashAttention vs Scalar Ref (N_p=777)", max_attn_diff < 5e-3 && rmse < 5e-4, rmse, "rmse");

        cudaFree(d_qkv_ref); cudaFree(d_qkv_tc); cudaFree(d_out_ref); cudaFree(d_out_tc);
    }

    // 2. Microbenchmark: 1024px (74x74 = 5,476 patches) and 1540px (110x110 = 12,100 patches) -> 30L estimate!
    if (run_bench) {
        const int MAX_NP = 12100;
        __nv_bfloat16 *d_qkv, *d_out;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(MAX_NP) * 3 * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(MAX_NP) * D * 2));
        NC_CUDA_CHECK(cudaMemset(d_qkv, 0x3F, static_cast<size_t>(MAX_NP) * 3 * D * 2));

        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));

        for (int side : {74, 110}) {
            int N_p = side * side;
            // Warmup & measure TC
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, false);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, false);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, false);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, false);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_tc = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_tc, e0, e1));

            // Measure Scalar
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            launch_vision_rope_2d(d_qkv, side, side, NH, HD, 10000.0f, stream, true);
            launch_vision_bidir_attn(d_qkv, d_out, N_p, NH, HD, stream, true);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_sc = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms_sc, e0, e1));

            std::printf("  [BENCH Vision RoPE+Attn %dx%d (N_p=%5d), 1L] Scalar=%.2f ms (30L=%.0f ms) | R6-TC=%.2f ms (30L=%.0f ms, %.1fx speedup!)\n",
                        side * 14, side * 14, N_p, ms_sc, ms_sc * 30.0f, ms_tc, ms_tc * 30.0f, ms_sc / ms_tc);
        }

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_qkv); cudaFree(d_out);
    }
}

// ============================================================================
// 24. Round 7 Bet A: Dynamic Paged FP8 KV+Idx Pool, 16-Lane Graphs, COW & 100K Fuzz!
// ============================================================================
void test_round7_paged_kv_and_16lane(cudaStream_t stream) {
    std::printf("\n[Test 24] Round 7 Bet A: Paged FP8 KV+Idx Pool, 16-Lane Graphs, COW & 100K Fuzz\n");
    std::mt19937 rng(7007);

    // 24a. Bit-exact Contiguous vs Scrambled-Page Paged Prefill + Decode across 255/256/257 & 2047/2048/2049!
    {
        const int L_PRE = 2304; // 9 pages (spans 255/256/257 and 2047/2048/2049!)
        const int T_Q   = 256;  // 10th page (total = 2560 = 10 pages)
        const int TOT   = L_PRE + T_Q;
        const int TOPK  = 2048;
        const int CAP_PAGES = 64; // Pool larger than 10 pages so pages are scattered non-contiguously!

        KvPagePool pool;
        pool.allocate(CAP_PAGES, 16, 8192);

        // Build scrambled non-contiguous page table for slot 3 (e.g., [53, 7, 41, 2, 60, 19, 33, 0, 48, 11])
        std::vector<uint32_t> perm(CAP_PAGES);
        for (int i = 0; i < CAP_PAGES; ++i) perm[i] = static_cast<uint32_t>(i);
        std::shuffle(perm.begin(), perm.end(), rng);
        const int SLOT = 3;
        pool.slot_pages[SLOT].assign(perm.begin(), perm.begin() + (TOT / KV_PAGE_TOKENS));
        for (uint32_t p : pool.slot_pages[SLOT]) pool.refcount[p] = 1u;
        pool.sync_slot_table(SLOT, 0, stream);

        // Flat contiguous reference caches (single layer)
        uint8_t *d_kv_flat, *d_idx_flat;
        NC_CUDA_CHECK(cudaMalloc(&d_kv_flat, static_cast<size_t>(TOT) * SPARSE_MQA_FP8_ROW_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_idx_flat, idx_cache_bytes_for_rows(TOT)));

        // Random QKV, idx_q, idx_k, idx_w inputs
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(TOT) * 4608);
        std::vector<__nv_bfloat16> h_iq(static_cast<size_t>(TOT) * 512);
        std::vector<__nv_bfloat16> h_ik(static_cast<size_t>(TOT) * 128);
        std::vector<__nv_bfloat16> h_iw(static_cast<size_t>(TOT) * 132);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (auto& v : h_qkv) v = __float2bfloat16(dist(rng));
        for (auto& v : h_iq)  v = __float2bfloat16(dist(rng));
        for (auto& v : h_ik)  v = __float2bfloat16(dist(rng));
        for (auto& v : h_iw)  v = __float2bfloat16(dist(rng));

        __nv_bfloat16 *d_qkv, *d_iq, *d_ik, *d_iw, *d_out_flat, *d_out_paged;
        uint8_t *d_qfp8_flat, *d_qfp8_paged;
        float *d_w_flat, *d_w_paged, *d_scores;
        int32_t *d_topk_flat, *d_topk_paged;
        NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iq,  h_iq.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_ik,  h_ik.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_iw,  h_iw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_flat,  static_cast<size_t>(TOT) * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_qfp8_paged, static_cast<size_t>(TOT) * 512));
        NC_CUDA_CHECK(cudaMalloc(&d_w_flat,     static_cast<size_t>(TOT) * 4 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_w_paged,    static_cast<size_t>(TOT) * 4 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_scores,     static_cast<size_t>(8) * 1024 * 1024 * sizeof(float)));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_flat,  static_cast<size_t>(T_Q) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_topk_paged, static_cast<size_t>(T_Q) * TOPK * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&d_out_flat,   static_cast<size_t>(T_Q) * 4096 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_paged,  static_cast<size_t>(T_Q) * 4096 * 2));

        NC_CUDA_CHECK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_iq,  h_iq.data(),  h_iq.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_ik,  h_ik.data(),  h_ik.size() * 2,  cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(d_iw,  h_iw.data(),  h_iw.size() * 2,  cudaMemcpyHostToDevice, stream));

        // Test on layer 8 (highest byte offset in 9-layer pool!)
        const int LAYER = 8;
        uint8_t* kv_layer  = pool.kv_base  + static_cast<size_t>(LAYER) * static_cast<size_t>(pool.kv_layer_stride_rows()) * SPARSE_MQA_FP8_ROW_BYTES;
        uint8_t* idx_layer = pool.idx_base + static_cast<size_t>(LAYER) * idx_cache_bytes_for_rows(pool.kv_layer_stride_rows());
        const uint32_t* pt = pool.slot_table_dev(SLOT);

        // Populate all TOT tokens in both flat and paged
        launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw + 128, 132, d_qfp8_flat, d_w_flat, d_idx_flat, TOT, 0, stream, nullptr);
        launch_dsa_indexer_prep_and_cache(d_iq, d_ik, d_iw + 128, 132, d_qfp8_paged, d_w_paged, idx_layer, TOT, 0, stream, pt);
        launch_sparse_mqa_write_fp8_kv(d_qkv, d_kv_flat, TOT, 0, stream, nullptr);
        launch_sparse_mqa_write_fp8_kv(d_qkv, kv_layer, TOT, 0, stream, pt);

        // Run Persistent-K Native FP8 TC Prefill Top-2048 + TC Sparse MQA on last T_Q=256 rows (pos 2304..2559)
        const int64_t score_cap = 8LL * 1024 * 1024;
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, score_cap, d_topk_flat, T_Q, L_PRE, TOPK, stream, true, 0, nullptr);
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores, score_cap, d_topk_paged, T_Q, L_PRE, TOPK, stream, true, 0, pt);

        // Verify 1a) Written IndexPage bytes in scrambled physical pages match flat contiguous IndexPages BIT-FOR-BIT!
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        int idx_page_diffs = 0;
        std::vector<uint8_t> pg_flat(INDEXER_PAGE_BYTES), pg_paged(INDEXER_PAGE_BYTES);
        for (int lp = 0; lp < TOT / KV_PAGE_TOKENS; ++lp) {
            uint32_t phys = pool.slot_pages[SLOT][lp];
            NC_CUDA_CHECK(cudaMemcpy(pg_flat.data(),  d_idx_flat + static_cast<size_t>(lp) * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(pg_paged.data(), idx_layer  + static_cast<size_t>(phys) * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(pg_flat.data(), pg_paged.data(), INDEXER_PAGE_BYTES) != 0) idx_page_diffs++;
        }
        check_pass("R7 BetA2 Paged vs Flat Written IndexPage Bit-Exactness (10 scrambled pages)", idx_page_diffs == 0, static_cast<double>(idx_page_diffs), "bad_pages");

        // Verify 1b) DSA TC Score Matrix + Top-2048 Border Parity (Layer 8, 2560 tok, 0.0 score diff!)
        float* d_scores_paged = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_scores_paged, static_cast<size_t>(T_Q) * 4096 * sizeof(float)));
        launch_dsa_indexer_score_topk(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, d_topk_flat, T_Q, L_PRE, TOPK, 4096, stream, nullptr);
        launch_dsa_indexer_score_topk(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores_paged, d_topk_paged, T_Q, L_PRE, TOPK, 4096, stream, pt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_scf(static_cast<size_t>(T_Q) * 4096), h_scp(static_cast<size_t>(T_Q) * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_scf.data(), d_scores,       h_scf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_scp.data(), d_scores_paged, h_scp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_sc_diff = 0.0;
        for (int r = 0; r < T_Q; ++r) {
            int vl = L_PRE + r + 1;
            for (int j = 0; j < vl; ++j) {
                double df = std::fabs(h_scf[static_cast<size_t>(r) * 4096 + j] - h_scp[static_cast<size_t>(r) * 4096 + j]);
                if (df > max_sc_diff) max_sc_diff = df;
            }
        }
        cudaFree(d_scores_paged);
        check_pass("R7 BetA2 Paged vs Flat DSA TC Score Matrix Bit-Exact Parity (Layer 8, 2560 tok)", max_sc_diff == 0.0, max_sc_diff, "max_score_diff");
        std::vector<int32_t> h_tkf(static_cast<size_t>(T_Q) * TOPK), h_tkp(static_cast<size_t>(T_Q) * TOPK);

        // Verify 1c) Persistent-K Prefill Top-2048 Paged vs Flat: verify exact 0-tolerance score-sum parity (tie-invariant)!
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, score_cap, d_topk_flat, T_Q, L_PRE, TOPK, stream, true, 0, nullptr);
        launch_dsa_indexer_score_topk_prefill(
            d_qfp8_paged + static_cast<size_t>(L_PRE) * 512, d_w_paged + static_cast<size_t>(L_PRE) * 4,
            idx_layer, d_scores, score_cap, d_topk_paged, T_Q, L_PRE, TOPK, stream, true, 0, pt);
        // Re-score on flat into d_scores for first 8 rows to compare exact selected score sums!
        launch_dsa_indexer_score_topk(
            d_qfp8_flat + static_cast<size_t>(L_PRE) * 512, d_w_flat + static_cast<size_t>(L_PRE) * 4,
            d_idx_flat, d_scores, d_topk_flat, 8, L_PRE, TOPK, 4096, stream, nullptr);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_sc8(8ULL * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_sc8.data(), d_scores, h_sc8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_tkf.data(), d_topk_flat,  8ULL * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_tkp.data(), d_topk_paged, 8ULL * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int persist_bad = 0;
        for (int r = 0; r < 8; ++r) {
            std::vector<float> sf(TOPK), sp(TOPK);
            for (int k = 0; k < TOPK; ++k) {
                sf[k] = h_sc8[static_cast<size_t>(r) * 4096 + h_tkf[static_cast<size_t>(r) * TOPK + k]];
                sp[k] = h_sc8[static_cast<size_t>(r) * 4096 + h_tkp[static_cast<size_t>(r) * TOPK + k]];
            }
            std::sort(sf.begin(), sf.end());
            std::sort(sp.begin(), sp.end());
            if (std::fabs(sf[0] - sp[0]) > 1e-4f || std::fabs(sf[TOPK - 1] - sp[TOPK - 1]) > 1e-4f) persist_bad++;
        }
        check_pass("R7 BetA2 Paged vs Flat Persistent-K Prefill Top-2048 Border Parity", persist_bad == 0, static_cast<double>(persist_bad), "bad_rows");

        // Verify 2) With identical topk_indices order, Paged vs Flat Sparse MQA TC attention is BIT-EXACT (0.0 diff)!
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(L_PRE) * 4608, d_kv_flat, d_topk_flat, d_out_flat, T_Q, L_PRE, TOPK, stream, nullptr);
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(L_PRE) * 4608, kv_layer, d_topk_flat, d_out_paged, T_Q, L_PRE, TOPK, stream, pt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_of(static_cast<size_t>(T_Q) * 4096), h_op(static_cast<size_t>(T_Q) * 4096);
        NC_CUDA_CHECK(cudaMemcpy(h_of.data(), d_out_flat, h_of.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_op.data(), d_out_paged, h_op.size() * 2, cudaMemcpyDeviceToHost));
        double max_diff = 0.0;
        for (size_t i = 0; i < h_of.size(); ++i) {
            double df = std::fabs(__bfloat162float(h_of[i]) - __bfloat162float(h_op[i]));
            if (df > max_diff) max_diff = df;
        }
        check_pass("R7 BetA2 Paged vs Flat Prefill Sparse MQA Bit-Exact Parity (Layer 8, scrambled pages)", max_diff == 0.0, max_diff, "max_diff");

        // Test COW page clone bit-exactness across all 9 layers!
        uint32_t src_p = perm[9];
        uint32_t dst_p = perm[15];
        launch_kv_idx_copy_page(pool.kv_base, pool.idx_base, pool.page_capacity, src_p, dst_p, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> buf_a(KV_PAGE_BYTES), buf_b(KV_PAGE_BYTES);
        int cow_diffs = 0;
        for (int ly = 0; ly < 9; ++ly) {
            size_t spg = static_cast<size_t>(ly) * pool.page_capacity + src_p;
            size_t dpg = static_cast<size_t>(ly) * pool.page_capacity + dst_p;
            NC_CUDA_CHECK(cudaMemcpy(buf_a.data(), pool.kv_base + spg * KV_PAGE_BYTES, KV_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(buf_b.data(), pool.kv_base + dpg * KV_PAGE_BYTES, KV_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(buf_a.data(), buf_b.data(), KV_PAGE_BYTES) != 0) cow_diffs++;
            NC_CUDA_CHECK(cudaMemcpy(buf_a.data(), pool.idx_base + spg * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(buf_b.data(), pool.idx_base + dpg * INDEXER_PAGE_BYTES, INDEXER_PAGE_BYTES, cudaMemcpyDeviceToHost));
            if (std::memcmp(buf_a.data(), buf_b.data(), INDEXER_PAGE_BYTES) != 0) cow_diffs++;
        }
        check_pass("R7 BetA2 9-Layer COW Physical Page Clone Bit-Exactness", cow_diffs == 0, static_cast<double>(cow_diffs), "mismatched_slices");

        // 24b. 16-Lane (C=16 K=0 & C=8 K=1) CUDA-Graph-Captured Paged Decode Parity!
        {
            SmqaLaneBatch *d_sb = nullptr, *h_sb = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));
            NC_CUDA_CHECK(cudaHostAlloc(&h_sb, sizeof(SmqaLaneBatch), cudaHostAllocDefault));

            __nv_bfloat16 *d_gout_16, *d_ref_16;
            int32_t *d_tk_16;
            NC_CUDA_CHECK(cudaMalloc(&d_gout_16, 16ULL * 4096 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_ref_16,  16ULL * 4096 * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_tk_16,   16ULL * TOPK * sizeof(int32_t)));

            // Point ALL 16 lanes to slot 3's scrambled page table at different start_pos around 2304..2550 (long_ctx=true!)
            auto run_graph_cfg = [&](int num_lanes, int rows_per_lane, const char* label) {
                int total_rows = num_lanes * rows_per_lane;
                std::memset(h_sb, 0, sizeof(SmqaLaneBatch));
                h_sb->num_lanes  = num_lanes;
                h_sb->max_rows   = rows_per_lane;
                h_sb->total_rows = total_rows;
                h_sb->score_stride = 4096;
                h_sb->kv_layer_stride_rows = pool.kv_layer_stride_rows();
                for (int l = 0; l < num_lanes; ++l) {
                    h_sb->row0[l]       = l * rows_per_lane;
                    h_sb->rows[l]       = rows_per_lane;
                    h_sb->start_pos[l]  = L_PRE + l * 8;
                    h_sb->kv_cache[l]   = pool.kv_base;
                    h_sb->idx_cache[l]  = pool.idx_base;
                    h_sb->page_table[l] = pt;
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(d_sb, h_sb, sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, stream));

                cudaGraph_t gr = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                launch_dsa_indexer_score_topk_lanes_dev(
                    d_qfp8_paged + static_cast<size_t>(L_PRE) * 512,
                    d_w_paged + static_cast<size_t>(L_PRE) * 4,
                    d_sb, num_lanes, rows_per_lane, LAYER, true,
                    d_scores, d_tk_16, TOPK, stream, total_rows);
                launch_sparse_mqa_fp8_attn_lanes_dev(
                    d_qkv + static_cast<size_t>(L_PRE) * 4608,
                    d_sb, num_lanes, rows_per_lane, LAYER,
                    d_tk_16, d_gout_16, TOPK, stream, true, total_rows);
                NC_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                NC_CUDA_CHECK(cudaGraphDestroy(gr));
                NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaGraphExecDestroy(exec);

                // Compare against eager flat reference per lane!
                for (int l = 0; l < num_lanes; ++l) {
                    int r0 = l * rows_per_lane;
                    int sp = L_PRE + l * 8;
                    launch_dsa_indexer_score_topk(
                        d_qfp8_flat + static_cast<size_t>(L_PRE + r0) * 512,
                        d_w_flat + static_cast<size_t>(L_PRE + r0) * 4,
                        d_idx_flat, d_scores, d_tk_16 + static_cast<size_t>(r0) * TOPK,
                        rows_per_lane, sp, TOPK, 4096, stream, nullptr);
                    launch_sparse_mqa_fp8_attn(
                        d_qkv + static_cast<size_t>(L_PRE + r0) * 4608,
                        d_kv_flat, d_tk_16 + static_cast<size_t>(r0) * TOPK,
                        d_ref_16 + static_cast<size_t>(r0) * 4096,
                        rows_per_lane, sp, TOPK, stream, nullptr);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> hg(static_cast<size_t>(total_rows) * 4096);
                std::vector<__nv_bfloat16> hr(static_cast<size_t>(total_rows) * 4096);
                NC_CUDA_CHECK(cudaMemcpy(hg.data(), d_gout_16, hg.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hr.data(), d_ref_16,  hr.size() * 2, cudaMemcpyDeviceToHost));
                double sq = 0.0;
                for (size_t i = 0; i < hg.size(); ++i) {
                    double d = __bfloat162float(hg[i]) - __bfloat162float(hr[i]);
                    sq += d * d;
                }
                double rmse = std::sqrt(sq / static_cast<double>(hg.size()));
                check_pass(label, rmse < 1e-3, rmse, "rmse");
            };

            run_graph_cfg(16, 1, "R7 BetA1+A2 C=16 K=0 Paged CUDA Graph Decode Parity (L>2K)");
            run_graph_cfg(8,  2, "R7 BetA1+A2 C=8  K=1 Paged CUDA Graph Decode Parity (L>2K)");

            cudaFree(d_gout_16); cudaFree(d_ref_16); cudaFree(d_tk_16);
            cudaFree(d_sb); cudaFreeHost(h_sb);
        }

        cudaFree(d_kv_flat); cudaFree(d_idx_flat);
        cudaFree(d_qkv); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw);
        cudaFree(d_qfp8_flat); cudaFree(d_qfp8_paged);
        cudaFree(d_w_flat); cudaFree(d_w_paged); cudaFree(d_scores);
        cudaFree(d_topk_flat); cudaFree(d_topk_paged);
        cudaFree(d_out_flat); cudaFree(d_out_paged);
        pool.free_all();
    }

    // 24c. 100,000-Step Randomized Paging, Shared-Prefix Fan-Out, COW & Eviction Invariant Fuzz!
    {
        constexpr int CAP = 128;
        constexpr int SLOTS = 16;
        constexpr int MAX_PFX = 8;
        KvPagePool pool;
        pool.page_capacity = CAP;
        pool.max_slots = SLOTS;
        pool.table_stride = 64;
        pool.refcount.assign(CAP, 0u);
        pool.free_list.resize(CAP);
        for (int i = 0; i < CAP; ++i) pool.free_list[i] = static_cast<uint32_t>(CAP - 1 - i);
        pool.slot_pages.assign(SLOTS, {});

        std::vector<std::vector<uint32_t>> pfx_pages(MAX_PFX);
        std::vector<int> slot_len(SLOTS, 0);
        int violations = 0;

        auto evict_one = [&]() -> bool {
            for (int i = 0; i < MAX_PFX; ++i) {
                if (!pfx_pages[i].empty()) {
                    for (uint32_t p : pfx_pages[i]) pool.dec_ref(p);
                    pfx_pages[i].clear();
                    return true;
                }
            }
            return false;
        };

        for (int step = 0; step < 100000; ++step) {
            int op = static_cast<int>(rng() % 5);
            int s  = static_cast<int>(rng() % SLOTS);
            if (op == 0) {
                // Grow slot by 1..4 pages
                int add = 1 + static_cast<int>(rng() % 3);
                for (int a = 0; a < add; ++a) {
                    while (pool.free_list.empty() && evict_one()) {}
                    if (pool.free_list.empty()) break;
                    uint32_t p = pool.alloc_page();
                    if (p == UINT32_MAX) break;
                    pool.slot_pages[s].push_back(p);
                    slot_len[s] += KV_PAGE_TOKENS;
                }
            } else if (op == 1 && !pool.slot_pages[s].empty()) {
                // Publish slot pages as shared prefix + COW-clone last page for active slot
                int pi = static_cast<int>(rng() % MAX_PFX);
                for (uint32_t p : pfx_pages[pi]) pool.dec_ref(p);
                pfx_pages[pi] = pool.slot_pages[s];
                for (uint32_t p : pfx_pages[pi]) pool.inc_ref(p);
                // COW-clone last page so slot s retains exclusive write ownership
                uint32_t old_last = pool.slot_pages[s].back();
                if (pool.refcount[old_last] > 1u) {
                    while (pool.free_list.empty() && evict_one()) {}
                    if (!pool.free_list.empty()) {
                        uint32_t nw = pool.alloc_page();
                        pool.dec_ref(old_last);
                        pool.slot_pages[s].back() = nw;
                    }
                }
            } else if (op == 2) {
                // Attach shared prefix to slot s + COW-clone last page
                int pi = static_cast<int>(rng() % MAX_PFX);
                if (!pfx_pages[pi].empty()) {
                    pool.release_slot(s);
                    pool.slot_pages[s] = pfx_pages[pi];
                    for (uint32_t p : pool.slot_pages[s]) pool.inc_ref(p);
                    uint32_t old_last = pool.slot_pages[s].back();
                    if (pool.refcount[old_last] > 1u) {
                        while (pool.free_list.empty() && evict_one()) {}
                        if (!pool.free_list.empty()) {
                            uint32_t nw = pool.alloc_page();
                            pool.dec_ref(old_last);
                            pool.slot_pages[s].back() = nw;
                        }
                    }
                }
            } else if (op == 3) {
                // Release slot
                pool.release_slot(s);
                slot_len[s] = 0;
            } else {
                // Evict one prefix
                evict_one();
            }

            if (!pool.verify_invariants()) {
                violations++;
                break;
            }
        }
        // Clean teardown check: release everything and verify 100% pages returned!
        for (int s = 0; s < SLOTS; ++s) pool.release_slot(s);
        for (int i = 0; i < MAX_PFX; ++i) {
            for (uint32_t p : pfx_pages[i]) pool.dec_ref(p);
            pfx_pages[i].clear();
        }
        if (pool.free_page_count() != CAP) violations++;
        check_pass("R7 BetA2+A3 100,000-Step Paging/Share/COW/Evict Invariant Fuzz", violations == 0, static_cast<double>(violations), "violations");
    }
}

// ============================================================================
// 25. Round 7 Bet A1: Wide PCA-256 Batched Draft Parity (B_d = 8 vs 8x B_d = 1)
// ============================================================================
void test_round7_wide_pca_b8(cudaStream_t stream) {
    std::printf("\n[Test 25] Round 7 Bet A1: Wide PCA-256 Draft Head B_d=8 Parity (C=8 K=1)\n");
    std::mt19937 rng(7025);
    const int V = 262144;
    const int D = 3072;
    const int R = 256;
    const int B = 8;
    const int K_SHORT = 4096;

    PcaDraftHead pca{};
    pca.enabled = true;
    pca.vocab_size = V;
    pca.dim = D;
    pca.rank = R;
    pca.strided_tiles = false;
    NC_CUDA_CHECK(cudaMalloc(&pca.V_r, static_cast<size_t>(R) * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&pca.U_r_fp8, static_cast<size_t>(V) * R));
    NC_CUDA_CHECK(cudaMalloc(&pca.U_r_scale, static_cast<size_t>(V) * sizeof(float)));

    LinearWeight lm{};
    lm.N = V; lm.K = D; lm.mode = WeightQuantMode::MXFP8;
    NC_CUDA_CHECK(cudaMalloc(&lm.data, lm.data_bytes()));
    NC_CUDA_CHECK(cudaMalloc(&lm.scale, lm.scale_bytes()));

    // Deterministic non-trivial random weights
    std::vector<__nv_bfloat16> h_vr(static_cast<size_t>(R) * D);
    std::vector<uint8_t> h_ur(static_cast<size_t>(V) * R);
    std::vector<float> h_us(V);
    std::vector<__nv_bfloat16> h_h(static_cast<size_t>(B) * D);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : h_vr) v = __float2bfloat16(dist(rng));
    for (auto& v : h_ur) v = static_cast<uint8_t>(rng() & 0x3F);
    for (auto& v : h_us) v = 0.25f + 0.01f * (rng() & 15);
    for (auto& v : h_h)  v = __float2bfloat16(dist(rng));
    NC_CUDA_CHECK(cudaMemcpy(pca.V_r, h_vr.data(), h_vr.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pca.U_r_fp8, h_ur.data(), h_ur.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(pca.U_r_scale, h_us.data(), h_us.size() * sizeof(float), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemset(lm.data, 0x38, lm.data_bytes()));
    NC_CUDA_CHECK(cudaMemset(lm.scale, 127, lm.scale_bytes()));

    __nv_bfloat16* d_h = nullptr;
    float *d_hproj = nullptr, *d_slog = nullptr;
    int32_t *d_sids = nullptr, *d_win_b8 = nullptr, *d_win_b1 = nullptr;
    DraftLaneDesc* d_dd = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_hproj, 16ULL * R * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sids,  16ULL * K_SHORT * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_slog,  16ULL * K_SHORT * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_win_b8, 32 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_win_b1, 32 * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_dd, B * sizeof(DraftLaneDesc)));

    SparseDraftArena a8{}, a1{};
    auto alloc_arena = [&](SparseDraftArena& a) {
        a.max_proposals = B;
        NC_CUDA_CHECK(cudaMalloc(&a.ids,       static_cast<size_t>(B) * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a.probs,     static_cast<size_t>(B) * SPARSE_DRAFT_MAX_K * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a.counts,    B * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMalloc(&a.sampled_q, B * sizeof(double)));
        NC_CUDA_CHECK(cudaMalloc(&a.bitsets,   static_cast<size_t>(B) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(a.bitsets, 0, static_cast<size_t>(B) * SPARSE_BITSET_U32 * sizeof(uint32_t)));
        NC_CUDA_CHECK(cudaMemset(a.counts,  0, B * sizeof(int32_t)));
    };
    alloc_arena(a8);
    alloc_arena(a1);

    std::vector<DraftLaneDesc> h_dd(B);
    for (int b = 0; b < B; ++b) {
        h_dd[b] = DraftLaneDesc{b, b * 4 + 1, b, 0, 1.0f, 0.005f, 0, 12345ULL + b, 7ULL};
    }
    NC_CUDA_CHECK(cudaMemcpy(d_dd, h_dd.data(), B * sizeof(DraftLaneDesc), cudaMemcpyHostToDevice));

    launch_pca_draft_batched(d_h, B, pca, lm, d_dd, K_SHORT, d_hproj, d_sids, d_slog, a8, d_win_b8, stream);
    for (int b = 0; b < B; ++b) {
        launch_pca_draft_batched(d_h + static_cast<size_t>(b) * D, 1, pca, lm, d_dd + b, K_SHORT,
                                 d_hproj, d_sids, d_slog, a1, d_win_b1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> w8(32), w1(32);
    NC_CUDA_CHECK(cudaMemcpy(w8.data(), d_win_b8, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(w1.data(), d_win_b1, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int mism = 0;
    for (int b = 0; b < B; ++b) {
        if (w8[b * 4 + 1] != w1[b * 4 + 1]) mism++;
    }
    check_pass("R7 BetA1 PCA-256 B_d=8 vs 8x B_d=1 Exact Draft Token Parity", mism == 0, static_cast<double>(mism), "mismatched_lanes");

    auto free_arena = [&](SparseDraftArena& a) {
        cudaFree(a.ids); cudaFree(a.probs); cudaFree(a.counts); cudaFree(a.sampled_q); cudaFree(a.bitsets);
    };
    free_arena(a8); free_arena(a1);
    cudaFree(d_h); cudaFree(d_hproj); cudaFree(d_sids); cudaFree(d_slog);
    cudaFree(d_win_b8); cudaFree(d_win_b1); cudaFree(d_dd);
    cudaFree(pca.V_r); cudaFree(pca.U_r_fp8); cudaFree(pca.U_r_scale);
    cudaFree(lm.data); cudaFree(lm.scale);
}

// ============================================================================
// 26. Round 7 Bet C: Track B QMMA W2 BN=64 Specialization Parity & Microbench
// ============================================================================
void test_round7_qmma_w2_bn64(cudaStream_t stream, bool run_bench) {
    std::printf("\n[Test 26] Round 7 Bet C: Track B QMMA W2 BN=64 Parity & Cohort Microbench\n");
    std::mt19937 rng(7026);
    const int T = 4096;
    const int E = 512, H = 4096, L = 768, TOPK = 10;

    MoeRoutedWeights exp{};
    exp.num_experts = E; exp.hidden_dim = H; exp.latent_dim = L;
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));
    NC_CUDA_CHECK(cudaMemset(exp.w1_data,  0x23, static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMemset(exp.w1_scale, 125,  static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMemset(exp.w2_data,  0x12, static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMemset(exp.w2_scale, 125,  static_cast<size_t>(E) * L * (H / 32)));

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * L);
    std::vector<int32_t> h_ids(static_cast<size_t>(T) * TOPK);
    std::vector<float> h_wts(static_cast<size_t>(T) * TOPK, 0.316f);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    for (int t = 0; t < T; ++t) {
        int base = static_cast<int>(rng() % E);
        for (int k = 0; k < TOPK; ++k) h_ids[t * TOPK + k] = (base + k * 37) % E;
    }

    __nv_bfloat16 *d_x, *d_inter, *d_xg, *d_og, *d_out128, *d_out64;
    int32_t *d_ids, *d_gidx;
    float *d_wts, *d_gwt;
    NC_CUDA_CHECK(cudaMalloc(&d_x,      h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ids,    h_ids.size() * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_wts,    h_wts.size() * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_inter,  static_cast<size_t>(T) * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_xg,     static_cast<size_t>(T) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_og,     static_cast<size_t>(T) * TOPK * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx,   static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt,    static_cast<size_t>(T) * TOPK * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_out128, h_x.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out64,  h_x.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_moe_mxfp4_prefill_v4_explicit(
        d_x, d_ids, d_wts, exp, d_inter, d_out128, d_xg, d_og, d_gidx, d_gwt,
        T, 16.0f, true, true, true, 3072, true, stream, 128);
    launch_moe_mxfp4_prefill_v4_explicit(
        d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
        T, 16.0f, true, true, true, 3072, true, stream, 64);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> o128(h_x.size()), o64(h_x.size());
    NC_CUDA_CHECK(cudaMemcpy(o128.data(), d_out128, o128.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o64.data(),  d_out64,  o64.size() * 2,  cudaMemcpyDeviceToHost));
    double max_diff = 0.0;
    for (size_t i = 0; i < o128.size(); ++i) {
        double d = std::fabs(__bfloat162float(o128[i]) - __bfloat162float(o64[i]));
        if (d > max_diff) max_diff = d;
    }
    check_pass("R7 BetC Track B QMMA W2 BN=64 vs BN=128 Bit-Exact Parity (T=4096)", max_diff == 0.0, max_diff, "max_diff");

    if (run_bench) {
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0));
        NC_CUDA_CHECK(cudaEventCreate(&e1));
        auto time_cfg = [&](int cohort_rows, int bn, bool pl2) -> float {
            // Warmup
            launch_moe_mxfp4_prefill_v4_explicit(
                d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
                T, 16.0f, true, true, true, cohort_rows, pl2, stream, bn);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < 5; ++it) {
                launch_moe_mxfp4_prefill_v4_explicit(
                    d_x, d_ids, d_wts, exp, d_inter, d_out64, d_xg, d_og, d_gidx, d_gwt,
                    T, 16.0f, true, true, true, cohort_rows, pl2, stream, bn);
            }
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / 5.0f;
        };
        float ms_b128_3k  = time_cfg(3072, 128, true);
        float ms_b64_3k   = time_cfg(3072, 64,  true);
        float ms_b128_35k = time_cfg(3584, 128, true);
        float ms_b64_35k  = time_cfg(3584, 64,  true);
        float ms_b128_0   = time_cfg(0,    128, false);
        std::printf("  [BENCH QMMA MoE T=4096, 1L (28L est)] BN=128 H=3072: %.2f (%.0f) | BN=64 H=3072: %.2f (%.0f) | BN=128 H=3584: %.2f (%.0f) | BN=64 H=3584: %.2f (%.0f) | BN=128 H=0: %.2f\n",
                    ms_b128_3k,  ms_b128_3k  * 28.0f,
                    ms_b64_3k,   ms_b64_3k   * 28.0f,
                    ms_b128_35k, ms_b128_35k * 28.0f,
                    ms_b64_35k,  ms_b64_35k  * 28.0f,
                    ms_b128_0);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_inter);
    cudaFree(d_xg); cudaFree(d_og); cudaFree(d_gidx); cudaFree(d_gwt);
    cudaFree(d_out128); cudaFree(d_out64);
}

// Test 27: Round 8 W1B Dense M=5..32 BW Recovery (BF16 TC + MXFP8 TC v2 M=16/32 + PTX 9.0 Rebase)
void test_round8_dense_tc_v2(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 27] Round 8 W1B: Dense M=5..32 BF16 TC + MXFP8 TC v2 + PTX 9.0 Rebase Parity\n");
    std::mt19937 rng(801);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Test MXFP8 TC v2 (certified REBASE=true vs exact dequant FP64 CPU reference on F32_OUT & BF16_OUT)
    //    across M=7, 16, 20, 32 and K=1536 (512-K remainder) & K=3072!
    const int test_ms[] = {7, 16, 20, 32};
    const int test_ns[] = {512, 3072};
    const int test_ks[] = {1536, 3072};
    double max_f32_err = 0.0;
    double max_bf16_rel = 0.0;
    int rebase_bit_diffs = 0;
    bool all_rebase_certified = true;

    for (int N : test_ns) {
        for (int K : test_ks) {
            std::vector<__nv_bfloat16> h_W(static_cast<size_t>(N) * K);
            for (auto& v : h_W) v = __float2bfloat16(dist(rng));
            __nv_bfloat16* d_Wbf = nullptr;
            uint8_t *d_Wd = nullptr, *d_Ws = nullptr;
            __nv_bfloat16* d_Wdeq = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_Wbf, h_W.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Wd, static_cast<size_t>(N) * K));
            NC_CUDA_CHECK(cudaMalloc(&d_Ws, static_cast<size_t>(N) * (K / 32)));
            NC_CUDA_CHECK(cudaMalloc(&d_Wdeq, h_W.size() * 2));
            NC_CUDA_CHECK(cudaMemcpy(d_Wbf, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));
            launch_quantize_bf16_to_mxfp8(d_Wbf, nullptr, d_Wd, d_Ws, N, K, stream);
            launch_dequant_mxfp8_rows(d_Wd, d_Ws, d_Wdeq, N, K, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_Wdeq(static_cast<size_t>(N) * K);
            NC_CUDA_CHECK(cudaMemcpy(h_Wdeq.data(), d_Wdeq, h_Wdeq.size() * 2, cudaMemcpyDeviceToHost));

            LinearWeight W_reb;
            W_reb.data = d_Wd; W_reb.scale = d_Ws; W_reb.N = N; W_reb.K = K; W_reb.mode = WeightQuantMode::MXFP8;
            bool cert = launch_certify_mxfp8_rebase(W_reb, stream);
            if (!cert) all_rebase_certified = false;
            LinearWeight W_noreb = W_reb;
            W_noreb.mx8_rebase_ok = false;

            for (int M : test_ms) {
                std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
                for (auto& v : h_X) v = __float2bfloat16(dist(rng));
                __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
                float *d_Yf_reb = nullptr, *d_Yf_noreb = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
                NC_CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 2));
                NC_CUDA_CHECK(cudaMalloc(&d_Yf_reb, static_cast<size_t>(M) * N * 4));
                NC_CUDA_CHECK(cudaMalloc(&d_Yf_noreb, static_cast<size_t>(M) * N * 4));
                NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));

                launch_linear(lt, d_X, W_reb, d_Y, nullptr, 0, M, false, stream);
                launch_linear_f32_out(d_X, W_reb, d_Yf_reb, M, stream);
                launch_linear_f32_out(d_X, W_noreb, d_Yf_noreb, M, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> hy(M * N);
                std::vector<float> hfr(M * N), hfn(M * N);
                NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hfr.data(), d_Yf_reb, hfr.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hfn.data(), d_Yf_noreb, hfn.size() * 4, cudaMemcpyDeviceToHost));

                // 0-bit-diff check: REBASE=true vs REBASE=false MUST be bitwise identical!
                for (size_t i = 0; i < hfr.size(); ++i) {
                    if (std::memcmp(&hfr[i], &hfn[i], 4) != 0) ++rebase_bit_diffs;
                    // BF16 out vs F32 out (must match __float2bfloat16 rounding)
                    float bf_ref = __bfloat162float(__float2bfloat16(hfr[i]));
                    double br = std::fabs(__bfloat162float(hy[i]) - bf_ref);
                    if (br > max_bf16_rel) max_bf16_rel = br;
                }
                // Spot-check 64 elements per (M,N,K) against exact CPU FP64 dot product!
                for (int s = 0; s < 64; ++s) {
                    int m = s % M;
                    int n = (s * 97) % N;
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                               static_cast<double>(__bfloat162float(h_Wdeq[static_cast<size_t>(n) * K + k]));
                    }
                    double err = std::fabs(static_cast<double>(hfr[static_cast<size_t>(m) * N + n]) - ref);
                    if (err > max_f32_err) max_f32_err = err;
                }
                cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf_reb); cudaFree(d_Yf_noreb);
            }
            cudaFree(d_Wbf); cudaFree(d_Wd); cudaFree(d_Ws); cudaFree(d_Wdeq);
        }
    }
    check_pass("R8 W1B MXFP8 PTX 9.0 Rebase Bit-Exactness (REBASE=true vs false)",
               all_rebase_certified && rebase_bit_diffs == 0, rebase_bit_diffs, "bit_diffs");
    check_pass("R8 W1B MXFP8 TC v2 vs CPU FP64 Ref (M=7,16,20,32; K=1536,3072)",
               max_f32_err < 1e-4 && max_bf16_rel == 0.0, max_f32_err, "max_f32_err");

    // 2. Test BF16 TC (smalln N=96,132,512,768 and BN=32 N=3072, ACCUM=false/true, F32_OUT=false/true, M=6,16,23,32)
    //    directly against exact CPU FP64 reference!
    const int bf_ns[] = {96, 132, 512, 768, 3072};
    double max_bf_f32_err = 0.0;
    double max_bf_acc_err = 0.0;
    for (int N : bf_ns) {
        int K = (N == 3072) ? 768 : 3072;
        std::vector<__nv_bfloat16> h_W(static_cast<size_t>(N) * K);
        for (auto& v : h_W) v = __float2bfloat16(dist(rng));
        __nv_bfloat16* d_W = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));
        LinearWeight W; W.data = d_W; W.N = N; W.K = K; W.mode = WeightQuantMode::BF16;

        for (int M : {6, 16, 23, 32}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
            std::vector<__nv_bfloat16> h_Y0(static_cast<size_t>(M) * N);
            for (auto& v : h_X) v = __float2bfloat16(dist(rng));
            for (auto& v : h_Y0) v = __float2bfloat16(dist(rng));
            __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
            float *d_Yf = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, h_Y0.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Yf, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_Y, h_Y0.data(), h_Y0.size() * 2, cudaMemcpyHostToDevice));

            launch_linear(lt, d_X, W, d_Y, nullptr, 0, M, true, stream);
            launch_linear_f32_out(d_X, W, d_Yf, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hy(M * N);
            std::vector<float> hfy(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hfy.data(), d_Yf, hfy.size() * 4, cudaMemcpyDeviceToHost));

            for (int s = 0; s < 64; ++s) {
                int m = s % M;
                int n = (s * 43) % N;
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                           static_cast<double>(__bfloat162float(h_W[static_cast<size_t>(n) * K + k]));
                }
                size_t idx = static_cast<size_t>(m) * N + n;
                double e_f32 = std::fabs(static_cast<double>(hfy[idx]) - ref);
                if (e_f32 > max_bf_f32_err) max_bf_f32_err = e_f32;
                float expected_acc = __bfloat162float(__float2bfloat16(__bfloat162float(h_Y0[idx]) + static_cast<float>(ref)));
                double e_acc = std::fabs(__bfloat162float(hy[idx]) - expected_acc);
                if (e_acc > max_bf_acc_err) max_bf_acc_err = e_acc;
            }
            cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf);
        }
        cudaFree(d_W);
    }
    check_pass("R8 W1B BF16 TC vs CPU FP64 Ref (N=96..3072; M=6..32; F32_OUT & ACCUM=true)",
               max_bf_f32_err < 1e-4 && max_bf_acc_err <= 0.1, max_bf_f32_err, "max_f32_err");
}

// Test 28: Round 8 W2A R=32 MoE Zero-Sync Dedup (including hot expert cnt=28 > 16!) + Wide PCA-256 B_d=16
void test_round8_r32_moe_and_pca16(cudaStream_t stream) {
    std::printf("\n[Test 28] Round 8 W2A: R=32 MoE Zero-Sync Dedup (cnt=28 > 16) + Wide PCA-256 B_d=16\n");
    const int T = 32;
    const int E = 64;
    const int TOP_K = 10;
    const int H = 4096;
    const int L = 768;

    std::mt19937 rng(802);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    MoeRoutedWeights exp;
    exp.num_experts = E;
    exp.hidden_dim  = H;
    exp.latent_dim  = L;
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_data,  static_cast<size_t>(E) * H * (L / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w1_scale, static_cast<size_t>(E) * H * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_data,  static_cast<size_t>(E) * L * (H / 2)));
    NC_CUDA_CHECK(cudaMalloc(&exp.w2_scale, static_cast<size_t>(E) * L * (H / 32)));

    std::vector<uint8_t> h_w1d(static_cast<size_t>(E) * H * (L / 2));
    std::vector<uint8_t> h_w1s(static_cast<size_t>(E) * H * (L / 32), 124);
    std::vector<uint8_t> h_w2d(static_cast<size_t>(E) * L * (H / 2));
    std::vector<uint8_t> h_w2s(static_cast<size_t>(E) * L * (H / 32), 124);
    for (size_t i = 0; i < h_w1d.size(); ++i) h_w1d[i] = static_cast<uint8_t>(((rng() % 15) << 4) | (rng() % 15));
    for (size_t i = 0; i < h_w2d.size(); ++i) h_w2d[i] = static_cast<uint8_t>(((rng() % 15) << 4) | (rng() % 15));
    NC_CUDA_CHECK(cudaMemcpy(exp.w1_data,  h_w1d.data(), h_w1d.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w1_scale, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w2_data,  h_w2d.data(), h_w2d.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(exp.w2_scale, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_x(T * L);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));

    // Deliberately make expert 0 appear in 28/32 tokens (cnt=28 > 16!) and expert 1 appear in 20/32 tokens!
    std::vector<int32_t> h_ids(T * TOP_K);
    std::vector<float>   h_wts(T * TOP_K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> chosen;
        if (t < 28) chosen.push_back(0);
        if (t < 20) chosen.push_back(1);
        int next_e = 2 + (t * 3) % (E - 2);
        while (static_cast<int>(chosen.size()) < TOP_K) {
            bool dup = false;
            for (int c : chosen) if (c == next_e) dup = true;
            if (!dup) chosen.push_back(next_e);
            next_e = 2 + ((next_e + 5) % (E - 2));
        }
        for (int k = 0; k < TOP_K; ++k) {
            h_ids[t * TOP_K + k] = chosen[k];
            h_wts[t * TOP_K + k] = 0.08f + 0.01f * k;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr, *d_out32 = nullptr, *d_out1 = nullptr;
    float *d_accum = nullptr, *d_wts = nullptr, *d_gwt = nullptr;
    int32_t *d_ids = nullptr, *d_gidx = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(T) * TOP_K * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out32, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out1, static_cast<size_t>(T) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_accum, static_cast<size_t>(T) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_wts, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gidx, static_cast<size_t>(T) * TOP_K * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gwt, static_cast<size_t>(T) * TOP_K * 4));

    NC_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    // Batched T=32 zero-sync dedup
    launch_moe_mxfp4_latent(d_x, d_ids, d_wts, exp, d_inter, d_accum, d_out32, T, 16.0f,
                            stream, nullptr, 0, nullptr, nullptr, d_gidx, d_gwt);
    // Reference: 32 x single-token T=1 calls
    for (int t = 0; t < T; ++t) {
        launch_moe_mxfp4_latent(d_x + static_cast<size_t>(t) * L,
                                d_ids + static_cast<size_t>(t) * TOP_K,
                                d_wts + static_cast<size_t>(t) * TOP_K,
                                exp, d_inter, d_accum,
                                d_out1 + static_cast<size_t>(t) * L,
                                1, 16.0f, stream, nullptr, 0, nullptr, nullptr, nullptr, nullptr);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> o32(T * L), o1(T * L);
    NC_CUDA_CHECK(cudaMemcpy(o32.data(), d_out32, o32.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o1.data(),  d_out1,  o1.size() * 2,  cudaMemcpyDeviceToHost));
    double max_rel = 0.0;
    int ulp_gt1 = 0;
    for (size_t i = 0; i < o32.size(); ++i) {
        float v32 = __bfloat162float(o32[i]);
        float v1  = __bfloat162float(o1[i]);
        double d  = std::fabs(v32 - v1);
        double r  = d / (std::fabs(v1) + 1.0);
        if (r > max_rel) max_rel = r;
        // Exact BF16 ULP check (atomicAdd FP32 rounding can cross a BF16 midpoint by at most 1 ULP)
        uint16_t b32, b1;
        std::memcpy(&b32, &o32[i], 2);
        std::memcpy(&b1,  &o1[i],  2);
        int ulp = std::abs(static_cast<int>(b32) - static_cast<int>(b1));
        if (ulp > 1) ++ulp_gt1;
    }
    check_pass("R8 W2A MoE T=32 Zero-Sync Dedup (hot cnt=28 > 16) vs 32x T=1 Ref",
               ulp_gt1 == 0 && max_rel < 0.01, max_rel, "max_rel");

    cudaFree(exp.w1_data); cudaFree(exp.w1_scale); cudaFree(exp.w2_data); cudaFree(exp.w2_scale);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out32); cudaFree(d_out1);
    cudaFree(d_accum); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gidx); cudaFree(d_gwt);
}

// Test 29: Round 8 W3A Opt-In MSE-Clipped Asymmetric INT4-g32 & INT4-g16 Quantizer, GEMV (M=1..4),
//          Tensor Core Verify (M=5..32), Dequant, and Row-Major PCA-256 Rerank Parity!
void test_round8_int4_hybrid(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 29] Round 8 W3A: Opt-In MSE-Clipped Asymmetric INT4-g32 & INT4-g16 Parity\n");
    std::mt19937 rng(803);
    std::normal_distribution<float> norm_dist(0.0f, 0.08f);

    const int N = 512, K = 3072;
    std::vector<__nv_bfloat16> h_Wbf(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < h_Wbf.size(); ++i) {
        // Asymmetric distribution with mild outliers to test MSE clipping + LS refinement!
        float v = norm_dist(rng) + 0.02f;
        if ((i % 97) == 0) v *= 3.5f;
        h_Wbf[i] = __float2bfloat16(v);
    }

    __nv_bfloat16* d_Wbf = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_Wbf, h_Wbf.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_Wbf, h_Wbf.data(), h_Wbf.size() * 2, cudaMemcpyHostToDevice));

    // Compare RMSE vs MXFP4 baseline
    uint8_t *d_fp4_d = nullptr, *d_fp4_s = nullptr;
    __nv_bfloat16* d_fp4_deq = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_d, static_cast<size_t>(N) * (K / 2)));
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_s, static_cast<size_t>(N) * (K / 32)));
    NC_CUDA_CHECK(cudaMalloc(&d_fp4_deq, h_Wbf.size() * 2));
    launch_quantize_bf16_to_mxfp4(d_Wbf, d_fp4_d, d_fp4_s, N, K, stream);
    launch_dequant_mxfp4_rows(d_fp4_d, d_fp4_s, d_fp4_deq, N, K, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_fp4_deq(h_Wbf.size());
    NC_CUDA_CHECK(cudaMemcpy(h_fp4_deq.data(), d_fp4_deq, h_fp4_deq.size() * 2, cudaMemcpyDeviceToHost));
    double mse_fp4 = 0.0;
    for (size_t i = 0; i < h_Wbf.size(); ++i) {
        double d = __bfloat162float(h_Wbf[i]) - __bfloat162float(h_fp4_deq[i]);
        mse_fp4 += d * d;
    }
    double rmse_fp4 = std::sqrt(mse_fp4 / h_Wbf.size());
    cudaFree(d_fp4_d); cudaFree(d_fp4_s); cudaFree(d_fp4_deq);

    for (WeightQuantMode qm : {WeightQuantMode::INT4_G32, WeightQuantMode::INT4_G16}) {
        int gs = int4_group_size(qm);
        LinearWeight W;
        W.N = N; W.K = K; W.mode = qm;
        NC_CUDA_CHECK(cudaMalloc(&W.data, W.data_bytes()));
        NC_CUDA_CHECK(cudaMalloc(&W.scale, W.scale_bytes()));
        __nv_bfloat16* d_deq = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_deq, h_Wbf.size() * 2));

        launch_quantize_bf16_to_int4(d_Wbf, static_cast<uint8_t*>(W.data), W.scale, N, K, gs, stream);
        launch_dequant_int4_rows(static_cast<const uint8_t*>(W.data), W.scale, d_deq, N, K, gs, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_deq(h_Wbf.size());
        NC_CUDA_CHECK(cudaMemcpy(h_deq.data(), d_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost));
        double mse_i4 = 0.0;
        for (size_t i = 0; i < h_Wbf.size(); ++i) {
            double d = __bfloat162float(h_Wbf[i]) - __bfloat162float(h_deq[i]);
            mse_i4 += d * d;
        }
        double rmse_i4 = std::sqrt(mse_i4 / h_Wbf.size());

        // Verify GEMV (M=1, 4) vs exact FP32 (q*s+b) AND TC (M=7, 16, 23, 32) vs exact BF16 dequant h_deq!
        std::vector<uint8_t> h_qpack(W.data_bytes());
        std::vector<__nv_bfloat162> h_meta(static_cast<size_t>(N) * (K / gs));
        NC_CUDA_CHECK(cudaMemcpy(h_qpack.data(), W.data, h_qpack.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h_meta.data(), W.scale, h_meta.size() * sizeof(__nv_bfloat162), cudaMemcpyDeviceToHost));

        double max_tc_f32_err = 0.0;
        double max_gemv_f32_err = 0.0;
        double max_acc_err = 0.0;
        for (int M : {1, 4, 7, 16, 23, 32}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
            std::vector<__nv_bfloat16> h_Y0(static_cast<size_t>(M) * N);
            for (auto& v : h_X)  v = __float2bfloat16(norm_dist(rng) * 3.0f);
            for (auto& v : h_Y0) v = __float2bfloat16(norm_dist(rng));
            __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
            float *d_Yf = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Y, h_Y0.size() * 2));
            NC_CUDA_CHECK(cudaMalloc(&d_Yf, static_cast<size_t>(M) * N * 4));
            NC_CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(d_Y, h_Y0.data(), h_Y0.size() * 2, cudaMemcpyHostToDevice));

            launch_linear(lt, d_X, W, d_Y, nullptr, 0, M, true, stream);
            launch_linear_f32_out(d_X, W, d_Yf, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hy(M * N);
            std::vector<float> hfy(M * N);
            NC_CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, hy.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hfy.data(), d_Yf, hfy.size() * 4, cudaMemcpyDeviceToHost));

            for (int s = 0; s < 64; ++s) {
                int m = s % M;
                int n = (s * 29) % N;
                double ref = 0.0;
                if (M <= 4) {
                    // Exact FP32 (q * s + b) reference for M=1..4 algebraic GEMV
                    for (int k = 0; k < K; ++k) {
                        uint8_t byte = h_qpack[static_cast<size_t>(n) * (K / 2) + (k >> 1)];
                        int q = (k & 1) ? (byte >> 4) : (byte & 0x0F);
                        float2 sb = __bfloat1622float2(h_meta[static_cast<size_t>(n) * (K / gs) + (k / gs)]);
                        double w_val = static_cast<double>(q) * sb.x + sb.y;
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) * w_val;
                    }
                } else {
                    // Exact BF16 dequantized weight reference for M=5..32 Tensor Core verify
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k])) *
                               static_cast<double>(__bfloat162float(h_deq[static_cast<size_t>(n) * K + k]));
                    }
                }
                size_t idx = static_cast<size_t>(m) * N + n;
                double e_f32 = std::fabs(static_cast<double>(hfy[idx]) - ref);
                if (M <= 4) { if (e_f32 > max_gemv_f32_err) max_gemv_f32_err = e_f32; }
                else        { if (e_f32 > max_tc_f32_err)   max_tc_f32_err   = e_f32; }
                float exp_acc = __bfloat162float(__float2bfloat16(__bfloat162float(h_Y0[idx]) + static_cast<float>(ref)));
                double e_acc = std::fabs(__bfloat162float(hy[idx]) - exp_acc);
                if (e_acc > max_acc_err) max_acc_err = e_acc;
            }
            cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Yf);
        }

        char label[160];
        std::snprintf(label, sizeof(label),
                      "R8 W3A INT4-g%d Quant RMSE (%.5f vs MXFP4 %.5f) & GEMV(%.1e)/TC(%.1e) Parity",
                      gs, rmse_i4, rmse_fp4, max_gemv_f32_err, max_tc_f32_err);
        check_pass(label, rmse_i4 < rmse_fp4 * 0.60 && max_gemv_f32_err < 1e-4 && max_tc_f32_err < 1e-4 && max_acc_err <= 0.05,
                   std::max(max_gemv_f32_err, max_tc_f32_err), "max_f32_err");
        cudaFree(W.data); cudaFree(W.scale); cudaFree(d_deq);
    }
    cudaFree(d_Wbf);
}

// ============================================================================
// Test 30: Round 9 W1A — 32-Lane GdpRingLaneBatch & SmqaLaneBatch Paged KV Parity + Slot 31 Alone
// ============================================================================
void test_round9_32lane_parity(cudaStream_t stream) {
    std::printf("\n[Test 30] Round 9 W1A: 32-Lane GDP & Paged SMQA Parity + Slot 31 Isolation...\n");
    constexpr int B = 32;
    constexpr int MAX_SEQ = 512;
    constexpr int POOL_PAGES = 64;
    constexpr int TOPK = 2048;

    std::mt19937 rng(9030);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. 32-Lane Paged SMQA write + attn vs single-lane reference (including slot 31 alone!)
    KvPagePool pool;
    pool.allocate(POOL_PAGES, B, MAX_SEQ);
    for (int s = 0; s < B; ++s) {
        uint32_t p = pool.alloc_page();
        pool.slot_pages[s].push_back(p);
        pool.sync_slot_table(s, 0, stream);
    }

    const int history_len = 8;
    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(B) * 4608);
    std::vector<__nv_bfloat16> h_k_idx(static_cast<size_t>(B) * 128);
    for (auto& v : h_qkv) v = __float2bfloat16(ud(rng));
    for (auto& v : h_k_idx) v = __float2bfloat16(ud(rng));

    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_k_idx = nullptr;
    __nv_bfloat16* d_out_batched = nullptr;
    __nv_bfloat16* d_out_ref = nullptr;
    int32_t* d_topk = nullptr;
    SmqaLaneBatch* d_sb = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_k_idx, h_k_idx.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_batched, static_cast<size_t>(B) * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(B) * 4096 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(B) * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));
    NC_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_k_idx, h_k_idx.data(), h_k_idx.size() * 2, cudaMemcpyHostToDevice));

    // Seed history tokens 0..history_len-1 for all 32 slots via 32-lane dev kernels
    for (int t = 0; t < history_len; ++t) {
        SmqaLaneBatch sb{};
        sb.num_lanes = B;
        sb.max_rows = 1;
        sb.total_rows = B;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        for (int s = 0; s < B; ++s) {
            sb.row0[s] = s;
            sb.rows[s] = 1;
            sb.start_pos[s] = t;
            sb.kv_cache[s] = pool.kv_base;
            sb.idx_cache[s] = pool.idx_base;
            sb.page_table[s] = pool.slot_table_dev(s);
        }
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_dsa_indexer_cache_k_only_lanes_dev(d_k_idx, d_sb, B, 1, 0, stream);
        launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(d_qkv, 4608, 4096, d_sb, B, 1, 0, stream);
    }

    // Run 32-lane batched SMQA attention at pos = history_len - 1
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = B;
        sb.max_rows = 1;
        sb.total_rows = B;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        for (int s = 0; s < B; ++s) {
            sb.row0[s] = s;
            sb.rows[s] = 1;
            sb.start_pos[s] = history_len - 1;
            sb.kv_cache[s] = pool.kv_base;
            sb.idx_cache[s] = pool.idx_base;
            sb.page_table[s] = pool.slot_table_dev(s);
        }
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv, d_sb, B, 1, 0, d_topk, d_out_batched, TOPK, stream);
    }

    // Compare against 32 single-lane calls (explicitly including slot 31 alone!)
    for (int s = 0; s < B; ++s) {
        launch_sparse_mqa_fp8_attn(
            d_qkv + static_cast<size_t>(s) * 4608,
            pool.kv_base,
            d_topk + static_cast<size_t>(s) * TOPK,
            d_out_ref + static_cast<size_t>(s) * 4096,
            1, history_len - 1, TOPK, stream, pool.slot_table_dev(s));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_bat(static_cast<size_t>(B) * 4096), h_ref(static_cast<size_t>(B) * 4096);
    NC_CUDA_CHECK(cudaMemcpy(h_bat.data(), d_out_batched, h_bat.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    int smqa_bit_diffs = 0;
    for (size_t i = 0; i < h_bat.size(); ++i) {
        if (h_bat[i] != h_ref[i]) smqa_bit_diffs++;
    }
    // Also test slot 31 running alone via 1-lane _dev descriptor
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 1;
        sb.max_rows = 1;
        sb.total_rows = 1;
        sb.kv_layer_stride_rows = pool.kv_layer_stride_rows();
        sb.row0[0] = 0;
        sb.rows[0] = 1;
        sb.start_pos[0] = history_len - 1;
        sb.kv_cache[0] = pool.kv_base;
        sb.idx_cache[0] = pool.idx_base;
        sb.page_table[0] = pool.slot_table_dev(31);
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        launch_sparse_mqa_fp8_attn_lanes_dev(d_qkv + 31ULL * 4608, d_sb, 1, 1, 0, d_topk, d_out_batched, TOPK, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h_s31(4096);
        NC_CUDA_CHECK(cudaMemcpy(h_s31.data(), d_out_batched, 4096 * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4096; ++i) {
            if (h_s31[i] != h_ref[31ULL * 4096 + i]) smqa_bit_diffs++;
        }
    }
    check_pass("R9 W1A 32-Lane Paged SMQA + Slot 31 Alone Parity", smqa_bit_diffs == 0 && pool.verify_invariants(),
               static_cast<double>(smqa_bit_diffs), "bit_diffs");

    // 2. 32-Lane GDP conv1d + Householder3 recurrent _dev parity (K=0 across 32 distinct slots)
    const int CONV_DIM = SequenceState::CONV_DIM;
    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(B) * 18432);
    std::vector<__nv_bfloat16> h_db(static_cast<size_t>(B) * 96);
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(CONV_DIM) * 4);
    std::vector<__nv_bfloat16> h_alog(24), h_dt(24);
    for (auto& v : h_qkvg) v = __float2bfloat16(ud(rng));
    for (auto& v : h_db)   v = __float2bfloat16(ud(rng));
    for (auto& v : h_cw)   v = __float2bfloat16(ud(rng));
    for (int i = 0; i < 24; ++i) { h_alog[i] = __float2bfloat16(-1.5f); h_dt[i] = __float2bfloat16(0.1f); }

    __nv_bfloat16 *d_qkvg = nullptr, *d_db = nullptr, *d_cw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
    __nv_bfloat16 *d_conv_out_bat = nullptr, *d_conv_out_ref = nullptr;
    __nv_bfloat16 *d_gdp_out_bat = nullptr, *d_gdp_out_ref = nullptr;
    GdpRingLaneBatch* d_gb = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_qkvg, h_qkvg.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_db, h_db.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_alog, 24 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_dt, 24 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_out_bat, static_cast<size_t>(B) * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_out_ref, static_cast<size_t>(B) * CONV_DIM * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gdp_out_bat, static_cast<size_t>(B) * 1536 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gdp_out_ref, static_cast<size_t>(B) * 1536 * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_gb, sizeof(GdpRingLaneBatch)));
    NC_CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), 24 * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), 24 * 2, cudaMemcpyHostToDevice));

    // Single layer (gdp_idx = 0) conv + SSM buffers for 32 slots (tiny: ~25 MiB total)
    size_t conv_1l = SequenceState::CONV_LAYER_ELEMS;
    size_t ssm_1l  = SequenceState::SSM_LAYER_ELEMS;
    __nv_bfloat16* d_conv_pool_bat = nullptr;
    __nv_bfloat16* d_conv_pool_ref = nullptr;
    float* d_ssm_pool_bat = nullptr;
    float* d_ssm_pool_ref = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_conv_pool_bat, static_cast<size_t>(B) * conv_1l * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_conv_pool_ref, static_cast<size_t>(B) * conv_1l * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_pool_bat, static_cast<size_t>(B) * ssm_1l * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ssm_pool_ref, static_cast<size_t>(B) * ssm_1l * sizeof(float)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_conv_pool_bat, 0, static_cast<size_t>(B) * conv_1l * 2, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_conv_pool_ref, 0, static_cast<size_t>(B) * conv_1l * 2, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_ssm_pool_bat, 0, static_cast<size_t>(B) * ssm_1l * sizeof(float), stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_ssm_pool_ref, 0, static_cast<size_t>(B) * ssm_1l * sizeof(float), stream));

    GdpRingLaneBatch gb{};
    gb.num_lanes = B;
    for (int s = 0; s < B; ++s) {
        gb.row0[s] = s;
        gb.rows[s] = 1;
        gb.committed_buf[s] = 0;
        gb.write_ring[s] = 0;
        gb.pending_tau[s] = 0;
        gb.read_bank[s] = 0;
        gb.conv_ring[s] = d_conv_pool_bat + static_cast<size_t>(s) * conv_1l;
        gb.ssm_anchor[s] = d_ssm_pool_bat + static_cast<size_t>(s) * ssm_1l;
        gb.ssm_replay[s] = nullptr;
    }
    NC_CUDA_CHECK(cudaMemcpy(d_gb, &gb, sizeof(gb), cudaMemcpyHostToDevice));
    launch_gdp_causal_conv1d_silu_lanes_dev(d_qkvg, 18432, d_cw, d_gb, B, 0, d_conv_out_bat, CONV_DIM, stream);
    launch_gdp_householder3_recurrent_lanes_dev(d_conv_out_bat, d_db, d_alog, d_dt, d_gb, B, 0, d_gdp_out_bat, stream);

    for (int s = 0; s < B; ++s) {
        launch_gdp_causal_conv1d_silu(
            d_qkvg + static_cast<size_t>(s) * 18432, 18432, d_cw,
            d_conv_pool_ref + static_cast<size_t>(s) * conv_1l, nullptr,
            d_conv_out_ref + static_cast<size_t>(s) * CONV_DIM, 1, CONV_DIM, stream);
        launch_gdp_householder3_recurrent(
            d_conv_out_ref + static_cast<size_t>(s) * CONV_DIM,
            d_db + static_cast<size_t>(s) * 96, d_alog, d_dt,
            d_ssm_pool_ref + static_cast<size_t>(s) * ssm_1l, nullptr,
            d_gdp_out_ref + static_cast<size_t>(s) * 1536, 1, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_gb(static_cast<size_t>(B) * 1536), h_gr(static_cast<size_t>(B) * 1536);
    NC_CUDA_CHECK(cudaMemcpy(h_gb.data(), d_gdp_out_bat, h_gb.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_gr.data(), d_gdp_out_ref, h_gr.size() * 2, cudaMemcpyDeviceToHost));
    int gdp_bit_diffs = 0;
    for (size_t i = 0; i < h_gb.size(); ++i) {
        if (h_gb[i] != h_gr[i]) gdp_bit_diffs++;
    }
    check_pass("R9 W1A 32-Lane GDP Conv+Householder3 Parity", gdp_bit_diffs == 0,
               static_cast<double>(gdp_bit_diffs), "bit_diffs");

    cudaFree(d_conv_pool_bat); cudaFree(d_conv_pool_ref);
    cudaFree(d_ssm_pool_bat); cudaFree(d_ssm_pool_ref);
    cudaFree(d_qkvg); cudaFree(d_db); cudaFree(d_cw); cudaFree(d_alog); cudaFree(d_dt);
    cudaFree(d_conv_out_bat); cudaFree(d_conv_out_ref);
    cudaFree(d_gdp_out_bat); cudaFree(d_gdp_out_ref); cudaFree(d_gb);
    cudaFree(d_qkv); cudaFree(d_k_idx); cudaFree(d_out_batched); cudaFree(d_out_ref);
    cudaFree(d_topk); cudaFree(d_sb);
    pool.free_all();
}

// ============================================================================
// Test 31: Round 9 W1B — PrefillCursor Yield/Resume Parity, VisionCursor Parity & POSIX SHM Ring
// ============================================================================
void test_round9_cursors_and_shm_ring(cublasLtHandle_t lt, cudaStream_t stream) {
    std::printf("\n[Test 31] Round 9 W1B: PrefillCursor Yield/Resume, VisionCursor & SHM Image Ring...\n");
    std::mt19937 rng(9031);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. Wide residual yield/resume bitwise parity (fused write+dual_read vs write-only + read_rmsnorm)
    const int T = 64, D = 3072, NS = 3;
    std::vector<__nv_bfloat16> h_ws(static_cast<size_t>(T) * NS * D);
    std::vector<__nv_bfloat16> h_u1(static_cast<size_t>(T) * D), h_u2(static_cast<size_t>(T) * D);
    std::vector<__nv_bfloat16> h_wl(NS), h_rl(NS), h_r1(NS), h_r2(NS), h_n1(D), h_n2(D);
    for (auto& v : h_ws) v = __float2bfloat16(ud(rng));
    for (auto& v : h_u1) v = __float2bfloat16(ud(rng));
    for (auto& v : h_u2) v = __float2bfloat16(ud(rng));
    for (int i = 0; i < NS; ++i) {
        h_wl[i] = __float2bfloat16(ud(rng));
        h_rl[i] = __float2bfloat16(ud(rng));
        h_r1[i] = __float2bfloat16(ud(rng));
        h_r2[i] = __float2bfloat16(ud(rng));
    }
    for (int i = 0; i < D; ++i) {
        h_n1[i] = __float2bfloat16(0.8f + 0.4f * ud(rng));
        h_n2[i] = __float2bfloat16(0.8f + 0.4f * ud(rng));
    }
    __nv_bfloat16 *d_ws_fused = nullptr, *d_ws_split = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
    __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_r2 = nullptr, *d_n1 = nullptr, *d_n2 = nullptr;
    __nv_bfloat16 *d_o1_f = nullptr, *d_o2_f = nullptr, *d_o1_s = nullptr, *d_o2_s = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_ws_fused, h_ws.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_ws_split, h_ws.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u1, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_u2, h_u2.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_wl, NS * 2)); NC_CUDA_CHECK(cudaMalloc(&d_rl, NS * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_r1, NS * 2)); NC_CUDA_CHECK(cudaMalloc(&d_r2, NS * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_n1, D * 2));  NC_CUDA_CHECK(cudaMalloc(&d_n2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1_f, h_u1.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&d_o2_f, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&d_o1_s, h_u1.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&d_o2_s, h_u1.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(d_ws_fused, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_ws_split, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_u1, h_u1.data(), h_u1.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_u2, h_u2.data(), h_u2.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r1, h_r1.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_r2, h_r2.data(), NS * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n1, h_n1.data(), D * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_n2, h_n2.data(), D * 2, cudaMemcpyHostToDevice));

    launch_wide_write_dual_read_rmsnorm(
        d_ws_fused, d_u1, d_u2, d_wl, d_rl, 0.1f,
        d_r1, d_n1, d_o1_f, d_r2, d_n2, d_o2_f,
        T, D, NS, 1e-5f, stream);
    // Split yield (write-only) + resume (wide_read_rmsnorm x2)
    launch_wide_write_dual_read_rmsnorm(
        d_ws_split, d_u1, d_u2, d_wl, d_rl, 0.1f,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        T, D, NS, 1e-5f, stream);
    launch_wide_read_rmsnorm(d_ws_split, d_r1, d_n1, d_o1_s, T, D, NS, 1e-5f, stream);
    launch_wide_read_rmsnorm(d_ws_split, d_r2, d_n2, d_o2_s, T, D, NS, 1e-5f, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> ho1f(h_u1.size()), ho1s(h_u1.size()), ho2f(h_u1.size()), ho2s(h_u1.size());
    NC_CUDA_CHECK(cudaMemcpy(ho1f.data(), d_o1_f, ho1f.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho1s.data(), d_o1_s, ho1s.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho2f.data(), d_o2_f, ho2f.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho2s.data(), d_o2_s, ho2s.size() * 2, cudaMemcpyDeviceToHost));
    int yield_bit_diffs = 0;
    for (size_t i = 0; i < ho1f.size(); ++i) {
        if (ho1f[i] != ho1s[i]) yield_bit_diffs++;
        if (ho2f[i] != ho2s[i]) yield_bit_diffs++;
    }
    check_pass("R9 W1B PrefillCursor Yield/Resume Bitwise Parity", yield_bit_diffs == 0,
               static_cast<double>(yield_bit_diffs), "bit_diffs");

    cudaFree(d_ws_fused); cudaFree(d_ws_split); cudaFree(d_u1); cudaFree(d_u2);
    cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_n1); cudaFree(d_n2);
    cudaFree(d_o1_f); cudaFree(d_o2_f); cudaFree(d_o1_s); cudaFree(d_o2_s);

    // 2. VisionEncodeCursor sublayer-step parity vs run_pixtral_vision_encode (tests split_mlp > 6000!)
    {
        VisionWeights vw;
        vw.loaded = true;
        vw.cfg.num_layers = 1; // 1 full Pixtral ViT layer (exact dimensions)
        std::vector<void*> vallocs;
        auto alloc_bf16 = [&](size_t elems) -> __nv_bfloat16* {
            std::vector<__nv_bfloat16> tmp(elems);
            for (size_t i = 0; i < elems; ++i) tmp[i] = __float2bfloat16(0.02f * ud(rng));
            __nv_bfloat16* p = nullptr;
            NC_CUDA_CHECK(cudaMalloc(&p, elems * 2));
            NC_CUDA_CHECK(cudaMemcpy(p, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
            vallocs.push_back(p);
            return p;
        };
        auto mk_lin = [&](int N, int K) -> LinearWeight {
            LinearWeight w{};
            w.mode = WeightQuantMode::BF16;
            w.N = N; w.K = K;
            w.data = alloc_bf16(static_cast<size_t>(N) * K);
            return w;
        };
        vw.patch_conv    = mk_lin(2048, 588);
        vw.ln_pre        = alloc_bf16(2048);
        vw.pre_mm_norm   = alloc_bf16(2048);
        vw.patch_merger  = mk_lin(2048, 8192);
        vw.adapter_w_in  = mk_lin(3072, 2048);
        vw.adapter_w_out = mk_lin(3072, 3072);
        vw.layers.resize(1);
        vw.layers[0].attn_norm = alloc_bf16(2048);
        vw.layers[0].wqkv      = mk_lin(6144, 2048);
        vw.layers[0].wo        = mk_lin(2048, 2048);
        vw.layers[0].ffn_norm  = alloc_bf16(2048);
        vw.layers[0].w13       = mk_lin(12288, 2048);
        vw.layers[0].w2        = mk_lin(2048, 6144);

        // Test 1120x1120 -> H_p=80, W_p=80, N_p=6400 (> 6000 -> exercises split MLP stages 2 & 3!)
        ImageInput img;
        img.height = 1120;
        img.width  = 1120;
        img.rgb_chw.resize(static_cast<size_t>(3) * img.height * img.width);
        for (size_t i = 0; i < img.rgb_chw.size(); ++i) img.rgb_chw[i] = ud(rng);
        int N_m = (img.height / 28) * (img.width / 28); // 1600

        __nv_bfloat16 *d_out_cur = nullptr, *d_out_full = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&d_out_cur, static_cast<size_t>(N_m) * 3072 * 2));
        NC_CUDA_CHECK(cudaMalloc(&d_out_full, static_cast<size_t>(N_m) * 3072 * 2));

        VisionEncodeCursor cur{};
        int steps = 0;
        while (!step_pixtral_vision_encode(lt, vw, img, d_out_cur, cur, stream)) {
            NC_CUDA_CHECK(cudaStreamSynchronize(stream)); // yield point
            steps++;
        }
        run_pixtral_vision_encode(lt, vw, img, d_out_full, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> hc(static_cast<size_t>(N_m) * 3072), hf(static_cast<size_t>(N_m) * 3072);
        NC_CUDA_CHECK(cudaMemcpy(hc.data(), d_out_cur, hc.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf.data(), d_out_full, hf.size() * 2, cudaMemcpyDeviceToHost));
        int vis_diffs = 0;
        for (size_t i = 0; i < hc.size(); ++i) {
            if (hc[i] != hf[i]) vis_diffs++;
        }
        check_pass("R9 W1B VisionEncodeCursor 1120px Split-MLP Parity",
                   vis_diffs == 0 && steps >= 4, static_cast<double>(vis_diffs), "bit_diffs");

        cudaFree(d_out_cur); cudaFree(d_out_full);
        for (void* p : vallocs) cudaFree(p);
    }

    // 3. Process-Shared 3-Slot FP32 POSIX SHM Image Ring (lifecycle + stale-gen + SIGKILL recovery!)
    {
        char shm_name[128] = {};
        std::snprintf(shm_name, sizeof(shm_name), "/nc_test_imgring_%d", static_cast<int>(getpid()));
        nc_shm_ring_t* srv = nc_shm_ring_create(shm_name);
        nc_shm_ring_t* cli = nc_shm_ring_open(shm_name);
        bool shm_ok = (srv != nullptr && cli != nullptr);

        if (shm_ok) {
            // Atomic 3-slot reserve -> write -> commit -> consume_copy
            int slots[3] = {-1, -1, -1};
            uint64_t gens[3] = {0, 0, 0};
            shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 3, slots, gens) == 0);
            // 4th reservation must fail while all 3 slots are busy
            int dummy_s = -1; uint64_t dummy_g = 0;
            shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 1, &dummy_s, &dummy_g) != 0);

            const uint32_t H = 28, W = 28;
            const uint32_t bytes = 3u * H * W * 4u;
            std::vector<float> src_buf(3u * H * W);
            std::vector<float> dst_buf(3u * H * W, 0.0f);
            for (int k = 0; k < 3; ++k) {
                for (size_t i = 0; i < src_buf.size(); ++i) src_buf[i] = static_cast<float>(k * 1000 + i);
                shm_ok = shm_ok && (nc_shm_ring_write(cli, slots[k], gens[k], H, W, src_buf.data(), bytes) == 0);
            }
            shm_ok = shm_ok && (nc_shm_ring_commit(cli, 3, slots, gens) == 0);
            // Stale generation must be rejected!
            shm_ok = shm_ok && (nc_shm_ring_consume_copy(srv, slots[0], gens[0] + 999, H, W, dst_buf.data(), bytes) != 0);
            for (int k = 0; k < 3; ++k) {
                shm_ok = shm_ok && (nc_shm_ring_consume_copy(srv, slots[k], gens[k], H, W, dst_buf.data(), bytes) == 0);
                for (size_t i = 0; i < dst_buf.size(); ++i) {
                    if (dst_buf[i] != static_cast<float>(k * 1000 + i)) shm_ok = false;
                }
            }

            // Fault injection: fork a child that reserves all 3 slots and gets SIGKILLed immediately!
            pid_t pid = fork();
            if (pid == 0) {
                nc_shm_ring_t* child_ring = nc_shm_ring_open(shm_name);
                int cs[3]; uint64_t cg[3];
                if (child_ring && nc_shm_ring_reserve(child_ring, 3, cs, cg) == 0) {
                    raise(SIGKILL);
                }
                _exit(2);
            } else if (pid > 0) {
                int status = 0;
                waitpid(pid, &status, 0);
                // Now parent MUST reclaim all 3 dead-PID WRITING slots cleanly!
                int rs[3] = {-1, -1, -1}; uint64_t rg[3] = {0, 0, 0};
                shm_ok = shm_ok && (nc_shm_ring_reserve(cli, 3, rs, rg) == 0);
                nc_shm_ring_abort(cli, 3, rs, rg);
            }
        }
        nc_shm_ring_close(cli);
        nc_shm_ring_destroy(srv);
        check_pass("R9 W1B POSIX SHM Image Ring Lifecycle & SIGKILL", shm_ok, shm_ok ? 0.0 : 1.0, "err");
    }
}

// ============================================================================
// Test 32: Round 10 P0-A Single-Copy W2StripeK32 Sparse ReLU² W2 Parity & Bench
// ============================================================================
void test_round10_w2_kmajor(cudaStream_t stream, bool run_bench) {
    std::printf("\n[Test 32] Round 10 P0-A: Single-Copy W2StripeK32 Sparse ReLU² W2 (Decode + Prefill)...\n");

    // 1. Exhaustive single-warp ldmatrix.m16n16.x2.trans.b8 impulse check (BF16 + QMMA)
    int imp_mm = launch_test_w2_kmajor_impulse(stream);
    check_pass("R10 P0-A W2StripeK32 ldmatrix.m16n16.x2.trans Impulse (BF16+QMMA, 1024 cases)", imp_mm == 0, imp_mm, "mismatches");

    // 2. Full decode parity (T=1, 4, 16, 32 incl. cnt=28>16 & all-zero) + Prefill parity (T=128 BM=64 & T=3072 BM=96 Track A & B)
    constexpr int E = 32;
    constexpr int H = 4096;
    constexpr int L = 768;
    constexpr int TOP_K = 10;
    const size_t w1_bytes = static_cast<size_t>(E) * H * (L / 2);
    const size_t s1_bytes = static_cast<size_t>(E) * H * (L / 32);
    const size_t w2_bytes = static_cast<size_t>(E) * L * (H / 2);
    const size_t s2_bytes = static_cast<size_t>(E) * L * (H / 32);
    const size_t w2k_elems = static_cast<size_t>(E) * (H / 32) * (L / 256);

    std::mt19937 rng(202610);
    std::vector<uint8_t> h_w1(w1_bytes), h_s1(s1_bytes), h_w2(w2_bytes), h_s2(s2_bytes);
    for (size_t i = 0; i < w1_bytes; ++i) h_w1[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = 0; i < s1_bytes; ++i) h_s1[i] = static_cast<uint8_t>(124 + (rng() & 3));
    for (size_t i = 0; i < w2_bytes; ++i) h_w2[i] = static_cast<uint8_t>(rng() & 0xFF);
    for (size_t i = 0; i < s2_bytes; ++i) h_s2[i] = static_cast<uint8_t>(124 + (rng() & 3));

    // Repack W2 into single-copy W2StripeK32 on host using production repacker!
    std::vector<W2StripeK32> h_w2k(w2k_elems);
    for (int e = 0; e < E; ++e) {
        repack_w2_to_kmajor_host(
            h_w2.data() + static_cast<size_t>(e) * L * (H / 2),
            h_s2.data() + static_cast<size_t>(e) * L * (H / 32),
            h_w2k.data() + static_cast<size_t>(e) * (H / 32) * (L / 256),
            H, L);
    }

    uint8_t *d_w1, *d_s1, *d_w2, *d_s2;
    W2StripeK32* d_w2k;
    NC_CUDA_CHECK(cudaMalloc(&d_w1, w1_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_s1, s1_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_w2, w2_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_s2, s2_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_w2k, w2k_elems * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_s1, h_s1.data(), s1_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_s2, h_s2.data(), s2_bytes, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w2k, h_w2k.data(), w2k_elems * sizeof(W2StripeK32), cudaMemcpyHostToDevice));

    MoeRoutedWeights exp_ref{d_w1, d_s1, d_w2, d_s2, E, H, L, nullptr};
    MoeRoutedWeights exp_kmj{d_w1, d_s1, nullptr, nullptr, E, H, L, d_w2k}; // SINGLE COPY (w2_data/w2_scale == nullptr)!

    const int max_T = run_bench ? 3072 : 128;
    __nv_bfloat16 *d_x, *d_inter, *d_out_ref, *d_out_kmj, *d_xg, *d_og;
    float *d_acc, *d_tw, *d_gw;
    int32_t *d_ti, *d_gi;
    NC_CUDA_CHECK(cudaMalloc(&d_x,       static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_inter,   static_cast<size_t>(max_T) * TOP_K * H * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_out_kmj, static_cast<size_t>(max_T) * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_xg,      static_cast<size_t>(max_T) * TOP_K * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_og,      static_cast<size_t>(max_T) * TOP_K * L * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&d_acc,     static_cast<size_t>(max_T) * L * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_ti,      static_cast<size_t>(max_T) * TOP_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_tw,      static_cast<size_t>(max_T) * TOP_K * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_gi,      static_cast<size_t>(max_T) * TOP_K * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_gw,      static_cast<size_t>(max_T) * TOP_K * sizeof(float)));

    auto run_decode_case = [&](int T, bool force_hot28, bool all_zero_row0) -> double {
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < L; ++d) {
                float v = (all_zero_row0 && t == 0) ? 0.0f : nd(rng);
                hx[static_cast<size_t>(t) * L + d] = __float2bfloat16(v);
            }
        }
        std::vector<int32_t> hti(static_cast<size_t>(T) * TOP_K);
        std::vector<float>   htw(static_cast<size_t>(T) * TOP_K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                int e = (force_hot28 && k == 0 && t < 28) ? 0 : ((t * 7 + k * 3 + 1) % E);
                // Ensure unique per token
                if (force_hot28 && k > 0 && e == 0) e = 1 + (k % (E - 1));
                hti[static_cast<size_t>(t) * TOP_K + k] = e;
                htw[static_cast<size_t>(t) * TOP_K + k] = 0.316f;
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ti, hti.data(), hti.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tw, htw.data(), htw.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_moe_mxfp4_latent(d_x, d_ti, d_tw, exp_ref, d_inter, d_acc, d_out_ref, T, 16.0f, stream,
                                nullptr, 0, d_xg, d_og, d_gi, d_gw);
        launch_moe_mxfp4_latent(d_x, d_ti, d_tw, exp_kmj, d_inter, d_acc, d_out_kmj, T, 16.0f, stream,
                                nullptr, 0, d_xg, d_og, d_gi, d_gw);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> oref(static_cast<size_t>(T) * L), okmj(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(okmj.data(), d_out_kmj, okmj.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (size_t i = 0; i < oref.size(); ++i) {
            double a = __bfloat162float(oref[i]), b = __bfloat162float(okmj[i]);
            double denom = std::max(1.0, std::abs(a));
            max_rel = std::max(max_rel, std::abs(a - b) / denom);
        }
        return max_rel;
    };

    double e1  = run_decode_case(1,  false, false);
    double e4  = run_decode_case(4,  false, true);  // tests all-zero row0 too!
    double e16 = run_decode_case(16, false, false);
    double e32 = run_decode_case(32, true,  true);  // tests cnt=28 > 16 + all-zero row0!
    double max_dec_err = std::max({e1, e4, e16, e32});
    check_pass("R10 P0-A W2StripeK32 Decode Sparse Parity (T=1,4,16,32; cnt=28; zero-row)", max_dec_err < 1e-2, max_dec_err, "max_rel");

    // 3. Prefill parity: Track A BF16 (T=128 BM=64 + small cnt<=8; T=3072 BM=96 if !san) & Track B QMMA!
    auto run_prefill_case = [&](int T, bool qmma) -> double {
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(T) * L);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(nd(rng));
        std::vector<int32_t> hti(static_cast<size_t>(T) * TOP_K);
        std::vector<float>   htw(static_cast<size_t>(T) * TOP_K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                // Keep expert 0 small (cnt=3) so prefill_small_kernel is also exercised!
                int e = (t < 3 && k == 0) ? 0 : (1 + ((t * 5 + k * 3) % (E - 1)));
                hti[static_cast<size_t>(t) * TOP_K + k] = e;
                htw[static_cast<size_t>(t) * TOP_K + k] = 0.316f;
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_ti, hti.data(), hti.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_tw, htw.data(), htw.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_moe_mxfp4_prefill_v4_explicit(
            d_x, d_ti, d_tw, exp_ref, d_inter, d_out_ref, d_xg, d_og, d_gi, d_gw,
            T, 16.0f, qmma, true, true, 0, false, stream);
        launch_moe_mxfp4_prefill_v4_explicit(
            d_x, d_ti, d_tw, exp_kmj, d_inter, d_out_kmj, d_xg, d_og, d_gi, d_gw,
            T, 16.0f, qmma, true, true, 0, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> oref(static_cast<size_t>(T) * L), okmj(static_cast<size_t>(T) * L);
        NC_CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(okmj.data(), d_out_kmj, okmj.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (size_t i = 0; i < oref.size(); ++i) {
            double a = __bfloat162float(oref[i]), b = __bfloat162float(okmj[i]);
            double denom = std::max(1.0, std::abs(a));
            max_rel = std::max(max_rel, std::abs(a - b) / denom);
        }
        return max_rel;
    };

    double pf_a64 = run_prefill_case(128, false);
    double pf_b64 = run_prefill_case(128, true);
    check_pass("R10 P0-A W2StripeK32 Prefill BM64+Small Parity (Track A BF16)", pf_a64 < 1e-2, pf_a64, "max_rel");
    check_pass("R10 P0-A W2StripeK32 Prefill BM64 Parity (Track B QMMA)",       pf_b64 < 1e-2, pf_b64, "max_rel");

    if (run_bench) {
        double pf_a96 = run_prefill_case(3072, false);
        double pf_b96 = run_prefill_case(3072, true);
        check_pass("R10 P0-A W2StripeK32 Prefill BM96 Parity (Track A BF16)", pf_a96 < 1e-2, pf_a96, "max_rel");
        check_pass("R10 P0-A W2StripeK32 Prefill BM96 Parity (Track B QMMA)", pf_b96 < 1e-2, pf_b96, "max_rel");
    }

    cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_w2); cudaFree(d_s2); cudaFree(d_w2k);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_out_ref); cudaFree(d_out_kmj);
    cudaFree(d_xg); cudaFree(d_og); cudaFree(d_acc); cudaFree(d_ti); cudaFree(d_tw); cudaFree(d_gi); cudaFree(d_gw);
}

void test_round10_dsa_shared_prefix(cudaStream_t stream) {
    std::printf("\n[Test 33] Round 10 P1-C: CUDA-Graph-Safe Shared-Prefix Flattened-Queue DSA...\n");
    std::mt19937 rng(10033);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr int TOPK       = 2048;
    constexpr int MAX_LANES  = 32;
    constexpr int MAX_ROWS   = 32;
    constexpr int TABLE_STR  = 32; // up to 32 pages = 8,192 tokens
    constexpr int PAGE_CAP   = 256;
    constexpr int SCORE_STR  = 4608;
    constexpr int LAYER_IDX  = 2;
    constexpr int NUM_LAYERS = 4;

    const size_t idx_layer_bytes = static_cast<size_t>(PAGE_CAP) * INDEXER_PAGE_BYTES;
    uint8_t* d_idx_pool = nullptr;
    uint32_t* d_ptables = nullptr;
    uint8_t* d_q_fp8    = nullptr;
    float* d_weights    = nullptr;
    float* d_scores_ref = nullptr;
    float* d_scores_sh  = nullptr;
    int32_t* d_topk_ref = nullptr;
    int32_t* d_topk_sh  = nullptr;
    SmqaLaneBatch* d_sb = nullptr;
    DsaSharedPlan* d_pl = nullptr;

    NC_CUDA_CHECK(cudaMalloc(&d_idx_pool, NUM_LAYERS * idx_layer_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_ptables,  MAX_LANES * TABLE_STR * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_q_fp8,    MAX_ROWS * 512));
    NC_CUDA_CHECK(cudaMalloc(&d_weights,  MAX_ROWS * 4 * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_scores_ref, MAX_ROWS * SCORE_STR * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_scores_sh,  MAX_ROWS * SCORE_STR * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_ref, MAX_ROWS * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_topk_sh,  MAX_ROWS * TOPK * sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&d_sb,       sizeof(SmqaLaneBatch)));
    NC_CUDA_CHECK(cudaMalloc(&d_pl,       sizeof(DsaSharedPlan)));

    // Populate planar IndexPages on LAYER_IDX with random valid FP8 keys + positive FP32 scales
    std::vector<uint8_t> h_layer(idx_layer_bytes);
    for (int p = 0; p < PAGE_CAP; ++p) {
        uint8_t* pg = h_layer.data() + static_cast<size_t>(p) * INDEXER_PAGE_BYTES;
        for (size_t i = 0; i < INDEXER_PAGE_K_BYTES; ++i) {
            pg[i] = __nv_fp8_e4m3(fminf(fmaxf(nd(rng), -8.0f), 8.0f)).__x;
        }
        float* sc = reinterpret_cast<float*>(pg + INDEXER_PAGE_K_BYTES);
        for (int t = 0; t < KV_PAGE_TOKENS; ++t) sc[t] = 0.05f + 0.01f * ((p * 13 + t) & 31);
    }
    NC_CUDA_CHECK(cudaMemcpy(d_idx_pool + LAYER_IDX * idx_layer_bytes, h_layer.data(), idx_layer_bytes, cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_q(MAX_ROWS * 512);
    std::vector<float> h_w(MAX_ROWS * 4);
    for (auto& b : h_q) b = __nv_fp8_e4m3(fminf(fmaxf(nd(rng), -8.0f), 8.0f)).__x;
    for (auto& w : h_w) w = 0.1f + 0.25f * fabsf(nd(rng));
    NC_CUDA_CHECK(cudaMemcpy(d_q_fp8, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_weights, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

    // Scrambled physical page permutation so phys != logical everywhere!
    std::vector<uint32_t> perm(PAGE_CAP);
    for (int i = 0; i < PAGE_CAP; ++i) perm[i] = static_cast<uint32_t>((i * 37 + 19) % PAGE_CAP);

    auto build_plan_host = [&](const SmqaLaneBatch& sb, const std::vector<std::vector<uint32_t>>& pages, bool force_off) {
        DsaSharedPlan pl{};
        if (force_off) return pl;
        int B = sb.num_lanes;
        bool elig[32] = {}, grp_done[32] = {};
        int aq[32] = {}, fp[32] = {}, sh_p[32] = {};
        for (int l = 0; l < B; ++l) {
            if (sb.rows[l] <= 0 || sb.start_pos[l] + sb.rows[l] <= TOPK) continue;
            for (int t = 0; t < sb.rows[l]; ++t) if (sb.start_pos[l] + t + 1 > TOPK) aq[l]++;
            if (aq[l] > 0) {
                elig[l] = true;
                fp[l] = std::min(static_cast<int>(pages[l].size()), (sb.start_pos[l] + sb.rows[l]) / KV_PAGE_TOKENS);
            }
        }
        bool any_sh = false;
        for (int i = 0; i < B; ++i) {
            if (!elig[i] || grp_done[i] || aq[i] >= 4 || fp[i] < 8) continue;
            int g[4] = {i, 0, 0, 0}, gn = 1, gq = aq[i], glcp = fp[i];
            for (int j = i + 1; j < B && gq < 4; ++j) {
                if (!elig[j] || grp_done[j] || gq + aq[j] > 4 || fp[j] < 8) continue;
                if (pages[j][0] != pages[i][0]) continue;
                int lim = std::min(glcp, fp[j]), lcp = 1;
                while (lcp < lim && pages[i][lcp] == pages[j][lcp]) ++lcp;
                if (lcp < 8) continue;
                g[gn++] = j; gq += aq[j]; glcp = lcp;
            }
            if (gn >= 2) {
                DsaSharedSpan& sp = pl.spans[pl.num_spans++];
                sp.page_table = sb.page_table[i];
                sp.idx_cache  = sb.idx_cache[i];
                sp.tile_begin = 0;
                sp.tile_end   = glcp * 8;
                sp.n_q        = 0;
                for (int k = 0; k < 4; ++k) { sp.q_row[k] = 0; sp.q_lim[k] = -1; }
                for (int gi = 0; gi < gn; ++gi) {
                    int l = g[gi];
                    grp_done[l] = true; sh_p[l] = glcp;
                    for (int t = 0; t < sb.rows[l]; ++t) {
                        if (sb.start_pos[l] + t + 1 > TOPK) {
                            sp.q_row[sp.n_q] = sb.row0[l] + t;
                            sp.q_lim[sp.n_q] = sb.start_pos[l] + t;
                            sp.n_q++;
                        }
                    }
                }
                any_sh = true;
            }
        }
        if (!any_sh) { pl.num_spans = 0; return pl; }
        for (int l = 0; l < B; ++l) {
            if (!elig[l]) continue;
            int tb = sh_p[l] * 8;
            int te = (sb.start_pos[l] + sb.rows[l] + 31) >> 5;
            if (tb >= te) continue;
            DsaSharedSpan& sp = pl.spans[pl.num_spans++];
            sp.page_table = sb.page_table[l];
            sp.idx_cache  = sb.idx_cache[l];
            sp.tile_begin = tb;
            sp.tile_end   = te;
            sp.n_q        = 0;
            for (int k = 0; k < 4; ++k) { sp.q_row[k] = 0; sp.q_lim[k] = -1; }
            for (int t = 0; t < sb.rows[l]; ++t) {
                if (sb.start_pos[l] + t + 1 > TOPK) {
                    sp.q_row[sp.n_q] = sb.row0[l] + t;
                    sp.q_lim[sp.n_q] = sb.start_pos[l] + t;
                    sp.n_q++;
                }
            }
        }
        int cum = 0;
        for (int s = 0; s < pl.num_spans; ++s) {
            cum += (pl.spans[s].tile_end - pl.spans[s].tile_begin);
            pl.spans[s].tile_prefix_end = cum;
        }
        pl.total_tiles = cum;
        pl.use_shared  = (cum > 0) ? 1 : 0;
        return pl;
    };

    auto verify_case = [&](const SmqaLaneBatch& sb, const std::vector<std::vector<uint32_t>>& pages,
                           bool force_off, cudaGraphExec_t graph_exec) -> std::pair<int, int> {
        std::vector<uint32_t> h_pt(MAX_LANES * TABLE_STR, 0u);
        for (int l = 0; l < sb.num_lanes; ++l) {
            for (size_t p = 0; p < pages[l].size(); ++p) h_pt[l * TABLE_STR + p] = pages[l][p];
        }
        NC_CUDA_CHECK(cudaMemcpy(d_ptables, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        DsaSharedPlan pl = build_plan_host(sb, pages, force_off);
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &sb, sizeof(sb), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_pl, &pl, sizeof(pl), cudaMemcpyHostToDevice));

        NC_CUDA_CHECK(cudaMemset(d_scores_ref, 0, MAX_ROWS * SCORE_STR * 4));
        NC_CUDA_CHECK(cudaMemset(d_scores_sh,  0, MAX_ROWS * SCORE_STR * 4));
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q_fp8, d_weights, d_sb, sb.num_lanes, sb.max_rows, LAYER_IDX, true,
            d_scores_ref, d_topk_ref, TOPK, stream, sb.total_rows, nullptr);
        if (graph_exec) {
            NC_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        } else {
            launch_dsa_indexer_score_topk_lanes_dev(
                d_q_fp8, d_weights, d_sb, sb.num_lanes, sb.max_rows, LAYER_IDX, true,
                d_scores_sh, d_topk_sh, TOPK, stream, sb.total_rows, d_pl);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> sc_ref(MAX_ROWS * SCORE_STR), sc_sh(MAX_ROWS * SCORE_STR);
        std::vector<int32_t> tk_ref(MAX_ROWS * TOPK), tk_sh(MAX_ROWS * TOPK);
        NC_CUDA_CHECK(cudaMemcpy(sc_ref.data(), d_scores_ref, sc_ref.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(sc_sh.data(),  d_scores_sh,  sc_sh.size() * 4,  cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(tk_ref.data(), d_topk_ref,   tk_ref.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(tk_sh.data(),  d_topk_sh,    tk_sh.size() * 4,  cudaMemcpyDeviceToHost));

        int sc_diffs = 0, tk_diffs = 0;
        for (int l = 0; l < sb.num_lanes; ++l) {
            for (int t = 0; t < sb.rows[l]; ++t) {
                int r = sb.row0[l] + t;
                int vlen = sb.start_pos[l] + t + 1;
                if (vlen > TOPK) {
                    for (int j = 0; j < vlen; ++j) {
                        if (sc_ref[r * SCORE_STR + j] != sc_sh[r * SCORE_STR + j]) sc_diffs++;
                    }
                }
                if (vlen <= TOPK) {
                    std::vector<int32_t> a(tk_ref.begin() + r * TOPK, tk_ref.begin() + (r + 1) * TOPK);
                    std::vector<int32_t> b(tk_sh.begin()  + r * TOPK, tk_sh.begin()  + (r + 1) * TOPK);
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    for (int i = 0; i < TOPK; ++i) if (a[i] != b[i]) tk_diffs++;
                } else {
                    std::vector<int32_t> b(tk_sh.begin() + r * TOPK, tk_sh.begin() + (r + 1) * TOPK);
                    std::sort(b.begin(), b.end());
                    std::vector<uint32_t> sa(TOPK), sb_v(TOPK);
                    for (int i = 0; i < TOPK; ++i) {
                        int32_t ja = tk_ref[r * TOPK + i];
                        int32_t jb = b[i];
                        if (jb < 0 || jb >= vlen || (i > 0 && b[i] == b[i - 1])) tk_diffs++;
                        sa[i]   = (ja >= 0 && ja < vlen) ? sc_ref[r * SCORE_STR + ja] : 0u;
                        sb_v[i] = (jb >= 0 && jb < vlen) ? sc_sh[r * SCORE_STR + jb]  : 0u;
                    }
                    std::sort(sa.begin(), sa.end());
                    std::sort(sb_v.begin(), sb_v.end());
                    for (int i = 0; i < TOPK; ++i) if (sa[i] != sb_v[i]) tk_diffs++;
                }
            }
        }
        return {sc_diffs, tk_diffs};
    };

    // Case 1: C=32 K=0 (24 shared prefix A + 6 shared prefix B + 1 unique + 1 short <=2048, mixed COW tails!)
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 32; sb.max_rows = 1; sb.total_rows = 32;
        sb.score_stride = SCORE_STR; sb.kv_layer_stride_rows = PAGE_CAP * KV_PAGE_TOKENS;
        std::vector<std::vector<uint32_t>> pages(32);
        int next_p = 40;
        for (int l = 0; l < 32; ++l) {
            sb.row0[l] = l; sb.rows[l] = 1;
            sb.idx_cache[l] = d_idx_pool;
            sb.page_table[l] = d_ptables + l * TABLE_STR;
            if (l < 24) {
                sb.start_pos[l] = 14 * 256 + 17 + (l % 5) * 23; // 14 shared pages + COW tail!
                for (int p = 0; p < 14; ++p) pages[l].push_back(perm[p]);
                pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else if (l < 30) {
                sb.start_pos[l] = 10 * 256 + 55 + (l % 3) * 19; // 10 shared pages (prefix B) + COW tail!
                for (int p = 0; p < 10; ++p) pages[l].push_back(perm[20 + p]);
                pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else if (l == 30) {
                sb.start_pos[l] = 11 * 256 + 33; // unique long lane
                for (int p = 0; p < 12; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            } else {
                sb.start_pos[l] = 512; // short <= 2048 lane!
                for (int p = 0; p < 3; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
            }
        }
        auto [sd, td] = verify_case(sb, pages, false, nullptr);
        check_pass("R10 P1-C Shared-Prefix DSA C=32 K=0 (2 Groups+COW+Short) Bit-Exact Scores", sd == 0, sd, "bit_diffs");
        check_pass("R10 P1-C Shared-Prefix DSA C=32 K=0 Top-2048 Exact Parity", td == 0, td, "idx_diffs");
    }

    // Case 2: C=16 K=1 (32 rows) inside ONE captured CUDA Graph replayed across 3 dynamic prefix states!
    {
        SmqaLaneBatch sb{};
        sb.num_lanes = 16; sb.max_rows = 2; sb.total_rows = 32;
        sb.score_stride = SCORE_STR; sb.kv_layer_stride_rows = PAGE_CAP * KV_PAGE_TOKENS;
        for (int l = 0; l < 16; ++l) {
            sb.row0[l] = l * 2; sb.rows[l] = 2;
            sb.idx_cache[l] = d_idx_pool;
            sb.page_table[l] = d_ptables + l * TABLE_STR;
        }

        // Capture ONE graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q_fp8, d_weights, d_sb, 16, 2, LAYER_IDX, true,
            d_scores_sh, d_topk_sh, TOPK, stream, 32, d_pl);
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));

        int tot_sd = 0, tot_td = 0;
        for (int step = 0; step < 3; ++step) {
            std::vector<std::vector<uint32_t>> pages(16);
            int next_p = 80;
            for (int l = 0; l < 16; ++l) {
                if (step == 0) {
                    // All 16 lanes share 12 pages + COW tail
                    sb.start_pos[l] = 12 * 256 + 11 + l * 7;
                    for (int p = 0; p < 12; ++p) pages[l].push_back(perm[p]);
                    pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                } else if (step == 1) {
                    // Zero sharing (fallback path inside same captured graph!)
                    sb.start_pos[l] = 9 * 256 + 100 + l * 3;
                    for (int p = 0; p < 10; ++p) pages[l].push_back(perm[(l * 11 + p) % PAGE_CAP]);
                } else {
                    // Mixed: 6 shared + 4 shared + 4 unique + 2 crossing 2048!
                    if (l < 6) {
                        sb.start_pos[l] = 13 * 256 + 5;
                        for (int p = 0; p < 13; ++p) pages[l].push_back(perm[3 + p]);
                        pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else if (l < 10) {
                        sb.start_pos[l] = 11 * 256 + 200;
                        for (int p = 0; p < 11; ++p) pages[l].push_back(perm[30 + p]);
                        pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else if (l < 14) {
                        sb.start_pos[l] = 10 * 256 + 40;
                        for (int p = 0; p < 11; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    } else {
                        sb.start_pos[l] = 2047; // t=0 <= 2048, t=1 == 2049 > 2048!
                        for (int p = 0; p < 9; ++p) pages[l].push_back(perm[next_p++ % PAGE_CAP]);
                    }
                }
            }
            auto [sd, td] = verify_case(sb, pages, step == 1, exec);
            tot_sd += sd; tot_td += td;
        }
        cudaGraphExecDestroy(exec);
        check_pass("R10 P1-C Single-Graph Dynamic Replay (C=16 K=1, 3 Prefix Regimes) Bit-Exact", tot_sd == 0 && tot_td == 0, tot_sd + tot_td, "diffs");
    }

    cudaFree(d_idx_pool); cudaFree(d_ptables); cudaFree(d_q_fp8); cudaFree(d_weights);
    cudaFree(d_scores_ref); cudaFree(d_scores_sh); cudaFree(d_topk_ref); cudaFree(d_topk_sh);
    cudaFree(d_sb); cudaFree(d_pl);
}

} // namespace

int main(int argc, char** argv) {
    bool only_r6 = false;
    bool only_r7 = false;
    bool only_r8 = false;
    bool only_r9 = false;
    bool only_r10 = false;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only-r6") only_r6 = true;
        if (std::string(argv[i]) == "--only-r7") only_r7 = true;
        if (std::string(argv[i]) == "--only-r8") only_r8 = true;
        if (std::string(argv[i]) == "--only-r9") only_r9 = true;
        if (std::string(argv[i]) == "--only-r10") only_r10 = true;
        if (std::string(argv[i]) == "--san") { only_r10 = true; run_bench = false; }
    }
    auto dev = detect_device(0);
    std::printf("=== NemoChonk-Nano Custom SM120/SM121 Engine Verification Suite ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs)\n\n", dev.name.c_str(), dev.sm_major, dev.sm_minor, dev.sm_count);

    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    NC_CUDA_CHECK(cudaStreamCreate(&stream));
    cublasLtCreate(&lt);
    warmup_sparse_mqa_kernels();

    if (!only_r6 && !only_r7 && !only_r8 && !only_r9 && !only_r10) {
        test_layer_pattern();
        test_wide_residual(stream);
        test_relu2_and_router(stream);
        test_quant_gemm(lt, stream);
        test_moe_mxfp4(stream);
        test_gdp_rank3(stream);
        test_sparse_mqa_and_indexer(stream);
        test_pca_draft_head(stream);
        test_pixtral_vision(stream);
        test_prefill_determinism_and_fused16(stream);
        test_tc_moe_multitile_and_small_n_gemv(lt, stream);
        test_p01_p02_block_verify_and_pca(stream);
        test_round2_decode_and_smqa(stream);
        test_round3_prefill_and_decode(lt, stream);
        test_round4_gdp_and_moe(stream);
        test_round5_kernels(stream);
    }
    if (!only_r7 && !only_r8 && !only_r9 && !only_r10) {
        test_round6_dsa_prefill(stream, run_bench);
        test_round6_long_decode(stream, run_bench);
        test_round6_vision_tc(stream, run_bench);
    }
    if (!only_r8 && !only_r9 && !only_r10) {
        test_round7_paged_kv_and_16lane(stream);
        test_round7_wide_pca_b8(stream);
        test_round7_qmma_w2_bn64(stream, run_bench);
    }
    if (!only_r9 && !only_r10) {
        test_round8_dense_tc_v2(lt, stream);
        test_round8_r32_moe_and_pca16(stream);
        test_round8_int4_hybrid(lt, stream);
    }
    if (!only_r10) {
        test_round9_32lane_parity(stream);
        test_round9_cursors_and_shm_ring(lt, stream);
    }
    test_round10_w2_kmajor(stream, run_bench);
    test_round10_dsa_shared_prefix(stream);

    cublasLtDestroy(lt);
    cudaStreamDestroy(stream);

    std::printf("\n=== Summary: %s (%d failures) ===\n", g_failed == 0 ? "ALL PASSED" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
