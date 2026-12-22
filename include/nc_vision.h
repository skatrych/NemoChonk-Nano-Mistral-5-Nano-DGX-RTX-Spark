#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "nc_types.h"

namespace nc {

// Exact Pixtral Vision Encoder configuration from params.json
struct VisionConfig {
    int hidden_size         = 2048;
    int intermediate_size   = 6144;
    int num_layers          = 30;
    int num_heads           = 16;
    int head_dim            = 128;   // 2048 / 16
    int patch_size          = 14;
    int spatial_merge_size  = 2;
    int max_image_size      = 1540;  // max 110x110 = 12,100 patches -> 55x55 = 3,025 merged tokens
    int text_hidden_size    = 3072;
    float rope_theta        = 10000.0f;
    float norm_eps          = 1e-5f;
    int image_token_id      = 10;
    int image_break_id      = 12;
    int image_end_id        = 13;
};

struct VisionLayerWeights {
    __nv_bfloat16* attn_norm = nullptr; // [2048]
    LinearWeight wqkv;                  // Stacked [6144, 2048] BF16 (Q, K, V)
    LinearWeight wo;                    // [2048, 2048] BF16
    __nv_bfloat16* ffn_norm  = nullptr; // [2048]
    LinearWeight w13;                   // Stacked [12288, 2048] BF16 (w1 gate, w3 up)
    LinearWeight w2;                    // [2048, 6144] BF16
};

struct VisionWeights {
    bool loaded = false;
    VisionConfig cfg;

    LinearWeight patch_conv;            // [2048, 588] BF16 (3 * 14 * 14)
    __nv_bfloat16* ln_pre    = nullptr; // [2048]
    std::vector<VisionLayerWeights> layers; // 30 layers
    __nv_bfloat16* pre_mm_norm = nullptr;   // [2048]
    LinearWeight patch_merger;          // [2048, 8192] BF16
    LinearWeight adapter_w_in;          // [3072, 2048] BF16
    LinearWeight adapter_w_out;         // [3072, 3072] BF16
};

// Encoded image descriptor passed into engine prefill
struct ImageInput {
    int height = 0; // Multiple of 28 (patch_size * spatial_merge_size), <= 1540
    int width  = 0;
    std::vector<float> rgb_chw; // Normalized [3, height, width] float32
    uint64_t content_hash = 0;  // FNV-1a 64-bit digest for prefix-cache image matching

    uint64_t ensure_hash() const {
        if (content_hash != 0) return content_hash;
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(height));
        mix(static_cast<uint64_t>(width));
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rgb_chw.data());
        size_t n = rgb_chw.size() * sizeof(float);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w64 = 0;
            __builtin_memcpy(&w64, bytes + i, 8);
            mix(w64);
        }
        for (; i < n; ++i) mix(bytes[i]);
        return (h == 0) ? 1ULL : h;
    }
};

// CUDA Vision Kernels (src/kernels/vision_kernels.cu)
void launch_vision_extract_patches(
    const float* d_rgb_chw, // [3, H, W]
    __nv_bfloat16* d_patches, // [H_p * W_p, 588]
    int H, int W, int patch_size,
    cudaStream_t stream);

void launch_vision_rope_2d(
    __nv_bfloat16* d_qkv, // [N_p, 6144] -> Q at [0..2047], K at [2048..4095]
    int H_p, int W_p, int n_heads, int head_dim, float theta,
    cudaStream_t stream,
    bool force_scalar = false);

void launch_vision_bidir_attn(
    const __nv_bfloat16* d_qkv, // [N_p, 6144]
    __nv_bfloat16* d_out,       // [N_p, 2048]
    int N_p, int n_heads, int head_dim,
    cudaStream_t stream,
    bool force_scalar = false);

void launch_vision_swiglu(
    const __nv_bfloat16* d_w13, // [N_p, 12288] = [gate(6144) | up(6144)]
    __nv_bfloat16* d_out,       // [N_p, 6144]
    int N_p, int inter_dim,
    cudaStream_t stream);

void launch_vision_residual_add(
    __nv_bfloat16* x,
    const __nv_bfloat16* r,
    int64_t numel,
    cudaStream_t stream);

// Exact channel-major 2x2 spatial merge matching Pixtral `F.unfold`!
// out[m, d*4 + q] = in[p_q, d] for q in {0:(2r,2c), 1:(2r,2c+1), 2:(2r+1,2c), 3:(2r+1,2c+1)}
void launch_vision_patch_merge_permute(
    const __nv_bfloat16* d_in,  // [H_p * W_p, D]
    __nv_bfloat16* d_out,       // [(H_p/2)*(W_p/2), D * 4]
    int H_p, int W_p, int D, int merge_size,
    cudaStream_t stream);

void launch_vision_gelu_tanh(
    __nv_bfloat16* x,
    int64_t numel,
    cudaStream_t stream);

// Multimodal embedding broadcast: replaces token_ids[t] == img_token_id with image_embeds[img_slot[t]]
void launch_embed_wide_init_mm(
    const int* token_ids,
    const int* img_embed_idx,          // [T]: >= 0 -> index into image_embeds, -1 -> text token
    const __nv_bfloat16* tok_embeddings,
    const __nv_bfloat16* image_embeds, // [N_img_toks, D] (nullable if no images)
    __nv_bfloat16* wide_streams,       // [T, num_streams, D]
    int T, int D, int num_streams,
    cudaStream_t stream);

// Run full Pixtral ViT + pre_mm_norm + PatchMerger + VisionLanguageAdapter for 1 image -> [N_merged, 3072]
void run_pixtral_vision_encode(
    cublasLtHandle_t lt_handle,
    const VisionWeights& vw,
    const ImageInput& img,
    __nv_bfloat16* d_out_embeds, // Caller allocates [(H/28)*(W/28), 3072]
    cudaStream_t stream);

// Round 9 W1B: Sublayer-resumable Pixtral Vision Cursor (reuses disjoint g_vis_arena, 0 MiB extra scratch!)
// Executes one bounded sublayer quantum (~10-30 ms at 1540px) per step() call so active decode streams
// never stall for 1000-2300 ms during multimodal admission!
struct VisionEncodeCursor {
    bool initialized = false;
    bool finished    = false;
    int H_p          = 0;
    int W_p          = 0;
    int N_p          = 0;
    int N_m          = 0;
    int layer_idx    = 0;
    int sub_stage    = 0; // 0=init, 1=attn(qkv+rope+flash), 2=wo+mlp_h0(or full), 3=mlp_h1, 4=finalize
};

// Advance one sublayer quantum of Pixtral Vision encoding; returns true when the image is completely encoded!
bool step_pixtral_vision_encode(
    cublasLtHandle_t lt_handle,
    const VisionWeights& vw,
    const ImageInput& img,
    __nv_bfloat16* d_out_embeds,
    VisionEncodeCursor& cur,
    cudaStream_t stream);

} // namespace nc
