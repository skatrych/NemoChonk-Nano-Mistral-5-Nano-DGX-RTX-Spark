#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "nc_config.h"

#define NC_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",               \
                         __FILE__, __LINE__, #call, cudaGetErrorString(err__));  \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)

namespace nc {

// Exact FP8 Sparse MQA KV Cache row layout (matching Mistral5 sparse_mqa_fp8_cache.py):
//   bytes [0..255]   : K quantized to FP8 E4M3 (256 elements)
//   bytes [256..511] : V quantized to FP8 E4M3 (256 elements)
//   bytes [512..527] : 4x float32 power-of-two (UE8M0) scales [k_s0, k_s1, v_s0, v_s1] (per-128 group)
constexpr int SPARSE_MQA_FP8_ROW_BYTES = 528;
constexpr int KV_PAGE_TOKENS           = 256;
constexpr size_t KV_PAGE_BYTES         = static_cast<size_t>(KV_PAGE_TOKENS) * SPARSE_MQA_FP8_ROW_BYTES; // 135,168 B

// Exact FP8 DSA Indexer K Cache planar page layout (Round 6 Frontier 2):
//   256 tokens per 128B-aligned IndexPage = 33,792 bytes (exact 132 B/tok, 0 extra VRAM!):
//     bytes [0..32767]     : K_idx[256][128] FP8 E4M3 (every row 128B aligned for cp.async.cg.16!)
//     bytes [32768..33791] : scale[256] float32 power-of-two (UE8M0)
constexpr int INDEXER_FP8_ROW_BYTES = 132;
constexpr int INDEXER_PAGE_TOKENS   = 256;
constexpr int INDEXER_PAGE_K_BYTES  = INDEXER_PAGE_TOKENS * 128; // 32,768 B
constexpr int INDEXER_PAGE_BYTES    = INDEXER_PAGE_K_BYTES + INDEXER_PAGE_TOKENS * 4; // 33,792 B
static_assert(INDEXER_PAGE_BYTES == INDEXER_PAGE_TOKENS * INDEXER_FP8_ROW_BYTES,
              "IndexPage must preserve exact 132 B/tok footprint");
static_assert(KV_PAGE_TOKENS == INDEXER_PAGE_TOKENS,
              "Bundled KV and Indexer pages must share 256-token page geometry");
constexpr size_t BUNDLED_9L_PAGE_BYTES = 9ULL * (KV_PAGE_BYTES + INDEXER_PAGE_BYTES); // 1,520,640 B / page

inline int idx_cache_aligned_rows(int rows) {
    return ((rows + INDEXER_PAGE_TOKENS - 1) / INDEXER_PAGE_TOKENS) * INDEXER_PAGE_TOKENS;
}

inline size_t idx_cache_bytes_for_rows(int rows) {
    return static_cast<size_t>(idx_cache_aligned_rows(rows)) * INDEXER_FP8_ROW_BYTES;
}

// Generic quantized linear weight matrix W of logical shape [N, K] (row-major).
// - BF16  : data is __nv_bfloat16[N * K], scale is nullptr.
// - MXFP8 : data is uint8_t (fp8_e4m3)[N * K], scale is uint8_t (UE8M0)[N * (K / 32)].
// - MXFP4 : data is uint8_t (2x fp4_e2m1 per byte)[N * (K / 2)], scale is uint8_t (UE8M0)[N * (K / 32)].
struct LinearWeight {
    void* data       = nullptr;
    uint8_t* scale   = nullptr; // UE8M0 exponents: real_scale = 2^(e - 127)
    int N            = 0;       // Output features (rows)
    int K            = 0;       // Input features (cols, divisible by 32)
    WeightQuantMode mode = WeightQuantMode::BF16;
    __nv_bfloat16* bf16_shadow = nullptr; // Round 3 Bet 1A: optional VRAM-gated pre-dequant BF16 shadow (M > 16)
    uint8_t* scale_lt          = nullptr; // Round 3 Bet 1B: optional 128x4 cuBLASLt MXFP8 tiled scales (M > 16)
    bool mx8_rebase_ok         = false;   // Round 8 W1B: certified all UE8M0 scales in {0} U [10,142] & finite FP8

    size_t data_bytes() const {
        if (mode == WeightQuantMode::BF16)  return static_cast<size_t>(N) * K * 2;
        if (mode == WeightQuantMode::MXFP8) return static_cast<size_t>(N) * K;
        return static_cast<size_t>(N) * (K / 2); // MXFP4, INT4_G32, INT4_G16
    }
    size_t scale_bytes() const {
        if (mode == WeightQuantMode::BF16)     return 0;
        if (mode == WeightQuantMode::INT4_G32) return static_cast<size_t>(N) * (K / 32) * 4; // __nv_bfloat162 (scale, bias)
        if (mode == WeightQuantMode::INT4_G16) return static_cast<size_t>(N) * (K / 16) * 4; // __nv_bfloat162 (scale, bias)
        return static_cast<size_t>(N) * (K / 32);
    }
};

// Round 10 P0-A: Single-copy K-major BN=256 striped MXFP4 W2 block (exact 4,352 B = 34 x 128B bursts!).
//   - code[k_in=0..31][p=0..127] : packed (fp4[n_lo] | (fp4[n_hi] << 4)),
//     where n_lo = 16 * (p >> 3) + (p & 7), n_hi = n_lo + 8.
//   - scale[n_local=0..255]      : UE8M0 scale for (k_blk, n_stripe * 256 + n_local).
//   - Total size per expert (128 K-blocks x 3 N-stripes) = 1,671,168 B == 768*2048 + 768*128 (0 B extra!).
struct alignas(128) W2StripeK32 {
    uint8_t code[32][128];
    uint8_t scale[256];
};
static_assert(sizeof(W2StripeK32) == 4352, "W2StripeK32 must be exactly 4352 bytes (34 x 128B)");

// Stacked MXFP4 routed expert weights for one MoE layer:
//   w1_data   : [E, N=4096, K/2=384]   uint8 (packed 2x FP4 E2M1)
//   w1_scale  : [E, N=4096, K/32=24]   uint8 (UE8M0)
//   w2_data   : [E, N=768,  K/2=2048]  uint8 (legacy row-major; nullptr when w2_kmajor is active)
//   w2_scale  : [E, N=768,  K/32=128]  uint8 (legacy row-major; nullptr when w2_kmajor is active)
//   w2_kmajor : [E, 128, 3] W2StripeK32 (single-copy K-major BN=256 layout; 0 B extra GPU memory!)
struct MoeRoutedWeights {
    uint8_t* w1_data       = nullptr;
    uint8_t* w1_scale      = nullptr;
    uint8_t* w2_data       = nullptr;
    uint8_t* w2_scale      = nullptr;
    int num_experts        = 512;
    int hidden_dim         = 4096; // expert_hidden_dim
    int latent_dim         = 768;  // expert_latent_dim
    W2StripeK32* w2_kmajor = nullptr;
};

// Wide residual connection parameters (num_streams = 3)
struct WideResidualParams {
    __nv_bfloat16* read_logit      = nullptr; // [3]
    __nv_bfloat16* write_logit     = nullptr; // [3]
    __nv_bfloat16* retention_logit = nullptr; // [3]
};

// Per-layer GDP (Gated DeltaProduct) weights (32 layers)
struct GdpLayerWeights {
    LinearWeight wqkv_gate;     // Stacked [wq(3072), wk(9216), wv(4608), wo_gate(1536)] -> [18432, 3072]
    LinearWeight w_decay_beta;  // Stacked [w_decay(24), w_beta(72)] -> [96, 3072] (always BF16)
    LinearWeight wo;            // [3072, 1536]
    __nv_bfloat16* conv_weight = nullptr; // Stacked [q_conv(3072), k_conv(9216), v_conv(4608)] x 4 -> [16896, 4]
    __nv_bfloat16* A_log       = nullptr; // [24]
    __nv_bfloat16* dt_bias     = nullptr; // [24]
    __nv_bfloat16* o_norm      = nullptr; // [1536]
};

// Per-layer DSA Indexer + Sparse MQA weights (8 main layers + 1 MTP layer)
struct SparseMqaLayerWeights {
    LinearWeight wqkv;          // Stacked [wq(4096), wk(256), wv(256)] -> [4608, 3072]
    LinearWeight wo;            // [3072, 4096]
    // DSA Indexer
    __nv_bfloat16* idx_q_norm_w = nullptr; // [3072] LayerNorm weight
    __nv_bfloat16* idx_q_norm_b = nullptr; // [3072] LayerNorm bias
    LinearWeight idx_wq_b;                 // [512, 3072] (4 heads x 128)
    LinearWeight idx_wk_wproj;             // Stacked [wk(128), weights_proj(4)] -> [132, 3072] (BF16)
    __nv_bfloat16* idx_k_norm_w = nullptr; // [128] LayerNorm weight
    __nv_bfloat16* idx_k_norm_b = nullptr; // [128] LayerNorm bias
};

// Per-layer Latent Shortcut MoE weights (28 main layers + 1 MTP layer)
struct MoeLayerWeights {
    __nv_bfloat16* shortcut_read_logit = nullptr; // [3] (main layers only; nullptr for MTP)
    __nv_bfloat16* shortcut_norm       = nullptr; // [3072]
    __nv_bfloat16* gate_weight         = nullptr; // [512, 3072] BF16 (compute in FP32)
    float* router_biases               = nullptr; // [512] FP32
    LinearWeight routed_down_proj;                // [768, 3072]
    __nv_bfloat16* routed_norm         = nullptr; // [768]
    LinearWeight routed_up_proj;                  // [3072, 768]
    MoeRoutedWeights experts;                     // 512 MXFP4 experts (768 <-> 4096)
    LinearWeight shared_w1;                       // [4096, 3072]
    LinearWeight shared_w2;                       // [3072, 4096]
};

// Per-layer Dense FFN weights (4 layers)
struct DenseFfnLayerWeights {
    LinearWeight w1; // [12288, 3072]
    LinearWeight w2; // [3072, 12288]
};

// Complete Decoder Block (40 blocks in main trunk)
struct DecoderBlockWeights {
    BlockSpec spec;
    __nv_bfloat16* attn_norm = nullptr; // [3072]
    WideResidualParams attn_res;
    __nv_bfloat16* ffn_norm  = nullptr; // [3072] (if ffn != NONE)
    WideResidualParams ffn_res;

    GdpLayerWeights gdp;
    SparseMqaLayerWeights smqa;
    MoeLayerWeights moe;
    DenseFfnLayerWeights dense_ffn;
};

// MTP Drafter Layer weights (1 layer, standard single residual stream, depth=3)
struct MtpWeights {
    __nv_bfloat16* norm_e     = nullptr; // [3072]
    __nv_bfloat16* norm_h     = nullptr; // [3072]
    LinearWeight mtp_linear;             // [3072, 6144] ([e, h] -> dim)
    __nv_bfloat16* attn_norm  = nullptr; // [3072]
    __nv_bfloat16* ffn_norm   = nullptr; // [3072]
    __nv_bfloat16* final_norm = nullptr; // [3072]
    SparseMqaLayerWeights smqa;
    MoeLayerWeights moe;
};

// Optional Two-Stage PCA Draft LM Head (cuts 3x MTP draft LM head traffic by ~70x!)
// Output logits approx: h_proj = h @ V_r^T ([r]), score_v = U_r[v] . h_proj -> top-K_short exact!
struct PcaDraftHead {
    bool enabled         = false;
    int vocab_size       = 262144;
    int dim              = 3072;
    int rank             = 64;
    __nv_bfloat16* V_r   = nullptr; // [rank, dim] BF16 (right singular vectors)
    uint8_t* U_r_fp8     = nullptr; // [vocab_size, rank] FP8 E4M3 (left singular vectors * singular values)
    float* U_r_scale     = nullptr; // [vocab_size] FP32 per-row scale
    bool strided_tiles   = false;   // True when U_r rows are stored as [num_tiles, 1024] with orig_v = r*num_tiles + tile
};

// Top-level Model Weights container
struct VisionWeights;

struct ModelWeights {
    ModelConfig cfg;
    RuntimeConfig rt;
    std::vector<BlockSpec> block_specs;

    __nv_bfloat16* tok_embeddings       = nullptr; // [262144, 3072] BF16
    __nv_bfloat16* wide_readout_logit   = nullptr; // [3] BF16
    __nv_bfloat16* final_norm           = nullptr; // [3072] BF16
    LinearWeight lm_head;                          // [262144, 3072] BF16 or MXFP8 (exact target)
    LinearWeight lm_head_draft;                    // [262144, 3072] MXFP4 (428 MB full-vocab fast MTP drafter!)
    PcaDraftHead pca_draft_head;

    std::vector<DecoderBlockWeights> blocks;       // 40 blocks
    MtpWeights mtp;
    VisionWeights* vision               = nullptr; // Pixtral 30-layer Vision Encoder (~3.11 GiB)

    // Single arena / slab allocations tracked for clean teardown
    std::vector<void*> device_allocs;
    size_t total_gpu_bytes = 0;

    void free_all();
};

// Image span inside a cached token prefix (for safe multimodal prefix reuse & Vision skip!)
struct ImageSpanKey {
    int start_pos     = 0;
    int end_pos       = 0; // exclusive token position of last image_token_id + 1
    int num_tokens    = 0;
    uint64_t hash     = 0;
    bool operator==(const ImageSpanKey& o) const {
        return start_pos == o.start_pos && end_pos == o.end_pos &&
               num_tokens == o.num_tokens && hash == o.hash;
    }
};

// Lightweight Mistral Hybrid Prefix Checkpoint (27.10 MiB for ALL 32 GDP layers + 6 KiB last_hidden!)
// In Paged KV mode, also holds refcounted physical page IDs for ZERO-COPY cross-slot prefix sharing!
struct PrefixCheckpoint {
    int len                         = 0;
    bool mtp_valid                  = false;
    uint32_t numeric_mode_tag       = 0; // Round 3: isolates Track A vs Track B (MX8/QMMA) prefix caches!
    uint64_t lru_seq                = 0; // Round 7: global LRU timestamp for cross-slot prefix pool
    std::vector<int> tokens;
    std::vector<ImageSpanKey> image_spans;
    std::vector<uint32_t> pages;         // Round 7: refcounted physical page IDs (empty in legacy flat mode)
    __nv_bfloat16* gdp_conv_state   = nullptr; // [32, CONV_DIM, 3] (3.09 MiB)
    float* gdp_ssm_state            = nullptr; // [32, 24, 64, 128] (24.00 MiB)
    __nv_bfloat16* last_hidden      = nullptr; // [3072] BF16 (6 KiB)
};

// Round 7 Frontier 1: Dynamic Bundled 9-Layer Paged FP8 KV + Planar IndexPage Pool
//   Physical pool layout:
//     kv_base  : [9, page_capacity, 135168] uint8 (256 rows x 528 B per page)
//     idx_base : [9, page_capacity,  33792] uint8 (existing planar IndexPage!)
//     d_tables : [max_slots, table_stride]  uint32 (logical_page -> physical_page)
struct KvPagePool {
    uint8_t*  kv_base        = nullptr;
    uint8_t*  idx_base       = nullptr;
    uint32_t* d_page_tables  = nullptr;
    int       page_capacity  = 0;
    int       max_slots      = 0;
    int       table_stride   = 0; // (max_seq_len + 255) / 256 (e.g. 4096 for 1M ctx)
    size_t    total_bytes    = 0;

    std::vector<uint32_t> refcount;
    std::vector<uint32_t> free_list;
    std::vector<std::vector<uint32_t>> slot_pages;

    void allocate(int capacity_pages, int num_slots, int max_seq_len);
    void free_all();

    int free_page_count() const { return static_cast<int>(free_list.size()); }
    int used_page_count() const { return page_capacity - static_cast<int>(free_list.size()); }
    int kv_layer_stride_rows() const { return page_capacity * KV_PAGE_TOKENS; }

    uint32_t* slot_table_dev(int slot) const {
        return d_page_tables ? (d_page_tables + static_cast<size_t>(slot) * table_stride) : nullptr;
    }

    uint32_t alloc_page();
    void inc_ref(uint32_t phys);
    void dec_ref(uint32_t phys);
    void release_slot(int slot);
    void sync_slot_table(int slot, int from_page, cudaStream_t stream);
    bool verify_invariants() const;
};

// Recurrent & KV state for one active sequence (single-stream / multi-slot)
struct SequenceState {
    int max_seq_len = 0;
    int cur_pos     = 0; // Current committed token count

    // 32 GDP layers:
    //   conv_state: [32, 16896, conv_len] BF16 where conv_len = 3 (kernel-1) + 4 (spec rollback slots)
    //   ssm_state : [32, 24, 64, 128] FP32 (25.2 MB total across all 32 layers)
    //   ssm_backup: [32, 24, 64, 128] FP32 (for instant MTP verify rollback of rejected draft tokens)
    static constexpr int CONV_DIM  = 3072 + 9216 + 4608; // 16896
    static constexpr int CONV_HIST = 3;                  // kernel_size - 1
    static constexpr int GDP_RING_SLOTS = 5;             // 5-slot conv ring (zero-copy rollback)
    static constexpr int GDP_SPEC_MAX   = 3;             // max speculative rows t=1..3 per step
    static constexpr size_t CONV_LAYER_ELEMS = static_cast<size_t>(CONV_DIM) * CONV_HIST;
    static constexpr size_t SSM_LAYER_ELEMS  = 24ULL * 64ULL * 128ULL;
    // Round 5 Bet 3 (Variant B1): Compact FP32 rank-one replay record per (spec_row, layer):
    //   g_exp[24] (24) + k_norm[24,3,128] (9216) + d_v[24,3,64] (4608) = 13,848 floats (55,392 B)
    //   2 ping-pong banks x 3 spec rows x 32 layers = 10.14 MiB/slot (saves 343.4 MiB across 4 slots!)
    static constexpr size_t SSM_REPLAY_LAYER_FLOATS = 24ULL + 24ULL * 3ULL * 128ULL + 24ULL * 3ULL * 64ULL;
    static constexpr size_t SSM_REPLAY_BANK_FLOATS  = static_cast<size_t>(GDP_SPEC_MAX) * 32ULL * SSM_REPLAY_LAYER_FLOATS;

    __nv_bfloat16* gdp_conv_ring  = nullptr; // [5, 32, CONV_DIM, 3]
    float*         gdp_ssm_anchor = nullptr; // [32, 24, 64, 128] (1 canonical anchor slab = 24 MiB/slot!)
    float*         gdp_ssm_replay = nullptr; // [2, 3, 32, 13848] (2 ping-pong B1 replay banks = 10.14 MiB/slot!)
    int     gdp_committed_buf     = 0;       // Active committed conv ring index in 0..4
    uint8_t gdp_pending_tau       = 0;       // 0..3 accepted spec rows pending deferred replay into anchor
    uint8_t gdp_replay_read_bank  = 0;       // 0 or 1: bank holding pending replay records

    __nv_bfloat16* gdp_conv_state_ptr() const {
        return gdp_conv_ring + static_cast<size_t>(gdp_committed_buf) * 32ULL * CONV_LAYER_ELEMS;
    }
    float* gdp_ssm_state_ptr() const {
        return gdp_ssm_anchor;
    }

    // 8 main Sparse MQA layers + 1 MTP Sparse MQA layer:
    //   Flat mode  : kv_cache [9, max_seq_len, 528], idx_cache [9, aligned(max_seq_len), 132], page_table = nullptr
    //   Paged mode : kv_cache = pool.kv_base, idx_cache = pool.idx_base, page_table = pool.slot_table_dev(slot),
    //                kv_layer_stride_rows = pool.page_capacity * 256, owns_kv_alloc = false
    uint8_t* smqa_kv_cache     = nullptr;
    uint8_t* smqa_idx_cache    = nullptr;
    uint32_t* smqa_page_table  = nullptr; // non-null in Paged KV mode (device pointer [table_stride])
    int kv_layer_stride_rows   = 0;       // max_seq_len in flat mode; pool.page_capacity * 256 in paged mode
    bool owns_kv_alloc         = true;
    int mtp_pos                = 0;

    // Native Mistral Hybrid Prefix Cache (legacy slot-local checkpoints, allocated ONLY in flat mode;
    // in Paged KV mode, global_prefixes_ holds cross-slot shared checkpoints!)
    PrefixCheckpoint prompt_ckpt;
    PrefixCheckpoint gen_ckpt;
    uint64_t last_used_seq  = 0;

    size_t total_state_bytes = 0;

    void allocate(const ModelConfig& cfg, int max_len, bool paged_mode = false);
    void reset(cudaStream_t stream);
    void clear_prefix_cache();
    void save_checkpoint(PrefixCheckpoint& dst, const std::vector<int>& toks,
                         const std::vector<ImageSpanKey>& img_spans,
                         const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                         int dim, cudaStream_t stream, uint32_t numeric_mode_tag = 0);
    void restore_checkpoint(const PrefixCheckpoint& src, __nv_bfloat16* d_last_hidden_out,
                            int dim, cudaStream_t stream);
    void free_all();
};

// Sampling parameters (defaults match Mistral5 README recommendations)
struct SamplingParams {
    float temperature = 1.0f;
    float top_p       = 1.0f;
    float min_p       = 0.005f;
    int max_tokens    = 512;
    uint64_t seed     = 42;
    bool greedy       = false;
    std::vector<int> stop_token_ids;
};

} // namespace nc
