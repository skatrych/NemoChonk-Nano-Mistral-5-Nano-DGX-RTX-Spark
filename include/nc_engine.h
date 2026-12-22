#pragma once

#include <atomic>
#include <condition_variable>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nc_config.h"
#include "nc_kernels.cuh"
#include "nc_types.h"
#include "nc_vision.h"

namespace nc {

struct GenerationStats {
    int prompt_tokens        = 0;
    int cached_tokens        = 0;
    int generated_tokens     = 0;
    int mtp_cycles           = 0;
    int mtp_drafted          = 0;
    int mtp_accepted         = 0;
    int copy_draft_proposed  = 0;
    int copy_draft_accepted  = 0;
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    double prefill_tok_s() const {
        int uncached = prompt_tokens - cached_tokens;
        int eff = (uncached > 0) ? uncached : prompt_tokens;
        return prefill_ms > 0 ? (eff * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_s()  const { return decode_ms  > 0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
    double mtp_accept_rate() const {
        int tot_d = mtp_drafted + copy_draft_proposed;
        int tot_a = mtp_accepted + copy_draft_accepted;
        return tot_d > 0 ? (100.0 * tot_a / tot_d) : 0.0;
    }
};

struct EngineMetricsSnapshot {
    int max_slots                    = 0;
    int active_sessions              = 0;
    int pending_requests             = 0;
    int max_seq_len                  = 0;
    int64_t kv_used_tokens           = 0;
    int64_t kv_capacity_tokens       = 0; // Round 7: total physical pool capacity (paged) or max_slots*max_seq_len (flat)
    int kv_used_pages                = 0;
    int kv_total_pages               = 0;
    bool kv_paged                    = false;
    uint64_t prompt_tokens_total     = 0;
    uint64_t cached_tokens_total     = 0;
    uint64_t generation_tokens_total = 0;
    uint64_t prefix_cache_hits       = 0;
    uint64_t prefix_cache_queries    = 0;
    uint64_t mtp_drafted_total       = 0;
    uint64_t mtp_accepted_total      = 0;
    uint64_t copy_draft_accepted     = 0;
};

struct SpecLane {
    int slot_id   = 0;
    int row0      = 0; // starting row offset in packed [total_rows, ...] activation buffer
    int rows      = 1; // 1..4 verify/draft tokens for this lane
    int start_pos = 0; // slot starting position (cur_pos for trunk, mtp_pos for MTP)
};

struct ConcurrentRequest {
    std::vector<int> prompt_ids;
    std::vector<int> prediction_ids; // Optional OpenAI "prediction" tokens for instant copy-drafting!
    std::vector<ImageInput> images;
    SamplingParams params;
    std::function<bool(int)> on_token;
    std::function<void(const GenerationStats&)> on_done;
};

class NemoChonkEngine {
public:
    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    // Initialize hardware handles, load checkpoint weights, allocate KV/GDP states & scratchpads.
    bool init(const RuntimeConfig& rt);

    // Run prefill on prompt_ids (with optional multimodal images) and autoregressively generate (slot 0).
    // Calls on_token(token_id) as each token is committed; return false from callback to abort early.
    GenerationStats generate(
        const std::vector<int>& prompt_ids,
        const SamplingParams& params,
        const std::function<bool(int)>& on_token,
        const std::vector<ImageInput>& images = {});

    // Multi-slot continuous-batching server API (thread-safe enqueue + single-GPU-thread scheduler loop)
    void enqueue_request(ConcurrentRequest req);
    void run_concurrent_scheduler(std::atomic<bool>& stop_flag);
    int max_slots() const { return static_cast<int>(slots_.size()); }
    int active_sessions() const { return active_sessions_.load(std::memory_order_relaxed); }
    EngineMetricsSnapshot metrics_snapshot() const;

    // Expose low-level forward pass for testing / verification
    // Runs main 40-block trunk for tokens[0..T-1] on `slot_idx` starting at slots_[slot_idx].cur_pos.
    // Writes final normalized hidden states [T, 3072] into out_final_hidden and updates cur_pos += T.
    // If record_spec_snapshots=true (T <= 4), records per-step GDP snapshots for rollback!
    void forward_trunk(
        const int* d_token_ids,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Round 9 W1B: Block-range resumable forward_trunk for PrefillCursor (bitwise identical to forward_trunk!).
    // Runs blocks [start_block, end_block) on `wide_buf` (private 36 MiB cursor_wide_streams or scratch_.wide_streams).
    // When start_block == 0, initializes embeddings; when end_block == n_blocks, writes out_final_hidden & advances cur_pos += T.
    void forward_trunk_range(
        const int* d_token_ids,
        int T,
        int start_block,
        int end_block,
        __nv_bfloat16* wide_buf,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Batched 1-token-per-slot decode across B >= 2 concurrent slots simultaneously!
    // Shares EVERY dense weight matrix read (GDP, Sparse MQA, MoE, Dense FFN) across all B slots!
    void forward_trunk_batched(
        const int* d_token_ids,
        const int* slot_ids,
        int B,
        __nv_bfloat16* out_final_hidden);

    // Ragged multi-stream speculative verify OR packed short prefill pass across `num_lanes` concurrent sessions!
    void forward_trunk_lanes(
        const int* d_token_ids,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        bool allow_graph = true);

    // Runs 1-layer MTP drafter for T tokens on `slot_idx`
    void forward_mtp_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        __nv_bfloat16* out_mtp_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Batched multi-stream 1-layer MTP pass (shared drafting & post-verify KV catch-up across lanes!)
    void forward_mtp_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out_mtp_hidden);

    // Round 2: Cache-Only MTP Layer (populates smqa_kv_cache[8] & smqa_idx_cache[8] bit-identically,
    // skipping Q[0..4095], DSA scoring, SMQA attention, wo, shared expert, and MTP routed MoE!)
    void forward_mtp_cache_only_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    void forward_mtp_cache_only_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool allow_graph = true);

    const DeviceProfile& device() const { return device_; }
    const ModelWeights& weights() const { return weights_; }

private:
    void allocate_scratchpads();
    void free_scratchpads();
    void prepare_prefill_dense_weights();

    // Round 3 Bet 1B helper: dispatches cuBLASLt MXFP8 (with optional pre-quantized X_fp8/X_sf_lt)
    // when enabled for family_bit & M > 16, else falls back cleanly to strict BF16 launch_linear!
    void run_prefill_dense_linear(
        const __nv_bfloat16* X_bf16,
        const uint8_t* opt_X_fp8,
        const uint8_t* opt_X_sf_lt,
        const LinearWeight& W,
        int family_bit,
        __nv_bfloat16* Y,
        int M,
        bool accumulate_y,
        cudaStream_t stream);

    void run_gdp_layer(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out,
        int slot_idx);

    void run_gdp_layer_lanes(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out);

    void run_sparse_mqa_layer(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        int T,
        int start_pos,
        __nv_bfloat16* out,
        int slot_idx);

    void run_sparse_mqa_layer_lanes(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out);

    void run_routed_moe(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        __nv_bfloat16* out,
        cudaStream_t stream);

    void run_shared_expert(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* ffn_normed,
        int T,
        __nv_bfloat16* out);

    // Roll back GDP conv/ssm states to snapshot slot `accepted_idx` (0..T-1)
    void emit_trunk_dev_kernels(int num_lanes, int max_rows, int total_rows, bool long_ctx,
                                const SmqaLaneBatch* d_smqa_batch,
                                const DsaSharedPlan* d_dsa_plan = nullptr);
    void emit_mtp_dev_kernels(int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
                              const DsaSharedPlan* d_dsa_plan = nullptr);
    void emit_mtp_cache_only_dev_kernels(int num_lanes, int max_rows, int total_rows,
                                         const SmqaLaneBatch* d_smqa_batch);
    void build_dsa_shared_plan(const SmqaLaneBatch& sb, const int* lane_slot_ids,
                               int topk, DsaSharedPlan& out) const;

    void commit_gdp_spec_snapshot(int accepted_idx, int slot_idx);
    void flush_gdp_pending(int slot_idx);

    // Round 7 Frontier 1: Dynamic Paged KV + Cross-Slot Global Prefix Pool helpers
    bool ensure_slot_kv_pages(int slot_idx, int needed_tokens, cudaStream_t stream);
    void cow_slot_last_page_if_shared(int slot_idx, int cur_pos, cudaStream_t stream);
    bool evict_one_global_prefix();
    void clear_global_prefix_entry(PrefixCheckpoint& e);
    void publish_global_prefix(int slot_idx, const std::vector<int>& toks,
                               const std::vector<ImageSpanKey>& img_spans,
                               const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                               bool will_continue_writing, uint64_t lru_seq, cudaStream_t stream);

    DeviceProfile device_;
    ModelWeights weights_;
    std::vector<SequenceState> slots_;
    bool paged_kv_enabled_ = false;
    KvPagePool kv_pool_;
    std::vector<PrefixCheckpoint> global_prefixes_;
    bool mtp_cache_only_graph_enabled_ = true;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<ConcurrentRequest> pending_queue_;
    std::atomic<int> active_sessions_{0};
    std::atomic<int> pending_requests_{0};
    std::atomic<int64_t> kv_used_tokens_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> cached_tokens_total_{0};
    std::atomic<uint64_t> generation_tokens_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_queries_{0};
    std::atomic<uint64_t> mtp_drafted_total_{0};
    std::atomic<uint64_t> mtp_accepted_total_{0};
    std::atomic<uint64_t> copy_draft_accepted_total_{0};

    cudaStream_t main_stream_ = nullptr;
    cudaStream_t moe_stream_  = nullptr;
    cudaEvent_t shortcut_ready_ev_ = nullptr;
    cudaEvent_t moe_done_ev_       = nullptr;
    cublasLtHandle_t lt_handle_    = nullptr;

    // Round 3 Prefill Dense controls (Track A shadow default ON; Track B MX8 default OFF!)
    int dense_prefill_mx8_mask_       = 0;
    int dense_prefill_fuse_mask_      = 0;
    uint32_t prefill_numeric_mode_tag_ = 0;

    // Round 4 P-B + Round 5 v5.4: Device-Resident Trunk+LM+PV & Static MTP Draft CUDA Graphs
    bool trunk_graph_enabled_         = false;
    bool mtp_graph_enabled_           = false;
    bool moe_small_dedup_warmed_      = false;
    std::unordered_map<uint64_t, cudaGraphExec_t> trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> ext_trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_draft_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_cache_only_graphs_;

    // Reusable device scratchpads (allocated once at init, zero dynamic malloc during inference!)
    struct Scratch {
        int* d_tokens                = nullptr; // [max_batch]
        __nv_bfloat16* wide_streams  = nullptr; // [max_batch, 3, 3072]
        __nv_bfloat16* normed_a      = nullptr; // [max_batch, 3072]
        __nv_bfloat16* normed_b      = nullptr; // [max_batch, 3072] (shortcut_moe input)
        __nv_bfloat16* normed_ffn    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mixer_out     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* routed_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* shared_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* final_hidden  = nullptr; // [max_batch, 3072]

        // GDP scratch
        __nv_bfloat16* gdp_qkv_gate  = nullptr; // [max_batch, 18432]
        __nv_bfloat16* gdp_qkv_conv  = nullptr; // [max_batch, 16896]
        __nv_bfloat16* gdp_dec_beta  = nullptr; // [max_batch, 96]
        __nv_bfloat16* gdp_attn_out  = nullptr; // [max_batch, 1536]
        __nv_bfloat16* gdp_norm_out  = nullptr; // [max_batch, 1536]

        // Sparse MQA + DSA Indexer scratch
        __nv_bfloat16* smqa_qkv      = nullptr; // [max_batch, 4608]
        __nv_bfloat16* smqa_attn_out = nullptr; // [max_batch, 4096]
        __nv_bfloat16* idx_q_norm    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* idx_q_raw     = nullptr; // [max_batch, 512]
        __nv_bfloat16* idx_kw_raw    = nullptr; // [max_batch, 132]
        __nv_bfloat16* idx_k_norm    = nullptr; // [max_batch, 128]
        uint8_t* idx_q_fp8           = nullptr; // [max_batch, 512]
        float* idx_weights           = nullptr; // [max_batch, 4]
        float* idx_scores            = nullptr; // [max_score_rows, max_seq_len]
        int32_t* idx_topk            = nullptr; // [max_batch, 2048]

        // MoE & Dense FFN scratch (dedicated buffers so moe_stream never aliases main_stream!)
        float* moe_router_logits     = nullptr; // [max_batch, 512]
        int32_t* moe_topk_ids        = nullptr; // [max_batch, 10]
        float* moe_topk_weights      = nullptr; // [max_batch, 10]
        __nv_bfloat16* moe_latent_in = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_inter     = nullptr; // [max_batch * 10, 4096]
        float* moe_accum_f32         = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_o  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_n  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_x_grouped = nullptr; // [max_batch * 10, 768]
        __nv_bfloat16* moe_o_grouped = nullptr; // [max_batch * 10, 768]
        int32_t* moe_gather_idx      = nullptr; // [max_batch * 10]
        float* moe_gather_wt         = nullptr; // [max_batch * 10]
        __nv_bfloat16* ffn_inter     = nullptr; // [max_batch, 12288]

        // Dequant tile workspace for cuBLAS prefill GEMM (128 MiB -> fits wqkv_gate [18432,3072] in 1 tile!)
        __nv_bfloat16* w_dequant     = nullptr;
        size_t w_dequant_bytes       = 0;

        // Round 3 Bet 1B: Optional MXFP8 activation scratch (allocated ONLY when NC_DENSE_PREFILL_MX8 != 0)
        uint8_t* act_fp8             = nullptr; // [max_batch * 12288]
        uint8_t* act_scale_lt        = nullptr; // mxfp8_lt_scale_bytes(max_batch, 12288)

        // MTP & LM Head & PCA draft scratch
        __nv_bfloat16* mtp_embed     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_concat    = nullptr; // [max_batch, 6144]
        __nv_bfloat16* mtp_x         = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_res       = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_hidden    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_prev_h    = nullptr; // [max_logits_rows, 3072] (batched multi-stream MTP input)
        __nv_bfloat16* prev_chunk_h  = nullptr; // [3072] (cross-chunk MTP boundary hidden)
        float* logits_f32            = nullptr; // [max(16, max_slots*4), 262144]
        float* mtp_draft_probs       = nullptr; // [max_slots*3, 262144] (exact multi-stream stochastic verify!)
        float* pca_h_proj            = nullptr; // [128]
        float* pca_approx            = nullptr; // [262144]
        int32_t* pca_short_ids       = nullptr; // [4096]
        float* pca_short_logits      = nullptr; // [4096]
        int32_t* d_sampled_tok       = nullptr; // [max_logits_rows]
        int32_t* d_spec_accepted     = nullptr; // [max_logits_rows]
        float* d_sampled_prob        = nullptr; // [max_logits_rows]
        int32_t* d_verify_window     = nullptr; // [max_logits_rows] (GPU-resident multi-draft window!)
        int32_t* d_idx_map           = nullptr; // [4 * max_logits_rows] (3 draft gather maps + 1 pack map)
        int32_t* h_pin_win           = nullptr; // pinned [max_logits_rows]
        int32_t* h_pin_map           = nullptr; // pinned [4 * max_logits_rows]
        int32_t* h_pin_toks          = nullptr; // pinned [max_logits_rows]
        int32_t* h_pin_acc           = nullptr; // pinned [max_logits_rows]
        int max_logits_rows          = 16; // max verify rows (<= 16)
        int max_win_slots            = 16; // max_slots * 4 (verify_window & idx_map stride)

        // P0.1 & P0.2: Sparse Draft Arena + Parallel Block Verify Scratch
        SparseDraftArena draft_arena;
        ParallelVerifyScratch pv_scratch;
        DraftLaneDesc* d_draft_descs          = nullptr; // [max_slots]
        DraftLaneDesc* h_pin_draft_descs      = nullptr; // pinned [max_slots]
        ParallelVerifyRowDesc* d_pv_rows      = nullptr; // [max_logits_rows]
        ParallelVerifyRowDesc* h_pin_pv_rows  = nullptr; // pinned [max_logits_rows]
        ParallelVerifyLaneDesc* d_pv_lanes    = nullptr; // [max_slots]
        ParallelVerifyLaneDesc* h_pin_pv_lanes= nullptr; // pinned [max_slots]
        int32_t* d_pv_accepted                = nullptr; // [max_slots]
        int32_t* d_pv_next_tok                = nullptr; // [max_slots]
        float*   d_pv_sw                      = nullptr; // [max_slots * 3] Round 3 zero-sync s_w[1..3]
        DraftRowStats* d_draft_stats          = nullptr; // [max_slots * 3] Round 3 DraftRowStats
        PvOracleStats* d_pv_oracle            = nullptr; // [max_slots] Round 4 Step 0 oracle telemetry
        int32_t* d_moe_uniq_sum               = nullptr; // [1] Round 4 Step 0 GPU unique-expert counter
        GdpRingLaneBatch* d_gdp_lane_batch    = nullptr; // [1] Round 4 P-B device-resident GDP batch desc
        SmqaLaneBatch*    d_smqa_lane_batch   = nullptr; // [4] Round 4 P-B device-resident SMQA batch desc
        DsaSharedPlan*    d_dsa_shared_plan   = nullptr; // [4] Round 10 P1-C shared-prefix DSA plan
        int32_t* h_pin_pv_accepted            = nullptr; // pinned [max_slots]
        int32_t* h_pin_pv_next_tok            = nullptr; // pinned [max_slots]
        float*   h_pin_pv_sw                  = nullptr; // pinned [max_slots * 3]
        DraftRowStats* h_pin_draft_stats      = nullptr; // pinned [max_slots * 3]
        PvOracleStats* h_pin_pv_oracle        = nullptr; // pinned [max_slots]
        int32_t* h_pin_moe_uniq_sum           = nullptr; // pinned [1]
        GdpRingLaneBatch* h_pin_gdp_lane_batch = nullptr; // pinned [1]
        SmqaLaneBatch*    h_pin_smqa_lane_batch= nullptr; // pinned [4]
        DsaSharedPlan*    h_pin_dsa_shared_plan= nullptr; // pinned [4] Round 10 P1-C

        int max_score_rows           = 16;
        // Round 9 W1B: Zero admission cudaMalloc + Resumable PrefillCursor (36 MiB) + Persistent Vision Embed Slab
        __nv_bfloat16* slot_mtp_hidden     = nullptr; // [max_slots, dim]
        __nv_bfloat16* slot_prev_chunk_h   = nullptr; // [max_slots, dim]
        __nv_bfloat16* cursor_wide_streams = nullptr; // [2048, 3, dim] (36.00 MiB private resumable prefill state)
        int*           cursor_d_tokens     = nullptr; // [2048]
        __nv_bfloat16* vision_embed_slab   = nullptr; // [vision_embed_cap, dim] (17.72 MiB persistent 1540px slab)
        int            vision_embed_cap    = 0;
        int*           vision_img_idx_buf  = nullptr; // [vision_img_idx_cap]
        int            vision_img_idx_cap  = 0;
        std::vector<void*> allocs;
        std::vector<void*> host_allocs;
        size_t total_bytes           = 0;
    } scratch_;
};

} // namespace nc
