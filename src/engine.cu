#include "nc_engine.h"
#include "nc_kernels.cuh"
#include "nc_weights.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

namespace nc {

// ============================================================================
// KvPagePool (Round 7 Frontier 1: Dynamic Bundled 9-Layer Paged FP8 KV + IndexPage)
// ============================================================================

void KvPagePool::allocate(int capacity_pages, int num_slots, int max_seq_len) {
    free_all();
    page_capacity = std::max(1, capacity_pages);
    max_slots     = std::max(1, num_slots);
    table_stride  = (max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;

    size_t kv_bytes    = 9ULL * static_cast<size_t>(page_capacity) * KV_PAGE_BYTES;
    size_t idx_bytes   = 9ULL * static_cast<size_t>(page_capacity) * INDEXER_PAGE_BYTES;
    size_t table_bytes = static_cast<size_t>(max_slots) * static_cast<size_t>(table_stride) * sizeof(uint32_t);

    NC_CUDA_CHECK(cudaMalloc(&kv_base, kv_bytes));
    NC_CUDA_CHECK(cudaMalloc(&idx_base, idx_bytes));
    NC_CUDA_CHECK(cudaMalloc(&d_page_tables, table_bytes));
    NC_CUDA_CHECK(cudaMemset(d_page_tables, 0, table_bytes));

    refcount.assign(static_cast<size_t>(page_capacity), 0u);
    free_list.resize(static_cast<size_t>(page_capacity));
    for (int i = 0; i < page_capacity; ++i) {
        free_list[static_cast<size_t>(i)] = static_cast<uint32_t>(page_capacity - 1 - i);
    }
    slot_pages.assign(static_cast<size_t>(max_slots), {});
    total_bytes = kv_bytes + idx_bytes + table_bytes;
}

void KvPagePool::free_all() {
    if (kv_base)       { cudaFree(kv_base); kv_base = nullptr; }
    if (idx_base)      { cudaFree(idx_base); idx_base = nullptr; }
    if (d_page_tables) { cudaFree(d_page_tables); d_page_tables = nullptr; }
    page_capacity = 0;
    max_slots     = 0;
    table_stride  = 0;
    total_bytes   = 0;
    refcount.clear();
    free_list.clear();
    slot_pages.clear();
}

uint32_t KvPagePool::alloc_page() {
    if (free_list.empty()) return UINT32_MAX;
    uint32_t phys = free_list.back();
    free_list.pop_back();
    refcount[phys] = 1u;
    return phys;
}

void KvPagePool::inc_ref(uint32_t phys) {
    if (phys < static_cast<uint32_t>(page_capacity)) {
        refcount[phys]++;
    }
}

void KvPagePool::dec_ref(uint32_t phys) {
    if (phys < static_cast<uint32_t>(page_capacity) && refcount[phys] > 0u) {
        refcount[phys]--;
        if (refcount[phys] == 0u) {
            free_list.push_back(phys);
        }
    }
}

void KvPagePool::release_slot(int slot) {
    if (slot < 0 || slot >= max_slots) return;
    for (uint32_t phys : slot_pages[slot]) {
        dec_ref(phys);
    }
    slot_pages[slot].clear();
}

void KvPagePool::sync_slot_table(int slot, int from_page, cudaStream_t stream) {
    if (slot < 0 || slot >= max_slots || !d_page_tables) return;
    const auto& sp = slot_pages[slot];
    int total = static_cast<int>(sp.size());
    if (from_page < 0) from_page = 0;
    if (from_page >= total) return;
    size_t count = static_cast<size_t>(total - from_page);
    NC_CUDA_CHECK(cudaMemcpyAsync(
        d_page_tables + static_cast<size_t>(slot) * table_stride + from_page,
        sp.data() + from_page,
        count * sizeof(uint32_t),
        cudaMemcpyHostToDevice, stream));
}

bool KvPagePool::verify_invariants() const {
    if (page_capacity <= 0) return true;
    int active_cnt = 0;
    for (int i = 0; i < page_capacity; ++i) {
        if (refcount[i] > 0u) active_cnt++;
    }
    return (active_cnt + static_cast<int>(free_list.size()) == page_capacity);
}

// ============================================================================
// SequenceState memory management
// ============================================================================

void SequenceState::allocate(const ModelConfig& cfg, int max_len, bool paged_mode) {
    free_all();
    max_seq_len = max_len;
    cur_pos = 0;
    mtp_pos = 0;
    owns_kv_alloc = !paged_mode;

    constexpr int N_GDP = 32;
    constexpr int N_SMQA_TOTAL = 9; // 8 main + 1 MTP

    size_t conv_bytes = static_cast<size_t>(N_GDP) * CONV_DIM * CONV_HIST * sizeof(__nv_bfloat16);
    size_t ssm_bytes  = static_cast<size_t>(N_GDP) * cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
    size_t hid_bytes  = static_cast<size_t>(cfg.dim) * sizeof(__nv_bfloat16);

    size_t replay_bytes = 2ULL * SSM_REPLAY_BANK_FLOATS * sizeof(float);
    NC_CUDA_CHECK(cudaMalloc(&gdp_conv_ring, static_cast<size_t>(GDP_RING_SLOTS) * conv_bytes));
    NC_CUDA_CHECK(cudaMalloc(&gdp_ssm_anchor, ssm_bytes));
    NC_CUDA_CHECK(cudaMalloc(&gdp_ssm_replay, replay_bytes));
    gdp_committed_buf = 0;
    gdp_pending_tau = 0;
    gdp_replay_read_bank = 0;

    if (!paged_mode) {
        size_t kv_bytes   = static_cast<size_t>(N_SMQA_TOTAL) * max_len * SPARSE_MQA_FP8_ROW_BYTES;
        size_t idx_bytes  = static_cast<size_t>(N_SMQA_TOTAL) * idx_cache_bytes_for_rows(max_len);
        NC_CUDA_CHECK(cudaMalloc(&smqa_kv_cache, kv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&smqa_idx_cache, idx_bytes));
        smqa_page_table      = nullptr;
        kv_layer_stride_rows = max_len;

        // Allocate 2 lightweight hybrid prefix checkpoints (27.1 MiB each = 54.2 MiB/slot)
        NC_CUDA_CHECK(cudaMalloc(&prompt_ckpt.gdp_conv_state, conv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&prompt_ckpt.gdp_ssm_state, ssm_bytes));
        NC_CUDA_CHECK(cudaMalloc(&prompt_ckpt.last_hidden, hid_bytes));
        NC_CUDA_CHECK(cudaMalloc(&gen_ckpt.gdp_conv_state, conv_bytes));
        NC_CUDA_CHECK(cudaMalloc(&gen_ckpt.gdp_ssm_state, ssm_bytes));
        NC_CUDA_CHECK(cudaMalloc(&gen_ckpt.last_hidden, hid_bytes));

        total_state_bytes = (GDP_RING_SLOTS + 2) * conv_bytes + 3 * ssm_bytes + replay_bytes + 2 * hid_bytes + kv_bytes + idx_bytes;
    } else {
        // Paged mode: KV+Idx live in shared KvPagePool, checkpoints live in global_prefixes_!
        smqa_kv_cache        = nullptr;
        smqa_idx_cache       = nullptr;
        smqa_page_table      = nullptr;
        kv_layer_stride_rows = 0;
        total_state_bytes    = static_cast<size_t>(GDP_RING_SLOTS) * conv_bytes + ssm_bytes + replay_bytes;
    }
}

void SequenceState::reset(cudaStream_t stream) {
    cur_pos = 0;
    mtp_pos = 0;
    gdp_committed_buf = 0;
    gdp_pending_tau = 0;
    gdp_replay_read_bank = 0;
    size_t conv_bytes = 32ULL * CONV_DIM * CONV_HIST * sizeof(__nv_bfloat16);
    size_t ssm_bytes  = 32ULL * 24ULL * 64ULL * 128ULL * sizeof(float);
    NC_CUDA_CHECK(cudaMemsetAsync(gdp_conv_state_ptr(), 0, conv_bytes, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(gdp_ssm_state_ptr(), 0, ssm_bytes, stream));
}

void SequenceState::clear_prefix_cache() {
    prompt_ckpt.len = 0;
    prompt_ckpt.mtp_valid = false;
    prompt_ckpt.numeric_mode_tag = 0;
    prompt_ckpt.tokens.clear();
    prompt_ckpt.image_spans.clear();
    gen_ckpt.len = 0;
    gen_ckpt.mtp_valid = false;
    gen_ckpt.numeric_mode_tag = 0;
    gen_ckpt.tokens.clear();
    gen_ckpt.image_spans.clear();
}

void SequenceState::save_checkpoint(
    PrefixCheckpoint& dst,
    const std::vector<int>& toks,
    const std::vector<ImageSpanKey>& img_spans,
    const __nv_bfloat16* d_last_hidden,
    bool mtp_valid,
    int dim,
    cudaStream_t stream,
    uint32_t numeric_mode_tag)
{
    size_t conv_bytes = 32ULL * CONV_DIM * CONV_HIST * sizeof(__nv_bfloat16);
    size_t ssm_bytes  = 32ULL * 24ULL * 64ULL * 128ULL * sizeof(float);
    size_t hid_bytes  = static_cast<size_t>(dim) * sizeof(__nv_bfloat16);

    NC_CUDA_CHECK(cudaMemcpyAsync(dst.gdp_conv_state, gdp_conv_state_ptr(), conv_bytes, cudaMemcpyDeviceToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dst.gdp_ssm_state, gdp_ssm_state_ptr(), ssm_bytes, cudaMemcpyDeviceToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dst.last_hidden, d_last_hidden, hid_bytes, cudaMemcpyDeviceToDevice, stream));
    dst.len              = static_cast<int>(toks.size());
    dst.mtp_valid        = mtp_valid;
    dst.numeric_mode_tag = numeric_mode_tag;
    dst.tokens           = toks;
    dst.image_spans      = img_spans;
}

void SequenceState::restore_checkpoint(
    const PrefixCheckpoint& src,
    __nv_bfloat16* d_last_hidden_out,
    int dim,
    cudaStream_t stream)
{
    size_t conv_bytes = 32ULL * CONV_DIM * CONV_HIST * sizeof(__nv_bfloat16);
    size_t ssm_bytes  = 32ULL * 24ULL * 64ULL * 128ULL * sizeof(float);
    size_t hid_bytes  = static_cast<size_t>(dim) * sizeof(__nv_bfloat16);

    gdp_committed_buf = 0;
    gdp_pending_tau = 0;
    gdp_replay_read_bank = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(gdp_conv_state_ptr(), src.gdp_conv_state, conv_bytes, cudaMemcpyDeviceToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(gdp_ssm_state_ptr(), src.gdp_ssm_state, ssm_bytes, cudaMemcpyDeviceToDevice, stream));
    if (d_last_hidden_out) {
        NC_CUDA_CHECK(cudaMemcpyAsync(d_last_hidden_out, src.last_hidden, hid_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    cur_pos = src.len;
    mtp_pos = src.mtp_valid ? std::max(0, src.len - 1) : 0;
}

void SequenceState::free_all() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(gdp_conv_ring);
    freep(gdp_ssm_anchor);
    freep(gdp_ssm_replay);
    gdp_committed_buf = 0;
    gdp_pending_tau = 0;
    gdp_replay_read_bank = 0;
    if (owns_kv_alloc) {
        freep(smqa_kv_cache);
        freep(smqa_idx_cache);
    } else {
        smqa_kv_cache  = nullptr;
        smqa_idx_cache = nullptr;
    }
    smqa_page_table      = nullptr;
    kv_layer_stride_rows = 0;
    owns_kv_alloc        = true;
    freep(prompt_ckpt.gdp_conv_state);
    freep(prompt_ckpt.gdp_ssm_state);
    freep(prompt_ckpt.last_hidden);
    freep(gen_ckpt.gdp_conv_state);
    freep(gen_ckpt.gdp_ssm_state);
    freep(gen_ckpt.last_hidden);
    clear_prefix_cache();
    total_state_bytes = 0;
}

// ============================================================================
// NemoChonkEngine implementation
// ============================================================================

NemoChonkEngine::~NemoChonkEngine() {
    for (auto& kv : trunk_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    trunk_graphs_.clear();
    for (auto& kv : ext_trunk_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    ext_trunk_graphs_.clear();
    for (auto& kv : mtp_draft_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    mtp_draft_graphs_.clear();
    for (auto& kv : mtp_cache_only_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    mtp_cache_only_graphs_.clear();
    for (auto& gp : global_prefixes_) {
        if (gp.gdp_conv_state) cudaFree(gp.gdp_conv_state);
        if (gp.gdp_ssm_state)  cudaFree(gp.gdp_ssm_state);
        if (gp.last_hidden)    cudaFree(gp.last_hidden);
    }
    global_prefixes_.clear();
    free_scratchpads();
    for (auto& st : slots_) st.free_all();
    slots_.clear();
    kv_pool_.free_all();
    weights_.free_all();
    if (lt_handle_) cublasLtDestroy(lt_handle_);
    if (shortcut_ready_ev_) cudaEventDestroy(shortcut_ready_ev_);
    if (moe_done_ev_) cudaEventDestroy(moe_done_ev_);
    if (moe_stream_) cudaStreamDestroy(moe_stream_);
    if (main_stream_) cudaStreamDestroy(main_stream_);
}

void NemoChonkEngine::allocate_scratchpads() {
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&p, bytes));
        scratch_.allocs.push_back(p);
        scratch_.total_bytes += bytes;
        return p;
    };

    const int B = weights_.rt.max_batch_tokens;
    const int D = weights_.cfg.dim;
    const int V = weights_.cfg.vocab_size;
    // Round 8 W2A: Expand verify rows to R <= 32 (C=16 K=1) while keeping MAX_SLOTS=16!
    const int max_slots_i     = std::max(1, static_cast<int>(slots_.size()));
    const int max_logits_rows = 32;
    const int max_win_slots   = std::max(32, max_slots_i * 4);
    const size_t max_draft_prob_rows = 3ULL; // Only used by single-slot generate()

    scratch_.d_tokens       = static_cast<int*>(alloc(B * sizeof(int)));
    scratch_.wide_streams   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 3 * D * 2));
    scratch_.normed_a       = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.normed_b       = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.normed_ffn     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.mixer_out      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.routed_out     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.shared_out     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.final_hidden   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));

    scratch_.gdp_qkv_gate   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 18432 * 2));
    scratch_.gdp_qkv_conv   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 16896 * 2));
    scratch_.gdp_dec_beta   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 96 * 2));
    scratch_.gdp_attn_out   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 1536 * 2));
    scratch_.gdp_norm_out   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 1536 * 2));

    scratch_.smqa_qkv       = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 4608 * 2));
    scratch_.smqa_attn_out  = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 4096 * 2));
    scratch_.idx_q_norm     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.idx_q_raw      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 512 * 2));
    scratch_.idx_kw_raw     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 132 * 2));
    scratch_.idx_k_norm     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 128 * 2));
    scratch_.idx_q_fp8      = static_cast<uint8_t*>(alloc(static_cast<size_t>(B) * 512));
    scratch_.idx_weights    = static_cast<float*>(alloc(static_cast<size_t>(B) * 4 * sizeof(float)));
    // Round 8 W2A: 32 rows x 1M x 4B = 128 MiB -> supports full 1M ctx CUDA Graphs up to R=32!
    scratch_.max_score_rows = 32;
    scratch_.idx_scores     = static_cast<float*>(alloc(static_cast<size_t>(scratch_.max_score_rows) * weights_.rt.max_seq_len * sizeof(float)));
    scratch_.idx_topk       = static_cast<int32_t*>(alloc(static_cast<size_t>(B) * weights_.cfg.dsa_topk * sizeof(int32_t)));

    scratch_.moe_router_logits = static_cast<float*>(alloc(static_cast<size_t>(B) * 512 * sizeof(float)));
    scratch_.moe_topk_ids      = static_cast<int32_t*>(alloc(static_cast<size_t>(B) * 10 * sizeof(int32_t)));
    scratch_.moe_topk_weights  = static_cast<float*>(alloc(static_cast<size_t>(B) * 10 * sizeof(float)));
    scratch_.moe_latent_in     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 768 * 2));
    scratch_.moe_inter         = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 10 * 4096 * 2));
    scratch_.moe_accum_f32     = static_cast<float*>(alloc(static_cast<size_t>(B) * 768 * sizeof(float)));
    scratch_.moe_latent_o      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 768 * 2));
    scratch_.moe_latent_n      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 768 * 2));
    scratch_.moe_x_grouped     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 10 * 768 * 2));
    scratch_.moe_o_grouped     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 10 * 768 * 2));
    scratch_.moe_gather_idx    = static_cast<int32_t*>(alloc(static_cast<size_t>(B) * 10 * sizeof(int32_t)));
    scratch_.moe_gather_wt     = static_cast<float*>(alloc(static_cast<size_t>(B) * 10 * sizeof(float)));
    scratch_.ffn_inter         = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 12288 * 2));

    scratch_.w_dequant_bytes   = 128ULL * 1024 * 1024;
    scratch_.w_dequant         = static_cast<__nv_bfloat16*>(alloc(scratch_.w_dequant_bytes));

    if (dense_prefill_mx8_mask_ != 0) {
        scratch_.act_fp8      = static_cast<uint8_t*>(alloc(static_cast<size_t>(B) * 12288));
        scratch_.act_scale_lt = static_cast<uint8_t*>(alloc(mxfp8_lt_scale_bytes(B, 12288)));
    }

    scratch_.mtp_embed         = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.mtp_concat        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * 2 * D * 2));
    scratch_.mtp_x             = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.mtp_res           = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.mtp_hidden        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(B) * D * 2));
    scratch_.mtp_prev_h        = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(std::max(max_win_slots, 2048)) * D * 2));
    scratch_.prev_chunk_h      = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(D) * 2));

    scratch_.logits_f32        = static_cast<float*>(alloc(static_cast<size_t>(max_logits_rows) * V * sizeof(float)));
    scratch_.mtp_draft_probs   = static_cast<float*>(alloc(max_draft_prob_rows * V * sizeof(float)));
    scratch_.pca_h_proj        = static_cast<float*>(alloc(16ULL * 256 * sizeof(float)));
    scratch_.pca_approx        = static_cast<float*>(alloc(static_cast<size_t>(V) * sizeof(float)));
    scratch_.pca_short_ids     = static_cast<int32_t*>(alloc(16ULL * 4096 * sizeof(int32_t)));
    scratch_.pca_short_logits  = static_cast<float*>(alloc(16ULL * 4096 * sizeof(float)));
    scratch_.d_sampled_tok     = static_cast<int32_t*>(alloc(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.d_spec_accepted   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.d_sampled_prob    = static_cast<float*>(alloc(static_cast<size_t>(max_win_slots) * sizeof(float)));
    scratch_.d_verify_window   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.d_idx_map         = static_cast<int32_t*>(alloc(static_cast<size_t>(max_win_slots) * 4 * sizeof(int32_t)));
    scratch_.max_logits_rows   = max_logits_rows;
    scratch_.max_win_slots     = max_win_slots;

    // P0.1 & P0.2: Sparse Draft Arena + 3-Kernel Parallel Block Verifier Scratch (~2-4 MiB total!)
    const int max_props   = max_slots_i * 3;
    scratch_.draft_arena.max_proposals = max_props;
    scratch_.draft_arena.ids       = static_cast<int32_t*>(alloc(static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K * sizeof(int32_t)));
    scratch_.draft_arena.probs     = static_cast<double*>(alloc(static_cast<size_t>(max_props) * SPARSE_DRAFT_MAX_K * sizeof(double)));
    scratch_.draft_arena.counts    = static_cast<int32_t*>(alloc(static_cast<size_t>(max_props) * sizeof(int32_t)));
    scratch_.draft_arena.sampled_q = static_cast<double*>(alloc(static_cast<size_t>(max_props) * sizeof(double)));
    scratch_.draft_arena.bitsets   = static_cast<uint32_t*>(alloc(static_cast<size_t>(max_props) * SPARSE_BITSET_U32 * sizeof(uint32_t)));

    scratch_.pv_scratch.max_rows      = max_logits_rows;
    scratch_.pv_scratch.tile_max      = static_cast<float*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(float)));
    scratch_.pv_scratch.tile_argmax   = static_cast<int32_t*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(int32_t)));
    scratch_.pv_scratch.tile_z_in     = static_cast<double*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(double)));
    scratch_.pv_scratch.tile_z_out    = static_cast<double*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(double)));
    scratch_.pv_scratch.tile_best_key = static_cast<double*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(double)));
    scratch_.pv_scratch.tile_best_id  = static_cast<int32_t*>(alloc(static_cast<size_t>(max_logits_rows) * PARALLEL_VERIFY_TILES * sizeof(int32_t)));

    scratch_.d_draft_descs = static_cast<DraftLaneDesc*>(alloc(static_cast<size_t>(max_slots_i) * 3 * sizeof(DraftLaneDesc)));
    scratch_.d_pv_rows     = static_cast<ParallelVerifyRowDesc*>(alloc(static_cast<size_t>(max_logits_rows) * sizeof(ParallelVerifyRowDesc)));
    scratch_.d_pv_lanes    = static_cast<ParallelVerifyLaneDesc*>(alloc(static_cast<size_t>(max_slots_i) * sizeof(ParallelVerifyLaneDesc)));
    scratch_.d_pv_accepted = static_cast<int32_t*>(alloc(static_cast<size_t>(max_slots_i) * sizeof(int32_t)));
    scratch_.d_pv_next_tok = static_cast<int32_t*>(alloc(static_cast<size_t>(max_slots_i) * sizeof(int32_t)));
    scratch_.d_pv_sw       = static_cast<float*>(alloc(static_cast<size_t>(max_slots_i) * 3 * sizeof(float)));
    scratch_.d_draft_stats = static_cast<DraftRowStats*>(alloc(static_cast<size_t>(max_slots_i) * 3 * sizeof(DraftRowStats)));
    scratch_.d_pv_oracle   = static_cast<PvOracleStats*>(alloc(static_cast<size_t>(max_slots_i) * sizeof(PvOracleStats)));
    scratch_.d_moe_uniq_sum = static_cast<int32_t*>(alloc(sizeof(int32_t)));
    scratch_.d_gdp_lane_batch  = static_cast<GdpRingLaneBatch*>(alloc(sizeof(GdpRingLaneBatch)));
    // 5 SmqaLaneBatch slots: [0..2]=MTP draft depths, [3]=Trunk verify, [4]=Graphed MTP cache-only catchup!
    scratch_.d_smqa_lane_batch = static_cast<SmqaLaneBatch*>(alloc(5ULL * sizeof(SmqaLaneBatch)));
    scratch_.d_dsa_shared_plan = static_cast<DsaSharedPlan*>(alloc(4ULL * sizeof(DsaSharedPlan)));

    auto alloc_host = [&](size_t bytes) -> void* {
        void* p = nullptr;
        NC_CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
        scratch_.host_allocs.push_back(p);
        return p;
    };
    scratch_.h_pin_win         = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.h_pin_map         = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_win_slots) * 4 * sizeof(int32_t)));
    scratch_.h_pin_toks        = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.h_pin_acc         = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_win_slots) * sizeof(int32_t)));
    scratch_.h_pin_draft_descs = static_cast<DraftLaneDesc*>(alloc_host(static_cast<size_t>(max_slots_i) * 3 * sizeof(DraftLaneDesc)));
    scratch_.h_pin_pv_rows     = static_cast<ParallelVerifyRowDesc*>(alloc_host(static_cast<size_t>(max_logits_rows) * sizeof(ParallelVerifyRowDesc)));
    scratch_.h_pin_pv_lanes    = static_cast<ParallelVerifyLaneDesc*>(alloc_host(static_cast<size_t>(max_slots_i) * sizeof(ParallelVerifyLaneDesc)));
    scratch_.h_pin_pv_accepted = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_slots_i) * sizeof(int32_t)));
    scratch_.h_pin_pv_next_tok = static_cast<int32_t*>(alloc_host(static_cast<size_t>(max_slots_i) * sizeof(int32_t)));
    scratch_.h_pin_pv_sw       = static_cast<float*>(alloc_host(static_cast<size_t>(max_slots_i) * 3 * sizeof(float)));
    scratch_.h_pin_draft_stats = static_cast<DraftRowStats*>(alloc_host(static_cast<size_t>(max_slots_i) * 3 * sizeof(DraftRowStats)));
    scratch_.h_pin_pv_oracle   = static_cast<PvOracleStats*>(alloc_host(static_cast<size_t>(max_slots_i) * sizeof(PvOracleStats)));
    scratch_.h_pin_moe_uniq_sum = static_cast<int32_t*>(alloc_host(sizeof(int32_t)));
    scratch_.h_pin_gdp_lane_batch  = static_cast<GdpRingLaneBatch*>(alloc_host(sizeof(GdpRingLaneBatch)));
    scratch_.h_pin_smqa_lane_batch = static_cast<SmqaLaneBatch*>(alloc_host(5ULL * sizeof(SmqaLaneBatch)));
    scratch_.h_pin_dsa_shared_plan = static_cast<DsaSharedPlan*>(alloc_host(4ULL * sizeof(DsaSharedPlan)));

    // Round 9 W1B: Pre-allocated per-slot MTP/prev_chunk hidden buffers + 36 MiB private PrefillCursor wide_streams
    // + 17.72 MiB persistent Vision embedding slab (eliminates ALL hot-path admission cudaMalloc stalls!)
    scratch_.slot_mtp_hidden     = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(max_slots_i) * D * sizeof(__nv_bfloat16)));
    scratch_.slot_prev_chunk_h   = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(max_slots_i) * D * sizeof(__nv_bfloat16)));
    const int cursor_max_t       = std::min(2048, B);
    scratch_.cursor_wide_streams = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(cursor_max_t) * 3 * D * sizeof(__nv_bfloat16)));
    scratch_.cursor_d_tokens     = static_cast<int*>(alloc(static_cast<size_t>(cursor_max_t) * sizeof(int)));
    if (weights_.vision && weights_.vision->loaded) {
        const auto& vc = weights_.vision->cfg;
        const int max_grid = (vc.max_image_size / vc.patch_size) / vc.spatial_merge_size; // 55
        scratch_.vision_embed_cap   = max_grid * max_grid; // 3025 merged patches = 17.72 MiB
        scratch_.vision_embed_slab  = static_cast<__nv_bfloat16*>(
            alloc(static_cast<size_t>(scratch_.vision_embed_cap) * D * sizeof(__nv_bfloat16)));
        scratch_.vision_img_idx_cap = 16384;
        scratch_.vision_img_idx_buf = static_cast<int*>(
            alloc(static_cast<size_t>(scratch_.vision_img_idx_cap) * sizeof(int)));
    }

    std::printf("[engine] Allocated reusable scratchpads (max_batch=%d, max_slots=%zu): %.2f MiB\n",
                B, slots_.size(), scratch_.total_bytes / (1024.0 * 1024.0));
}

void NemoChonkEngine::free_scratchpads() {
    for (void* p : scratch_.allocs) {
        if (p) cudaFree(p);
    }
    scratch_.allocs.clear();
    for (void* p : scratch_.host_allocs) {
        if (p) cudaFreeHost(p);
    }
    scratch_.host_allocs.clear();
    scratch_.total_bytes = 0;
}

bool NemoChonkEngine::init(const RuntimeConfig& rt) {
    device_ = detect_device(0);
    NC_CUDA_CHECK(cudaSetDevice(device_.device_id));
    std::printf("[engine] Target GPU: %s (SM %d.%d, %d SMs, %.1f GiB) -> Profile: %s\n",
                device_.name.c_str(), device_.sm_major, device_.sm_minor, device_.sm_count,
                device_.total_mem_bytes / (1024.0 * 1024.0 * 1024.0),
                device_.is_spark ? "DGX Spark (SM121 Bandwidth-Optimized)" :
                (device_.is_pro6000 ? "RTX PRO 6000 Blackwell (SM120 Latency-Optimized)" : "Generic SM12x"));

    int stream_prio = 1;
    if (const char* e = std::getenv("NC_STREAM_PRIO")) {
        stream_prio = (std::atoi(e) != 0) ? 1 : 0;
    }
    int least_prio = 0, greatest_prio = 0;
    if (stream_prio && cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
        greatest_prio < least_prio) {
        NC_CUDA_CHECK(cudaStreamCreateWithPriority(&main_stream_, cudaStreamNonBlocking, greatest_prio));
        NC_CUDA_CHECK(cudaStreamCreateWithPriority(&moe_stream_, cudaStreamNonBlocking, least_prio));
        std::printf("[engine] Stream priorities enabled: main=%d (high), moe=%d (low)\n",
                    greatest_prio, least_prio);
    } else {
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&main_stream_, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&moe_stream_, cudaStreamNonBlocking));
    }
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&shortcut_ready_ev_, cudaEventDisableTiming));
    NC_CUDA_CHECK(cudaEventCreateWithFlags(&moe_done_ev_, cudaEventDisableTiming));
    cublasLtCreate(&lt_handle_);

    if (!load_nemochonk_weights(rt, weights_, main_stream_)) {
        return false;
    }

    // Round 7 Frontier 1: Dynamic Bundled 9-Layer Paged FP8 KV + Planar IndexPage Pool (default ON!)
    if (const char* e = std::getenv("NC_KV_PAGED")) {
        paged_kv_enabled_ = (std::atoi(e) != 0);
    } else {
        paged_kv_enabled_ = true;
    }

    int requested_slots = std::max(1, std::min(32, rt.max_slots));
    size_t conv_bytes = 32ULL * SequenceState::CONV_DIM * SequenceState::CONV_HIST * sizeof(__nv_bfloat16);
    size_t ssm_bytes  = 32ULL * weights_.cfg.gdp_n_v_heads * weights_.cfg.gdp_v_head_dim * weights_.cfg.gdp_qk_head_dim * sizeof(float);
    size_t replay_bytes = 2ULL * SequenceState::SSM_REPLAY_BANK_FLOATS * sizeof(float);
    size_t hid_bytes  = static_cast<size_t>(weights_.cfg.dim) * sizeof(__nv_bfloat16);
    size_t mem_budget = static_cast<size_t>(device_.total_mem_bytes * 0.90);
    size_t reserved   = weights_.total_gpu_bytes + (4ULL * 1024 * 1024 * 1024); // scratchpads + vision + shadows headroom

    int actual_slots = requested_slots;
    size_t total_state_all = 0;

    if (paged_kv_enabled_) {
        int global_lru_entries = 16;
        if (const char* e = std::getenv("NC_PREFIX_GLOBAL_LRU")) {
            global_lru_entries = std::max(1, std::min(64, std::atoi(e)));
        }
        size_t per_slot_gdp = static_cast<size_t>(SequenceState::GDP_RING_SLOTS) * conv_bytes + ssm_bytes + replay_bytes;
        size_t per_prefix_bytes = conv_bytes + ssm_bytes + hid_bytes;
        size_t non_kv_state = static_cast<size_t>(actual_slots) * per_slot_gdp +
                              static_cast<size_t>(global_lru_entries) * per_prefix_bytes;

        int req_pages = 16384; // 16,384 x 256 = 4,194,304 tokens = 23.203 GiB (parity with 4x1M static!)
        if (const char* e = std::getenv("NC_KV_POOL_PAGES")) {
            int v = std::atoi(e);
            if (v > 0) req_pages = v;
        }
        // Cap pages cleanly to available GPU memory budget (works on both 121.7 GiB GB10 & 96 GiB RTX PRO 6000!)
        size_t avail_for_kv = (mem_budget > reserved + non_kv_state)
            ? (mem_budget - reserved - non_kv_state) : (2ULL * 1024 * 1024 * 1024);
        int max_fit_pages = static_cast<int>(avail_for_kv / BUNDLED_9L_PAGE_BYTES);
        int min_pages_1slot = (rt.max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        int actual_pages = std::max(std::min(min_pages_1slot, std::max(256, max_fit_pages)),
                                    std::min(req_pages, max_fit_pages));

        kv_pool_.allocate(actual_pages, actual_slots, rt.max_seq_len);
        slots_.resize(actual_slots);
        for (int s = 0; s < actual_slots; ++s) {
            slots_[s].allocate(weights_.cfg, rt.max_seq_len, true);
            slots_[s].smqa_kv_cache        = kv_pool_.kv_base;
            slots_[s].smqa_idx_cache       = kv_pool_.idx_base;
            slots_[s].smqa_page_table      = kv_pool_.slot_table_dev(s);
            slots_[s].kv_layer_stride_rows = kv_pool_.kv_layer_stride_rows();
            slots_[s].reset(main_stream_);
            total_state_all += slots_[s].total_state_bytes;
        }
        global_prefixes_.resize(static_cast<size_t>(global_lru_entries));
        for (auto& gp : global_prefixes_) {
            NC_CUDA_CHECK(cudaMalloc(&gp.gdp_conv_state, conv_bytes));
            NC_CUDA_CHECK(cudaMalloc(&gp.gdp_ssm_state, ssm_bytes));
            NC_CUDA_CHECK(cudaMalloc(&gp.last_hidden, hid_bytes));
            total_state_all += per_prefix_bytes;
        }
        total_state_all += kv_pool_.total_bytes;

        std::printf("[state] Paged FP8 KV+Idx Pool: %d physical pages (%lld tokens, %.2f GiB) | %d concurrent slots (max_seq_len=%d, %.1f MiB GDP/slot) | %d global prefix LRU entries (%.1f MiB)\n",
                    kv_pool_.page_capacity,
                    static_cast<long long>(kv_pool_.page_capacity) * KV_PAGE_TOKENS,
                    kv_pool_.total_bytes / (1024.0 * 1024.0 * 1024.0),
                    actual_slots, rt.max_seq_len,
                    per_slot_gdp / (1024.0 * 1024.0),
                    global_lru_entries,
                    (static_cast<size_t>(global_lru_entries) * per_prefix_bytes) / (1024.0 * 1024.0));
    } else {
        // Legacy contiguous flat fallback (NC_KV_PAGED=0)
        size_t kv_bytes   = 9ULL * rt.max_seq_len * (SPARSE_MQA_FP8_ROW_BYTES + INDEXER_FP8_ROW_BYTES);
        size_t per_slot_bytes = 8ULL * (conv_bytes + ssm_bytes) + kv_bytes;
        int max_fit_slots = (mem_budget > reserved) ? static_cast<int>((mem_budget - reserved) / per_slot_bytes) : 1;
        actual_slots = std::max(1, std::min(requested_slots, max_fit_slots));
        if (actual_slots < requested_slots) {
            std::printf("[state] Capped concurrent slots %d -> %d to fit GPU memory safely at max_seq_len=%d.\n",
                        requested_slots, actual_slots, rt.max_seq_len);
        }
        slots_.resize(actual_slots);
        for (int s = 0; s < actual_slots; ++s) {
            slots_[s].allocate(weights_.cfg, rt.max_seq_len, false);
            slots_[s].reset(main_stream_);
            total_state_all += slots_[s].total_state_bytes;
        }
        std::printf("[state] Allocated %d flat sequence slots (max_seq_len=%d each): %.2f GiB total (%.2f GiB/slot)\n",
                    actual_slots, rt.max_seq_len,
                    total_state_all / (1024.0 * 1024.0 * 1024.0),
                    per_slot_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // Round 3 Bet 1B opt-in controls (OFF by default -> 100% strict Track A!)
    if (const char* e = std::getenv("NC_DENSE_PREFILL_MX8")) {
        dense_prefill_mx8_mask_ = std::atoi(e) & 15;
    } else {
        dense_prefill_mx8_mask_ = 0;
    }
    if (const char* e = std::getenv("NC_DENSE_PREFILL_FUSE")) {
        dense_prefill_fuse_mask_ = std::atoi(e) & 15;
    } else {
        dense_prefill_fuse_mask_ = (dense_prefill_mx8_mask_ != 0) ? 7 : 0; // bits 1|2|4: ReLU2, FFN norm, GDP norm
    }
    int moe_qmma_flag = 0;
    if (const char* e = std::getenv("NC_MOE_PREFILL_QMMA")) {
        moe_qmma_flag = (std::atoi(e) != 0) ? 1 : 0;
    }
    prefill_numeric_mode_tag_ = static_cast<uint32_t>(
        (dense_prefill_mx8_mask_ & 0xF) |
        ((dense_prefill_fuse_mask_ & 0xF) << 4) |
        (moe_qmma_flag << 8) |
        ((static_cast<uint32_t>(weights_.rt.gdp_quant) & 0x7u) << 12) |
        ((static_cast<uint32_t>(weights_.rt.trunk_quant) & 0x7u) << 15) |
        ((static_cast<uint32_t>(weights_.rt.lm_head_quant) & 0x7u) << 18));

    // Round 4 P-B + Round 5 v5.4: Device-Resident Trunk+LM+PV & Static MTP Draft CUDA Graphs!
    if (const char* e = std::getenv("NC_TRUNK_GRAPH")) {
        trunk_graph_enabled_ = (std::atoi(e) != 0);
    } else {
        trunk_graph_enabled_ = true;
    }
    if (const char* e = std::getenv("NC_MTP_GRAPH")) {
        mtp_graph_enabled_ = (std::atoi(e) != 0);
    } else {
        mtp_graph_enabled_ = trunk_graph_enabled_;
    }
    if (const char* e = std::getenv("NC_MTP_CACHE_ONLY_GRAPH")) {
        mtp_cache_only_graph_enabled_ = (std::atoi(e) != 0);
    } else {
        mtp_cache_only_graph_enabled_ = trunk_graph_enabled_;
    }

    allocate_scratchpads();
    prepare_prefill_dense_weights();
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));

    double total_gib = (weights_.total_gpu_bytes + total_state_all + scratch_.total_bytes) /
                       (1024.0 * 1024.0 * 1024.0);
    std::printf("[engine] Ready! Total resident GPU memory: %.2f GiB (%d concurrent slots, mode_tag=0x%x)\n",
                total_gib, actual_slots, prefill_numeric_mode_tag_);
    return true;
}

void NemoChonkEngine::prepare_prefill_dense_weights() {
    // Round 5 v5.0: Eagerly allocate GDP WY + MoE cohort workspaces and set SMEM carveouts at init
    // so prompt #1 incurs ZERO lazy cudaMalloc / cudaFuncSetAttribute stalls!
    warmup_gdp_wy_workspace();
    warmup_moe_prefill_workspace();
    warmup_sparse_mqa_kernels();
    warmup_quant_gemm_kernels();

    auto register_and_pack_lt = [&](LinearWeight& W, int fam_bit) -> size_t {
        if ((dense_prefill_mx8_mask_ & fam_bit) == 0) return 0;
        if (W.mode != WeightQuantMode::MXFP8 || W.scale == nullptr || (W.K % 128) != 0) return 0;
        size_t sf_bytes = mxfp8_lt_scale_bytes(W.N, W.K);
        void* p = nullptr;
        if (cudaMalloc(&p, sf_bytes) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        weights_.device_allocs.push_back(p);
        weights_.total_gpu_bytes += sf_bytes;
        W.scale_lt = static_cast<uint8_t*>(p);
        launch_pack_mxfp8_scales_lt(W.scale, W.scale_lt, W.N, W.K, main_stream_);
        return sf_bytes;
    };

    // 1. Prepack 128x4 cuBLASLt MXFP8 scales if NC_DENSE_PREFILL_MX8 != 0 (~99.5 MiB max)
    if (dense_prefill_mx8_mask_ != 0) {
        size_t lt_bytes = 0;
        int lt_cnt = 0;
        for (auto& blk : weights_.blocks) {
            if (blk.spec.mixer == MixerType::GDP) {
                size_t b4 = register_and_pack_lt(blk.gdp.wqkv_gate, 8); if (b4) { lt_bytes += b4; lt_cnt++; }
                size_t b3 = register_and_pack_lt(blk.gdp.wo, 4);        if (b3) { lt_bytes += b3; lt_cnt++; }
            } else {
                size_t b2a = register_and_pack_lt(blk.smqa.wqkv, 2);    if (b2a) { lt_bytes += b2a; lt_cnt++; }
                size_t b2b = register_and_pack_lt(blk.smqa.wo, 2);      if (b2b) { lt_bytes += b2b; lt_cnt++; }
            }
            if (blk.spec.ffn == FfnType::DENSE) {
                size_t b1a = register_and_pack_lt(blk.dense_ffn.w1, 1); if (b1a) { lt_bytes += b1a; lt_cnt++; }
                size_t b1b = register_and_pack_lt(blk.dense_ffn.w2, 1); if (b1b) { lt_bytes += b1b; lt_cnt++; }
            } else if (blk.spec.ffn == FfnType::MOE) {
                size_t b1c = register_and_pack_lt(blk.moe.shared_w1, 1); if (b1c) { lt_bytes += b1c; lt_cnt++; }
                size_t b1d = register_and_pack_lt(blk.moe.shared_w2, 1); if (b1d) { lt_bytes += b1d; lt_cnt++; }
            }
        }
        std::printf("[prefill] Track B cuBLASLt MXFP8 enabled (mask=0x%x, fuse=0x%x): prepacked %d matrices (%.2f MiB scale_lt).\n",
                    dense_prefill_mx8_mask_, dense_prefill_fuse_mask_, lt_cnt, lt_bytes / (1024.0 * 1024.0));
        // Round 4 Parallel Track P-A: Complete cuBLASLt MXFP8 execution warmup across ALL distinct
        // dense (N, K) weight families at M in {128, 2048, 2049, 4096} so prompt #1 incurs zero module-load stall!
        if (scratch_.act_fp8 && scratch_.act_scale_lt && scratch_.gdp_qkv_gate && !weights_.blocks.empty()) {
            auto t_w0 = std::chrono::steady_clock::now();
            std::vector<const LinearWeight*> reps;
            auto add_rep = [&](const LinearWeight& W) {
                if (W.scale_lt == nullptr) return;
                for (const LinearWeight* r : reps) {
                    if (r->N == W.N && r->K == W.K) return;
                }
                reps.push_back(&W);
            };
            for (const auto& blk : weights_.blocks) {
                if (blk.spec.mixer == MixerType::GDP) {
                    add_rep(blk.gdp.wqkv_gate);
                    add_rep(blk.gdp.wo);
                } else {
                    add_rep(blk.smqa.wqkv);
                    add_rep(blk.smqa.wo);
                }
                if (blk.spec.ffn == FfnType::DENSE) {
                    add_rep(blk.dense_ffn.w1);
                    add_rep(blk.dense_ffn.w2);
                } else if (blk.spec.ffn == FfnType::MOE) {
                    add_rep(blk.moe.shared_w1);
                    add_rep(blk.moe.shared_w2);
                }
            }
            const int max_b = weights_.rt.max_batch_tokens;
            const int warm_ms[] = {128, 2048, 4096, 2028, 2049, 3918};
            NC_CUDA_CHECK(cudaMemsetAsync(scratch_.act_fp8, 0, static_cast<size_t>(max_b) * 12288, main_stream_));
            NC_CUDA_CHECK(cudaMemsetAsync(scratch_.act_scale_lt, 0, mxfp8_lt_scale_bytes(max_b, 12288), main_stream_));
            int n_warm_exec = 0;
            for (const LinearWeight* W : reps) {
                for (int wm : warm_ms) {
                    if (wm > max_b) continue;
                    if (launch_cublaslt_mxfp8_gemm(
                            lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt,
                            *W, scratch_.gdp_qkv_gate, wm, false, main_stream_)) {
                        n_warm_exec++;
                    }
                }
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            double warm_ms_elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_w0).count();
            std::printf("[prefill] Track B cuBLASLt MXFP8 execution warmup: %d GEMMs across %zu shape families in %.1f ms.\n",
                        n_warm_exec, reps.size(), warm_ms_elapsed);
        }
    }

    // 2. Round 3 Bet 1A: Strict Bitwise VRAM-Gated BF16 Shadow Residency (default: auto)
    //    Run BEFORE BF16 cuBLAS warmup so warmup exercises resident shadows directly (zero throwaway dequant!).
    const char* env_sh = std::getenv("NC_PREFILL_BF16_SHADOW");
    int shadow_mode = 2; // 0=off, 1=force, 2=auto
    if (env_sh) {
        if (std::strcmp(env_sh, "0") == 0 || std::strcmp(env_sh, "off") == 0) shadow_mode = 0;
        else if (std::strcmp(env_sh, "1") == 0 || std::strcmp(env_sh, "on") == 0) shadow_mode = 1;
        else shadow_mode = 2;
    }
    if (shadow_mode == 0) {
        std::printf("[prefill] Bet 1A BF16 shadow residency disabled (NC_PREFILL_BF16_SHADOW=0).\n");
    } else {
        size_t free_vram = 0, total_vram = 0;
        NC_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        size_t avail = free_vram;
        if (device_.is_spark) {
            std::ifstream mi("/proc/meminfo");
            std::string key;
            size_t kb = 0;
            std::string unit;
            while (mi >> key >> kb >> unit) {
                if (key == "MemAvailable:") {
                    size_t os_avail = kb * 1024ULL;
                    if (os_avail < avail) avail = os_avail;
                    break;
                }
            }
        }
        const size_t reserve_margin = (shadow_mode == 1)
            ? (2ULL * 1024 * 1024 * 1024)
            : (device_.is_spark ? (12ULL * 1024 * 1024 * 1024) : (4ULL * 1024 * 1024 * 1024));
        size_t budget = (avail > reserve_margin) ? (avail - reserve_margin) : 0;

        std::vector<LinearWeight*> candidates;
        for (auto& blk : weights_.blocks) {
            if (blk.spec.mixer == MixerType::GDP) candidates.push_back(&blk.gdp.wqkv_gate);
        }
        for (auto& blk : weights_.blocks) {
            if (blk.spec.ffn == FfnType::DENSE) {
                candidates.push_back(&blk.dense_ffn.w1);
                candidates.push_back(&blk.dense_ffn.w2);
            } else if (blk.spec.ffn == FfnType::MOE) {
                candidates.push_back(&blk.moe.shared_w1);
                candidates.push_back(&blk.moe.shared_w2);
            }
        }
        for (auto& blk : weights_.blocks) {
            if (blk.spec.mixer == MixerType::SPARSE_MQA) {
                candidates.push_back(&blk.smqa.wqkv);
                candidates.push_back(&blk.smqa.wo);
                candidates.push_back(&blk.smqa.idx_wq_b);
            } else {
                candidates.push_back(&blk.gdp.wo);
            }
        }

        int admitted = 0;
        size_t admitted_bytes = 0;
        for (LinearWeight* pw : candidates) {
            const bool is_mx8 = (pw->mode == WeightQuantMode::MXFP8 && pw->scale != nullptr && pw->scale_lt == nullptr);
            const bool is_i4  = (is_int4_quant(pw->mode) && pw->scale != nullptr);
            if (!is_mx8 && !is_i4) continue;
            size_t need = static_cast<size_t>(pw->N) * pw->K * sizeof(__nv_bfloat16);
            if (need > budget) continue;
            void* p = nullptr;
            if (cudaMalloc(&p, need) != cudaSuccess) {
                cudaGetLastError();
                break;
            }
            weights_.device_allocs.push_back(p);
            weights_.total_gpu_bytes += need;
            pw->bf16_shadow = static_cast<__nv_bfloat16*>(p);
            if (is_mx8) {
                launch_dequant_mxfp8_rows(static_cast<const uint8_t*>(pw->data), pw->scale,
                                          pw->bf16_shadow, pw->N, pw->K, main_stream_);
            } else {
                launch_dequant_int4_rows(static_cast<const uint8_t*>(pw->data), pw->scale,
                                         pw->bf16_shadow, pw->N, pw->K, int4_group_size(pw->mode), main_stream_);
            }
            budget -= need;
            admitted_bytes += need;
            admitted++;
        }
        std::printf("[prefill] Bet 1A BF16 shadow residency (mode=%s, avail=%.2f GiB): admitted %d matrices (%.2f GiB, bitwise-exact).\n",
                    shadow_mode == 1 ? "force" : "auto",
                    avail / (1024.0 * 1024.0 * 1024.0),
                    admitted, admitted_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // 3. Round 5 v5.0 (Both Track A & Track B): Complete cuBLAS BF16 warmup across ALL distinct
    //    dense (N, K) shape families + MoE router (BF16->F32) at aligned & unaligned M!
    if (!weights_.blocks.empty() && scratch_.ffn_inter && scratch_.gdp_qkv_gate) {
        auto t_b0 = std::chrono::steady_clock::now();
        const int max_b = weights_.rt.max_batch_tokens;
        std::vector<const LinearWeight*> bf16_reps;
        __nv_bfloat16* gate_w_rep = nullptr;
        auto add_bf16_rep = [&](const LinearWeight& W) {
            if (W.data == nullptr || W.K > 12288 || W.N > 18432) return;
            for (const LinearWeight* r : bf16_reps) {
                if (r->N == W.N && r->K == W.K) return;
            }
            bf16_reps.push_back(&W);
        };
        for (auto& blk : weights_.blocks) {
            if (blk.spec.mixer == MixerType::GDP) {
                add_bf16_rep(blk.gdp.wqkv_gate);
                add_bf16_rep(blk.gdp.w_decay_beta);
                add_bf16_rep(blk.gdp.wo);
            } else {
                add_bf16_rep(blk.smqa.wqkv);
                add_bf16_rep(blk.smqa.wo);
                add_bf16_rep(blk.smqa.idx_wq_b);
                add_bf16_rep(blk.smqa.idx_wk_wproj);
            }
            if (blk.spec.ffn == FfnType::DENSE) {
                add_bf16_rep(blk.dense_ffn.w1);
                add_bf16_rep(blk.dense_ffn.w2);
            } else if (blk.spec.ffn == FfnType::MOE) {
                add_bf16_rep(blk.moe.shared_w1);
                add_bf16_rep(blk.moe.shared_w2);
                add_bf16_rep(blk.moe.routed_down_proj);
                add_bf16_rep(blk.moe.routed_up_proj);
                if (!gate_w_rep && blk.moe.gate_weight != nullptr) gate_w_rep = blk.moe.gate_weight;
            }
        }
        const int warm_bf16_ms[] = {128, 2028, 2048, 3918};
        NC_CUDA_CHECK(cudaMemsetAsync(scratch_.ffn_inter, 0,
            static_cast<size_t>(max_b) * 12288 * sizeof(__nv_bfloat16), main_stream_));
        int n_bf16_warm = 0;
        for (const LinearWeight* W : bf16_reps) {
            for (int wm : warm_bf16_ms) {
                if (wm > max_b) continue;
                launch_linear(lt_handle_, scratch_.ffn_inter, *W, scratch_.gdp_qkv_gate,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, wm, false, main_stream_);
                n_bf16_warm++;
            }
        }
        if (gate_w_rep && scratch_.moe_router_logits) {
            LinearWeight gw{};
            gw.data = gate_w_rep;
            gw.N    = weights_.cfg.moe_num_experts;
            gw.K    = weights_.cfg.dim;
            gw.mode = WeightQuantMode::BF16;
            for (int wm : warm_bf16_ms) {
                if (wm > max_b) continue;
                launch_linear_f32_out(scratch_.ffn_inter, gw, scratch_.moe_router_logits, wm, main_stream_);
                n_bf16_warm++;
            }
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        double bf16_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_b0).count();
        std::printf("[prefill] Complete cuBLAS BF16 warmup: %d GEMMs across %zu shape families in %.1f ms.\n",
                    n_bf16_warm, bf16_reps.size() + (gate_w_rep ? 1 : 0), bf16_ms);
    }
}

void NemoChonkEngine::run_prefill_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint8_t* opt_X_fp8,
    const uint8_t* opt_X_sf_lt,
    const LinearWeight& W,
    int family_bit,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M > 16 && (dense_prefill_mx8_mask_ & family_bit) != 0 &&
        W.mode == WeightQuantMode::MXFP8 && W.scale_lt != nullptr &&
        scratch_.act_fp8 != nullptr && scratch_.act_scale_lt != nullptr)
    {
        if (opt_X_fp8 != nullptr && opt_X_sf_lt != nullptr) {
            if (launch_cublaslt_mxfp8_gemm(lt_handle_, opt_X_fp8, opt_X_sf_lt, W, Y, M, accumulate_y, stream)) {
                return;
            }
        } else if (check_mxfp8_lt_plan(lt_handle_, M, W.N, W.K, accumulate_y)) {
            launch_quantize_bf16_to_mxfp8_lt(X_bf16, scratch_.act_fp8, scratch_.act_scale_lt, M, W.K, stream);
            if (launch_cublaslt_mxfp8_gemm(lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt, W, Y, M, accumulate_y, stream)) {
                return;
            }
        }
    }
    launch_linear(lt_handle_, X_bf16, W, Y, scratch_.w_dequant, scratch_.w_dequant_bytes, M, accumulate_y, stream);
}

void NemoChonkEngine::run_gdp_layer(
    const GdpLayerWeights& gdp,
    int gdp_idx,
    const __nv_bfloat16* normed_in,
    int T,
    bool record_spec_snapshots,
    __nv_bfloat16* out,
    int slot_idx)
{
    auto& st = slots_[slot_idx];

    // 1. Stacked [wq(3072), wk(9216), wv(4608), wo_gate(1536)] projection
    run_prefill_dense_linear(normed_in, nullptr, nullptr, gdp.wqkv_gate, 8,
                             scratch_.gdp_qkv_gate, T, false, main_stream_);

    // 2. Stacked [w_decay(24), w_beta(72)] projection (BF16)
    launch_linear(lt_handle_, normed_in, gdp.w_decay_beta, scratch_.gdp_dec_beta,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);

    // 3. Causal conv1d (k=4) + SiLU + 4. Rank-3 Householder GDP
    //    When record_spec_snapshots && T > 1: writes post-token states into 5-slot ring (0-copy rollback!)
    if (record_spec_snapshots && T > 1) {
        GdpRingLaneBatch batch{};
        batch.num_lanes        = 1;
        batch.row0[0]          = 0;
        batch.rows[0]          = T;
        batch.committed_buf[0] = st.gdp_committed_buf;
        batch.write_ring[0]    = 1;
        batch.pending_tau[0]   = st.gdp_pending_tau;
        batch.read_bank[0]     = st.gdp_replay_read_bank;
        batch.conv_ring[0]     = st.gdp_conv_ring;
        batch.ssm_anchor[0]    = st.gdp_ssm_anchor;
        batch.ssm_replay[0]    = st.gdp_ssm_replay;
        launch_gdp_causal_conv1d_silu_lanes(
            scratch_.gdp_qkv_gate, 18432, gdp.conv_weight, batch, gdp_idx,
            scratch_.gdp_qkv_conv, SequenceState::CONV_DIM, main_stream_);
        launch_gdp_householder3_recurrent_lanes(
            scratch_.gdp_qkv_conv, scratch_.gdp_dec_beta, gdp.A_log, gdp.dt_bias,
            batch, gdp_idx, scratch_.gdp_attn_out, main_stream_);
    } else {
        __nv_bfloat16* conv_st = st.gdp_conv_state_ptr() + static_cast<size_t>(gdp_idx) * SequenceState::CONV_LAYER_ELEMS;
        float* ssm_st          = st.gdp_ssm_state_ptr()  + static_cast<size_t>(gdp_idx) * SequenceState::SSM_LAYER_ELEMS;
        static const bool env_fuse_conv_wy = []() {
            const char* e = std::getenv("NC_GDP_WY_FUSE_CONV");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (env_fuse_conv_wy && T >= 32) {
            launch_gdp_fused_conv_wy(
                scratch_.gdp_qkv_gate, 18432, gdp.conv_weight, conv_st,
                scratch_.gdp_dec_beta, gdp.A_log, gdp.dt_bias,
                ssm_st, scratch_.gdp_attn_out, T, main_stream_);
        } else {
            launch_gdp_causal_conv1d_silu(
                scratch_.gdp_qkv_gate, 18432, gdp.conv_weight, conv_st, nullptr,
                scratch_.gdp_qkv_conv, T, SequenceState::CONV_DIM, main_stream_);
            launch_gdp_householder3_recurrent(
                scratch_.gdp_qkv_conv, scratch_.gdp_dec_beta, gdp.A_log, gdp.dt_bias,
                ssm_st, nullptr, scratch_.gdp_attn_out, T, main_stream_);
        }
    }

    // 5. Fused RMSNormGated(norm_before_gate=False) + 6. Output projection wo [3072, 1536]
    if (T > 16 && (dense_prefill_mx8_mask_ & 4) != 0 && (dense_prefill_fuse_mask_ & 4) != 0 &&
        gdp.wo.scale_lt != nullptr && scratch_.act_fp8 != nullptr &&
        check_mxfp8_lt_plan(lt_handle_, T, gdp.wo.N, gdp.wo.K, false)) {
        launch_gdp_gated_rmsnorm_to_mxfp8_lt(
            scratch_.gdp_attn_out, scratch_.gdp_qkv_gate + 16896, 18432,
            gdp.o_norm, scratch_.act_fp8, scratch_.act_scale_lt,
            T, 24, 64, weights_.cfg.norm_eps, main_stream_);
        launch_cublaslt_mxfp8_gemm(
            lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt, gdp.wo, out, T, false, main_stream_);
    } else {
        launch_gdp_gated_rmsnorm(
            scratch_.gdp_attn_out, scratch_.gdp_qkv_gate + 16896, 18432,
            gdp.o_norm, scratch_.gdp_norm_out, T, 24, 64, weights_.cfg.norm_eps, main_stream_);
        run_prefill_dense_linear(scratch_.gdp_norm_out, nullptr, nullptr, gdp.wo, 4,
                                 out, T, false, main_stream_);
    }
}

void NemoChonkEngine::run_gdp_layer_lanes(
    const GdpLayerWeights& gdp,
    int gdp_idx,
    const __nv_bfloat16* normed_in,
    const SpecLane* lanes,
    int num_lanes,
    int total_rows,
    bool record_spec_snapshots,
    __nv_bfloat16* out)
{
    // Share wqkv_gate & w_decay_beta weight reads across ALL packed multi-stream verify rows!
    launch_linear(lt_handle_, normed_in, gdp.wqkv_gate, scratch_.gdp_qkv_gate,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    launch_linear(lt_handle_, normed_in, gdp.w_decay_beta, scratch_.gdp_dec_beta,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    // P1.1: Batched single-launch multi-lane GDP conv1d + Rank-3 Householder with 0-copy 5-slot ring rotation!
    GdpRingLaneBatch batch{};
    batch.num_lanes = num_lanes;
    for (int l = 0; l < num_lanes; ++l) {
        const auto& ln = lanes[l];
        auto& st = slots_[ln.slot_id];
        batch.row0[l]          = ln.row0;
        batch.rows[l]          = ln.rows;
        batch.committed_buf[l] = st.gdp_committed_buf;
        batch.write_ring[l]    = (record_spec_snapshots && ln.rows > 1) ? 1 : 0;
        batch.pending_tau[l]   = st.gdp_pending_tau;
        batch.read_bank[l]     = st.gdp_replay_read_bank;
        batch.conv_ring[l]     = st.gdp_conv_ring;
        batch.ssm_anchor[l]    = st.gdp_ssm_anchor;
        batch.ssm_replay[l]    = st.gdp_ssm_replay;
    }
    launch_gdp_causal_conv1d_silu_lanes(
        scratch_.gdp_qkv_gate, 18432, gdp.conv_weight, batch, gdp_idx,
        scratch_.gdp_qkv_conv, SequenceState::CONV_DIM, main_stream_);
    launch_gdp_householder3_recurrent_lanes(
        scratch_.gdp_qkv_conv, scratch_.gdp_dec_beta, gdp.A_log, gdp.dt_bias,
        batch, gdp_idx, scratch_.gdp_attn_out, main_stream_);

    launch_gdp_gated_rmsnorm(
        scratch_.gdp_attn_out, scratch_.gdp_qkv_gate + 16896, 18432,
        gdp.o_norm, scratch_.gdp_norm_out, total_rows, 24, 64, weights_.cfg.norm_eps, main_stream_);

    launch_linear(lt_handle_, scratch_.gdp_norm_out, gdp.wo, out,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
}

void NemoChonkEngine::run_sparse_mqa_layer(
    const SparseMqaLayerWeights& smqa,
    int cache_layer_idx,
    const __nv_bfloat16* normed_in,
    int T,
    int start_pos,
    __nv_bfloat16* out,
    int slot_idx)
{
    auto& st = slots_[slot_idx];
    uint8_t* kv_cache  = st.smqa_kv_cache  + static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    uint8_t* idx_cache = st.smqa_idx_cache + static_cast<size_t>(cache_layer_idx) * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
    const uint32_t* pt = st.smqa_page_table;

    // 1. DSA Lightning Indexer: Round 5 v5.0 chronological bypass for rows with valid_len <= topk!
    //    Always populate K indexer cache for all T rows (future rows >= 2048 query them),
    //    but skip idx_q_norm, idx_wq_b, Q-quant, and score/topk for t < t_short (100% bitwise-exact!).
    const int dsa_topk = weights_.cfg.dsa_topk;
    const int t_short = std::max(0, std::min(T, dsa_topk - start_pos));
    const int T_long  = T - t_short;

    launch_linear(lt_handle_, normed_in, smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);
    launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, T, 128, weights_.cfg.dsa_norm_eps, main_stream_, 132);

    if (t_short > 0) {
        launch_dsa_indexer_cache_k_only(scratch_.idx_k_norm, idx_cache, t_short, start_pos, main_stream_, pt);
    }

    if (T_long > 0) {
        const __nv_bfloat16* normed_long = normed_in + static_cast<size_t>(t_short) * weights_.cfg.dim;
        launch_layernorm(normed_long, smqa.idx_q_norm_w, smqa.idx_q_norm_b,
                         scratch_.idx_q_norm, T_long, weights_.cfg.dim, weights_.cfg.dsa_norm_eps, main_stream_);
        launch_linear(lt_handle_, scratch_.idx_q_norm, smqa.idx_wq_b, scratch_.idx_q_raw,
                      scratch_.w_dequant, scratch_.w_dequant_bytes, T_long, false, main_stream_);
        launch_dsa_indexer_prep_and_cache(
            scratch_.idx_q_raw,
            scratch_.idx_k_norm + static_cast<size_t>(t_short) * 128,
            scratch_.idx_kw_raw + static_cast<size_t>(t_short) * 132 + 128, 132,
            scratch_.idx_q_fp8, scratch_.idx_weights, idx_cache,
            T_long, start_pos + t_short, main_stream_, pt);

        const int64_t score_cap = static_cast<int64_t>(scratch_.max_score_rows) * st.max_seq_len;
        static int s_dsa_persist = -1;
        static int s_dsa_native_fp8 = -1;
        if (s_dsa_persist < 0) {
            const char* e = std::getenv("NC_DSA_PERSIST");
            s_dsa_persist = (e && std::atoi(e) == 0) ? 0 : 1;
            const char* e2 = std::getenv("NC_DSA_NATIVE_FP8");
            s_dsa_native_fp8 = (e2 && std::atoi(e2) == 0) ? 0 : 1;
        }
        if (s_dsa_persist && T_long >= 16) {
            launch_dsa_indexer_score_topk_prefill(
                scratch_.idx_q_fp8, scratch_.idx_weights,
                idx_cache, scratch_.idx_scores, score_cap,
                scratch_.idx_topk + static_cast<size_t>(t_short) * dsa_topk,
                T_long, start_pos + t_short, dsa_topk, main_stream_,
                s_dsa_native_fp8 != 0, 0, pt);
        } else {
            const int max_valid_all = start_pos + T;
            const int score_stride = ((max_valid_all + 15) / 16) * 16;
            const int macro_rows = std::max(
                1, static_cast<int>(std::min<int64_t>(T_long, score_cap / std::max(1, score_stride))));
            for (int t0 = 0; t0 < T_long; t0 += macro_rows) {
                int tb = std::min(macro_rows, T_long - t0);
                launch_dsa_indexer_score_topk(
                    scratch_.idx_q_fp8 + static_cast<size_t>(t0) * 512,
                    scratch_.idx_weights + static_cast<size_t>(t0) * 4,
                    idx_cache, scratch_.idx_scores,
                    scratch_.idx_topk + static_cast<size_t>(t_short + t0) * dsa_topk,
                    tb, start_pos + t_short + t0, dsa_topk, score_stride, main_stream_, pt);
            }
        }
    }

    // 2. QKV projection [4608, 3072] + write exact 528-byte FP8 KV rows
    run_prefill_dense_linear(normed_in, nullptr, nullptr, smqa.wqkv, 2,
                             scratch_.smqa_qkv, T, false, main_stream_);
    launch_sparse_mqa_write_fp8_kv(scratch_.smqa_qkv, kv_cache, T, start_pos, main_stream_, pt);

    // 3. Online-softmax FP8 Sparse MQA attention (16 Q heads, 1 KV head, head_dim=256, NoPE)
    launch_sparse_mqa_fp8_attn(
        scratch_.smqa_qkv, kv_cache, scratch_.idx_topk, scratch_.smqa_attn_out,
        T, start_pos, weights_.cfg.dsa_topk, main_stream_, pt);

    // 4. Output projection wo [3072, 4096]
    run_prefill_dense_linear(scratch_.smqa_attn_out, nullptr, nullptr, smqa.wo, 2,
                             out, T, false, main_stream_);
}

void NemoChonkEngine::run_sparse_mqa_layer_lanes(
    const SparseMqaLayerWeights& smqa,
    int cache_layer_idx,
    const __nv_bfloat16* normed_in,
    const SpecLane* lanes,
    int num_lanes,
    int total_rows,
    __nv_bfloat16* out)
{
    int max_valid_lanes = 0;
    for (int l = 0; l < num_lanes; ++l) {
        int mv = lanes[l].start_pos + lanes[l].rows;
        if (mv > max_valid_lanes) max_valid_lanes = mv;
    }
    const bool need_dsa_q = (max_valid_lanes > weights_.cfg.dsa_topk);

    // Share ALL linear projections across ALL packed multi-stream rows!
    // Round 5 v5.0: Skip idx_q_norm + idx_wq_b + Q-quant + topk when every lane has valid_len <= topk!
    if (need_dsa_q) {
        launch_layernorm(normed_in, smqa.idx_q_norm_w, smqa.idx_q_norm_b,
                         scratch_.idx_q_norm, total_rows, weights_.cfg.dim, weights_.cfg.dsa_norm_eps, main_stream_);
        launch_linear(lt_handle_, scratch_.idx_q_norm, smqa.idx_wq_b, scratch_.idx_q_raw,
                      scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    }
    launch_linear(lt_handle_, normed_in, smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, total_rows, 128, weights_.cfg.dsa_norm_eps, main_stream_, 132);

    launch_linear(lt_handle_, normed_in, smqa.wqkv, scratch_.smqa_qkv,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    static const bool env_batched_smqa = []() {
        const char* e = std::getenv("NC_USE_BATCHED_SMQA");
        return e ? (std::atoi(e) != 0) : true;
    }();

    if (env_batched_smqa && num_lanes > 1 && num_lanes <= SmqaLaneBatch::MAX_LANES) {
        SmqaLaneBatch batch{};
        batch.num_lanes  = num_lanes;
        batch.max_rows   = 0;
        batch.total_rows = total_rows;
        for (int l = 0; l < num_lanes; ++l) {
            const auto& ln = lanes[l];
            auto& st = slots_[ln.slot_id];
            batch.row0[l]       = ln.row0;
            batch.rows[l]       = ln.rows;
            batch.start_pos[l]  = ln.start_pos;
            batch.kv_cache[l]   = st.smqa_kv_cache  + static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
            batch.idx_cache[l]  = st.smqa_idx_cache + static_cast<size_t>(cache_layer_idx) * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
            batch.page_table[l] = st.smqa_page_table;
            if (ln.rows > batch.max_rows) batch.max_rows = ln.rows;
        }
        if (need_dsa_q) {
            const int64_t score_cap = static_cast<int64_t>(scratch_.max_score_rows) * slots_[lanes[0].slot_id].max_seq_len;
            launch_dsa_indexer_prep_and_cache_lanes(
                scratch_.idx_q_raw, scratch_.idx_k_norm,
                scratch_.idx_kw_raw + 128, 132,
                scratch_.idx_q_fp8, scratch_.idx_weights,
                batch, main_stream_);
            launch_dsa_indexer_score_topk_lanes(
                scratch_.idx_q_fp8, scratch_.idx_weights,
                batch, scratch_.idx_scores, score_cap,
                scratch_.idx_topk, weights_.cfg.dsa_topk, main_stream_);
        } else {
            launch_dsa_indexer_cache_k_only_lanes(scratch_.idx_k_norm, batch, main_stream_);
        }
        launch_sparse_mqa_write_fp8_kv_strided_lanes(
            scratch_.smqa_qkv, 4608, 4096, batch, main_stream_);
        launch_sparse_mqa_fp8_attn_lanes(
            scratch_.smqa_qkv, batch, scratch_.idx_topk,
            scratch_.smqa_attn_out, weights_.cfg.dsa_topk, main_stream_);
    } else {
        for (int l = 0; l < num_lanes; ++l) {
            const auto& ln = lanes[l];
            auto& st = slots_[ln.slot_id];
            uint8_t* kv_cache  = st.smqa_kv_cache  + static_cast<size_t>(cache_layer_idx) * static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
            uint8_t* idx_cache = st.smqa_idx_cache + static_cast<size_t>(cache_layer_idx) * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
            const uint32_t* pt = st.smqa_page_table;

            if (need_dsa_q && (ln.start_pos + ln.rows > weights_.cfg.dsa_topk)) {
                launch_dsa_indexer_prep_and_cache(
                    scratch_.idx_q_raw  + static_cast<size_t>(ln.row0) * 512,
                    scratch_.idx_k_norm + static_cast<size_t>(ln.row0) * 128,
                    scratch_.idx_kw_raw + static_cast<size_t>(ln.row0) * 132 + 128, 132,
                    scratch_.idx_q_fp8  + static_cast<size_t>(ln.row0) * 512,
                    scratch_.idx_weights + static_cast<size_t>(ln.row0) * 4,
                    idx_cache, ln.rows, ln.start_pos, main_stream_, pt);

                launch_dsa_indexer_score_topk(
                    scratch_.idx_q_fp8   + static_cast<size_t>(ln.row0) * 512,
                    scratch_.idx_weights + static_cast<size_t>(ln.row0) * 4,
                    idx_cache, scratch_.idx_scores,
                    scratch_.idx_topk + static_cast<size_t>(ln.row0) * weights_.cfg.dsa_topk,
                    ln.rows, ln.start_pos, weights_.cfg.dsa_topk, st.max_seq_len, main_stream_, pt);
            } else {
                launch_dsa_indexer_cache_k_only(
                    scratch_.idx_k_norm + static_cast<size_t>(ln.row0) * 128,
                    idx_cache, ln.rows, ln.start_pos, main_stream_, pt);
            }

            launch_sparse_mqa_write_fp8_kv(
                scratch_.smqa_qkv + static_cast<size_t>(ln.row0) * 4608, kv_cache, ln.rows, ln.start_pos, main_stream_, pt);

            launch_sparse_mqa_fp8_attn(
                scratch_.smqa_qkv + static_cast<size_t>(ln.row0) * 4608,
                kv_cache,
                scratch_.idx_topk + static_cast<size_t>(ln.row0) * weights_.cfg.dsa_topk,
                scratch_.smqa_attn_out + static_cast<size_t>(ln.row0) * 4096,
                ln.rows, ln.start_pos, weights_.cfg.dsa_topk, main_stream_, pt);
        }
    }

    launch_linear(lt_handle_, scratch_.smqa_attn_out, smqa.wo, out,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
}

void NemoChonkEngine::run_routed_moe(
    const MoeLayerWeights& moe,
    const __nv_bfloat16* shortcut_normed,
    int T,
    __nv_bfloat16* out,
    cudaStream_t stream)
{
    LinearWeight gate_w;
    gate_w.data  = moe.gate_weight;
    gate_w.scale = nullptr;
    gate_w.N     = weights_.cfg.moe_num_experts;
    gate_w.K     = weights_.cfg.dim;
    gate_w.mode  = WeightQuantMode::BF16;

    launch_linear_f32_out(shortcut_normed, gate_w, scratch_.moe_router_logits, T, stream);
    launch_sigmoid_bias_topk(
        scratch_.moe_router_logits, moe.router_biases,
        scratch_.moe_topk_ids, scratch_.moe_topk_weights,
        T, weights_.cfg.moe_num_experts, weights_.cfg.moe_top_k,
        weights_.cfg.moe_routed_scale, stream);

    launch_linear(lt_handle_, shortcut_normed, moe.routed_down_proj, scratch_.moe_latent_in,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, stream);

    launch_moe_mxfp4_latent(
        scratch_.moe_latent_in, scratch_.moe_topk_ids, scratch_.moe_topk_weights,
        moe.experts, scratch_.moe_inter, scratch_.moe_accum_f32, scratch_.moe_latent_o,
        T, weights_.cfg.clamp_scale, stream,
        scratch_.w_dequant, scratch_.w_dequant_bytes, scratch_.moe_x_grouped, scratch_.moe_o_grouped,
        scratch_.moe_gather_idx, scratch_.moe_gather_wt);

    launch_rmsnorm(scratch_.moe_latent_o, moe.routed_norm, scratch_.moe_latent_n,
                   T, weights_.cfg.moe_latent_dim, weights_.cfg.norm_eps, stream);
    launch_linear(lt_handle_, scratch_.moe_latent_n, moe.routed_up_proj, out,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, stream);
}

void NemoChonkEngine::run_shared_expert(
    const MoeLayerWeights& moe,
    const __nv_bfloat16* ffn_normed,
    int T,
    __nv_bfloat16* out)
{
    run_prefill_dense_linear(ffn_normed, nullptr, nullptr, moe.shared_w1, 1,
                             scratch_.ffn_inter, T, false, main_stream_);
    if (T > 16 && (dense_prefill_mx8_mask_ & 1) != 0 && (dense_prefill_fuse_mask_ & 1) != 0 &&
        moe.shared_w2.scale_lt != nullptr && scratch_.act_fp8 != nullptr &&
        check_mxfp8_lt_plan(lt_handle_, T, moe.shared_w2.N, moe.shared_w2.K, false)) {
        launch_clamped_relu2_to_mxfp8_lt(
            scratch_.ffn_inter, scratch_.act_fp8, scratch_.act_scale_lt,
            T, weights_.cfg.moe_shared_hidden_dim, weights_.cfg.clamp_scale, main_stream_);
        launch_cublaslt_mxfp8_gemm(
            lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt, moe.shared_w2, out, T, false, main_stream_);
    } else {
        launch_clamped_relu2(scratch_.ffn_inter, scratch_.ffn_inter,
                             static_cast<int64_t>(T) * weights_.cfg.moe_shared_hidden_dim,
                             weights_.cfg.clamp_scale, main_stream_);
        run_prefill_dense_linear(scratch_.ffn_inter, nullptr, nullptr, moe.shared_w2, 1,
                                 out, T, false, main_stream_);
    }
}

void NemoChonkEngine::forward_trunk(
    const int* d_token_ids,
    int T,
    bool record_spec_snapshots,
    __nv_bfloat16* out_final_hidden,
    const int* d_img_embed_idx,
    const __nv_bfloat16* d_image_embeds,
    int slot_idx)
{
    forward_trunk_range(
        d_token_ids, T, 0, static_cast<int>(weights_.blocks.size()),
        scratch_.wide_streams, record_spec_snapshots, out_final_hidden,
        d_img_embed_idx, d_image_embeds, slot_idx);
}

void NemoChonkEngine::forward_trunk_range(
    const int* d_token_ids,
    int T,
    int start_block,
    int end_block,
    __nv_bfloat16* wide_buf,
    bool record_spec_snapshots,
    __nv_bfloat16* out_final_hidden,
    const int* d_img_embed_idx,
    const __nv_bfloat16* d_image_embeds,
    int slot_idx)
{
    const auto& cfg = weights_.cfg;
    const int n_blocks = static_cast<int>(weights_.blocks.size());
    start_block = std::max(0, start_block);
    end_block   = std::min(n_blocks, end_block);
    if (start_block >= end_block || T <= 0) return;

    auto& st = slots_[slot_idx];
    if (start_block == 0) {
        if (!(record_spec_snapshots && T > 1) && st.gdp_pending_tau > 0) {
            flush_gdp_pending(slot_idx);
        }

        if (d_img_embed_idx != nullptr && d_image_embeds != nullptr) {
            launch_embed_wide_init_mm(d_token_ids, d_img_embed_idx, weights_.tok_embeddings,
                                      d_image_embeds, wide_buf,
                                      T, cfg.dim, cfg.num_residual_streams, main_stream_);
        } else {
            launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, wide_buf,
                                   T, cfg.dim, cfg.num_residual_streams, main_stream_);
        }
    }

    const auto& b_start = weights_.blocks[start_block];
    launch_wide_read_rmsnorm(wide_buf, b_start.attn_res.read_logit, b_start.attn_norm,
                             scratch_.normed_a, T, cfg.dim, cfg.num_residual_streams,
                             cfg.norm_eps, main_stream_);
    if (b_start.spec.ffn == FfnType::MOE) {
        launch_wide_read_rmsnorm(wide_buf, b_start.moe.shortcut_read_logit, b_start.moe.shortcut_norm,
                                 scratch_.normed_b, T, cfg.dim, cfg.num_residual_streams,
                                 cfg.norm_eps, main_stream_);
    }

    for (int bi = start_block; bi < end_block; ++bi) {
        const auto& blk = weights_.blocks[bi];
        bool is_moe = (blk.spec.ffn == FfnType::MOE);
        bool overlap_moe = is_moe && weights_.rt.enable_shortcut_overlap && (T <= 16);

        if (overlap_moe) {
            NC_CUDA_CHECK(cudaEventRecord(shortcut_ready_ev_, main_stream_));
            NC_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, shortcut_ready_ev_, 0));
            run_routed_moe(blk.moe, scratch_.normed_b, T, scratch_.routed_out, moe_stream_);
            NC_CUDA_CHECK(cudaEventRecord(moe_done_ev_, moe_stream_));
        }

        if (blk.spec.mixer == MixerType::GDP) {
            run_gdp_layer(blk.gdp, blk.spec.gdp_idx, scratch_.normed_a, T,
                          record_spec_snapshots, scratch_.mixer_out, slot_idx);
        } else {
            run_sparse_mqa_layer(blk.smqa, blk.spec.smqa_idx, scratch_.normed_a, T,
                                 st.cur_pos, scratch_.mixer_out, slot_idx);
        }

        const __nv_bfloat16* next_r1_logit = nullptr;
        const __nv_bfloat16* next_n1_w     = nullptr;
        __nv_bfloat16* next_o1             = nullptr;
        const __nv_bfloat16* next_r2_logit = nullptr;
        const __nv_bfloat16* next_n2_w     = nullptr;
        __nv_bfloat16* next_o2             = nullptr;

        const bool is_yield_boundary = (bi + 1 == end_block) && (end_block < n_blocks);
        if (!is_yield_boundary) {
            if (bi + 1 < n_blocks) {
                const auto& nb = weights_.blocks[bi + 1];
                next_r1_logit = nb.attn_res.read_logit;
                next_n1_w     = nb.attn_norm;
                next_o1       = scratch_.normed_a;
                if (nb.spec.ffn == FfnType::MOE) {
                    next_r2_logit = nb.moe.shortcut_read_logit;
                    next_n2_w     = nb.moe.shortcut_norm;
                    next_o2       = scratch_.normed_b;
                }
            } else {
                next_r1_logit = weights_.wide_readout_logit;
                next_n1_w     = weights_.final_norm;
                next_o1       = out_final_hidden;
            }
        }

        if (blk.spec.ffn == FfnType::NONE) {
            launch_wide_write_dual_read_rmsnorm(
                wide_buf, scratch_.mixer_out, nullptr,
                blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                next_r1_logit, next_n1_w, next_o1,
                next_r2_logit, next_n2_w, next_o2,
                T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
        } else {
            const LinearWeight& w1_ref = (blk.spec.ffn == FfnType::DENSE) ? blk.dense_ffn.w1 : blk.moe.shared_w1;
            const bool fuse_ffn_norm =
                (T > 16) && ((dense_prefill_mx8_mask_ & 1) != 0) && ((dense_prefill_fuse_mask_ & 2) != 0) &&
                (w1_ref.scale_lt != nullptr) && (scratch_.act_fp8 != nullptr) &&
                check_mxfp8_lt_plan(lt_handle_, T, w1_ref.N, w1_ref.K, false);

            if (fuse_ffn_norm) {
                launch_wide_write_read_rmsnorm_to_mxfp8_lt(
                    wide_buf, scratch_.mixer_out, nullptr,
                    blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                    blk.ffn_res.read_logit, blk.ffn_norm, nullptr,
                    scratch_.act_fp8, scratch_.act_scale_lt,
                    nullptr, nullptr, nullptr,
                    T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            } else {
                launch_wide_write_dual_read_rmsnorm(
                    wide_buf, scratch_.mixer_out, nullptr,
                    blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                    blk.ffn_res.read_logit, blk.ffn_norm, scratch_.normed_ffn,
                    nullptr, nullptr, nullptr,
                    T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            }

            if (blk.spec.ffn == FfnType::DENSE) {
                if (fuse_ffn_norm) {
                    launch_cublaslt_mxfp8_gemm(lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt,
                                               blk.dense_ffn.w1, scratch_.ffn_inter, T, false, main_stream_);
                } else {
                    run_prefill_dense_linear(scratch_.normed_ffn, nullptr, nullptr, blk.dense_ffn.w1, 1,
                                             scratch_.ffn_inter, T, false, main_stream_);
                }
                if (T > 16 && (dense_prefill_mx8_mask_ & 1) != 0 && (dense_prefill_fuse_mask_ & 1) != 0 &&
                    blk.dense_ffn.w2.scale_lt != nullptr && scratch_.act_fp8 != nullptr &&
                    check_mxfp8_lt_plan(lt_handle_, T, blk.dense_ffn.w2.N, blk.dense_ffn.w2.K, false)) {
                    launch_clamped_relu2_to_mxfp8_lt(
                        scratch_.ffn_inter, scratch_.act_fp8, scratch_.act_scale_lt,
                        T, cfg.dense_hidden_dim, cfg.clamp_scale, main_stream_);
                    launch_cublaslt_mxfp8_gemm(lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt,
                                               blk.dense_ffn.w2, scratch_.shared_out, T, false, main_stream_);
                } else {
                    launch_clamped_relu2(scratch_.ffn_inter, scratch_.ffn_inter,
                                         static_cast<int64_t>(T) * cfg.dense_hidden_dim,
                                         cfg.clamp_scale, main_stream_);
                    run_prefill_dense_linear(scratch_.ffn_inter, nullptr, nullptr, blk.dense_ffn.w2, 1,
                                             scratch_.shared_out, T, false, main_stream_);
                }

                launch_wide_write_dual_read_rmsnorm(
                    wide_buf, scratch_.shared_out, nullptr,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1,
                    next_r2_logit, next_n2_w, next_o2,
                    T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            } else {
                if (fuse_ffn_norm) {
                    launch_cublaslt_mxfp8_gemm(lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt,
                                               blk.moe.shared_w1, scratch_.ffn_inter, T, false, main_stream_);
                    if (T > 16 && (dense_prefill_mx8_mask_ & 1) != 0 && (dense_prefill_fuse_mask_ & 1) != 0 &&
                        blk.moe.shared_w2.scale_lt != nullptr &&
                        check_mxfp8_lt_plan(lt_handle_, T, blk.moe.shared_w2.N, blk.moe.shared_w2.K, false)) {
                        launch_clamped_relu2_to_mxfp8_lt(
                            scratch_.ffn_inter, scratch_.act_fp8, scratch_.act_scale_lt,
                            T, cfg.moe_shared_hidden_dim, cfg.clamp_scale, main_stream_);
                        launch_cublaslt_mxfp8_gemm(lt_handle_, scratch_.act_fp8, scratch_.act_scale_lt,
                                                   blk.moe.shared_w2, scratch_.shared_out, T, false, main_stream_);
                    } else {
                        launch_clamped_relu2(scratch_.ffn_inter, scratch_.ffn_inter,
                                             static_cast<int64_t>(T) * cfg.moe_shared_hidden_dim,
                                             cfg.clamp_scale, main_stream_);
                        run_prefill_dense_linear(scratch_.ffn_inter, nullptr, nullptr, blk.moe.shared_w2, 1,
                                                 scratch_.shared_out, T, false, main_stream_);
                    }
                } else {
                    run_shared_expert(blk.moe, scratch_.normed_ffn, T, scratch_.shared_out);
                }
                if (overlap_moe) {
                    NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, moe_done_ev_, 0));
                } else {
                    run_routed_moe(blk.moe, scratch_.normed_b, T, scratch_.routed_out, main_stream_);
                }
                launch_wide_write_dual_read_rmsnorm(
                    wide_buf, scratch_.shared_out, scratch_.routed_out,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1,
                    next_r2_logit, next_n2_w, next_o2,
                    T, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            }
        }
    }

    if (end_block == n_blocks) {
        st.cur_pos += T;
        // Round 4: Release prefill persisting L2 partition immediately after large prefill chunks so
        // subsequent decode steps get 100% of the L2 cache (prevents -13%..-28% GB10 decode L2 starvation!).
        if (T >= 256) {
            size_t cur_lim = 0;
            if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim > 0) {
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                NC_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
                NC_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
            }
        }
    }
}

void NemoChonkEngine::build_dsa_shared_plan(
    const SmqaLaneBatch& sb, const int* lane_slot_ids, int topk, DsaSharedPlan& out) const
{
    static const bool env_dsa_shared = []() {
        const char* e = std::getenv("NC_DSA_SHARED_PREFIX");
        return e ? (std::atoi(e) != 0) : true;
    }();
    out.use_shared  = 0;
    out.num_spans   = 0;
    out.total_tiles = 0;
    out._pad        = 0;

    const int B = sb.num_lanes;
    if (!env_dsa_shared || !paged_kv_enabled_ || B < 2 || B > SmqaLaneBatch::MAX_LANES) return;

    bool eligible[SmqaLaneBatch::MAX_LANES] = {};
    int  act_q[SmqaLaneBatch::MAX_LANES]    = {};
    int  full_pages[SmqaLaneBatch::MAX_LANES] = {};
    int  n_elig = 0;
    for (int l = 0; l < B; ++l) {
        int R = sb.rows[l];
        int sp = sb.start_pos[l];
        if (R <= 0 || sp + R <= topk || !sb.page_table[l]) continue;
        int sid = lane_slot_ids[l];
        if (sid < 0 || sid >= static_cast<int>(kv_pool_.slot_pages.size())) continue;
        const auto& pg = kv_pool_.slot_pages[sid];
        int aq = 0;
        for (int t = 0; t < R; ++t) {
            if (sp + t + 1 > topk) aq++;
        }
        if (aq <= 0) continue;
        eligible[l]   = true;
        act_q[l]      = aq;
        full_pages[l] = std::min(static_cast<int>(pg.size()), (sp + R) / KV_PAGE_TOKENS);
        n_elig++;
    }
    if (n_elig < 2) return;

    bool grouped[SmqaLaneBatch::MAX_LANES] = {};
    int  shared_pages[SmqaLaneBatch::MAX_LANES] = {};
    bool any_shared = false;

    for (int i = 0; i < B; ++i) {
        if (!eligible[i] || grouped[i] || act_q[i] >= 4 || full_pages[i] < 8) continue;
        const auto& p_i = kv_pool_.slot_pages[lane_slot_ids[i]];
        int grp[4];
        int grp_n = 1;
        grp[0] = i;
        int grp_q   = act_q[i];
        int grp_lcp = full_pages[i];

        for (int j = i + 1; j < B && grp_q < 4; ++j) {
            if (!eligible[j] || grouped[j] || grp_q + act_q[j] > 4 || full_pages[j] < 8) continue;
            const auto& p_j = kv_pool_.slot_pages[lane_slot_ids[j]];
            if (p_j[0] != p_i[0]) continue;
            int lim = std::min(grp_lcp, full_pages[j]);
            int lcp = 1;
            while (lcp < lim && p_i[lcp] == p_j[lcp]) ++lcp;
            if (lcp < 8) continue;
            grp[grp_n++] = j;
            grp_q += act_q[j];
            grp_lcp = lcp;
        }

        if (grp_n >= 2) {
            if (out.num_spans >= DsaSharedPlan::MAX_SPANS) { out.use_shared = 0; return; }
            DsaSharedSpan& span = out.spans[out.num_spans++];
            span.page_table = sb.page_table[i];
            span.idx_cache  = sb.idx_cache[i];
            span.tile_begin = 0;
            span.tile_end   = grp_lcp * (KV_PAGE_TOKENS >> 5); // grp_lcp * 8
            span.n_q        = 0;
            for (int k = 0; k < 4; ++k) { span.q_row[k] = 0; span.q_lim[k] = -1; }
            for (int g = 0; g < grp_n; ++g) {
                int l = grp[g];
                grouped[l]      = true;
                shared_pages[l] = grp_lcp;
                for (int t = 0; t < sb.rows[l]; ++t) {
                    if (sb.start_pos[l] + t + 1 > topk) {
                        span.q_row[span.n_q] = sb.row0[l] + t;
                        span.q_lim[span.n_q] = sb.start_pos[l] + t;
                        span.n_q++;
                    }
                }
            }
            any_shared = true;
        }
    }

    if (!any_shared) {
        out.num_spans = 0;
        return;
    }

    // Emit private suffix spans (for grouped lanes) and full private spans (for ungrouped eligible lanes)
    for (int l = 0; l < B; ++l) {
        if (!eligible[l]) continue;
        int t_beg = shared_pages[l] * (KV_PAGE_TOKENS >> 5);
        int t_end = (sb.start_pos[l] + sb.rows[l] + 31) >> 5;
        if (t_beg >= t_end) continue;
        if (out.num_spans >= DsaSharedPlan::MAX_SPANS) { out.use_shared = 0; return; }
        DsaSharedSpan& span = out.spans[out.num_spans++];
        span.page_table = sb.page_table[l];
        span.idx_cache  = sb.idx_cache[l];
        span.tile_begin = t_beg;
        span.tile_end   = t_end;
        span.n_q        = 0;
        for (int k = 0; k < 4; ++k) { span.q_row[k] = 0; span.q_lim[k] = -1; }
        for (int t = 0; t < sb.rows[l]; ++t) {
            if (sb.start_pos[l] + t + 1 > topk) {
                span.q_row[span.n_q] = sb.row0[l] + t;
                span.q_lim[span.n_q] = sb.start_pos[l] + t;
                span.n_q++;
            }
        }
    }

    int cum = 0;
    for (int s = 0; s < out.num_spans; ++s) {
        cum += (out.spans[s].tile_end - out.spans[s].tile_begin);
        out.spans[s].tile_prefix_end = cum;
    }
    out.total_tiles = cum;
    out.use_shared  = (cum > 0) ? 1 : 0;
}

void NemoChonkEngine::emit_trunk_dev_kernels(
    int num_lanes, int max_rows, int total_rows, bool long_ctx,
    const SmqaLaneBatch* d_smqa_batch,
    const DsaSharedPlan* d_dsa_plan)
{
    const auto& cfg = weights_.cfg;
    const int n_blocks = static_cast<int>(weights_.blocks.size());

    launch_embed_wide_init(scratch_.d_tokens, weights_.tok_embeddings, scratch_.wide_streams,
                           total_rows, cfg.dim, cfg.num_residual_streams, main_stream_);
    const auto& b0 = weights_.blocks[0];
    launch_wide_read_rmsnorm(scratch_.wide_streams, b0.attn_res.read_logit, b0.attn_norm,
                             scratch_.normed_a, total_rows, cfg.dim, cfg.num_residual_streams,
                             cfg.norm_eps, main_stream_);
    if (b0.spec.ffn == FfnType::MOE) {
        launch_wide_read_rmsnorm(scratch_.wide_streams, b0.moe.shortcut_read_logit, b0.moe.shortcut_norm,
                                 scratch_.normed_b, total_rows, cfg.dim, cfg.num_residual_streams,
                                 cfg.norm_eps, main_stream_);
    }
    for (int bi = 0; bi < n_blocks; ++bi) {
        const auto& blk = weights_.blocks[bi];
        bool is_moe = (blk.spec.ffn == FfnType::MOE);
        bool overlap_moe = is_moe && weights_.rt.enable_shortcut_overlap;
        if (overlap_moe) {
            NC_CUDA_CHECK(cudaEventRecord(shortcut_ready_ev_, main_stream_));
            NC_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, shortcut_ready_ev_, 0));
            run_routed_moe(blk.moe, scratch_.normed_b, total_rows, scratch_.routed_out, moe_stream_);
            NC_CUDA_CHECK(cudaEventRecord(moe_done_ev_, moe_stream_));
        }
        if (blk.spec.mixer == MixerType::GDP) {
            launch_linear(lt_handle_, scratch_.normed_a, blk.gdp.wqkv_gate, scratch_.gdp_qkv_gate,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
            launch_linear(lt_handle_, scratch_.normed_a, blk.gdp.w_decay_beta, scratch_.gdp_dec_beta,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
            launch_gdp_causal_conv1d_silu_lanes_dev(
                scratch_.gdp_qkv_gate, 18432, blk.gdp.conv_weight,
                scratch_.d_gdp_lane_batch, num_lanes, blk.spec.gdp_idx,
                scratch_.gdp_qkv_conv, SequenceState::CONV_DIM, main_stream_);
            launch_gdp_householder3_recurrent_lanes_dev(
                scratch_.gdp_qkv_conv, scratch_.gdp_dec_beta, blk.gdp.A_log, blk.gdp.dt_bias,
                scratch_.d_gdp_lane_batch, num_lanes, blk.spec.gdp_idx,
                scratch_.gdp_attn_out, main_stream_);
            launch_gdp_gated_rmsnorm(
                scratch_.gdp_attn_out, scratch_.gdp_qkv_gate + 16896, 18432,
                blk.gdp.o_norm, scratch_.gdp_norm_out, total_rows, 24, 64, cfg.norm_eps, main_stream_);
            launch_linear(lt_handle_, scratch_.gdp_norm_out, blk.gdp.wo, scratch_.mixer_out,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
        } else {
            const auto& smqa = blk.smqa;
            if (long_ctx) {
                launch_layernorm(scratch_.normed_a, smqa.idx_q_norm_w, smqa.idx_q_norm_b,
                                 scratch_.idx_q_norm, total_rows, cfg.dim, cfg.dsa_norm_eps, main_stream_);
                launch_linear(lt_handle_, scratch_.idx_q_norm, smqa.idx_wq_b, scratch_.idx_q_raw,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
            }
            launch_linear(lt_handle_, scratch_.normed_a, smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
            launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b,
                             scratch_.idx_k_norm, total_rows, 128, cfg.dsa_norm_eps, main_stream_, 132);
            launch_linear(lt_handle_, scratch_.normed_a, smqa.wqkv, scratch_.smqa_qkv,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
            if (long_ctx) {
                launch_dsa_indexer_prep_and_cache_lanes_dev(
                    scratch_.idx_q_raw, scratch_.idx_k_norm, scratch_.idx_kw_raw + 128, 132,
                    scratch_.idx_q_fp8, scratch_.idx_weights,
                    d_smqa_batch, num_lanes, max_rows, blk.spec.smqa_idx, main_stream_);
                launch_dsa_indexer_score_topk_lanes_dev(
                    scratch_.idx_q_fp8, scratch_.idx_weights,
                    d_smqa_batch, num_lanes, max_rows, blk.spec.smqa_idx, true,
                    scratch_.idx_scores, scratch_.idx_topk, cfg.dsa_topk, main_stream_, total_rows,
                    d_dsa_plan);
            } else {
                launch_dsa_indexer_cache_k_only_lanes_dev(
                    scratch_.idx_k_norm, d_smqa_batch,
                    num_lanes, max_rows, blk.spec.smqa_idx, main_stream_);
            }
            launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
                scratch_.smqa_qkv, 4608, 4096,
                d_smqa_batch, num_lanes, max_rows, blk.spec.smqa_idx, main_stream_);
            launch_sparse_mqa_fp8_attn_lanes_dev(
                scratch_.smqa_qkv, d_smqa_batch, num_lanes, max_rows, blk.spec.smqa_idx,
                scratch_.idx_topk, scratch_.smqa_attn_out, cfg.dsa_topk, main_stream_, long_ctx, total_rows);
            launch_linear(lt_handle_, scratch_.smqa_attn_out, smqa.wo, scratch_.mixer_out,
                          scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
        }
        const __nv_bfloat16 *next_r1_logit = nullptr, *next_n1_w = nullptr;
        __nv_bfloat16* next_o1 = nullptr;
        const __nv_bfloat16 *next_r2_logit = nullptr, *next_n2_w = nullptr;
        __nv_bfloat16* next_o2 = nullptr;
        if (bi + 1 < n_blocks) {
            const auto& nb = weights_.blocks[bi + 1];
            next_r1_logit = nb.attn_res.read_logit; next_n1_w = nb.attn_norm; next_o1 = scratch_.normed_a;
            if (nb.spec.ffn == FfnType::MOE) {
                next_r2_logit = nb.moe.shortcut_read_logit; next_n2_w = nb.moe.shortcut_norm; next_o2 = scratch_.normed_b;
            }
        } else {
            next_r1_logit = weights_.wide_readout_logit; next_n1_w = weights_.final_norm; next_o1 = scratch_.final_hidden;
        }
        if (blk.spec.ffn == FfnType::NONE) {
            launch_wide_write_dual_read_rmsnorm(
                scratch_.wide_streams, scratch_.mixer_out, nullptr,
                blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                next_r1_logit, next_n1_w, next_o1, next_r2_logit, next_n2_w, next_o2,
                total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
        } else {
            launch_wide_write_dual_read_rmsnorm(
                scratch_.wide_streams, scratch_.mixer_out, nullptr,
                blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                blk.ffn_res.read_logit, blk.ffn_norm, scratch_.normed_ffn,
                nullptr, nullptr, nullptr,
                total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            if (blk.spec.ffn == FfnType::DENSE) {
                launch_linear(lt_handle_, scratch_.normed_ffn, blk.dense_ffn.w1, scratch_.ffn_inter,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
                launch_clamped_relu2(scratch_.ffn_inter, scratch_.ffn_inter,
                                     static_cast<int64_t>(total_rows) * cfg.dense_hidden_dim,
                                     cfg.clamp_scale, main_stream_);
                launch_linear(lt_handle_, scratch_.ffn_inter, blk.dense_ffn.w2, scratch_.shared_out,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
                launch_wide_write_dual_read_rmsnorm(
                    scratch_.wide_streams, scratch_.shared_out, nullptr,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1, next_r2_logit, next_n2_w, next_o2,
                    total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            } else {
                run_shared_expert(blk.moe, scratch_.normed_ffn, total_rows, scratch_.shared_out);
                if (overlap_moe) {
                    NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, moe_done_ev_, 0));
                } else {
                    run_routed_moe(blk.moe, scratch_.normed_b, total_rows, scratch_.routed_out, main_stream_);
                }
                launch_wide_write_dual_read_rmsnorm(
                    scratch_.wide_streams, scratch_.shared_out, scratch_.routed_out,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1, next_r2_logit, next_n2_w, next_o2,
                    total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            }
        }
    }
}

void NemoChonkEngine::emit_mtp_dev_kernels(
    int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
    const DsaSharedPlan* d_dsa_plan)
{
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;

    launch_embed_wide_init(scratch_.d_tokens, weights_.tok_embeddings, scratch_.mtp_embed,
                           B_d, cfg.dim, 1, main_stream_);
    launch_mtp_concat_norms(scratch_.mtp_embed, scratch_.mtp_hidden, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, B_d, cfg.dim, cfg.norm_eps, main_stream_);
    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, B_d, false, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, B_d, cfg.dim, cfg.norm_eps, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.moe.shortcut_norm, scratch_.normed_b, B_d, cfg.dim, cfg.norm_eps, main_stream_);

    const bool overlap_mtp_moe = weights_.rt.enable_shortcut_overlap;
    if (overlap_mtp_moe) {
        NC_CUDA_CHECK(cudaEventRecord(shortcut_ready_ev_, main_stream_));
        NC_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, shortcut_ready_ev_, 0));
        run_routed_moe(mtp.moe, scratch_.normed_b, B_d, scratch_.routed_out, moe_stream_);
        NC_CUDA_CHECK(cudaEventRecord(moe_done_ev_, moe_stream_));
    }

    const auto& smqa = mtp.smqa;
    if (long_ctx) {
        launch_layernorm(scratch_.normed_a, smqa.idx_q_norm_w, smqa.idx_q_norm_b,
                         scratch_.idx_q_norm, B_d, cfg.dim, cfg.dsa_norm_eps, main_stream_);
        launch_linear(lt_handle_, scratch_.idx_q_norm, smqa.idx_wq_b, scratch_.idx_q_raw,
                      scratch_.w_dequant, scratch_.w_dequant_bytes, B_d, false, main_stream_);
    }
    launch_linear(lt_handle_, scratch_.normed_a, smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, B_d, false, main_stream_);
    launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, B_d, 128, cfg.dsa_norm_eps, main_stream_, 132);
    launch_linear(lt_handle_, scratch_.normed_a, smqa.wqkv, scratch_.smqa_qkv,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, B_d, false, main_stream_);
    if (long_ctx) {
        launch_dsa_indexer_prep_and_cache_lanes_dev(
            scratch_.idx_q_raw, scratch_.idx_k_norm, scratch_.idx_kw_raw + 128, 132,
            scratch_.idx_q_fp8, scratch_.idx_weights,
            d_smqa_batch, B_d, 1, 8, main_stream_);
        launch_dsa_indexer_score_topk_lanes_dev(
            scratch_.idx_q_fp8, scratch_.idx_weights,
            d_smqa_batch, B_d, 1, 8, true,
            scratch_.idx_scores, scratch_.idx_topk, cfg.dsa_topk, main_stream_, B_d,
            d_dsa_plan);
    } else {
        launch_dsa_indexer_cache_k_only_lanes_dev(
            scratch_.idx_k_norm, d_smqa_batch, B_d, 1, 8, main_stream_);
    }
    launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
        scratch_.smqa_qkv, 4608, 4096, d_smqa_batch, B_d, 1, 8, main_stream_);
    launch_sparse_mqa_fp8_attn_lanes_dev(
        scratch_.smqa_qkv, d_smqa_batch, B_d, 1, 8,
        scratch_.idx_topk, scratch_.smqa_attn_out, cfg.dsa_topk, main_stream_, long_ctx, B_d);
    launch_linear(lt_handle_, scratch_.smqa_attn_out, smqa.wo, scratch_.mixer_out,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, B_d, false, main_stream_);

    launch_add_rmsnorm(scratch_.mixer_out, scratch_.mtp_res, mtp.ffn_norm,
                       scratch_.normed_ffn, B_d, cfg.dim, cfg.norm_eps, main_stream_);
    run_shared_expert(mtp.moe, scratch_.normed_ffn, B_d, scratch_.shared_out);
    if (overlap_mtp_moe) {
        NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, moe_done_ev_, 0));
    } else {
        run_routed_moe(mtp.moe, scratch_.normed_b, B_d, scratch_.routed_out, main_stream_);
    }
    launch_add2_rmsnorm(scratch_.routed_out, scratch_.shared_out, scratch_.mtp_res, mtp.final_norm,
                        scratch_.mtp_hidden, B_d, cfg.dim, cfg.norm_eps, main_stream_);
}

void NemoChonkEngine::forward_trunk_lanes(
    const int* d_token_ids,
    const SpecLane* lanes,
    int num_lanes,
    int total_rows,
    bool record_spec_snapshots,
    __nv_bfloat16* out_final_hidden,
    bool allow_graph)
{
    const auto& cfg = weights_.cfg;
    const int n_blocks = static_cast<int>(weights_.blocks.size());

    // Round 4 Parallel Track P-B: Device-Resident Trunk CUDA Graphs (covers decode/verify only; allow_graph=false for PackedPrefill!)
    int max_rows = 0;
    int max_valid_all = 0;
    for (int l = 0; l < num_lanes; ++l) {
        if (lanes[l].rows > max_rows) max_rows = lanes[l].rows;
        int mv = lanes[l].start_pos + lanes[l].rows;
        if (mv > max_valid_all) max_valid_all = mv;
    }
    const bool long_ctx = (max_valid_all > cfg.dsa_topk);
    const int64_t score_cap = static_cast<int64_t>(scratch_.max_score_rows) * slots_[lanes[0].slot_id].max_seq_len;
    const int graph_score_stride = static_cast<int>((score_cap / std::max(1, total_rows)) & ~int64_t(15));
    const bool can_use_graph = allow_graph && trunk_graph_enabled_ &&
        (d_token_ids == scratch_.d_tokens) &&
        (out_final_hidden == scratch_.final_hidden) &&
        (total_rows >= 1 && total_rows <= 32) &&
        (num_lanes >= 1 && num_lanes <= SmqaLaneBatch::MAX_LANES) &&
        (!long_ctx || max_valid_all <= graph_score_stride);

    if (can_use_graph) {
        GdpRingLaneBatch& gb = *scratch_.h_pin_gdp_lane_batch;
        gb.num_lanes = num_lanes;
        SmqaLaneBatch& sb = scratch_.h_pin_smqa_lane_batch[3];
        sb.num_lanes  = num_lanes;
        sb.max_rows   = max_rows;
        sb.total_rows = total_rows;
        sb.score_stride = graph_score_stride;
        sb.kv_layer_stride_rows = slots_[lanes[0].slot_id].kv_layer_stride_rows;
        for (int l = 0; l < num_lanes; ++l) {
            const auto& ln = lanes[l];
            auto& st = slots_[ln.slot_id];
            gb.row0[l]          = ln.row0;
            gb.rows[l]          = ln.rows;
            gb.committed_buf[l] = st.gdp_committed_buf;
            gb.write_ring[l]    = (record_spec_snapshots && ln.rows > 1) ? 1 : 0;
            gb.pending_tau[l]   = st.gdp_pending_tau;
            gb.read_bank[l]     = st.gdp_replay_read_bank;
            gb.conv_ring[l]     = st.gdp_conv_ring;
            gb.ssm_anchor[l]    = st.gdp_ssm_anchor;
            gb.ssm_replay[l]    = st.gdp_ssm_replay;

            sb.row0[l]       = ln.row0;
            sb.rows[l]       = ln.rows;
            sb.start_pos[l]  = ln.start_pos;
            sb.kv_cache[l]   = st.smqa_kv_cache;
            sb.idx_cache[l]  = st.smqa_idx_cache;
            sb.page_table[l] = st.smqa_page_table;
        }
        int lane_sids[SmqaLaneBatch::MAX_LANES];
        for (int l = 0; l < num_lanes; ++l) lane_sids[l] = lanes[l].slot_id;
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_gdp_lane_batch, scratch_.h_pin_gdp_lane_batch,
                                      sizeof(GdpRingLaneBatch), cudaMemcpyHostToDevice, main_stream_));
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_smqa_lane_batch + 3, &scratch_.h_pin_smqa_lane_batch[3],
                                      sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, main_stream_));
        if (long_ctx) {
            build_dsa_shared_plan(sb, lane_sids, cfg.dsa_topk, scratch_.h_pin_dsa_shared_plan[3]);
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_dsa_shared_plan + 3, &scratch_.h_pin_dsa_shared_plan[3],
                                          sizeof(DsaSharedPlan), cudaMemcpyHostToDevice, main_stream_));
        }

        if (!moe_small_dedup_warmed_ && total_rows >= 2) {
            emit_trunk_dev_kernels(num_lanes, max_rows, total_rows, long_ctx,
                                   scratch_.d_smqa_lane_batch + 3, scratch_.d_dsa_shared_plan + 3);
            moe_small_dedup_warmed_ = true;
        } else {
            uint64_t gkey = (static_cast<uint64_t>(num_lanes) << 24) |
                            (static_cast<uint64_t>(max_rows) << 16) |
                            (static_cast<uint64_t>(total_rows) << 4) |
                            (long_ctx ? 1ULL : 0ULL);
            auto it = trunk_graphs_.find(gkey);
            if (it == trunk_graphs_.end()) {
                cudaGraph_t graph = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
                emit_trunk_dev_kernels(num_lanes, max_rows, total_rows, long_ctx,
                                       scratch_.d_smqa_lane_batch + 3, scratch_.d_dsa_shared_plan + 3);
                NC_CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                NC_CUDA_CHECK(cudaGraphDestroy(graph));
                it = trunk_graphs_.emplace(gkey, exec).first;
            }
            NC_CUDA_CHECK(cudaGraphLaunch(it->second, main_stream_));
        }

        for (int l = 0; l < num_lanes; ++l) {
            auto& st = slots_[lanes[l].slot_id];
            st.cur_pos += lanes[l].rows;
            if (!(record_spec_snapshots && lanes[l].rows > 1)) {
                st.gdp_pending_tau = 0;
            }
        }
        return;
    }

    launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, scratch_.wide_streams,
                           total_rows, cfg.dim, cfg.num_residual_streams, main_stream_);

    const auto& b0 = weights_.blocks[0];
    launch_wide_read_rmsnorm(scratch_.wide_streams, b0.attn_res.read_logit, b0.attn_norm,
                             scratch_.normed_a, total_rows, cfg.dim, cfg.num_residual_streams,
                             cfg.norm_eps, main_stream_);
    if (b0.spec.ffn == FfnType::MOE) {
        launch_wide_read_rmsnorm(scratch_.wide_streams, b0.moe.shortcut_read_logit, b0.moe.shortcut_norm,
                                 scratch_.normed_b, total_rows, cfg.dim, cfg.num_residual_streams,
                                 cfg.norm_eps, main_stream_);
    }

    for (int bi = 0; bi < n_blocks; ++bi) {
        const auto& blk = weights_.blocks[bi];
        bool is_moe = (blk.spec.ffn == FfnType::MOE);
        bool overlap_moe = is_moe && weights_.rt.enable_shortcut_overlap && (total_rows <= 32);

        if (overlap_moe) {
            NC_CUDA_CHECK(cudaEventRecord(shortcut_ready_ev_, main_stream_));
            NC_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, shortcut_ready_ev_, 0));
            run_routed_moe(blk.moe, scratch_.normed_b, total_rows, scratch_.routed_out, moe_stream_);
            NC_CUDA_CHECK(cudaEventRecord(moe_done_ev_, moe_stream_));
        }

        if (blk.spec.mixer == MixerType::GDP) {
            run_gdp_layer_lanes(blk.gdp, blk.spec.gdp_idx, scratch_.normed_a,
                                lanes, num_lanes, total_rows, record_spec_snapshots, scratch_.mixer_out);
        } else {
            run_sparse_mqa_layer_lanes(blk.smqa, blk.spec.smqa_idx, scratch_.normed_a,
                                       lanes, num_lanes, total_rows, scratch_.mixer_out);
        }

        const __nv_bfloat16* next_r1_logit = nullptr;
        const __nv_bfloat16* next_n1_w     = nullptr;
        __nv_bfloat16* next_o1             = nullptr;
        const __nv_bfloat16* next_r2_logit = nullptr;
        const __nv_bfloat16* next_n2_w     = nullptr;
        __nv_bfloat16* next_o2             = nullptr;

        if (bi + 1 < n_blocks) {
            const auto& nb = weights_.blocks[bi + 1];
            next_r1_logit = nb.attn_res.read_logit;
            next_n1_w     = nb.attn_norm;
            next_o1       = scratch_.normed_a;
            if (nb.spec.ffn == FfnType::MOE) {
                next_r2_logit = nb.moe.shortcut_read_logit;
                next_n2_w     = nb.moe.shortcut_norm;
                next_o2       = scratch_.normed_b;
            }
        } else {
            next_r1_logit = weights_.wide_readout_logit;
            next_n1_w     = weights_.final_norm;
            next_o1       = out_final_hidden;
        }

        if (blk.spec.ffn == FfnType::NONE) {
            launch_wide_write_dual_read_rmsnorm(
                scratch_.wide_streams, scratch_.mixer_out, nullptr,
                blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                next_r1_logit, next_n1_w, next_o1,
                next_r2_logit, next_n2_w, next_o2,
                total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
        } else {
            launch_wide_write_dual_read_rmsnorm(
                scratch_.wide_streams, scratch_.mixer_out, nullptr,
                blk.attn_res.write_logit, blk.attn_res.retention_logit, cfg.wide_max_forget,
                blk.ffn_res.read_logit, blk.ffn_norm, scratch_.normed_ffn,
                nullptr, nullptr, nullptr,
                total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);

            if (blk.spec.ffn == FfnType::DENSE) {
                launch_linear(lt_handle_, scratch_.normed_ffn, blk.dense_ffn.w1, scratch_.ffn_inter,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
                launch_clamped_relu2(scratch_.ffn_inter, scratch_.ffn_inter,
                                     static_cast<int64_t>(total_rows) * cfg.dense_hidden_dim,
                                     cfg.clamp_scale, main_stream_);
                launch_linear(lt_handle_, scratch_.ffn_inter, blk.dense_ffn.w2, scratch_.shared_out,
                              scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

                launch_wide_write_dual_read_rmsnorm(
                    scratch_.wide_streams, scratch_.shared_out, nullptr,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1,
                    next_r2_logit, next_n2_w, next_o2,
                    total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            } else {
                run_shared_expert(blk.moe, scratch_.normed_ffn, total_rows, scratch_.shared_out);
                if (overlap_moe) {
                    NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, moe_done_ev_, 0));
                } else {
                    run_routed_moe(blk.moe, scratch_.normed_b, total_rows, scratch_.routed_out, main_stream_);
                }
                launch_wide_write_dual_read_rmsnorm(
                    scratch_.wide_streams, scratch_.shared_out, scratch_.routed_out,
                    blk.ffn_res.write_logit, blk.ffn_res.retention_logit, cfg.wide_max_forget,
                    next_r1_logit, next_n1_w, next_o1,
                    next_r2_logit, next_n2_w, next_o2,
                    total_rows, cfg.dim, cfg.num_residual_streams, cfg.norm_eps, main_stream_);
            }
        }
    }

    for (int l = 0; l < num_lanes; ++l) {
        auto& st = slots_[lanes[l].slot_id];
        st.cur_pos += lanes[l].rows;
        if (!(record_spec_snapshots && lanes[l].rows > 1)) {
            st.gdp_pending_tau = 0;
        }
    }
}

void NemoChonkEngine::forward_trunk_batched(
    const int* d_token_ids,
    const int* slot_ids,
    int B,
    __nv_bfloat16* out_final_hidden)
{
    std::vector<SpecLane> lanes(B);
    for (int b = 0; b < B; ++b) {
        lanes[b] = SpecLane{slot_ids[b], b, 1, slots_[slot_ids[b]].cur_pos};
    }
    forward_trunk_lanes(d_token_ids, lanes.data(), B, B, false, out_final_hidden);
}

void NemoChonkEngine::forward_mtp_lanes(
    const int* d_token_ids,
    const __nv_bfloat16* d_prev_hidden,
    const SpecLane* lanes,
    int num_lanes,
    int total_rows,
    __nv_bfloat16* out_mtp_hidden)
{
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;

    launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, scratch_.mtp_embed,
                           total_rows, cfg.dim, 1, main_stream_);
    launch_mtp_concat_norms(scratch_.mtp_embed, d_prev_hidden, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, total_rows, cfg.dim, cfg.norm_eps, main_stream_);

    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, total_rows, cfg.dim, cfg.norm_eps, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.moe.shortcut_norm, scratch_.normed_b, total_rows, cfg.dim, cfg.norm_eps, main_stream_);

    // Round 4: Overlap MTP routed MoE on moe_stream_ with SMQA + shared expert (same shortcut invariant as trunk!)
    const bool overlap_mtp_moe = weights_.rt.enable_shortcut_overlap && (total_rows <= 32);
    if (overlap_mtp_moe) {
        NC_CUDA_CHECK(cudaEventRecord(shortcut_ready_ev_, main_stream_));
        NC_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, shortcut_ready_ev_, 0));
        run_routed_moe(mtp.moe, scratch_.normed_b, total_rows, scratch_.routed_out, moe_stream_);
        NC_CUDA_CHECK(cudaEventRecord(moe_done_ev_, moe_stream_));
    }

    run_sparse_mqa_layer_lanes(mtp.smqa, 8, scratch_.normed_a, lanes, num_lanes, total_rows, scratch_.mixer_out);

    launch_add_rmsnorm(scratch_.mixer_out, scratch_.mtp_res, mtp.ffn_norm,
                       scratch_.normed_ffn, total_rows, cfg.dim, cfg.norm_eps, main_stream_);

    run_shared_expert(mtp.moe, scratch_.normed_ffn, total_rows, scratch_.shared_out);
    if (overlap_mtp_moe) {
        NC_CUDA_CHECK(cudaStreamWaitEvent(main_stream_, moe_done_ev_, 0));
    } else {
        run_routed_moe(mtp.moe, scratch_.normed_b, total_rows, scratch_.routed_out, main_stream_);
    }

    launch_add2_rmsnorm(scratch_.routed_out, scratch_.shared_out, scratch_.mtp_res, mtp.final_norm,
                        out_mtp_hidden, total_rows, cfg.dim, cfg.norm_eps, main_stream_);
}

void NemoChonkEngine::forward_mtp_layer(
    const int* d_token_ids,
    const __nv_bfloat16* d_prev_hidden,
    int T,
    int mtp_start_pos,
    __nv_bfloat16* out_mtp_hidden,
    const int* d_img_embed_idx,
    const __nv_bfloat16* d_image_embeds,
    int slot_idx)
{
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;

    if (d_img_embed_idx != nullptr && d_image_embeds != nullptr) {
        launch_embed_wide_init_mm(d_token_ids, d_img_embed_idx, weights_.tok_embeddings,
                                  d_image_embeds, scratch_.mtp_embed, T, cfg.dim, 1, main_stream_);
    } else {
        launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, scratch_.mtp_embed,
                               T, cfg.dim, 1, main_stream_);
    }
    launch_mtp_concat_norms(scratch_.mtp_embed, d_prev_hidden, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, T, cfg.dim, cfg.norm_eps, main_stream_);

    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);

    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, T, cfg.dim, cfg.norm_eps, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.moe.shortcut_norm, scratch_.normed_b, T, cfg.dim, cfg.norm_eps, main_stream_);

    run_sparse_mqa_layer(mtp.smqa, 8, scratch_.normed_a, T, mtp_start_pos, scratch_.mixer_out, slot_idx);

    launch_add_rmsnorm(scratch_.mixer_out, scratch_.mtp_res, mtp.ffn_norm,
                       scratch_.normed_ffn, T, cfg.dim, cfg.norm_eps, main_stream_);

    run_shared_expert(mtp.moe, scratch_.normed_ffn, T, scratch_.shared_out);
    run_routed_moe(mtp.moe, scratch_.normed_b, T, scratch_.routed_out, main_stream_);

    launch_add2_rmsnorm(scratch_.routed_out, scratch_.shared_out, scratch_.mtp_res, mtp.final_norm,
                        out_mtp_hidden, T, cfg.dim, cfg.norm_eps, main_stream_);
}

namespace {
inline LinearWeight slice_linear_rows(const LinearWeight& W, int row_start, int num_rows) {
    LinearWeight s = W;
    s.N = num_rows;
    if (W.mode == WeightQuantMode::BF16) {
        s.data  = static_cast<__nv_bfloat16*>(W.data) + static_cast<size_t>(row_start) * W.K;
        s.scale = nullptr;
    } else if (W.mode == WeightQuantMode::MXFP8) {
        s.data  = static_cast<uint8_t*>(W.data) + static_cast<size_t>(row_start) * W.K;
        s.scale = W.scale + static_cast<size_t>(row_start) * (W.K / 32);
    } else if (is_int4_quant(W.mode)) {
        int gs = int4_group_size(W.mode);
        s.data  = static_cast<uint8_t*>(W.data) + static_cast<size_t>(row_start) * (W.K / 2);
        s.scale = W.scale + static_cast<size_t>(row_start) * (W.K / gs) * 4;
    } else {
        s.data  = static_cast<uint8_t*>(W.data) + static_cast<size_t>(row_start) * (W.K / 2);
        s.scale = W.scale + static_cast<size_t>(row_start) * (W.K / 32);
    }
    return s;
}
} // namespace

void NemoChonkEngine::forward_mtp_cache_only_layer(
    const int* d_token_ids,
    const __nv_bfloat16* d_prev_hidden,
    int T,
    int mtp_start_pos,
    const int* d_img_embed_idx,
    const __nv_bfloat16* d_image_embeds,
    int slot_idx)
{
    if (T <= 0) return;
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;
    auto& st = slots_[slot_idx];
    uint8_t* kv_cache  = st.smqa_kv_cache  + 8ULL * static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
    uint8_t* idx_cache = st.smqa_idx_cache + 8ULL * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
    const uint32_t* pt = st.smqa_page_table;

    if (d_img_embed_idx != nullptr && d_image_embeds != nullptr) {
        launch_embed_wide_init_mm(d_token_ids, d_img_embed_idx, weights_.tok_embeddings,
                                  d_image_embeds, scratch_.mtp_embed, T, cfg.dim, 1, main_stream_);
    } else {
        launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, scratch_.mtp_embed,
                               T, cfg.dim, 1, main_stream_);
    }
    launch_mtp_concat_norms(scratch_.mtp_embed, d_prev_hidden, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, T, cfg.dim, cfg.norm_eps, main_stream_);
    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, T, cfg.dim, cfg.norm_eps, main_stream_);

    // 1. Indexer K cache ONLY (skip idx_q_norm, idx_wq_b, DSA scoring, topk!)
    launch_linear(lt_handle_, scratch_.normed_a, mtp.smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);
    launch_layernorm(scratch_.idx_kw_raw, mtp.smqa.idx_k_norm_w, mtp.smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, T, 128, cfg.dsa_norm_eps, main_stream_, 132);
    launch_dsa_indexer_cache_k_only(scratch_.idx_k_norm, idx_cache, T, mtp_start_pos, main_stream_, pt);

    // 2. KV cache ONLY via 512-row slice [4096..4608) of smqa.wqkv (11% of wqkv, skips Q/attn/wo/shared/MoE!)
    LinearWeight wkv_slice = slice_linear_rows(mtp.smqa.wqkv, 4096, 512);
    launch_linear(lt_handle_, scratch_.normed_a, wkv_slice, scratch_.smqa_qkv,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);
    launch_sparse_mqa_write_fp8_kv_strided(scratch_.smqa_qkv, 512, 0, kv_cache, T, mtp_start_pos, main_stream_, pt);
}

void NemoChonkEngine::emit_mtp_cache_only_dev_kernels(
    int num_lanes, int max_rows, int total_rows,
    const SmqaLaneBatch* d_smqa_batch)
{
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;

    launch_embed_wide_init(scratch_.d_tokens, weights_.tok_embeddings, scratch_.mtp_embed,
                           total_rows, cfg.dim, 1, main_stream_);
    launch_mtp_concat_norms(scratch_.mtp_embed, scratch_.mtp_prev_h, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, total_rows, cfg.dim, cfg.norm_eps, main_stream_);
    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, total_rows, cfg.dim, cfg.norm_eps, main_stream_);

    launch_linear(lt_handle_, scratch_.normed_a, mtp.smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    launch_layernorm(scratch_.idx_kw_raw, mtp.smqa.idx_k_norm_w, mtp.smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, total_rows, 128, cfg.dsa_norm_eps, main_stream_, 132);

    LinearWeight wkv_slice = slice_linear_rows(mtp.smqa.wqkv, 4096, 512);
    launch_linear(lt_handle_, scratch_.normed_a, wkv_slice, scratch_.smqa_qkv,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    launch_dsa_indexer_cache_k_only_lanes_dev(
        scratch_.idx_k_norm, d_smqa_batch, num_lanes, max_rows, 8, main_stream_);
    launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
        scratch_.smqa_qkv, 512, 0, d_smqa_batch, num_lanes, max_rows, 8, main_stream_);
}

void NemoChonkEngine::forward_mtp_cache_only_lanes(
    const int* d_token_ids,
    const __nv_bfloat16* d_prev_hidden,
    const SpecLane* lanes,
    int num_lanes,
    int total_rows,
    bool allow_graph)
{
    if (num_lanes <= 0 || total_rows <= 0) return;

    int max_rows = 0;
    for (int l = 0; l < num_lanes; ++l) {
        if (lanes[l].rows > max_rows) max_rows = lanes[l].rows;
    }

    const bool can_graph = allow_graph && mtp_cache_only_graph_enabled_ &&
        (d_token_ids == scratch_.d_tokens) &&
        (d_prev_hidden == scratch_.mtp_prev_h) &&
        (num_lanes >= 1 && num_lanes <= SmqaLaneBatch::MAX_LANES) &&
        (total_rows >= 1 && total_rows <= 32);

    if (can_graph) {
        SmqaLaneBatch& sb = scratch_.h_pin_smqa_lane_batch[4];
        sb.num_lanes  = num_lanes;
        sb.max_rows   = max_rows;
        sb.total_rows = total_rows;
        sb.score_stride = 0;
        sb.kv_layer_stride_rows = slots_[lanes[0].slot_id].kv_layer_stride_rows;
        for (int l = 0; l < num_lanes; ++l) {
            const auto& ln = lanes[l];
            auto& st = slots_[ln.slot_id];
            sb.row0[l]       = ln.row0;
            sb.rows[l]       = ln.rows;
            sb.start_pos[l]  = ln.start_pos;
            sb.kv_cache[l]   = st.smqa_kv_cache;
            sb.idx_cache[l]  = st.smqa_idx_cache;
            sb.page_table[l] = st.smqa_page_table;
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_smqa_lane_batch + 4, &sb,
                                      sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, main_stream_));

        uint64_t ckey = (static_cast<uint64_t>(num_lanes) << 20) |
                        (static_cast<uint64_t>(max_rows) << 12) |
                        static_cast<uint64_t>(total_rows);
        auto cit = mtp_cache_only_graphs_.find(ckey);
        if (cit == mtp_cache_only_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            NC_CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
            emit_mtp_cache_only_dev_kernels(num_lanes, max_rows, total_rows, scratch_.d_smqa_lane_batch + 4);
            NC_CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
            cudaGraphExec_t exec = nullptr;
            NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            NC_CUDA_CHECK(cudaGraphDestroy(graph));
            cit = mtp_cache_only_graphs_.emplace(ckey, exec).first;
        }
        NC_CUDA_CHECK(cudaGraphLaunch(cit->second, main_stream_));
        return;
    }

    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;

    launch_embed_wide_init(d_token_ids, weights_.tok_embeddings, scratch_.mtp_embed,
                           total_rows, cfg.dim, 1, main_stream_);
    launch_mtp_concat_norms(scratch_.mtp_embed, d_prev_hidden, mtp.norm_e, mtp.norm_h,
                            scratch_.mtp_concat, total_rows, cfg.dim, cfg.norm_eps, main_stream_);
    launch_linear(lt_handle_, scratch_.mtp_concat, mtp.mtp_linear, scratch_.mtp_res,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    launch_rmsnorm(scratch_.mtp_res, mtp.attn_norm, scratch_.normed_a, total_rows, cfg.dim, cfg.norm_eps, main_stream_);

    launch_linear(lt_handle_, scratch_.normed_a, mtp.smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);
    launch_layernorm(scratch_.idx_kw_raw, mtp.smqa.idx_k_norm_w, mtp.smqa.idx_k_norm_b,
                     scratch_.idx_k_norm, total_rows, 128, cfg.dsa_norm_eps, main_stream_, 132);

    LinearWeight wkv_slice = slice_linear_rows(mtp.smqa.wqkv, 4096, 512);
    launch_linear(lt_handle_, scratch_.normed_a, wkv_slice, scratch_.smqa_qkv,
                  scratch_.w_dequant, scratch_.w_dequant_bytes, total_rows, false, main_stream_);

    SmqaLaneBatch batch{};
    batch.num_lanes  = num_lanes;
    batch.max_rows   = max_rows;
    batch.total_rows = total_rows;
    for (int l = 0; l < num_lanes; ++l) {
        const auto& ln = lanes[l];
        auto& st = slots_[ln.slot_id];
        batch.row0[l]       = ln.row0;
        batch.rows[l]       = ln.rows;
        batch.start_pos[l]  = ln.start_pos;
        batch.kv_cache[l]   = st.smqa_kv_cache  + 8ULL * static_cast<size_t>(st.kv_layer_stride_rows) * SPARSE_MQA_FP8_ROW_BYTES;
        batch.idx_cache[l]  = st.smqa_idx_cache + 8ULL * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
        batch.page_table[l] = st.smqa_page_table;
    }
    launch_dsa_indexer_cache_k_only_lanes(scratch_.idx_k_norm, batch, main_stream_);
    launch_sparse_mqa_write_fp8_kv_strided_lanes(scratch_.smqa_qkv, 512, 0, batch, main_stream_);
}

// ============================================================================
// Round 7 Frontier 1: Dynamic Paged KV + Cross-Slot Global Prefix Pool Helpers
// ============================================================================

void NemoChonkEngine::clear_global_prefix_entry(PrefixCheckpoint& e) {
    if (paged_kv_enabled_) {
        for (uint32_t phys : e.pages) {
            kv_pool_.dec_ref(phys);
        }
    }
    e.pages.clear();
    e.len = 0;
    e.mtp_valid = false;
    e.numeric_mode_tag = 0;
    e.lru_seq = 0;
    e.tokens.clear();
    e.image_spans.clear();
}

bool NemoChonkEngine::evict_one_global_prefix() {
    if (!paged_kv_enabled_ || global_prefixes_.empty()) return false;
    // Prefer evicting the oldest LRU entry that actually frees >= 1 physical page (refcount == 1).
    // Fallback: evict oldest non-empty entry.
    int best_reclaim_idx = -1;
    uint64_t best_reclaim_lru = UINT64_MAX;
    int oldest_any_idx = -1;
    uint64_t oldest_any_lru = UINT64_MAX;

    for (int i = 0; i < static_cast<int>(global_prefixes_.size()); ++i) {
        const auto& e = global_prefixes_[i];
        if (e.len <= 0) continue;
        if (e.lru_seq < oldest_any_lru) {
            oldest_any_lru = e.lru_seq;
            oldest_any_idx = i;
        }
        bool reclaims_any = false;
        for (uint32_t p : e.pages) {
            if (p < static_cast<uint32_t>(kv_pool_.page_capacity) && kv_pool_.refcount[p] == 1u) {
                reclaims_any = true;
                break;
            }
        }
        if (reclaims_any && e.lru_seq < best_reclaim_lru) {
            best_reclaim_lru = e.lru_seq;
            best_reclaim_idx = i;
        }
    }
    int victim = (best_reclaim_idx >= 0) ? best_reclaim_idx : oldest_any_idx;
    if (victim < 0) return false;
    clear_global_prefix_entry(global_prefixes_[victim]);
    return true;
}

bool NemoChonkEngine::ensure_slot_kv_pages(int slot_idx, int needed_tokens, cudaStream_t stream) {
    if (!paged_kv_enabled_) return true;
    int needed_pages = (needed_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    if (needed_pages <= 0) return true;
    if (needed_pages > kv_pool_.table_stride) return false;

    auto& sp = kv_pool_.slot_pages[slot_idx];
    int old_pages = static_cast<int>(sp.size());
    if (needed_pages <= old_pages) return true;

    while (static_cast<int>(sp.size()) < needed_pages) {
        while (kv_pool_.free_list.empty()) {
            if (!evict_one_global_prefix()) {
                return false;
            }
        }
        uint32_t phys = kv_pool_.alloc_page();
        if (phys == UINT32_MAX) return false;
        sp.push_back(phys);
    }
    kv_pool_.sync_slot_table(slot_idx, old_pages, stream);
    return true;
}

void NemoChonkEngine::cow_slot_last_page_if_shared(int slot_idx, int cur_pos, cudaStream_t stream) {
    if (!paged_kv_enabled_ || cur_pos <= 0) return;
    int last_lp = (cur_pos - 1) / KV_PAGE_TOKENS;
    auto& sp = kv_pool_.slot_pages[slot_idx];
    if (last_lp < 0 || last_lp >= static_cast<int>(sp.size())) return;
    uint32_t old_phys = sp[last_lp];
    if (kv_pool_.refcount[old_phys] <= 1u) return;

    while (kv_pool_.free_list.empty()) {
        if (!evict_one_global_prefix()) break;
    }
    uint32_t new_phys = kv_pool_.alloc_page();
    if (new_phys == UINT32_MAX) return;
    launch_kv_idx_copy_page(kv_pool_.kv_base, kv_pool_.idx_base, kv_pool_.page_capacity,
                            old_phys, new_phys, stream);
    kv_pool_.dec_ref(old_phys);
    sp[last_lp] = new_phys;
    kv_pool_.sync_slot_table(slot_idx, last_lp, stream);
}

void NemoChonkEngine::publish_global_prefix(
    int slot_idx,
    const std::vector<int>& toks,
    const std::vector<ImageSpanKey>& img_spans,
    const __nv_bfloat16* d_last_hidden,
    bool mtp_valid,
    bool will_continue_writing,
    uint64_t lru_seq,
    cudaStream_t stream)
{
    if (!paged_kv_enabled_ || global_prefixes_.empty() || toks.empty()) return;
    int len = static_cast<int>(toks.size());
    int need_pages = (len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    const auto& sp = kv_pool_.slot_pages[slot_idx];
    if (static_cast<int>(sp.size()) < need_pages) return;

    // Avoid storing duplicate identical prefix (just refresh LRU timestamp if already present!)
    for (auto& e : global_prefixes_) {
        if (e.len == len && e.numeric_mode_tag == prefill_numeric_mode_tag_ &&
            e.mtp_valid == mtp_valid && e.image_spans == img_spans && e.tokens == toks) {
            e.lru_seq = lru_seq;
            return;
        }
    }

    // Pick empty entry or oldest LRU entry
    int target = -1;
    uint64_t oldest_lru = UINT64_MAX;
    for (int i = 0; i < static_cast<int>(global_prefixes_.size()); ++i) {
        if (global_prefixes_[i].len <= 0) {
            target = i;
            break;
        }
        if (global_prefixes_[i].lru_seq < oldest_lru) {
            oldest_lru = global_prefixes_[i].lru_seq;
            target = i;
        }
    }
    if (target < 0) return;

    auto& dst = global_prefixes_[target];
    clear_global_prefix_entry(dst);

    auto& st = slots_[slot_idx];
    st.save_checkpoint(dst, toks, img_spans, d_last_hidden, mtp_valid,
                       weights_.cfg.dim, stream, prefill_numeric_mode_tag_);
    dst.lru_seq = lru_seq;
    dst.pages.assign(sp.begin(), sp.begin() + need_pages);
    for (uint32_t phys : dst.pages) {
        kv_pool_.inc_ref(phys);
    }

    // CRITICAL INVARIANT: If the publishing slot is still going to append tokens (e.g. end of prefill
    // before decoding, or intermediate 4K chunk boundary), COW-clone its last page NOW so future writes
    // (including MTP layer 8 at cur_pos - 1!) NEVER mutate the immutable shared prefix entry!
    if (will_continue_writing) {
        cow_slot_last_page_if_shared(slot_idx, len, stream);
    }
}

void NemoChonkEngine::commit_gdp_spec_snapshot(int accepted_idx, int slot_idx) {
    // Round 5 Bet 3: Zero-copy conv ring rotation + Anchored Deferred B1 SSM Replay state transition!
    // Row 0 is already anchored in gdp_ssm_anchor; accepted_idx (0..3) spec rows in (read_bank^1)
    // will be replayed into gdp_ssm_anchor on the next step (or flushed before checkpoint/prefill).
    auto& st = slots_[slot_idx];
    st.gdp_committed_buf    = (st.gdp_committed_buf + 1 + accepted_idx) % SequenceState::GDP_RING_SLOTS;
    st.gdp_pending_tau      = static_cast<uint8_t>(accepted_idx);
    st.gdp_replay_read_bank = static_cast<uint8_t>(st.gdp_replay_read_bank ^ 1u);
}

void NemoChonkEngine::flush_gdp_pending(int slot_idx) {
    auto& st = slots_[slot_idx];
    if (st.gdp_pending_tau > 0) {
        launch_gdp_flush_pending_ssm(
            st.gdp_ssm_anchor, st.gdp_ssm_replay,
            static_cast<int>(st.gdp_replay_read_bank),
            static_cast<int>(st.gdp_pending_tau), main_stream_);
        st.gdp_pending_tau = 0;
    }
}

// ============================================================================
// Single-slot synchronous generate() (CLI / tests / bench)
// ============================================================================

GenerationStats NemoChonkEngine::generate(
    const std::vector<int>& prompt_ids,
    const SamplingParams& params,
    const std::function<bool(int)>& on_token,
    const std::vector<ImageInput>& images)
{
    GenerationStats stats;
    if (prompt_ids.empty()) return stats;

    constexpr int SLOT = 0;
    auto& st = slots_[SLOT];
    if (paged_kv_enabled_) kv_pool_.release_slot(SLOT);
    st.reset(main_stream_);
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());

    auto is_stop = [&](int tok) -> bool {
        if (tok == 2) return true;
        for (int s : params.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    };

    auto t0 = std::chrono::steady_clock::now();
    __nv_bfloat16* d_all_img_embeds = nullptr;
    int* d_img_embed_idx_full = nullptr;
    int total_img_tokens = 0;

    if (!images.empty() && weights_.vision && weights_.vision->loaded) {
        const auto& vc = weights_.vision->cfg;
        for (const auto& img : images) {
            int h_m = (img.height / vc.patch_size) / vc.spatial_merge_size;
            int w_m = (img.width  / vc.patch_size) / vc.spatial_merge_size;
            total_img_tokens += h_m * w_m;
        }
        if (total_img_tokens > 0) {
            NC_CUDA_CHECK(cudaMalloc(&d_all_img_embeds, static_cast<size_t>(total_img_tokens) * weights_.cfg.dim * 2));
            int offset = 0;
            for (const auto& img : images) {
                int n_m = ((img.height / vc.patch_size) / vc.spatial_merge_size) *
                          ((img.width  / vc.patch_size) / vc.spatial_merge_size);
                run_pixtral_vision_encode(
                    lt_handle_, *weights_.vision, img,
                    d_all_img_embeds + static_cast<size_t>(offset) * weights_.cfg.dim,
                    main_stream_);
                offset += n_m;
            }
            std::vector<int> h_img_idx(prompt_ids.size(), -1);
            int cur_img_tok = 0;
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                if (prompt_ids[i] == vc.image_token_id && cur_img_tok < total_img_tokens) {
                    h_img_idx[i] = cur_img_tok++;
                }
            }
            NC_CUDA_CHECK(cudaMalloc(&d_img_embed_idx_full, prompt_ids.size() * sizeof(int)));
            NC_CUDA_CHECK(cudaMemcpy(d_img_embed_idx_full, h_img_idx.data(),
                                     prompt_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
    }

    // Phase 1: Macro-chunked Prefill (with exact cross-chunk MTP alignment!)
    const int chunk_sz = weights_.rt.max_batch_tokens;
    int prompt_len = static_cast<int>(prompt_ids.size());

    for (int pos = 0; pos < prompt_len; pos += chunk_sz) {
        int cur_len = std::min(chunk_sz, prompt_len - pos);
        if (!ensure_slot_kv_pages(SLOT, pos + cur_len + 4, main_stream_)) {
            std::fprintf(stderr, "[error] KV page pool exhausted during generate() prefill at pos=%d\n", pos);
            break;
        }
        NC_CUDA_CHECK(cudaMemcpy(
            scratch_.d_tokens, prompt_ids.data() + pos,
            cur_len * sizeof(int), cudaMemcpyHostToDevice));
        const int* chunk_img_idx = d_img_embed_idx_full ? (d_img_embed_idx_full + pos) : nullptr;
        forward_trunk(scratch_.d_tokens, cur_len, false, scratch_.final_hidden,
                      chunk_img_idx, d_all_img_embeds, SLOT);

        if (weights_.rt.mtp_steps > 0) {
            static const bool env_mtp_cache_only = []() {
                const char* e = std::getenv("NC_MTP_CACHE_ONLY");
                return e ? (std::atoi(e) != 0) : true;
            }();
            if (pos > 0) {
                // Cross-chunk boundary pair: (prompt[pos], prev_chunk_last_hidden)
                if (env_mtp_cache_only) {
                    forward_mtp_cache_only_layer(scratch_.d_tokens, scratch_.prev_chunk_h, 1,
                                                 st.mtp_pos, chunk_img_idx, d_all_img_embeds, SLOT);
                } else {
                    forward_mtp_layer(scratch_.d_tokens, scratch_.prev_chunk_h, 1,
                                      st.mtp_pos, scratch_.mtp_hidden,
                                      chunk_img_idx, d_all_img_embeds, SLOT);
                }
                st.mtp_pos += 1;
            }
            if (cur_len > 1) {
                const int* mtp_img_idx = chunk_img_idx ? (chunk_img_idx + 1) : nullptr;
                if (env_mtp_cache_only) {
                    forward_mtp_cache_only_layer(scratch_.d_tokens + 1, scratch_.final_hidden,
                                                 cur_len - 1, st.mtp_pos, mtp_img_idx, d_all_img_embeds, SLOT);
                } else {
                    forward_mtp_layer(scratch_.d_tokens + 1, scratch_.final_hidden,
                                      cur_len - 1, st.mtp_pos, scratch_.mtp_hidden,
                                      mtp_img_idx, d_all_img_embeds, SLOT);
                }
                st.mtp_pos += (cur_len - 1);
            }
            // Save last hidden state of this chunk for next chunk's MTP boundary
            const __nv_bfloat16* chunk_last_h =
                scratch_.final_hidden + static_cast<size_t>(cur_len - 1) * weights_.cfg.dim;
            NC_CUDA_CHECK(cudaMemcpyAsync(
                scratch_.prev_chunk_h, chunk_last_h, weights_.cfg.dim * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, main_stream_));
        }
    }

    if (d_img_embed_idx_full) { cudaFree(d_img_embed_idx_full); d_img_embed_idx_full = nullptr; }
    if (d_all_img_embeds)     { cudaFree(d_all_img_embeds);     d_all_img_embeds = nullptr; }

    int last_chunk_len = (prompt_len % chunk_sz == 0) ? chunk_sz : (prompt_len % chunk_sz);
    const __nv_bfloat16* last_h = scratch_.final_hidden + static_cast<size_t>(last_chunk_len - 1) * weights_.cfg.dim;

    NC_CUDA_CHECK(cudaMemcpyAsync(
        scratch_.mtp_hidden, last_h, weights_.cfg.dim * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, main_stream_));

    launch_linear_f32_out(last_h, weights_.lm_head, scratch_.logits_f32, 1, main_stream_);
    uint64_t rng_step = params.seed;
    launch_sample_token(scratch_.logits_f32, weights_.cfg.vocab_size,
                        params.temperature, params.top_p, params.min_p, params.greedy,
                        rng_step++, scratch_.d_sampled_tok, scratch_.d_sampled_prob, main_stream_);

    int32_t cur_tok = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, scratch_.d_sampled_tok, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, main_stream_));
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));

    auto t1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    stats.generated_tokens = 1;
    if (!on_token(cur_tok) || is_stop(cur_tok) || stats.generated_tokens >= params.max_tokens) {
        return stats;
    }

    // Phase 2: Autoregressive Decode (Standard OR 3-Step MTP Speculative!)
    auto td0 = std::chrono::steady_clock::now();
    const int mtp_k = std::min(3, std::max(0, weights_.rt.mtp_steps));

    while (stats.generated_tokens < params.max_tokens && st.cur_pos + mtp_k + 1 < st.max_seq_len) {
        if (!ensure_slot_kv_pages(SLOT, st.cur_pos + mtp_k + 2, main_stream_)) {
            break;
        }
        if (mtp_k == 0) {
            NC_CUDA_CHECK(cudaMemcpy(scratch_.d_tokens, &cur_tok, sizeof(int), cudaMemcpyHostToDevice));
            forward_trunk(scratch_.d_tokens, 1, false, scratch_.final_hidden, nullptr, nullptr, SLOT);
            launch_linear_f32_out(scratch_.final_hidden, weights_.lm_head, scratch_.logits_f32, 1, main_stream_);
            launch_sample_token(scratch_.logits_f32, weights_.cfg.vocab_size,
                                params.temperature, params.top_p, params.min_p, params.greedy,
                                rng_step++, scratch_.d_sampled_tok, scratch_.d_sampled_prob, main_stream_);
            NC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, scratch_.d_sampled_tok, sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, main_stream_));
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            stats.generated_tokens++;
            if (!on_token(cur_tok) || is_stop(cur_tok)) break;
        } else {
            int32_t verify_window[4];
            verify_window[0] = cur_tok;
            int mtp_base_pos = st.mtp_pos;
            bool has_mxfp4_draft = (weights_.lm_head_draft.data != nullptr);
            bool use_stochastic_spec = (!params.greedy && params.temperature > 1e-6f &&
                                        (has_mxfp4_draft || weights_.pca_draft_head.enabled));

            for (int d = 0; d < mtp_k; ++d) {
                NC_CUDA_CHECK(cudaMemcpy(scratch_.d_tokens, &verify_window[d], sizeof(int), cudaMemcpyHostToDevice));
                forward_mtp_layer(scratch_.d_tokens, scratch_.mtp_hidden, 1,
                                  mtp_base_pos + d, scratch_.mtp_hidden, nullptr, nullptr, SLOT);

                float* d_probs_slot = use_stochastic_spec
                    ? (scratch_.mtp_draft_probs + static_cast<size_t>(d) * weights_.cfg.vocab_size)
                    : nullptr;
                if (has_mxfp4_draft) {
                    // Full-vocab MXFP4 draft LM head (428 MB -> ~1.5 ms/step on Spark, ~98% recall across all 262K tokens!)
                    launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head_draft, scratch_.logits_f32, 1, main_stream_);
                    launch_sample_token(scratch_.logits_f32, weights_.cfg.vocab_size,
                                        params.temperature, params.top_p, params.min_p, !use_stochastic_spec,
                                        rng_step++, scratch_.d_sampled_tok, nullptr, main_stream_, d_probs_slot);
                } else if (weights_.pca_draft_head.enabled) {
                    launch_pca_draft_lm_head(
                        scratch_.mtp_hidden, weights_.pca_draft_head, weights_.lm_head,
                        scratch_.pca_h_proj, scratch_.pca_approx,
                        scratch_.pca_short_ids, scratch_.pca_short_logits,
                        scratch_.d_sampled_tok, weights_.rt.pca_shortlist_k, main_stream_,
                        params.temperature, params.min_p, !use_stochastic_spec, rng_step++, d_probs_slot);
                } else {
                    launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head, scratch_.logits_f32, 1, main_stream_);
                    launch_sample_token(scratch_.logits_f32, weights_.cfg.vocab_size,
                                        1.0f, 1.0f, 0.0f, true, 0,
                                        scratch_.d_sampled_tok, nullptr, main_stream_);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(&verify_window[d + 1], scratch_.d_sampled_tok,
                                              sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            }

            int W = mtp_k + 1;
            int pos_before = st.cur_pos;
            NC_CUDA_CHECK(cudaMemcpy(scratch_.d_tokens, verify_window, W * sizeof(int), cudaMemcpyHostToDevice));
            forward_trunk(scratch_.d_tokens, W, true, scratch_.final_hidden, nullptr, nullptr, SLOT);
            launch_linear_f32_out(scratch_.final_hidden, weights_.lm_head, scratch_.logits_f32, W, main_stream_);

            int32_t target_toks[4];
            int32_t accepted_flags[4] = {0, 0, 0, 0};

            if (use_stochastic_spec) {
                for (int i = 0; i < mtp_k; ++i) {
                    launch_spec_verify_token(
                        scratch_.logits_f32 + static_cast<size_t>(i) * weights_.cfg.vocab_size,
                        scratch_.mtp_draft_probs + static_cast<size_t>(i) * weights_.cfg.vocab_size,
                        verify_window[i + 1], weights_.cfg.vocab_size,
                        params.temperature, params.min_p, rng_step++,
                        scratch_.d_spec_accepted + i, scratch_.d_sampled_tok + i, main_stream_);
                }
                launch_sample_token(
                    scratch_.logits_f32 + static_cast<size_t>(mtp_k) * weights_.cfg.vocab_size,
                    weights_.cfg.vocab_size, params.temperature, params.top_p, params.min_p, false,
                    rng_step++, scratch_.d_sampled_tok + mtp_k, scratch_.d_sampled_prob + mtp_k, main_stream_);
                NC_CUDA_CHECK(cudaMemcpyAsync(accepted_flags, scratch_.d_spec_accepted, mtp_k * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaMemcpyAsync(target_toks, scratch_.d_sampled_tok, W * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            } else {
                for (int i = 0; i < W; ++i) {
                    launch_sample_token(
                        scratch_.logits_f32 + static_cast<size_t>(i) * weights_.cfg.vocab_size,
                        weights_.cfg.vocab_size, params.temperature, params.top_p, params.min_p, params.greedy,
                        rng_step++, scratch_.d_sampled_tok + i, scratch_.d_sampled_prob + i, main_stream_);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(target_toks, scratch_.d_sampled_tok, W * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                for (int i = 0; i < mtp_k; ++i) {
                    accepted_flags[i] = (target_toks[i] == verify_window[i + 1]) ? 1 : 0;
                }
            }

            int accepted = 0;
            bool stopped = false;
            int last_commit_slot = 0;
            for (int i = 0; i < mtp_k; ++i) {
                if (accepted_flags[i]) {
                    accepted++;
                    last_commit_slot = i + 1;
                    stats.generated_tokens++;
                    if (!on_token(verify_window[i + 1]) || is_stop(verify_window[i + 1]) ||
                        stats.generated_tokens >= params.max_tokens) {
                        stopped = true;
                        break;
                    }
                } else {
                    last_commit_slot = i;
                    cur_tok = target_toks[i];
                    stats.generated_tokens++;
                    if (!on_token(cur_tok) || is_stop(cur_tok) ||
                        stats.generated_tokens >= params.max_tokens) {
                        stopped = true;
                    }
                    break;
                }
            }

            if (!stopped && accepted == mtp_k) {
                last_commit_slot = mtp_k;
                cur_tok = target_toks[mtp_k];
                stats.generated_tokens++;
                if (!on_token(cur_tok) || is_stop(cur_tok) ||
                    stats.generated_tokens >= params.max_tokens) {
                    stopped = true;
                }
            }

            stats.mtp_cycles++;
            stats.mtp_drafted += mtp_k;
            stats.mtp_accepted += accepted;

            // Rotate 5-slot GDP ring buffer to exact committed state (0 bytes copied!)
            commit_gdp_spec_snapshot(last_commit_slot, SLOT);
            // Exact invariant: st.mtp_pos == st.cur_pos - 1 ALWAYS!
            st.cur_pos = pos_before + last_commit_slot + 1;
            st.mtp_pos = mtp_base_pos + last_commit_slot + 1;

            NC_CUDA_CHECK(cudaMemcpyAsync(
                scratch_.mtp_hidden,
                scratch_.final_hidden + static_cast<size_t>(last_commit_slot) * weights_.cfg.dim,
                weights_.cfg.dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, main_stream_));

            if (stopped) break;
        }
    }

    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
    auto td1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return stats;
}

// ============================================================================
// Multi-Slot Continuous Batching Scheduler + Mistral Hybrid Prefix Cache
// + Adaptive MTP Cost-Model Gate + Zero-Cost Prompt/Prediction Copy-Drafter
// ============================================================================

namespace {

// Extract exact token spans for each multimodal image in prompt_ids
std::vector<ImageSpanKey> compute_image_spans(
    const std::vector<int>& prompt_ids,
    const std::vector<ImageInput>& images,
    const VisionConfig& vc)
{
    std::vector<ImageSpanKey> spans;
    if (images.empty()) return spans;
    spans.reserve(images.size());
    size_t scan = 0;
    for (const auto& img : images) {
        int n_m = ((img.height / vc.patch_size) / vc.spatial_merge_size) *
                  ((img.width  / vc.patch_size) / vc.spatial_merge_size);
        if (n_m <= 0) continue;
        int start_p = -1;
        int end_p   = -1;
        int found   = 0;
        while (scan < prompt_ids.size() && found < n_m) {
            if (prompt_ids[scan] == vc.image_token_id) {
                if (found == 0) start_p = static_cast<int>(scan);
                found++;
                if (found == n_m) end_p = static_cast<int>(scan) + 1;
            }
            scan++;
        }
        if (found == n_m && start_p >= 0 && end_p > start_p) {
            spans.push_back(ImageSpanKey{start_p, end_p, n_m, img.ensure_hash()});
        }
    }
    return spans;
}

// Check if a PrefixCheckpoint is an exact token + image-span prefix of an incoming request
bool checkpoint_matches(
    const PrefixCheckpoint& ckpt,
    const std::vector<int>& prompt_ids,
    const std::vector<ImageSpanKey>& incoming_spans,
    uint32_t expected_mode_tag)
{
    if (ckpt.numeric_mode_tag != expected_mode_tag) return false;
    if (ckpt.len <= 0 || ckpt.len > static_cast<int>(prompt_ids.size())) return false;
    if (static_cast<int>(ckpt.tokens.size()) != ckpt.len) return false;
    if (std::memcmp(ckpt.tokens.data(), prompt_ids.data(),
                    static_cast<size_t>(ckpt.len) * sizeof(int)) != 0) {
        return false;
    }
    std::vector<ImageSpanKey> prefix_spans;
    for (const auto& sp : incoming_spans) {
        if (sp.start_pos < ckpt.len) {
            if (sp.end_pos > ckpt.len) return false; // Image straddles checkpoint boundary
            prefix_spans.push_back(sp);
        }
    }
    return prefix_spans == ckpt.image_spans;
}

// Adaptive MTP draft depth (1..max_k) via measured GB10/Blackwell cost model:
//   step_ms(k) = c0 + k * d_row   (GB10: 30.0 + 5.8 * k; Pro 6000: 10.0 + 2.2 * k)
//   E[tok(k)]  = 1 + p + p^2 + ... + p^k
int choose_adaptive_mtp_depth(float p_ema, int max_k, bool is_spark, bool fast_pca_draft = false) {
    if (max_k <= 1) return max_k;
    // Calibrated from Step 0 GB10 timings:
    //   With fused PCA-64 draft + parallel 3-kernel verify: ~24.5 ms base + ~3.3 ms per draft (~0.7 ms MTP+PCA + ~2.6 ms MoE)
    //   With full MXFP4 draft: ~26.5 ms base + ~4.8 ms per draft
    const float c0 = is_spark ? (fast_pca_draft ? 24.5f : 26.5f) : (fast_pca_draft ? 8.0f : 9.5f);
    const float dr = is_spark ? (fast_pca_draft ?  3.3f :  4.8f) : (fast_pca_draft ? 1.2f : 1.9f);
    float p = std::max(0.05f, std::min(0.95f, p_ema));
    int best_k = 1;
    float best_tps = -1.0f;
    float etok = 1.0f;
    float p_pow = 1.0f;
    for (int k = 1; k <= max_k; ++k) {
        p_pow *= p;
        etok += p_pow;
        float tps = etok / (c0 + dr * static_cast<float>(k));
        if (tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

// MoE-aware TensorFold Roofline Multi-Stream Depth Allocator:
// Models shared dense weight pass + birthday-paradox 512-expert top-10 MoE unique-expert scaling
// + batched MTP drafting cost to choose optimal heterogeneous per-lane depths k_b in 0..max_k
// while staying inside the zero-dequant M <= 16 verify envelope!
struct LaneDepthInput {
    float p_ema       = 0.55f;
    float sw_ema[3]   = {0.54f, 0.30f, 0.17f}; // Round 3: exact Rao-Blackwellized per-depth survival s_w[1..3]
    int copy_k        = 0;     // >0 if CPU copy-draft matched (zero GPU draft cost!)
    int copy_match_len = 0;    // Match length (3..12) from hierarchical suffix copy
    int kv_headroom   = 3;     // max drafts that fit before max_seq_len
    bool mtp_synced   = true;
    int probe_counter = 0;     // periodic probe when depth dropped to 0 so p_ema stays fresh
    bool is_greedy    = false;
};

// Round 3 Bet 3.3: Wave-Balanced Empirical-Survival Allocator (Option A, Zero Extra Syncs!)
// Uses exact Rao-Blackwellized per-depth s_w[1..3], within-stream MoE locality (R_eff = B + 0.72*(R-B)),
// and wave-balance constraints (k>=1 for synced GPU lanes, max_gpu_k - min_gpu_k <= 1) to eliminate C=2..4 stragglers!
void allocate_multi_stream_depths_v3(
    const std::vector<LaneDepthInput>& in,
    int max_k,
    bool is_spark,
    bool can_use_pca,
    bool has_mxfp4_draft,
    int pca_max_b,
    int pca_rank,
    int pca_k,
    bool cache_only_mtp,
    std::vector<int>& out_k)
{
    const int B = static_cast<int>(in.size());
    out_k.assign(B, 0);
    if (B <= 0 || max_k <= 0) return;

    static const int max_packed_rows = []() {
        const char* e = std::getenv("NC_MAX_VERIFY_ROWS");
        int v = e ? std::atoi(e) : 32;
        return std::max(16, std::min(32, v));
    }();
    static const bool env_partial_buckets = []() {
        const char* e = std::getenv("NC_PARTIAL_SPEC_BUCKETS");
        return e ? (std::atoi(e) != 0) : true;
    }();
    const int k_hi = std::min(3, max_k);
    static const bool env_allow_k0 = []() {
        const char* e = std::getenv("NC_ALLOW_K0");
        return e ? (std::atoi(e) != 0) : true;
    }();
    static const bool env_force_k0 = []() {
        const char* e = std::getenv("NC_FORCE_K0");
        return e ? (std::atoi(e) != 0) : false;
    }();
    static const int env_partial_spec_max_b = []() {
        const char* e = std::getenv("NC_PARTIAL_SPEC_MAX_B");
        return e ? std::max(1, std::min(32, std::atoi(e))) : 28;
    }();
    // Round 9 W1A: Mandatory-row-first scheduling for C = 17..32 within R <= 32!
    // Preserves C=1..16 exact Round 8 policy while running C > env_partial_spec_max_b at K=0.
    if (env_force_k0 || B >= max_packed_rows || B > env_partial_spec_max_b) {
        return;
    }

    int cap[32] = {};
    int lo[32]  = {};
    for (int b = 0; b < B && b < 32; ++b) {
        if (in[b].copy_k > 0) {
            cap[b] = std::min({in[b].copy_k, k_hi, in[b].kv_headroom});
            lo[b]  = (B <= 4) ? cap[b] : 0; // C=1..4 preserve exact Round 6 copy-admit; C>=5 bounded by R<=16!
        } else if (in[b].mtp_synced) {
            cap[b] = std::min(k_hi, in[b].kv_headroom);
            // Keep k >= 1 for C=1..4 (preserving exact R6); allow k=0 for B >= 5 when NC_ALLOW_K0=1!
            lo[b]  = (B <= 4 && cap[b] >= 1) ? 1 : ((!env_allow_k0 && B <= 8 && cap[b] >= 1) ? 1 : 0);
        } else {
            cap[b] = 0;
            lo[b]  = 0;
        }
    }

    // B <= 4 retains exact Round 6 calibrated roofline; B >= 5 uses live STEP_PROF GB10 calibration
    // (accounts for per-lane GDP state R+W + empirical MoE U/L scaling across 5..16 concurrent streams).
    const double c_dense   = is_spark ? ((B >= 5) ? (26.0 + 0.25 * static_cast<double>(B)) : 21.0) : 4.8;
    const double c_exp     = is_spark ? ((B >= 5) ? 0.44 : 0.39) : 0.085;
    const double c_verify  = is_spark ? 0.015 : 0.008;
    const double c_catchup = is_spark ? (cache_only_mtp ? 0.11 : 0.55) : (cache_only_mtp ? 0.05 : 0.22);

    auto draft_depth_ms = [&](int B_d) -> double {
        if (B_d <= 0) return 0.0;
        bool pca_d = can_use_pca && (B_d <= pca_max_b || !has_mxfp4_draft);
        if (is_spark) {
            double mtp_ms = 0.42 + 0.07 * static_cast<double>(B_d);
            double head_ms = 0.0;
            if (pca_d) {
                int chunks = (B_d + 3) / 4;
                double base = (pca_rank >= 128) ? 0.16 : 0.10;
                double rerank = (pca_k <= 2048) ? 0.065 : 0.125;
                head_ms = static_cast<double>(chunks) * base + rerank * (0.75 + 0.25 * static_cast<double>(B_d));
            } else {
                head_ms = 1.56 + 0.12 * static_cast<double>(B_d);
            }
            return mtp_ms + head_ms;
        } else {
            double mtp_ms = 0.16 + 0.02 * static_cast<double>(B_d);
            double head_ms = pca_d ? (0.09 + 0.015 * B_d) : (0.28 + 0.03 * B_d);
            return mtp_ms + head_ms;
        }
    };

    auto lane_expected_commits = [&](int b, int k, double& p_all_acc_out) -> double {
        if (k <= 0) {
            p_all_acc_out = 1.0;
            return 1.0;
        }
        if (in[b].copy_k > 0) {
            double p_copy = (in[b].copy_match_len >= 6) ? 0.84 :
                            ((in[b].copy_match_len >= 4) ? 0.76 : (in[b].is_greedy ? 0.74 : 0.62));
            double e = 1.0, surv = 1.0;
            for (int d = 0; d < k; ++d) {
                surv *= p_copy;
                e += surv;
            }
            p_all_acc_out = surv;
            return e;
        }
        // Monotone empirical per-depth survival from exact Rao-Blackwellized s_w[1..3]!
        double e = 1.0;
        double prev_s = 1.0;
        for (int d = 0; d < k; ++d) {
            double sd = std::max(0.03, std::min(prev_s, static_cast<double>(in[b].sw_ema[d])));
            e += sd;
            prev_s = sd;
        }
        p_all_acc_out = prev_s;
        return e;
    };

    double best_score = -1.0;
    int best_ks[32] = {};
    int cur_ks[32] = {};

    auto eval_and_update = [&]() {
        int R = 0;
        int bd[3] = {0, 0, 0};
        int min_gpu_k = 99, max_gpu_k = -1;
        double etok = 0.0;
        double min_e = 1e9;
        double p_no_catchup = 1.0;

        for (int b = 0; b < B; ++b) {
            int k = cur_ks[b];
            R += (k + 1);
            if (R > max_packed_rows) return;
            if (in[b].copy_k == 0 && cap[b] > 0) {
                if (k < min_gpu_k) min_gpu_k = k;
                if (k > max_gpu_k) max_gpu_k = k;
                for (int d = 0; d < k; ++d) bd[d]++;
            }
            double p_all = 0.0;
            double eb = lane_expected_commits(b, k, p_all);
            etok += eb;
            if (eb < min_e) min_e = eb;
            if (in[b].mtp_synced) {
                double p_cu = (in[b].copy_k > 0 || k == 0) ? 1.0 : p_all;
                p_no_catchup *= (1.0 - p_cu);
            }
        }
        // Wave-balance constraint for B <= 8; relaxed for B >= 9 mixed K=0/K=1!
        if (B <= 8 && max_gpu_k >= 0 && (max_gpu_k - min_gpu_k) > 1) return;

        // Locality-calibrated MoE unique experts (calibrated against Round 4/7/8 GPU uniq28L telemetry!)
        static const double env_r_base = []() {
            const char* e = std::getenv("NC_ALLOC_R_BASE");
            return e ? std::atof(e) : -1.0;
        }();
        static const double env_r_extra = []() {
            const char* e = std::getenv("NC_ALLOC_R_EXTRA");
            return e ? std::atof(e) : -1.0;
        }();
        const double rb = (env_r_base  > 0.0) ? env_r_base  : ((B >= 5) ? 0.78 : 0.85);
        const double re = (env_r_extra > 0.0) ? env_r_extra : ((B >= 5) ? 0.58 : 0.60);
        double r_eff = rb * static_cast<double>(B) + re * static_cast<double>(R - B);
        double e_uniq = 512.0 * (1.0 - std::pow(502.0 / 512.0, r_eff));
        // Account for M_TILES=2 (+1.2 ms measured W1B dense step at R > 16)
        double extra_dense_r32 = (is_spark && R > 16) ? 1.2 : 0.0;
        double t_ms = c_dense + extra_dense_r32 + c_exp * e_uniq + c_verify * static_cast<double>(R)
                    + draft_depth_ms(bd[0]) + draft_depth_ms(bd[1]) + draft_depth_ms(bd[2])
                    + c_catchup * (1.0 - p_no_catchup);

        // Blend total throughput with wave-completion makespan (C=2..8 keeps wave lockstep; C>=9 aggregate throughput!)
        double eff_tok = (B > 1 && B <= 8) ? (0.65 * etok + 0.35 * (static_cast<double>(B) * min_e)) : etok;
        double score = eff_tok / t_ms;
        // Require a modest +2% margin over K=0 before activating R>16 speculation at B>=12 (hysteresis/stability)
        if (B >= 12 && R > B) score *= 0.98;
        if (score > best_score) {
            best_score = score;
            for (int b = 0; b < B; ++b) best_ks[b] = cur_ks[b];
        }
    };

    if (B <= 4) {
        int l0 = lo[0], c0 = cap[0];
        int l1 = (B > 1) ? lo[1] : 0, c1 = (B > 1) ? cap[1] : 0;
        int l2 = (B > 2) ? lo[2] : 0, c2 = (B > 2) ? cap[2] : 0;
        int l3 = (B > 3) ? lo[3] : 0, c3 = (B > 3) ? cap[3] : 0;
        for (int k0 = l0; k0 <= c0; ++k0) {
            cur_ks[0] = k0;
            for (int k1 = l1; k1 <= c1; ++k1) {
                cur_ks[1] = k1;
                for (int k2 = l2; k2 <= c2; ++k2) {
                    cur_ks[2] = k2;
                    for (int k3 = l3; k3 <= c3; ++k3) {
                        cur_ks[3] = k3;
                        eval_and_update();
                    }
                }
            }
        }
    } else {
        // Round 8 W2A: Bounded multi-candidate allocator for B = 5..16 inside R <= max_packed_rows (32)!
        // For B >= 9 with env_partial_buckets=1, step extra rows by 4 (aligned with 4-lane PCA-256 chunks
        // and keeping CUDA Graph count tiny: e.g. R in {16, 20, 24, 28, 32} at C=16!).
        const int budget = max_packed_rows - B;
        for (int k = (env_allow_k0 ? 0 : 1); k <= k_hi; ++k) {
            int r_sum = 0;
            for (int b = 0; b < B; ++b) {
                cur_ks[b] = std::min(k, cap[b]);
                r_sum += cur_ks[b] + 1;
            }
            if (r_sum <= max_packed_rows) eval_and_update();
        }
        std::vector<int> order(B);
        for (int b = 0; b < B; ++b) order[b] = b;
        auto lane_rank_d0 = [&](int b) -> double {
            if (cap[b] <= 0) return -1.0;
            if (in[b].copy_k > 0) return 2.0 + 0.05 * static_cast<double>(in[b].copy_match_len);
            double boost = (in[b].probe_counter >= 16) ? 0.15 : 0.0;
            return static_cast<double>(in[b].sw_ema[0]) + boost;
        };
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return lane_rank_d0(a) > lane_rank_d0(b);
        });
        const int step = (B >= 9 && env_partial_buckets) ? 4 : 1;
        for (int extra = 0; extra <= budget; extra += step) {
            for (int b = 0; b < B; ++b) cur_ks[b] = 0;
            int rem = extra;
            for (int idx = 0; idx < B && rem > 0; ++idx) {
                int b = order[idx];
                if (cap[b] >= 1) {
                    cur_ks[b] = 1;
                    rem--;
                }
            }
            for (int idx = 0; idx < B && rem > 0; ++idx) {
                int b = order[idx];
                if (cap[b] >= 2) {
                    cur_ks[b] = 2;
                    rem--;
                }
            }
            eval_and_update();
        }
    }

    if (best_score < 0.0) {
        int rem = max_packed_rows - B;
        for (int b = 0; b < B; ++b) {
            int k = std::min(cap[b], rem);
            out_k[b] = k;
            rem -= k;
        }
        return;
    }
    for (int b = 0; b < B; ++b) out_k[b] = best_ks[b];
}

// Round 2 Step 2.4: Exact 256-vector (<= 4^C) multi-stream depth allocator with per-depth B_d head cost
// (PCA vs lm_head_draft), cache-only MTP catch-up cost, and calibrated GB10/Pro6000 roofline!
void allocate_multi_stream_depths_v2(
    const std::vector<LaneDepthInput>& in,
    int max_k,
    bool is_spark,
    bool can_use_pca,
    bool has_mxfp4_draft,
    int pca_max_b,
    int pca_rank,
    int pca_k,
    bool cache_only_mtp,
    std::vector<int>& out_k)
{
    const int B = static_cast<int>(in.size());
    out_k.assign(B, 0);
    if (B <= 0 || max_k <= 0) return;

    constexpr int MAX_PACKED_ROWS = 32;
    const int k_hi = std::min(3, max_k);

    int cap[32] = {};
    for (int b = 0; b < B && b < 32; ++b) {
        if (in[b].copy_k > 0) {
            cap[b] = std::min({in[b].copy_k, k_hi, in[b].kv_headroom});
        } else if (in[b].mtp_synced) {
            cap[b] = std::min(k_hi, in[b].kv_headroom);
        } else {
            cap[b] = 0;
        }
    }

    // Calibrated GB10 (245 GB/s) & RTX PRO 6000 (1800 GB/s) step latency model (ms)
    const double c_dense   = is_spark ? 21.0  : 4.5;
    const double c_exp     = is_spark ? 0.39  : 0.08;
    const double c_verify  = is_spark ? 0.015 : 0.008;
    const double c_catchup = is_spark ? (cache_only_mtp ? 0.11 : 0.55) : (cache_only_mtp ? 0.05 : 0.22);

    auto draft_depth_ms = [&](int B_d) -> double {
        if (B_d <= 0) return 0.0;
        bool pca_d = can_use_pca && (B_d <= pca_max_b || !has_mxfp4_draft);
        if (is_spark) {
            double mtp_ms = 0.42 + 0.07 * static_cast<double>(B_d);
            double head_ms = 0.0;
            if (pca_d) {
                double base = (pca_rank >= 128) ? 0.16 : 0.10;
                double rerank = (pca_k <= 2048) ? 0.065 : 0.125;
                head_ms = base + rerank * (0.75 + 0.25 * static_cast<double>(B_d));
            } else {
                head_ms = 1.56 + 0.12 * static_cast<double>(B_d);
            }
            return mtp_ms + head_ms;
        } else {
            double mtp_ms = 0.16 + 0.02 * static_cast<double>(B_d);
            double head_ms = pca_d ? (0.09 + 0.015 * B_d) : (0.28 + 0.03 * B_d);
            return mtp_ms + head_ms;
        }
    };

    // Depth-calibrated expected commits: depth-0 has highest survival, deeper slots decay slightly faster
    auto lane_expected_commits = [&](int b, int k, double& p_all_acc_out) -> double {
        if (k <= 0) {
            p_all_acc_out = 1.0;
            return 1.0;
        }
        double p0 = (in[b].copy_k > 0)
            ? (in[b].is_greedy ? 0.82 : 0.68)
            : std::max(0.05, std::min(0.95, static_cast<double>(in[b].p_ema)));
        // Slight depth decay on GPU MTP (0.96x per additional depth); copy drafts stay flat
        double decay = (in[b].copy_k > 0) ? 1.0 : 0.96;
        double e = 1.0;
        double surv = 1.0;
        for (int d = 0; d < k; ++d) {
            double pd = std::max(0.03, std::min(0.96, p0 * std::pow(decay, static_cast<double>(d))));
            surv *= pd;
            e += surv;
        }
        p_all_acc_out = surv;
        return e;
    };

    double best_score = -1.0;
    int best_ks[32] = {};
    int cur_ks[32] = {};

    auto eval_and_update = [&]() {
        int R = 0;
        int bd[3] = {0, 0, 0};
        double etok = 0.0;
        double p_no_catchup = 1.0;

        for (int b = 0; b < B; ++b) {
            int k = cur_ks[b];
            R += (k + 1);
            if (R > MAX_PACKED_ROWS) return;
            if (in[b].copy_k == 0) {
                for (int d = 0; d < k; ++d) bd[d]++;
            }
            double p_all = 0.0;
            etok += lane_expected_commits(b, k, p_all);
            if (in[b].mtp_synced) {
                double p_cu = (in[b].copy_k > 0 || k == 0) ? 1.0 : p_all;
                p_no_catchup *= (1.0 - p_cu);
            }
        }

        double e_uniq = 512.0 * (1.0 - std::pow(502.0 / 512.0, static_cast<double>(R)));
        double t_ms = c_dense + c_exp * e_uniq + c_verify * static_cast<double>(R)
                    + draft_depth_ms(bd[0]) + draft_depth_ms(bd[1]) + draft_depth_ms(bd[2])
                    + c_catchup * (1.0 - p_no_catchup);

        double score = etok / t_ms;
        if (score > best_score) {
            best_score = score;
            for (int b = 0; b < B; ++b) best_ks[b] = cur_ks[b];
        }
    };

    // Exact exhaustive enumeration over all feasible depth vectors (<= 4^4 = 256 for B <= 4)
    if (B <= 4) {
        int c0 = cap[0];
        int c1 = (B > 1) ? cap[1] : 0;
        int c2 = (B > 2) ? cap[2] : 0;
        int c3 = (B > 3) ? cap[3] : 0;
        for (int k0 = 0; k0 <= c0; ++k0) {
            cur_ks[0] = k0;
            for (int k1 = 0; k1 <= c1; ++k1) {
                cur_ks[1] = k1;
                for (int k2 = 0; k2 <= c2; ++k2) {
                    cur_ks[2] = k2;
                    for (int k3 = 0; k3 <= c3; ++k3) {
                        cur_ks[3] = k3;
                        eval_and_update();
                    }
                }
            }
        }
    } else {
        // Fallback for B > 4: uniform sweep
        for (int k = 0; k <= k_hi; ++k) {
            for (int b = 0; b < B; ++b) cur_ks[b] = std::min(k, cap[b]);
            eval_and_update();
        }
    }

    int used_rows = 0;
    for (int b = 0; b < B; ++b) {
        out_k[b] = best_ks[b];
        used_rows += out_k[b] + 1;
    }

    // Periodic liveness probe: if a synced lane sat at k=0 for 6 rounds, probe k=1 to refresh p_ema!
    for (int b = 0; b < B && used_rows < MAX_PACKED_ROWS; ++b) {
        if (in[b].copy_k == 0 && in[b].mtp_synced && out_k[b] == 0 &&
            in[b].kv_headroom >= 1 && in[b].probe_counter >= 6) {
            out_k[b] = 1;
            used_rows++;
        }
    }
}

void allocate_multi_stream_depths(
    const std::vector<LaneDepthInput>& in,
    int max_k,
    bool is_spark,
    bool fast_pca_draft,
    std::vector<int>& out_k)
{
    const int B = static_cast<int>(in.size());
    out_k.assign(B, 0);
    if (B <= 0 || max_k <= 0) return;

    // Single-stream case: always keep k >= 1 so EMA continuously observes acceptance
    if (B == 1) {
        if (in[0].copy_k > 0) {
            out_k[0] = std::min(in[0].copy_k, std::min(max_k, in[0].kv_headroom));
        } else if (in[0].mtp_synced && in[0].kv_headroom >= 1) {
            out_k[0] = std::min(choose_adaptive_mtp_depth(in[0].p_ema, max_k, is_spark, fast_pca_draft), in[0].kv_headroom);
        }
        return;
    }

    constexpr int MAX_PACKED_ROWS = 16;
    // Calibrated for BK=128/256 TC GEMVs + zero-sync MoE dedup + P0.1 parallel verify + P0.2 fused PCA-64!
    const double c_dense = is_spark ? 21.0 : 7.5;
    const double c_exp   = is_spark ? 0.39 : 0.14;
    const double c_draft = is_spark ? (fast_pca_draft ? 0.78 : 2.30) : (fast_pca_draft ? 0.30 : 0.85);

    auto step_ms = [&](int R, int max_gpu_k) -> double {
        double e_uniq = 512.0 * (1.0 - std::pow(502.0 / 512.0, static_cast<double>(R)));
        return c_dense + c_exp * e_uniq + c_draft * static_cast<double>(max_gpu_k);
    };

    auto eval_tps = [&](const std::vector<int>& ks) -> double {
        int R = 0;
        int max_gpu_k = 0;
        double etok = 0.0;
        for (int b = 0; b < B; ++b) {
            int k = ks[b];
            R += (k + 1);
            if (in[b].copy_k == 0 && k > max_gpu_k) max_gpu_k = k;
            double p = (in[b].copy_k > 0) ? 0.85 : std::max(0.05, std::min(0.95, static_cast<double>(in[b].p_ema)));
            double e = 1.0, pp = 1.0;
            for (int d = 0; d < k; ++d) { pp *= p; e += pp; }
            etok += e;
        }
        return etok / step_ms(R, max_gpu_k);
    };

    int used_rows = B;
    // 1. Admit zero-cost CPU copy-drafts first (highest ROI: 0 GPU draft cost!)
    for (int b = 0; b < B; ++b) {
        if (in[b].copy_k > 0 && in[b].kv_headroom > 0) {
            int cap = std::min({in[b].copy_k, max_k, in[b].kv_headroom, MAX_PACKED_ROWS - used_rows});
            if (cap > 0) {
                out_k[b] = cap;
                used_rows += cap;
            }
        }
    }

    // 2. Greedy roofline marginal-gain allocation across GPU-drafting lanes:
    //    Also test simultaneous +1 across all eligible lanes at each depth level d = 1..max_k
    //    because shared batched MTP drafting amortizes c_draft across all lanes at the same depth!
    double cur_tps = eval_tps(out_k);

    while (used_rows < MAX_PACKED_ROWS) {
        // Candidate A: add +1 draft to the single best eligible lane
        int best_single = -1;
        double best_single_tps = cur_tps;
        for (int b = 0; b < B; ++b) {
            if (in[b].copy_k > 0 || !in[b].mtp_synced) continue;
            int cap = std::min(max_k, in[b].kv_headroom);
            if (out_k[b] >= cap) continue;
            out_k[b]++;
            double t = eval_tps(out_k);
            out_k[b]--;
            if (t > best_single_tps) {
                best_single_tps = t;
                best_single = b;
            }
        }

        // Candidate B: raise ALL eligible lanes currently at the minimum GPU depth together by +1
        // (crucial because the first lane to cross depth d pays the full shared c_draft(d)!)
        int cur_max_gpu_k = 0;
        for (int b = 0; b < B; ++b) {
            if (in[b].copy_k == 0 && out_k[b] > cur_max_gpu_k) cur_max_gpu_k = out_k[b];
        }
        std::vector<int> wave = out_k;
        int wave_added = 0;
        // Sort eligible lanes descending by marginal gain p^(k+1)
        std::vector<int> order;
        for (int b = 0; b < B; ++b) {
            if (in[b].copy_k > 0 || !in[b].mtp_synced) continue;
            if (wave[b] <= cur_max_gpu_k && wave[b] < std::min(max_k, in[b].kv_headroom)) {
                order.push_back(b);
            }
        }
        std::sort(order.begin(), order.end(), [&](int a, int c) {
            return std::pow(in[a].p_ema, wave[a] + 1) > std::pow(in[c].p_ema, wave[c] + 1);
        });
        for (int b : order) {
            if (used_rows + wave_added >= MAX_PACKED_ROWS) break;
            wave[b]++;
            wave_added++;
        }
        double wave_tps = (wave_added > 1) ? eval_tps(wave) : -1.0;

        if (wave_tps > best_single_tps && wave_tps > cur_tps) {
            out_k = std::move(wave);
            used_rows += wave_added;
            cur_tps = wave_tps;
        } else if (best_single >= 0) {
            out_k[best_single]++;
            used_rows++;
            cur_tps = best_single_tps;
        } else {
            break;
        }
    }

    // 3. Periodic liveness probe: if a synced lane sat at k=0 for 6 rounds, probe k=1 to refresh p_ema!
    for (int b = 0; b < B && used_rows < MAX_PACKED_ROWS; ++b) {
        if (in[b].copy_k == 0 && in[b].mtp_synced && out_k[b] == 0 &&
            in[b].kv_headroom >= 1 && in[b].probe_counter >= 6) {
            out_k[b] = 1;
            used_rows++;
        }
    }
}

// Round 3 Bet 3.2: Hierarchical Suffix Copy Drafter ({12, 8, 6, 4, 3}) with Match-Class Backoff!
// Single backwards scan over bounded 32K history (<10 us CPU p95): picks longest suffix match (tie-break: most recent),
// stops immediately on >=8-token match, and separates ambiguous 3-gram cooldown from high-confidence >=4-gram matches!
int try_copy_draft_hierarchical(
    const std::vector<int>& prediction_ids,
    size_t& pred_cursor,
    const std::vector<int>& committed_tokens,
    int cur_tok,
    int max_k,
    bool allow_short_3gram,
    bool allow_long_copy,
    int32_t* out_drafts,
    int& out_match_len)
{
    out_match_len = 0;
    if (max_k <= 0 || committed_tokens.size() < 2) return 0;
    if (!allow_short_3gram && !allow_long_copy) return 0;

    const size_t n = committed_tokens.size();
    const int t0 = committed_tokens[n - 2];
    const int t1 = committed_tokens[n - 1];
    const int t2 = cur_tok;

    // 1. Check OpenAI "prediction" buffer first (cursor-accelerated, longest suffix match up to 12)
    if (prediction_ids.size() >= 4) {
        size_t pn = prediction_ids.size();
        auto match_in_pred = [&](size_t start, size_t end) -> int {
            int best_mlen = 0;
            size_t best_i = 0;
            for (size_t i = start; i + 3 < end; ++i) {
                if (prediction_ids[i] == t0 && prediction_ids[i + 1] == t1 && prediction_ids[i + 2] == t2) {
                    int mlen = 3;
                    while (mlen < 12 && i >= static_cast<size_t>(mlen - 2) &&
                           n >= static_cast<size_t>(mlen) &&
                           prediction_ids[i - (mlen - 2)] == committed_tokens[n - mlen]) {
                        mlen++;
                    }
                    bool ok = (mlen >= 4) ? allow_long_copy : allow_short_3gram;
                    if (ok && mlen > best_mlen) {
                        best_mlen = mlen;
                        best_i = i;
                        if (mlen >= 8) break;
                    }
                }
            }
            if (best_mlen > 0) {
                int k = std::min(max_k, static_cast<int>(pn - (best_i + 3)));
                for (int d = 0; d < k; ++d) out_drafts[d] = prediction_ids[best_i + 3 + d];
                pred_cursor = best_i + 1;
                out_match_len = best_mlen;
                return k;
            }
            return 0;
        };
        if (pred_cursor < pn) {
            int k = match_in_pred(pred_cursor, pn);
            if (k > 0) return k;
        }
        int k = match_in_pred(0, std::min(pred_cursor + 3, pn));
        if (k > 0) return k;
    }

    // 2. Single backwards pass over bounded 32K committed history: prefer longest match (12, 8, 6, 4, 3), tie-break recency!
    if (n >= 5) {
        size_t min_i = (n > 32768) ? (n - 32768) : 0;
        int best_mlen = 0;
        size_t best_i = 0;
        for (size_t i = n - 3; i > min_i; ) {
            --i;
            if (committed_tokens[i + 2] == t2 &&
                committed_tokens[i + 1] == t1 &&
                committed_tokens[i]     == t0) {
                int mlen = 3;
                while (mlen < 12 && i >= static_cast<size_t>(mlen - 2) &&
                       n >= static_cast<size_t>(mlen) &&
                       committed_tokens[i - (mlen - 2)] == committed_tokens[n - mlen]) {
                    mlen++;
                }
                bool ok = (mlen >= 4) ? allow_long_copy : allow_short_3gram;
                if (ok && mlen > best_mlen) {
                    best_mlen = mlen;
                    best_i = i;
                    if (mlen >= 8) break; // Early-exit on strong unique >=8-gram match!
                }
            }
        }
        if (best_mlen > 0) {
            int avail = static_cast<int>(n - (best_i + 3));
            if (avail >= 1) {
                int k = std::min(max_k, avail);
                for (int d = 0; d < k; ++d) out_drafts[d] = committed_tokens[best_i + 3 + d];
                out_match_len = best_mlen;
                return k;
            }
        }
    }
    return 0;
}

// Legacy 3-gram lookahead drafter (retained for NC_HIER_COPY=0 A/B comparison)
int try_copy_draft_3gram(
    const std::vector<int>& prediction_ids,
    size_t& pred_cursor,
    const std::vector<int>& committed_tokens,
    int cur_tok,
    int max_k,
    int32_t* out_drafts)
{
    if (max_k <= 0 || committed_tokens.size() < 2) return 0;
    int t0 = committed_tokens[committed_tokens.size() - 2];
    int t1 = committed_tokens[committed_tokens.size() - 1];
    int t2 = cur_tok;

    // 1. Check OpenAI "prediction" buffer first (cursor-accelerated for fast sequential edits!)
    if (prediction_ids.size() >= 4) {
        size_t n = prediction_ids.size();
        auto match_in_pred = [&](size_t start, size_t end) -> int {
            for (size_t i = start; i + 3 < end; ++i) {
                if (prediction_ids[i] == t0 && prediction_ids[i + 1] == t1 && prediction_ids[i + 2] == t2) {
                    int k = std::min(max_k, static_cast<int>(n - (i + 3)));
                    for (int d = 0; d < k; ++d) out_drafts[d] = prediction_ids[i + 3 + d];
                    pred_cursor = i + 1;
                    return k;
                }
            }
            return 0;
        };
        if (pred_cursor < n) {
            int k = match_in_pred(pred_cursor, n);
            if (k > 0) return k;
        }
        int k = match_in_pred(0, std::min(pred_cursor + 3, n));
        if (k > 0) return k;
    }

    // 2. Search backwards in committed prompt + generated history (bounded window for <10 us CPU lookup)
    size_t n = committed_tokens.size();
    if (n >= 5) {
        size_t min_i = (n > 32768) ? (n - 32768) : 0;
        // Stop at n - 3 so we don't match the current tail itself
        for (size_t i = n - 3; i > min_i; ) {
            --i;
            if (committed_tokens[i] == t0 &&
                committed_tokens[i + 1] == t1 &&
                committed_tokens[i + 2] == t2) {
                int avail = static_cast<int>(n - (i + 3));
                if (avail >= 1) {
                    int k = std::min(max_k, avail);
                    for (int d = 0; d < k; ++d) out_drafts[d] = committed_tokens[i + 3 + d];
                    return k;
                }
            }
        }
    }
    return 0;
}

} // namespace

EngineMetricsSnapshot NemoChonkEngine::metrics_snapshot() const {
    EngineMetricsSnapshot m;
    m.max_slots               = static_cast<int>(slots_.size());
    m.active_sessions         = active_sessions_.load(std::memory_order_relaxed);
    m.pending_requests        = pending_requests_.load(std::memory_order_relaxed);
    m.max_seq_len             = weights_.rt.max_seq_len;
    m.kv_used_tokens          = kv_used_tokens_.load(std::memory_order_relaxed);
    m.kv_paged                = paged_kv_enabled_;
    m.kv_total_pages          = paged_kv_enabled_ ? kv_pool_.page_capacity : 0;
    m.kv_used_pages           = paged_kv_enabled_ ? static_cast<int>(m.kv_used_tokens / KV_PAGE_TOKENS) : 0;
    m.kv_capacity_tokens      = paged_kv_enabled_
        ? (static_cast<int64_t>(kv_pool_.page_capacity) * KV_PAGE_TOKENS)
        : (static_cast<int64_t>(m.max_slots) * m.max_seq_len);
    m.prompt_tokens_total     = prompt_tokens_total_.load(std::memory_order_relaxed);
    m.cached_tokens_total     = cached_tokens_total_.load(std::memory_order_relaxed);
    m.generation_tokens_total = generation_tokens_total_.load(std::memory_order_relaxed);
    m.prefix_cache_hits       = prefix_cache_hits_.load(std::memory_order_relaxed);
    m.prefix_cache_queries    = prefix_cache_queries_.load(std::memory_order_relaxed);
    m.mtp_drafted_total       = mtp_drafted_total_.load(std::memory_order_relaxed);
    m.mtp_accepted_total      = mtp_accepted_total_.load(std::memory_order_relaxed);
    m.copy_draft_accepted     = copy_draft_accepted_total_.load(std::memory_order_relaxed);
    return m;
}

void NemoChonkEngine::enqueue_request(ConcurrentRequest req) {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        pending_queue_.push_back(std::move(req));
        pending_requests_.store(static_cast<int>(pending_queue_.size()), std::memory_order_relaxed);
    }
    queue_cv_.notify_one();
}

void NemoChonkEngine::run_concurrent_scheduler(std::atomic<bool>& stop_flag) {
    struct ActiveSession {
        int slot_id = -1;
        ConcurrentRequest req;
        GenerationStats stats;
        std::chrono::steady_clock::time_point t_prefill_start;
        std::chrono::steady_clock::time_point t_decode_start;
        int prefill_pos = 0;
        int32_t cur_tok = 0;
        uint64_t rng_step = 42;
        bool prefill_done = false;
        bool mtp_synced   = false;
        bool restored_exact_prompt = false;

        // Per-session prefix & adaptive speculative decoding state
        std::vector<int> committed_tokens;
        std::vector<ImageSpanKey> image_spans;
        float mtp_p_ema          = 0.55f;
        float sw_ema[3]          = {0.54f, 0.30f, 0.17f}; // Round 3: Rao-Blackwellized per-depth survival s_w[1..3]
        int copy_miss_streak     = 0;
        int copy_cooldown        = 0;
        int copy_long_miss       = 0; // Round 3 Bet 3.2: independent cooldown for >=4-gram matches
        int copy_long_cooldown   = 0;
        int plain_probe_count    = 0;
        size_t pred_cursor       = 0;

        __nv_bfloat16* d_mtp_hidden     = nullptr; // [dim] (points into scratch_.slot_mtp_hidden)
        __nv_bfloat16* d_prev_chunk_h   = nullptr; // [dim] (points into scratch_.slot_prev_chunk_h)
        __nv_bfloat16* d_all_img_embeds = nullptr;
        int* d_img_embed_idx_full       = nullptr;
        bool owns_img_embeds            = false;
        bool owns_img_idx               = false;

        // Round 9 W1B: Resumable VisionCursor pending metadata (zero admission cudaMalloc!)
        std::vector<size_t> uncached_img_indices;
        int total_new_img_tokens        = 0;
        int vision_cached_boundary      = 0;
        bool vision_pending             = false;

        ~ActiveSession() {
            if (owns_img_embeds && d_all_img_embeds) cudaFree(d_all_img_embeds);
            if (owns_img_idx && d_img_embed_idx_full) cudaFree(d_img_embed_idx_full);
        }

        bool is_stop(int tok) const {
            if (tok == 2) return true;
            for (int s : req.params.stop_token_ids) {
                if (tok == s) return true;
            }
            return false;
        }
    };

    const int num_slots = static_cast<int>(slots_.size());
    const int max_mtp_k = std::min(3, std::max(0, weights_.rt.mtp_steps));
    std::vector<std::unique_ptr<ActiveSession>> active(num_slots);
    uint64_t lru_clock = 1;

    auto update_kv_gauge = [&]() {
        if (paged_kv_enabled_) {
            int64_t used = static_cast<int64_t>(kv_pool_.used_page_count()) * KV_PAGE_TOKENS;
            kv_used_tokens_.store(used, std::memory_order_relaxed);
            return;
        }
        int64_t used = 0;
        for (int i = 0; i < num_slots; ++i) {
            if (active[i]) {
                used += slots_[i].cur_pos;
            } else {
                used += std::max(slots_[i].prompt_ckpt.len, slots_[i].gen_ckpt.len);
            }
        }
        kv_used_tokens_.store(used, std::memory_order_relaxed);
    };

    struct ActivePrefillCursor {
        bool active = false;
        int slot_id = -1;
        int pos     = 0;
        int cur_len = 0;
        int next_block = 0;
        double ema_block_ms = 9.0;
    } pf_cursor;

    struct ActiveVisionCursor {
        bool active = false;
        int slot_id = -1;
        size_t img_list_pos = 0;
        int embed_offset = 0;
        VisionEncodeCursor cur{};
    } vis_cursor;

    int vision_slab_owner_slot = -1;
    int vision_idx_owner_slot  = -1;
    double adm_credit_ms       = 0.0;

    auto release_session_vision_bufs = [&](int s, ActiveSession& sess) {
        if (sess.d_all_img_embeds) {
            if (sess.owns_img_embeds) {
                cudaFree(sess.d_all_img_embeds);
            } else if (vision_slab_owner_slot == s) {
                vision_slab_owner_slot = -1;
            }
            sess.d_all_img_embeds = nullptr;
            sess.owns_img_embeds  = false;
        }
        if (sess.d_img_embed_idx_full) {
            if (sess.owns_img_idx) {
                cudaFree(sess.d_img_embed_idx_full);
            } else if (vision_idx_owner_slot == s) {
                vision_idx_owner_slot = -1;
            }
            sess.d_img_embed_idx_full = nullptr;
            sess.owns_img_idx         = false;
        }
    };

    auto finish_session = [&](int s) {
        if (!active[s]) return;
        auto& sess = *active[s];
        auto& st   = slots_[s];

        if (pf_cursor.active && pf_cursor.slot_id == s) {
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            pf_cursor = {};
            st.reset(main_stream_);
        }
        if (vis_cursor.active && vis_cursor.slot_id == s) {
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            vis_cursor = {};
        }
        release_session_vision_bufs(s, sess);

        // Save end-of-generation hybrid checkpoint so multi-turn/completion continuations get ~99.9% cache hit!
        if (sess.prefill_done && sess.d_mtp_hidden &&
            static_cast<int>(sess.committed_tokens.size()) == st.cur_pos &&
            st.cur_pos > sess.stats.prompt_tokens)
        {
            flush_gdp_pending(s);
            if (paged_kv_enabled_) {
                publish_global_prefix(s, sess.committed_tokens, sess.image_spans,
                                      sess.d_mtp_hidden, sess.mtp_synced, false,
                                      lru_clock++, main_stream_);
            } else if (st.cur_pos > st.prompt_ckpt.len) {
                st.save_checkpoint(st.gen_ckpt, sess.committed_tokens, sess.image_spans,
                                   sess.d_mtp_hidden, sess.mtp_synced, weights_.cfg.dim, main_stream_,
                                   prefill_numeric_mode_tag_);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        } else if (paged_kv_enabled_) {
            NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        }
        if (paged_kv_enabled_) {
            kv_pool_.release_slot(s);
        }
        st.last_used_seq = lru_clock++;

        if (sess.prefill_done && sess.stats.decode_ms == 0.0) {
            auto td1 = std::chrono::steady_clock::now();
            sess.stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - sess.t_decode_start).count();
        }
        if (sess.req.on_done) {
            sess.req.on_done(sess.stats);
        }
        active[s].reset();
        int cnt = 0;
        for (int i = 0; i < num_slots; ++i) if (active[i]) cnt++;
        active_sessions_.store(cnt, std::memory_order_relaxed);
        update_kv_gauge();
    };

    int prefill_rr = 0;

    while (!stop_flag.load(std::memory_order_relaxed)) {
        // 1. Admit pending requests into free slots with Mistral Hybrid Prefix Affinity!
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            int n_active = 0;
            for (int s = 0; s < num_slots; ++s) if (active[s]) n_active++;

            if (n_active == 0 && pending_queue_.empty()) {
                queue_cv_.wait(lk, [&]() {
                    return stop_flag.load(std::memory_order_relaxed) || !pending_queue_.empty();
                });
                if (stop_flag.load(std::memory_order_relaxed)) break;

                // Round 8 W1A: Adaptive burst coalescing for simultaneous short-prompt arrivals!
                //   - Lone request: <= 2 ms (0 ms for long prompts > max_lane_len or vision)
                //   - Burst (>=2 arrivals within 2 ms): extends once up to 6 ms (or num_slots) to pack ALL lanes!
                static const bool env_pf_pack = []() {
                    const char* e = std::getenv("NC_PACKED_PREFILL");
                    return e ? (std::atoi(e) != 0) : true;
                }();
                static const int env_pf_max_lane = []() {
                    const char* e = std::getenv("NC_PACKED_MAX_LANE_LEN");
                    return e ? std::max(1, std::atoi(e)) : 256;
                }();
                static const int env_pf_coalesce_ms = []() {
                    const char* e = std::getenv("NC_PACKED_COALESCE_MS");
                    return e ? std::max(0, std::atoi(e)) : 2;
                }();
                if (env_pf_pack && env_pf_coalesce_ms > 0 &&
                    pending_queue_.size() >= 1 &&
                    static_cast<int>(pending_queue_.size()) < num_slots &&
                    pending_queue_.front().images.empty() &&
                    static_cast<int>(pending_queue_.front().prompt_ids.size()) <= env_pf_max_lane)
                {
                    auto t_first = std::chrono::steady_clock::now();
                    if (pending_queue_.size() == 1) {
                        auto dl1 = t_first + std::chrono::milliseconds(env_pf_coalesce_ms);
                        queue_cv_.wait_until(lk, dl1, [&]() {
                            return stop_flag.load(std::memory_order_relaxed) ||
                                   static_cast<int>(pending_queue_.size()) >= 2;
                        });
                    }
                    if (!stop_flag.load(std::memory_order_relaxed) &&
                        pending_queue_.size() >= 2 &&
                        static_cast<int>(pending_queue_.size()) < num_slots)
                    {
                        auto dl2 = t_first + std::chrono::milliseconds(std::min(14, env_pf_coalesce_ms * 6));
                        queue_cv_.wait_until(lk, dl2, [&]() {
                            return stop_flag.load(std::memory_order_relaxed) ||
                                   static_cast<int>(pending_queue_.size()) >= num_slots;
                        });
                    }
                    if (stop_flag.load(std::memory_order_relaxed)) break;
                }
            }

            while (!pending_queue_.empty()) {
                // Check if any free slot exists
                int any_free = -1;
                for (int s = 0; s < num_slots; ++s) {
                    if (!active[s]) { any_free = s; break; }
                }
                if (any_free < 0) break;

                // In Paged KV mode, verify physical page headroom before admitting a new request
                // when other sessions are already active (evicting LRU global prefixes as needed!).
                if (paged_kv_enabled_) {
                    int n_act_now = 0;
                    for (int s = 0; s < num_slots; ++s) if (active[s]) n_act_now++;
                    int front_len = static_cast<int>(pending_queue_.front().prompt_ids.size());
                    int min_pages = std::min(16, (front_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS + 2);
                    if (n_act_now > 0) {
                        while (kv_pool_.free_page_count() < min_pages) {
                            if (!evict_one_global_prefix()) break;
                        }
                        if (kv_pool_.free_page_count() < min_pages) {
                            break;
                        }
                    }
                }

                ConcurrentRequest req = std::move(pending_queue_.front());
                pending_queue_.pop_front();
                pending_requests_.store(static_cast<int>(pending_queue_.size()), std::memory_order_relaxed);

                if (req.prompt_ids.empty()) {
                    GenerationStats empty_stats;
                    if (req.on_done) req.on_done(empty_stats);
                    continue;
                }

                std::vector<ImageSpanKey> incoming_spans;
                if (!req.images.empty() && weights_.vision && weights_.vision->loaded) {
                    incoming_spans = compute_image_spans(req.prompt_ids, req.images, weights_.vision->cfg);
                }

                int chosen_slot = any_free;
                int best_slot = -1;
                int best_len  = 0;
                bool best_use_gen = false;
                int best_global_idx = -1;

                prefix_cache_queries_.fetch_add(1, std::memory_order_relaxed);
                if (paged_kv_enabled_) {
                    // Round 7 Frontier 1: Cross-Slot Global GDP-Aware Prefix Sharing!
                    uint64_t oldest_lru = UINT64_MAX;
                    for (int s = 0; s < num_slots; ++s) {
                        if (!active[s] && slots_[s].last_used_seq < oldest_lru) {
                            oldest_lru = slots_[s].last_used_seq;
                            chosen_slot = s;
                        }
                    }
                    for (int gi = 0; gi < static_cast<int>(global_prefixes_.size()); ++gi) {
                        const auto& gp = global_prefixes_[gi];
                        if (gp.len > best_len && !gp.pages.empty() &&
                            checkpoint_matches(gp, req.prompt_ids, incoming_spans, prefill_numeric_mode_tag_)) {
                            best_len = gp.len;
                            best_global_idx = gi;
                        }
                    }
                } else {
                    uint64_t oldest_lru = UINT64_MAX;
                    int lru_slot = any_free;
                    for (int s = 0; s < num_slots; ++s) {
                        if (active[s]) continue;
                        const auto& st = slots_[s];
                        if (st.last_used_seq < oldest_lru) {
                            oldest_lru = st.last_used_seq;
                            lru_slot = s;
                        }
                        if (checkpoint_matches(st.gen_ckpt, req.prompt_ids, incoming_spans, prefill_numeric_mode_tag_) &&
                            st.gen_ckpt.len > best_len) {
                            best_len = st.gen_ckpt.len;
                            best_slot = s;
                            best_use_gen = true;
                        }
                        if (checkpoint_matches(st.prompt_ckpt, req.prompt_ids, incoming_spans, prefill_numeric_mode_tag_) &&
                            st.prompt_ckpt.len > best_len) {
                            best_len = st.prompt_ckpt.len;
                            best_slot = s;
                            best_use_gen = false;
                        }
                    }
                    chosen_slot = (best_slot >= 0) ? best_slot : lru_slot;
                }

                auto sess = std::make_unique<ActiveSession>();
                sess->slot_id  = chosen_slot;
                sess->req      = std::move(req);
                sess->image_spans = std::move(incoming_spans);
                sess->rng_step = sess->req.params.seed;
                sess->mtp_p_ema = sess->req.params.greedy ? 0.60f : 0.45f;
                if (sess->req.params.greedy) {
                    sess->sw_ema[0] = 0.63f; sess->sw_ema[1] = 0.41f; sess->sw_ema[2] = 0.26f;
                } else {
                    sess->sw_ema[0] = 0.56f; sess->sw_ema[1] = 0.33f; sess->sw_ema[2] = 0.20f;
                }
                sess->stats.prompt_tokens = static_cast<int>(sess->req.prompt_ids.size());
                sess->t_prefill_start = std::chrono::steady_clock::now();

                sess->d_mtp_hidden   = scratch_.slot_mtp_hidden   + static_cast<size_t>(chosen_slot) * weights_.cfg.dim;
                sess->d_prev_chunk_h = scratch_.slot_prev_chunk_h + static_cast<size_t>(chosen_slot) * weights_.cfg.dim;

                auto& st = slots_[chosen_slot];
                st.last_used_seq = lru_clock++;

                if (paged_kv_enabled_ && best_global_idx >= 0 && best_len > 0) {
                    auto& gp = global_prefixes_[best_global_idx];
                    gp.lru_seq = lru_clock++;
                    kv_pool_.release_slot(chosen_slot);
                    int need_pages = static_cast<int>(gp.pages.size());
                    auto& sp = kv_pool_.slot_pages[chosen_slot];
                    sp.reserve(need_pages);
                    for (int lp = 0; lp < need_pages; ++lp) {
                        uint32_t phys = gp.pages[lp];
                        kv_pool_.inc_ref(phys);
                        sp.push_back(phys);
                    }
                    cow_slot_last_page_if_shared(chosen_slot, best_len, main_stream_);
                    kv_pool_.sync_slot_table(chosen_slot, 0, main_stream_);

                    st.restore_checkpoint(gp, sess->d_prev_chunk_h, weights_.cfg.dim, main_stream_);
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess->d_mtp_hidden, sess->d_prev_chunk_h,
                        static_cast<size_t>(weights_.cfg.dim) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                    sess->prefill_pos = best_len;
                    sess->stats.cached_tokens = best_len;
                    sess->mtp_synced = gp.mtp_valid && (max_mtp_k > 0);
                    sess->restored_exact_prompt = (best_len == sess->stats.prompt_tokens);
                    sess->committed_tokens.assign(
                        sess->req.prompt_ids.begin(), sess->req.prompt_ids.begin() + best_len);
                    prefix_cache_hits_.fetch_add(1, std::memory_order_relaxed);
                    cached_tokens_total_.fetch_add(static_cast<uint64_t>(best_len), std::memory_order_relaxed);
                } else if (!paged_kv_enabled_ && best_slot >= 0 && best_len > 0) {
                    const PrefixCheckpoint& ckpt = best_use_gen ? st.gen_ckpt : st.prompt_ckpt;
                    st.restore_checkpoint(ckpt, sess->d_prev_chunk_h, weights_.cfg.dim, main_stream_);
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess->d_mtp_hidden, sess->d_prev_chunk_h,
                        static_cast<size_t>(weights_.cfg.dim) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                    sess->prefill_pos = best_len;
                    sess->stats.cached_tokens = best_len;
                    sess->mtp_synced = ckpt.mtp_valid && (max_mtp_k > 0);
                    sess->restored_exact_prompt = (best_len == sess->stats.prompt_tokens);
                    sess->committed_tokens.assign(
                        sess->req.prompt_ids.begin(), sess->req.prompt_ids.begin() + best_len);
                    prefix_cache_hits_.fetch_add(1, std::memory_order_relaxed);
                    cached_tokens_total_.fetch_add(static_cast<uint64_t>(best_len), std::memory_order_relaxed);
                } else {
                    if (paged_kv_enabled_) {
                        kv_pool_.release_slot(chosen_slot);
                    } else {
                        st.clear_prefix_cache();
                    }
                    st.reset(main_stream_);
                    sess->prefill_pos = 0;
                    sess->stats.cached_tokens = 0;
                    sess->mtp_synced = (max_mtp_k > 0);
                }
                prompt_tokens_total_.fetch_add(
                    static_cast<uint64_t>(sess->stats.prompt_tokens), std::memory_order_relaxed);

                // Vision Encoder with Prefix-Cache Image-Skip:
                // Only encode NEW images strictly after the cached prefix boundary `sess->prefill_pos`!
                if (!sess->req.images.empty() && weights_.vision && weights_.vision->loaded) {
                    const auto& vc = weights_.vision->cfg;
                    int cached_boundary = sess->prefill_pos;
                    std::vector<size_t> uncached_img_indices;
                    int total_new_img_tokens = 0;
                    for (size_t idx = 0; idx < sess->req.images.size(); ++idx) {
                        bool is_cached = (idx < sess->image_spans.size() &&
                                          sess->image_spans[idx].end_pos <= cached_boundary);
                        if (!is_cached) {
                            const auto& img = sess->req.images[idx];
                            int n_m = ((img.height / vc.patch_size) / vc.spatial_merge_size) *
                                      ((img.width  / vc.patch_size) / vc.spatial_merge_size);
                            if (n_m > 0) {
                                uncached_img_indices.push_back(idx);
                                total_new_img_tokens += n_m;
                            }
                        }
                    }
                    if (total_new_img_tokens > 0) {
                        // Round 9 W1B: Defer Vision encoding to resumable VisionCursor so admission NEVER stalls decode!
                        sess->uncached_img_indices   = std::move(uncached_img_indices);
                        sess->total_new_img_tokens   = total_new_img_tokens;
                        sess->vision_cached_boundary = cached_boundary;
                        sess->vision_pending         = true;
                    }
                }
                active[chosen_slot] = std::move(sess);
            }
        }

        int cnt_active = 0;
        int cnt_decoding = 0;
        for (int s = 0; s < num_slots; ++s) {
            if (active[s]) {
                cnt_active++;
                if (active[s]->prefill_done) cnt_decoding++;
            }
        }
        active_sessions_.store(cnt_active, std::memory_order_relaxed);
        update_kv_gauge();
        if (cnt_active == 0) continue;

        // 2. Step A: Round 9 W1B Resumable VisionCursor + PrefillCursor + Packed Short Prefill!
        static const bool env_prefill_cursor = []() {
            const char* e = std::getenv("NC_PREFILL_CURSOR");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const double env_prefill_quantum_ms = []() {
            const char* e = std::getenv("NC_PREFILL_QUANTUM_MS");
            return e ? std::max(4.0, std::atof(e)) : 16.0;
        }();
        static const int env_prefill_mixed_chunk = []() {
            const char* e = std::getenv("NC_PREFILL_MIXED_CHUNK");
            return e ? std::max(64, std::min(2048, std::atoi(e))) : 1024;
        }();
        static const int env_prefill_cursor_min_len = []() {
            const char* e = std::getenv("NC_PREFILL_CURSOR_MIN_LEN");
            return e ? std::max(1, std::atoi(e)) : 257;
        }();
        static const bool env_vision_cursor = []() {
            const char* e = std::getenv("NC_VISION_CURSOR");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const int env_adm_credit_pct = []() {
            const char* e = std::getenv("NC_ADMISSION_CREDIT_PCT");
            return e ? std::max(5, std::min(100, std::atoi(e))) : 50;
        }();
        static const bool env_packed_prefill = []() {
            const char* e = std::getenv("NC_PACKED_PREFILL");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const int env_packed_max_rows = []() {
            const char* e = std::getenv("NC_PACKED_MAX_ROWS");
            return e ? std::max(32, std::min(2048, std::atoi(e))) : 2048;
        }();
        static const int env_packed_max_lane = []() {
            const char* e = std::getenv("NC_PACKED_MAX_LANE_LEN");
            return e ? std::max(1, std::atoi(e)) : 256;
        }();
        static const int64_t env_packed_max_pairs = []() {
            const char* e = std::getenv("NC_PACKED_MAX_CAUSAL_PAIRS");
            return e ? std::max<int64_t>(1024, std::atoll(e)) : 262144LL;
        }();
        static const bool env_mtp_cache_only_pf_g = []() {
            const char* e = std::getenv("NC_MTP_CACHE_ONLY");
            return e ? (std::atoi(e) != 0) : true;
        }();

        if (cnt_decoding == 0) {
            adm_credit_ms = 0.0;
        }
        const bool can_run_adm = (cnt_decoding == 0) || (adm_credit_ms >= 0.0);
        bool ran_adm_quantum = false;

        // 2.0 Resumable VisionCursor (0 MiB extra scratch, sublayer-yielding under active decode!)
        if (can_run_adm && weights_.vision && weights_.vision->loaded) {
            if (vis_cursor.active && (!active[vis_cursor.slot_id] || !active[vis_cursor.slot_id]->vision_pending)) {
                vis_cursor = {};
            }
            if (!vis_cursor.active) {
                for (int k = 0; k < num_slots; ++k) {
                    int s = (prefill_rr + k) % num_slots;
                    if (active[s] && !active[s]->prefill_done && active[s]->vision_pending) {
                        auto& sess = *active[s];
                        if (sess.d_all_img_embeds == nullptr) {
                            if (vision_slab_owner_slot < 0 && scratch_.vision_embed_slab != nullptr &&
                                sess.total_new_img_tokens <= scratch_.vision_embed_cap) {
                                sess.d_all_img_embeds  = scratch_.vision_embed_slab;
                                sess.owns_img_embeds   = false;
                                vision_slab_owner_slot = s;
                            } else {
                                NC_CUDA_CHECK(cudaMalloc(&sess.d_all_img_embeds,
                                                         static_cast<size_t>(sess.total_new_img_tokens) * weights_.cfg.dim * sizeof(__nv_bfloat16)));
                                sess.owns_img_embeds = true;
                            }
                        }
                        vis_cursor.active       = true;
                        vis_cursor.slot_id      = s;
                        vis_cursor.img_list_pos = 0;
                        vis_cursor.embed_offset = 0;
                        vis_cursor.cur          = {};
                        break;
                    }
                }
            }
            if (vis_cursor.active) {
                auto& sess = *active[vis_cursor.slot_id];
                const auto& vc = weights_.vision->cfg;
                auto t_vq0 = std::chrono::steady_clock::now();
                const bool drain_vision = (cnt_decoding == 0) || !env_vision_cursor;
                while (vis_cursor.active) {
                    size_t img_idx = sess.uncached_img_indices[vis_cursor.img_list_pos];
                    const auto& img = sess.req.images[img_idx];
                    int n_m = ((img.height / vc.patch_size) / vc.spatial_merge_size) *
                              ((img.width  / vc.patch_size) / vc.spatial_merge_size);
                    __nv_bfloat16* dst = sess.d_all_img_embeds + static_cast<size_t>(vis_cursor.embed_offset) * weights_.cfg.dim;
                    bool img_done = step_pixtral_vision_encode(lt_handle_, *weights_.vision, img, dst, vis_cursor.cur, main_stream_);
                    if (img_done) {
                        vis_cursor.embed_offset += n_m;
                        vis_cursor.img_list_pos++;
                        vis_cursor.cur = {};
                        if (vis_cursor.img_list_pos >= sess.uncached_img_indices.size()) {
                            std::vector<int> h_img_idx(sess.req.prompt_ids.size(), -1);
                            int cur_img_tok = 0;
                            for (size_t i = static_cast<size_t>(sess.vision_cached_boundary); i < sess.req.prompt_ids.size(); ++i) {
                                if (sess.req.prompt_ids[i] == vc.image_token_id && cur_img_tok < sess.total_new_img_tokens) {
                                    h_img_idx[i] = cur_img_tok++;
                                }
                            }
                            if (vision_idx_owner_slot < 0 && scratch_.vision_img_idx_buf != nullptr &&
                                static_cast<int>(sess.req.prompt_ids.size()) <= scratch_.vision_img_idx_cap) {
                                sess.d_img_embed_idx_full = scratch_.vision_img_idx_buf;
                                sess.owns_img_idx         = false;
                                vision_idx_owner_slot     = vis_cursor.slot_id;
                            } else {
                                NC_CUDA_CHECK(cudaMalloc(&sess.d_img_embed_idx_full, sess.req.prompt_ids.size() * sizeof(int)));
                                sess.owns_img_idx = true;
                            }
                            NC_CUDA_CHECK(cudaMemcpyAsync(sess.d_img_embed_idx_full, h_img_idx.data(),
                                                          sess.req.prompt_ids.size() * sizeof(int),
                                                          cudaMemcpyHostToDevice, main_stream_));
                            sess.vision_pending = false;
                            vis_cursor = {};
                            break;
                        }
                    }
                    if (!drain_vision) break;
                }
                if (cnt_decoding > 0) {
                    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                    double q_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vq0).count();
                    adm_credit_ms -= q_ms;
                }
                ran_adm_quantum = true;
            }
        }

        // Helper: finish a completed single-slot prefill chunk (MTP catch-up, prefix publish, first-token sample)
        auto finish_single_prefill_chunk = [&](int pf_slot, const int* d_chunk_tokens, int pos, int cur_len, int chunk_sz) {
            auto& sess = *active[pf_slot];
            auto& st   = slots_[pf_slot];
            int prompt_len = static_cast<int>(sess.req.prompt_ids.size());
            const int* chunk_img_idx = sess.d_img_embed_idx_full ? (sess.d_img_embed_idx_full + pos) : nullptr;

            if (cur_len > 0) {
                if (max_mtp_k > 0 && sess.mtp_synced) {
                    static const bool env_mtp_cache_only_pf = []() {
                        const char* e = std::getenv("NC_MTP_CACHE_ONLY");
                        return e ? (std::atoi(e) != 0) : true;
                    }();
                    if (pos > 0) {
                        if (env_mtp_cache_only_pf) {
                            forward_mtp_cache_only_layer(d_chunk_tokens, sess.d_prev_chunk_h, 1,
                                                         st.mtp_pos, chunk_img_idx, sess.d_all_img_embeds, pf_slot);
                        } else {
                            forward_mtp_layer(d_chunk_tokens, sess.d_prev_chunk_h, 1,
                                              st.mtp_pos, scratch_.mtp_hidden,
                                              chunk_img_idx, sess.d_all_img_embeds, pf_slot);
                        }
                        st.mtp_pos += 1;
                    }
                    if (cur_len > 1) {
                        const int* mtp_img_idx = chunk_img_idx ? (chunk_img_idx + 1) : nullptr;
                        if (env_mtp_cache_only_pf) {
                            forward_mtp_cache_only_layer(d_chunk_tokens + 1, scratch_.final_hidden,
                                                         cur_len - 1, st.mtp_pos, mtp_img_idx, sess.d_all_img_embeds, pf_slot);
                        } else {
                            forward_mtp_layer(d_chunk_tokens + 1, scratch_.final_hidden,
                                              cur_len - 1, st.mtp_pos, scratch_.mtp_hidden,
                                              mtp_img_idx, sess.d_all_img_embeds, pf_slot);
                        }
                        st.mtp_pos += (cur_len - 1);
                    }
                    const __nv_bfloat16* chunk_last_h =
                        scratch_.final_hidden + static_cast<size_t>(cur_len - 1) * weights_.cfg.dim;
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess.d_prev_chunk_h, chunk_last_h, weights_.cfg.dim * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                }

                sess.committed_tokens.insert(
                    sess.committed_tokens.end(),
                    sess.req.prompt_ids.begin() + pos,
                    sess.req.prompt_ids.begin() + pos + cur_len);
                sess.prefill_pos += cur_len;

                if (paged_kv_enabled_ && sess.prefill_pos < prompt_len &&
                    (sess.prefill_pos + chunk_sz >= prompt_len) &&
                    (sess.prefill_pos % KV_PAGE_TOKENS == 0))
                {
                    bool straddles_img = false;
                    std::vector<ImageSpanKey> pfx_spans;
                    for (const auto& sp : sess.image_spans) {
                        if (sp.start_pos < sess.prefill_pos) {
                            if (sp.end_pos > sess.prefill_pos) { straddles_img = true; break; }
                            pfx_spans.push_back(sp);
                        }
                    }
                    if (!straddles_img) {
                        flush_gdp_pending(pf_slot);
                        const __nv_bfloat16* chunk_last_h =
                            scratch_.final_hidden + static_cast<size_t>(cur_len - 1) * weights_.cfg.dim;
                        publish_global_prefix(pf_slot, sess.committed_tokens, pfx_spans,
                                              chunk_last_h, sess.mtp_synced && (max_mtp_k > 0),
                                              true, lru_clock++, main_stream_);
                    }
                }
            }

            if (sess.prefill_pos >= prompt_len) {
                release_session_vision_bufs(pf_slot, sess);

                const __nv_bfloat16* last_h = nullptr;
                if (cur_len > 0) {
                    last_h = scratch_.final_hidden + static_cast<size_t>(cur_len - 1) * weights_.cfg.dim;
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess.d_mtp_hidden, last_h, weights_.cfg.dim * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                    flush_gdp_pending(pf_slot);
                    if (paged_kv_enabled_) {
                        publish_global_prefix(pf_slot, sess.committed_tokens, sess.image_spans,
                                              sess.d_mtp_hidden, sess.mtp_synced && (max_mtp_k > 0),
                                              true, lru_clock++, main_stream_);
                    } else {
                        st.save_checkpoint(st.prompt_ckpt, sess.committed_tokens, sess.image_spans,
                                           sess.d_mtp_hidden, sess.mtp_synced && (max_mtp_k > 0),
                                           weights_.cfg.dim, main_stream_, prefill_numeric_mode_tag_);
                    }
                } else {
                    last_h = sess.d_mtp_hidden;
                }

                launch_linear_f32_out(last_h, weights_.lm_head, scratch_.logits_f32, 1, main_stream_);
                launch_parallel_sample_one(
                    scratch_.logits_f32, weights_.cfg.vocab_size,
                    sess.req.params.temperature, sess.req.params.min_p, sess.req.params.greedy,
                    sess.req.params.seed, sess.rng_step++, scratch_.pv_scratch,
                    scratch_.d_sampled_tok, main_stream_);
                NC_CUDA_CHECK(cudaMemcpyAsync(&sess.cur_tok, scratch_.d_sampled_tok, sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));

                auto t1 = std::chrono::steady_clock::now();
                sess.stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - sess.t_prefill_start).count();
                sess.prefill_done = true;
                sess.t_decode_start = t1;

                sess.stats.generated_tokens = 1;
                generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                bool keep_going = sess.req.on_token ? sess.req.on_token(sess.cur_tok) : true;
                if (!keep_going || sess.is_stop(sess.cur_tok) || sess.stats.generated_tokens >= sess.req.params.max_tokens) {
                    finish_session(pf_slot);
                }
            }
        };

        // 2.1 Resume an in-progress PrefillCursor if one exists
        if (!ran_adm_quantum && pf_cursor.active && !active[pf_cursor.slot_id]) {
            pf_cursor = {};
        }
        if (!ran_adm_quantum && pf_cursor.active && can_run_adm) {
            auto& sess = *active[pf_cursor.slot_id];
            const int n_blocks = static_cast<int>(weights_.blocks.size());
            const bool drain_cursor = (cnt_decoding == 0) || !env_prefill_cursor;
            int step_blocks = drain_cursor
                ? (n_blocks - pf_cursor.next_block)
                : std::max(1, std::min(n_blocks - pf_cursor.next_block,
                                       static_cast<int>(std::floor(env_prefill_quantum_ms / std::max(0.5, pf_cursor.ema_block_ms)))));
            set_moe_prefill_allow_persist_l2(cnt_decoding == 0);
            const int* chunk_img_idx = sess.d_img_embed_idx_full ? (sess.d_img_embed_idx_full + pf_cursor.pos) : nullptr;
            auto t_pq0 = std::chrono::steady_clock::now();
            forward_trunk_range(
                scratch_.cursor_d_tokens, pf_cursor.cur_len,
                pf_cursor.next_block, pf_cursor.next_block + step_blocks,
                scratch_.cursor_wide_streams, false, scratch_.final_hidden,
                chunk_img_idx, sess.d_all_img_embeds, pf_cursor.slot_id);
            pf_cursor.next_block += step_blocks;
            bool finished_chunk = (pf_cursor.next_block >= n_blocks);
            if (finished_chunk) {
                int s_done = pf_cursor.slot_id;
                int p_done = pf_cursor.pos;
                int l_done = pf_cursor.cur_len;
                pf_cursor.active = false;
                finish_single_prefill_chunk(s_done, scratch_.cursor_d_tokens, p_done, l_done, env_prefill_mixed_chunk);
            }
            if (cnt_decoding > 0) {
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                double q_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pq0).count();
                adm_credit_ms -= q_ms;
                if (!finished_chunk && step_blocks > 0) {
                    pf_cursor.ema_block_ms = 0.70 * pf_cursor.ema_block_ms + 0.30 * (q_ms / static_cast<double>(step_blocks));
                }
            }
            ran_adm_quantum = true;
        }

        // 2.2 Packed Short Prefill (Round 8 W1A + Round 9 32-lane / 2048-row extension)
        bool ran_packed_prefill = false;
        if (!ran_adm_quantum && !pf_cursor.active && can_run_adm &&
            env_packed_prefill && (max_mtp_k == 0 || env_mtp_cache_only_pf_g))
        {
            const int eff_packed_max_rows = (cnt_decoding > 0) ? std::min(1024, env_packed_max_rows) : env_packed_max_rows;
            std::vector<int> packed_slots;
            int packed_rows = 0;
            int64_t causal_pairs = 0;
            for (int k = 0; k < num_slots && static_cast<int>(packed_slots.size()) < SmqaLaneBatch::MAX_LANES; ++k) {
                int s = (prefill_rr + k) % num_slots;
                if (!active[s] || active[s]->prefill_done || active[s]->vision_pending) continue;
                auto& sess = *active[s];
                int prompt_len = static_cast<int>(sess.req.prompt_ids.size());
                int pos = sess.prefill_pos;
                int rem = prompt_len - pos;
                if (rem <= 0 || rem > env_packed_max_lane) continue;
                if (pos + rem > weights_.cfg.dsa_topk) continue;
                if (sess.d_img_embed_idx_full != nullptr || sess.d_all_img_embeds != nullptr) continue;
                if (packed_rows + rem > eff_packed_max_rows) continue;
                int64_t lane_pairs = static_cast<int64_t>(rem) * pos + (static_cast<int64_t>(rem) * (rem + 1)) / 2;
                if (causal_pairs + lane_pairs > env_packed_max_pairs) continue;
                if (!ensure_slot_kv_pages(s, pos + rem + 2, main_stream_)) continue;
                packed_slots.push_back(s);
                packed_rows += rem;
                causal_pairs += lane_pairs;
            }

            if (static_cast<int>(packed_slots.size()) >= 2) {
                ran_packed_prefill = true;
                ran_adm_quantum = true;
                auto t_pk0 = std::chrono::steady_clock::now();
                prefill_rr = (packed_slots.back() + 1) % num_slots;
                const int B_pf = static_cast<int>(packed_slots.size());
                const int D = weights_.cfg.dim;
                const int V_pf = weights_.cfg.vocab_size;

                set_moe_prefill_allow_persist_l2(cnt_decoding == 0);

                std::vector<int> h_pf_tokens;
                h_pf_tokens.reserve(packed_rows);
                std::vector<SpecLane> pf_lanes;
                pf_lanes.reserve(B_pf);
                int row_off = 0;
                for (int l = 0; l < B_pf; ++l) {
                    int s = packed_slots[l];
                    auto& sess = *active[s];
                    int pos = sess.prefill_pos;
                    int rem = static_cast<int>(sess.req.prompt_ids.size()) - pos;
                    pf_lanes.push_back(SpecLane{s, row_off, rem, pos});
                    h_pf_tokens.insert(h_pf_tokens.end(),
                                       sess.req.prompt_ids.begin() + pos,
                                       sess.req.prompt_ids.begin() + pos + rem);
                    row_off += rem;
                }

                NC_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_.d_tokens, h_pf_tokens.data(),
                    static_cast<size_t>(packed_rows) * sizeof(int),
                    cudaMemcpyHostToDevice, main_stream_));

                forward_trunk_lanes(scratch_.d_tokens, pf_lanes.data(), B_pf, packed_rows,
                                    false, scratch_.final_hidden, /*allow_graph=*/false);
                if (packed_rows >= 256) {
                    size_t cur_lim = 0;
                    if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim > 0) {
                        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                        NC_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
                        NC_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
                    }
                }

                // Mixed cold + partial-hit MTP cache-only update (handles 1-token cold prompts & saved prev_chunk_h!)
                if (max_mtp_k > 0) {
                    std::vector<int> h_mtp_tokens;
                    std::vector<SpecLane> mtp_lanes;
                    int mtp_row_off = 0;
                    for (int l = 0; l < B_pf; ++l) {
                        int s = packed_slots[l];
                        auto& sess = *active[s];
                        if (!sess.mtp_synced) continue;
                        int pos = pf_lanes[l].start_pos;
                        int rem = pf_lanes[l].rows;
                        int trunk_r0 = pf_lanes[l].row0;
                        int skip_l = (pos == 0) ? 1 : 0;
                        int n_mtp = rem - skip_l;
                        if (n_mtp <= 0) continue; // 1-token cold prompt: no MTP token to cache yet

                        mtp_lanes.push_back(SpecLane{s, mtp_row_off, n_mtp, slots_[s].mtp_pos});
                        h_mtp_tokens.insert(h_mtp_tokens.end(),
                                            sess.req.prompt_ids.begin() + pos + skip_l,
                                            sess.req.prompt_ids.begin() + pos + rem);

                        if (pos > 0) {
                            // Partial hit: first MTP token pairs with saved d_prev_chunk_h BEFORE overwrite!
                            NC_CUDA_CHECK(cudaMemcpyAsync(
                                scratch_.mtp_prev_h + static_cast<size_t>(mtp_row_off) * D,
                                sess.d_prev_chunk_h, static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, main_stream_));
                            if (rem > 1) {
                                NC_CUDA_CHECK(cudaMemcpyAsync(
                                    scratch_.mtp_prev_h + static_cast<size_t>(mtp_row_off + 1) * D,
                                    scratch_.final_hidden + static_cast<size_t>(trunk_r0) * D,
                                    static_cast<size_t>(rem - 1) * D * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, main_stream_));
                            }
                        } else {
                            NC_CUDA_CHECK(cudaMemcpyAsync(
                                scratch_.mtp_prev_h + static_cast<size_t>(mtp_row_off) * D,
                                scratch_.final_hidden + static_cast<size_t>(trunk_r0) * D,
                                static_cast<size_t>(n_mtp) * D * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, main_stream_));
                        }
                        mtp_row_off += n_mtp;
                    }
                    if (mtp_row_off > 0) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.d_tokens, h_mtp_tokens.data(),
                            static_cast<size_t>(mtp_row_off) * sizeof(int),
                            cudaMemcpyHostToDevice, main_stream_));
                        forward_mtp_cache_only_lanes(
                            scratch_.d_tokens, scratch_.mtp_prev_h,
                            mtp_lanes.data(), static_cast<int>(mtp_lanes.size()), mtp_row_off,
                            /*allow_graph=*/false);
                        for (const auto& ml : mtp_lanes) {
                            slots_[ml.slot_id].mtp_pos += ml.rows;
                        }
                    }
                }

                // Gather last trunk hidden row per lane into scratch_.mtp_hidden [B_pf, D] + update prefix caches
                for (int l = 0; l < B_pf; ++l) {
                    int s = packed_slots[l];
                    auto& sess = *active[s];
                    auto& st = slots_[s];
                    int pos = pf_lanes[l].start_pos;
                    int rem = pf_lanes[l].rows;
                    const __nv_bfloat16* last_h =
                        scratch_.final_hidden + static_cast<size_t>(pf_lanes[l].row0 + rem - 1) * D;
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess.d_prev_chunk_h, last_h, static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        sess.d_mtp_hidden, last_h, static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        scratch_.mtp_hidden + static_cast<size_t>(l) * D, last_h,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, main_stream_));

                    sess.committed_tokens.insert(
                        sess.committed_tokens.end(),
                        sess.req.prompt_ids.begin() + pos,
                        sess.req.prompt_ids.begin() + pos + rem);
                    sess.prefill_pos += rem;

                    flush_gdp_pending(s);
                    if (paged_kv_enabled_) {
                        publish_global_prefix(s, sess.committed_tokens, sess.image_spans,
                                              sess.d_mtp_hidden, sess.mtp_synced && (max_mtp_k > 0),
                                              true, lru_clock++, main_stream_);
                    } else {
                        st.save_checkpoint(st.prompt_ckpt, sess.committed_tokens, sess.image_spans,
                                           sess.d_mtp_hidden, sess.mtp_synced && (max_mtp_k > 0),
                                           D, main_stream_, prefill_numeric_mode_tag_);
                    }
                }

                // ONE batched lm_head read across ALL B_pf prompts (saves 12.46 GB on 16-slot burst!)
                launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head, scratch_.logits_f32, B_pf, main_stream_);
                for (int l = 0; l < B_pf; ++l) {
                    auto& sess = *active[packed_slots[l]];
                    launch_parallel_sample_one(
                        scratch_.logits_f32 + static_cast<size_t>(l) * V_pf, V_pf,
                        sess.req.params.temperature, sess.req.params.min_p, sess.req.params.greedy,
                        sess.req.params.seed, sess.rng_step++, scratch_.pv_scratch,
                        scratch_.d_sampled_tok + l, main_stream_);
                }
                int32_t h_sampled[SmqaLaneBatch::MAX_LANES];
                NC_CUDA_CHECK(cudaMemcpyAsync(h_sampled, scratch_.d_sampled_tok,
                                              static_cast<size_t>(B_pf) * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, main_stream_));
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));

                auto t1 = std::chrono::steady_clock::now();
                if (cnt_decoding > 0) {
                    adm_credit_ms -= std::chrono::duration<double, std::milli>(t1 - t_pk0).count();
                }
                for (int l = 0; l < B_pf; ++l) {
                    int s = packed_slots[l];
                    auto& sess = *active[s];
                    sess.cur_tok = h_sampled[l];
                    sess.stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - sess.t_prefill_start).count();
                    sess.prefill_done = true;
                    sess.t_decode_start = t1;
                    sess.stats.generated_tokens = 1;
                    generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                    bool keep_going = sess.req.on_token ? sess.req.on_token(sess.cur_tok) : true;
                    if (!keep_going || sess.is_stop(sess.cur_tok) || sess.stats.generated_tokens >= sess.req.params.max_tokens) {
                        finish_session(s);
                    }
                }
            }
        }

        // 2.3 Single-slot chunked prefill (starts resumable PrefillCursor under active decode; unsplit 4K when idle!)
        int pf_slot = -1;
        if (!ran_adm_quantum && !ran_packed_prefill && !pf_cursor.active && can_run_adm) {
            for (int k = 0; k < num_slots; ++k) {
                int s = (prefill_rr + k) % num_slots;
                if (active[s] && !active[s]->prefill_done && !active[s]->vision_pending) {
                    pf_slot = s;
                    prefill_rr = (s + 1) % num_slots;
                    break;
                }
            }
        }
        if (pf_slot >= 0) {
            auto& sess = *active[pf_slot];
            int prompt_len = static_cast<int>(sess.req.prompt_ids.size());
            const bool use_cursor_now = (cnt_decoding > 0) && env_prefill_cursor;
            int chunk_sz = use_cursor_now
                ? std::min(env_prefill_mixed_chunk, std::min(2048, weights_.rt.max_batch_tokens))
                : weights_.rt.max_batch_tokens;
            int pos     = sess.prefill_pos;
            int cur_len = std::min(chunk_sz, prompt_len - pos);

            if (cur_len > 0) {
                set_moe_prefill_allow_persist_l2(cnt_decoding == 0);
                if (!ensure_slot_kv_pages(pf_slot, pos + cur_len + 2, main_stream_)) {
                    cur_len = 0;
                }
            }

            if (cur_len >= env_prefill_cursor_min_len && use_cursor_now) {
                NC_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_.cursor_d_tokens, sess.req.prompt_ids.data() + pos,
                    static_cast<size_t>(cur_len) * sizeof(int), cudaMemcpyHostToDevice, main_stream_));
                const int n_blocks = static_cast<int>(weights_.blocks.size());
                // Estimate initial block cost conservatively by chunk size (~8 ms/blk at 1024, ~15 ms/blk at 2048)
                double init_blk_ms = std::max(0.5, 8.0 * (static_cast<double>(cur_len) / 1024.0));
                int step_blocks = std::max(1, std::min(n_blocks,
                                                       static_cast<int>(std::floor(env_prefill_quantum_ms / init_blk_ms))));
                const int* chunk_img_idx = sess.d_img_embed_idx_full ? (sess.d_img_embed_idx_full + pos) : nullptr;
                auto t_pq0 = std::chrono::steady_clock::now();
                forward_trunk_range(
                    scratch_.cursor_d_tokens, cur_len, 0, step_blocks,
                    scratch_.cursor_wide_streams, false, scratch_.final_hidden,
                    chunk_img_idx, sess.d_all_img_embeds, pf_slot);
                if (step_blocks >= n_blocks) {
                    finish_single_prefill_chunk(pf_slot, scratch_.cursor_d_tokens, pos, cur_len, chunk_sz);
                } else {
                    pf_cursor.active       = true;
                    pf_cursor.slot_id      = pf_slot;
                    pf_cursor.pos          = pos;
                    pf_cursor.cur_len      = cur_len;
                    pf_cursor.next_block   = step_blocks;
                    pf_cursor.ema_block_ms = init_blk_ms;
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                double q_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pq0).count();
                adm_credit_ms -= q_ms;
                if (pf_cursor.active && step_blocks > 0) {
                    pf_cursor.ema_block_ms = q_ms / static_cast<double>(step_blocks);
                }
            } else if (cur_len > 0) {
                NC_CUDA_CHECK(cudaMemcpy(
                    scratch_.d_tokens, sess.req.prompt_ids.data() + pos,
                    cur_len * sizeof(int), cudaMemcpyHostToDevice));
                const int* chunk_img_idx = sess.d_img_embed_idx_full ? (sess.d_img_embed_idx_full + pos) : nullptr;
                forward_trunk(scratch_.d_tokens, cur_len, false, scratch_.final_hidden,
                              chunk_img_idx, sess.d_all_img_embeds, pf_slot);
                finish_single_prefill_chunk(pf_slot, scratch_.d_tokens, pos, cur_len, chunk_sz);
            } else {
                finish_single_prefill_chunk(pf_slot, scratch_.d_tokens, pos, 0, chunk_sz);
            }
        }

        // 3. Step B: Unified Multi-Stream Speculative Batching ("Multi-Draft Lanes")!
        //    Handles B = 1..max_slots concurrently with heterogeneous per-lane draft depths,
        //    shared batched MTP drafting, single-pass M<=16 verify, independent per-lane rollback,
        //    and unified MTP KV catch-up so MTP NEVER desyncs when concurrent streams overlap!
        std::vector<int> dec_slots;
        for (int s = 0; s < num_slots; ++s) {
            if (active[s] && active[s]->prefill_done) {
                if (slots_[s].cur_pos + 1 >= slots_[s].max_seq_len) {
                    finish_session(s);
                } else {
                    dec_slots.push_back(s);
                }
            }
        }
        if (dec_slots.empty()) continue;

        const int B = static_cast<int>(dec_slots.size());
        const int V = weights_.cfg.vocab_size;
        const int D = weights_.cfg.dim;
        const size_t dim_bytes = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        const bool has_mxfp4_draft = (weights_.lm_head_draft.data != nullptr);

        // Runtime A/B knobs (read once at first decode tick; safe defaults for production!)
        static const bool env_use_pca = []() {
            const char* e = std::getenv("NC_USE_PCA_DRAFT");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const int env_pca_k = []() {
            const char* e = std::getenv("NC_PCA_K");
            int k = e ? std::atoi(e) : 4096;
            return (k <= 2048) ? 2048 : 4096;
        }();
        static const bool env_block_verify = []() {
            const char* e = std::getenv("NC_USE_BLOCK_VERIFY");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_stoch_copy = []() {
            const char* e = std::getenv("NC_STOCHASTIC_COPY");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const int env_pca_max_b = [&]() {
            const char* e = std::getenv("NC_PCA_MAX_B");
            if (e) return std::atoi(e);
            return (weights_.pca_draft_head.rank >= 128) ? 16 : 4;
        }();
        static const bool env_mtp_cache_only = []() {
            const char* e = std::getenv("NC_MTP_CACHE_ONLY");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_alloc_v2 = []() {
            const char* e = std::getenv("NC_ALLOC_V2");
            return e ? (std::atoi(e) != 0) : false;
        }();
        static const bool env_alloc_v3 = []() {
            const char* e = std::getenv("NC_ALLOC_V3");
            return e ? (std::atoi(e) != 0) : true; // Round 3 Bet 3.3: wave-balanced empirical-survival allocator
        }();
        static const bool env_hier_copy = []() {
            const char* e = std::getenv("NC_HIER_COPY");
            return e ? (std::atoi(e) != 0) : true; // Round 3 Bet 3.2: hierarchical {12,8,6,4,3} suffix copy
        }();
        static const float env_draft_temp_scale = []() {
            const char* e = std::getenv("NC_DRAFT_TEMP_SCALE");
            return e ? static_cast<float>(std::atof(e)) : 0.92f;
        }();
        static const float env_draft_temp_d[3] = {
            []() { const char* e = std::getenv("NC_DRAFT_TEMP_D0"); return e ? static_cast<float>(std::atof(e)) : env_draft_temp_scale; }(),
            []() { const char* e = std::getenv("NC_DRAFT_TEMP_D1"); return e ? static_cast<float>(std::atof(e)) : env_draft_temp_scale; }(),
            []() { const char* e = std::getenv("NC_DRAFT_TEMP_D2"); return e ? static_cast<float>(std::atof(e)) : env_draft_temp_scale; }()
        };
        static const float env_draft_min_p = []() {
            const char* e = std::getenv("NC_DRAFT_MIN_P");
            return e ? static_cast<float>(std::atof(e)) : -1.0f;
        }();
        static const float env_draft_minp_d[3] = {
            []() { const char* e = std::getenv("NC_DRAFT_MINP_D0"); return e ? static_cast<float>(std::atof(e)) : env_draft_min_p; }(),
            []() { const char* e = std::getenv("NC_DRAFT_MINP_D1"); return e ? static_cast<float>(std::atof(e)) : env_draft_min_p; }(),
            []() { const char* e = std::getenv("NC_DRAFT_MINP_D2"); return e ? static_cast<float>(std::atof(e)) : env_draft_min_p; }()
        };
        static const float env_stop_gate_pmax = []() {
            const char* e = std::getenv("NC_STOP_GATE_PMAX");
            return e ? static_cast<float>(std::atof(e)) : 0.0f; // 0 = disabled (opt-in A/B exact stopping-time gate!)
        }();
        static const bool env_pv_telemetry = []() {
            const char* e = std::getenv("NC_PV_TELEMETRY");
            return e ? (std::atoi(e) != 0) : false; // Round 4 Step 0 zero-sync sibling oracle & MoE uniq telemetry
        }();
        const bool can_use_pca = env_use_pca && weights_.pca_draft_head.enabled;
        const bool use_pca_for_alloc = can_use_pca && (B <= env_pca_max_b || !has_mxfp4_draft);

        // 3.1 Plan per-lane copy-drafts + TensorFold roofline heterogeneous draft depths
        std::vector<std::array<int32_t, 4>> verify_window(B);
        std::vector<int> pos_before(B, 0);
        std::vector<int> mtp_base_pos(B, 0);
        std::vector<bool> used_copy_draft(B, false);
        std::vector<int> copy_match_lens(B, 0);
        std::vector<bool> use_stochastic_spec(B, false);
        std::vector<LaneDepthInput> depth_in(B);

        for (int b = 0; b < B; ++b) {
            int s = dec_slots[b];
            auto& sess = *active[s];
            auto& st   = slots_[s];
            const auto& params = sess.req.params;

            verify_window[b][0] = sess.cur_tok;
            pos_before[b]   = st.cur_pos;
            mtp_base_pos[b] = st.mtp_pos;
            use_stochastic_spec[b] = (!params.greedy && params.temperature > 1e-6f &&
                                      (can_use_pca || has_mxfp4_draft));

            int kv_headroom = std::max(0, std::min(max_mtp_k, st.max_seq_len - st.cur_pos - 2));
            int ck = 0;
            int mlen = 0;
            bool allow_copy = params.greedy || env_stoch_copy;
            if (env_hier_copy) {
                bool allow_short = (sess.copy_cooldown == 0);
                bool allow_long  = (sess.copy_long_cooldown == 0);
                if (max_mtp_k > 0 && allow_copy && kv_headroom > 0 && (allow_short || allow_long)) {
                    ck = try_copy_draft_hierarchical(
                        sess.req.prediction_ids, sess.pred_cursor,
                        sess.committed_tokens, sess.cur_tok, std::min(max_mtp_k, kv_headroom),
                        allow_short, allow_long, &verify_window[b][1], mlen);
                }
                if (sess.copy_cooldown > 0) sess.copy_cooldown--;
                if (sess.copy_long_cooldown > 0) sess.copy_long_cooldown--;
            } else {
                if (max_mtp_k > 0 && allow_copy && sess.copy_cooldown == 0 && kv_headroom > 0) {
                    ck = try_copy_draft_3gram(
                        sess.req.prediction_ids, sess.pred_cursor,
                        sess.committed_tokens, sess.cur_tok, std::min(max_mtp_k, kv_headroom),
                        &verify_window[b][1]);
                    mlen = (ck > 0) ? 3 : 0;
                } else if (sess.copy_cooldown > 0) {
                    sess.copy_cooldown--;
                }
            }
            copy_match_lens[b] = mlen;

            LaneDepthInput ldi{};
            ldi.p_ema          = sess.mtp_p_ema;
            ldi.sw_ema[0]      = sess.sw_ema[0];
            ldi.sw_ema[1]      = sess.sw_ema[1];
            ldi.sw_ema[2]      = sess.sw_ema[2];
            ldi.copy_k         = ck;
            ldi.copy_match_len = mlen;
            ldi.kv_headroom    = kv_headroom;
            ldi.mtp_synced     = sess.mtp_synced && (max_mtp_k > 0);
            ldi.probe_counter  = sess.plain_probe_count;
            ldi.is_greedy      = params.greedy || (params.temperature <= 1e-6f);
            depth_in[b]        = ldi;
        }

        std::vector<int> used_k;
        if (env_alloc_v3) {
            allocate_multi_stream_depths_v3(
                depth_in, max_mtp_k, device_.is_spark, can_use_pca, has_mxfp4_draft,
                env_pca_max_b, weights_.pca_draft_head.rank, env_pca_k, env_mtp_cache_only, used_k);
        } else if (env_alloc_v2) {
            allocate_multi_stream_depths_v2(
                depth_in, max_mtp_k, device_.is_spark, can_use_pca, has_mxfp4_draft,
                env_pca_max_b, weights_.pca_draft_head.rank, env_pca_k, env_mtp_cache_only, used_k);
        } else {
            allocate_multi_stream_depths(depth_in, max_mtp_k, device_.is_spark, use_pca_for_alloc, used_k);
        }

        int max_gpu_draft_k = 0;
        bool any_spec = false;
        bool any_sparse_draft = false;
        for (int b = 0; b < B; ++b) {
            if (depth_in[b].copy_k > 0 && used_k[b] > 0) {
                used_copy_draft[b] = true;
            } else if (used_k[b] > 0) {
                max_gpu_draft_k = std::max(max_gpu_draft_k, used_k[b]);
                if (use_stochastic_spec[b]) any_sparse_draft = true;
            }
            if (used_k[b] > 0) any_spec = true;
            if (used_k[b] == 0) active[dec_slots[b]]->plain_probe_count++;
            else                active[dec_slots[b]]->plain_probe_count = 0;
        }

        // Advance per-lane Philox step counter ONCE per decode cycle (shared across draft/accept/mix/outside/inside)
        std::vector<uint64_t> lane_rng_step(B, 0);
        for (int b = 0; b < B; ++b) {
            lane_rng_step[b] = active[dec_slots[b]]->rng_step++;
        }

        // 3.2 Zero-Sync Batched Multi-Stream MTP Drafting + Single-Pass Verify Pipeline!
        static const bool env_step_prof = []() {
            const char* e = std::getenv("NC_STEP_PROFILE");
            return e ? (std::atoi(e) != 0) : false;
        }();
        auto t_prof_0 = std::chrono::steady_clock::now();

        if (paged_kv_enabled_) {
            for (int b = 0; b < B; ++b) {
                int s = dec_slots[b];
                if (!ensure_slot_kv_pages(s, pos_before[b] + used_k[b] + 2, main_stream_)) {
                    used_k[b] = 0;
                    used_copy_draft[b] = false;
                }
            }
            max_gpu_draft_k = 0;
            any_spec = false;
            any_sparse_draft = false;
            for (int b = 0; b < B; ++b) {
                if (!used_copy_draft[b] && used_k[b] > 0) {
                    max_gpu_draft_k = std::max(max_gpu_draft_k, used_k[b]);
                    if (use_stochastic_spec[b]) any_sparse_draft = true;
                }
                if (used_k[b] > 0) any_spec = true;
            }
        }

        const int stride_map = scratch_.max_win_slots;
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < 4; ++i) {
                scratch_.h_pin_win[b * 4 + i] = verify_window[b][i];
            }
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(
            scratch_.d_verify_window, scratch_.h_pin_win,
            static_cast<size_t>(B * 4) * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));

        // Zero active 32 KiB support bitsets + counts ONCE before any draft step (static & graph-safe!)
        if (any_sparse_draft) {
            int active_props = B * 3;
            NC_CUDA_CHECK(cudaMemsetAsync(
                scratch_.draft_arena.bitsets, 0,
                static_cast<size_t>(active_props) * SPARSE_BITSET_U32 * sizeof(uint32_t), main_stream_));
            NC_CUDA_CHECK(cudaMemsetAsync(
                scratch_.draft_arena.counts, 0,
                static_cast<size_t>(active_props) * sizeof(int32_t), main_stream_));
        }

        if (max_gpu_draft_k > 0) {
            for (int b = 0; b < B; ++b) {
                if (!used_copy_draft[b] && used_k[b] > 0) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        scratch_.mtp_prev_h + static_cast<size_t>(b) * D,
                        active[dec_slots[b]]->d_mtp_hidden, dim_bytes,
                        cudaMemcpyDeviceToDevice, main_stream_));
                }
            }

            std::vector<int> active_b;
            std::vector<SpecLane> draft_lanes;

            for (int d = 0; d < max_gpu_draft_k; ++d) {
                active_b.clear();
                draft_lanes.clear();
                int32_t* h_map_d = scratch_.h_pin_map + d * stride_map;
                int32_t* d_map_d = scratch_.d_idx_map + d * stride_map;
                DraftLaneDesc* h_dd_d = scratch_.h_pin_draft_descs + d * num_slots;
                DraftLaneDesc* d_dd_d = scratch_.d_draft_descs + d * num_slots;

                for (int b = 0; b < B; ++b) {
                    if (!used_copy_draft[b] && d < used_k[b]) {
                        int ai = static_cast<int>(active_b.size());
                        active_b.push_back(b);
                        h_map_d[ai] = b * 4 + d;
                        draft_lanes.push_back(SpecLane{dec_slots[b], ai, 1, mtp_base_pos[b] + d});
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.mtp_hidden + static_cast<size_t>(ai) * D,
                            scratch_.mtp_prev_h + static_cast<size_t>(b) * D,
                            dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));

                        auto& sess = *active[dec_slots[b]];
                        const auto& params = sess.req.params;
                        DraftLaneDesc dd{};
                        dd.prop_slot    = use_stochastic_spec[b] ? (b * 3 + d) : -1;
                        dd.out_win_idx  = b * 4 + d + 1;
                        dd.logical_lane = b;
                        dd.draft_depth  = d;
                        dd.temperature  = use_stochastic_spec[b]
                            ? std::max(0.05f, params.temperature * env_draft_temp_d[d])
                            : params.temperature;
                        dd.min_p        = use_stochastic_spec[b]
                            ? ((env_draft_minp_d[d] >= 0.0f) ? env_draft_minp_d[d]
                               : ((params.min_p > 0.0f) ? std::min(params.min_p, 0.002f) : 0.002f))
                            : params.min_p;
                        dd.greedy       = use_stochastic_spec[b] ? 0 : 1;
                        dd.rng_key      = params.seed;
                        dd.rng_step     = lane_rng_step[b];
                        h_dd_d[ai]      = dd;
                    }
                }
                int B_d = static_cast<int>(active_b.size());
                if (B_d == 0) break;

                NC_CUDA_CHECK(cudaMemcpyAsync(d_map_d, h_map_d,
                                              static_cast<size_t>(B_d) * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, main_stream_));
                NC_CUDA_CHECK(cudaMemcpyAsync(d_dd_d, h_dd_d,
                                              static_cast<size_t>(B_d) * sizeof(DraftLaneDesc),
                                              cudaMemcpyHostToDevice, main_stream_));

                // Round 2 Step 2.1: Per-depth B_d head dispatch!
                const bool use_pca_d = can_use_pca && (B_d <= env_pca_max_b || !has_mxfp4_draft);
                const bool want_stop_gate = (d == 0 && env_stop_gate_pmax > 0.0f && max_gpu_draft_k >= 2 && use_pca_d);
                const int head_mode = use_pca_d ? 0 : (has_mxfp4_draft ? 1 : 2);

                int max_valid_mtp = 0;
                for (int ai = 0; ai < B_d; ++ai) {
                    int mv = draft_lanes[ai].start_pos + 1;
                    if (mv > max_valid_mtp) max_valid_mtp = mv;
                }
                const bool long_ctx_mtp = (max_valid_mtp > weights_.cfg.dsa_topk);
                const int64_t mtp_score_cap = static_cast<int64_t>(scratch_.max_score_rows) * slots_[draft_lanes[0].slot_id].max_seq_len;
                const int mtp_score_stride = static_cast<int>((mtp_score_cap / std::max(1, B_d)) & ~int64_t(15));
                const bool can_mtp_graph = mtp_graph_enabled_ && !want_stop_gate &&
                    (B_d >= 1 && B_d <= SmqaLaneBatch::MAX_LANES) &&
                    (!long_ctx_mtp || max_valid_mtp <= mtp_score_stride) &&
                    (B_d == 1 || moe_small_dedup_warmed_);

                if (can_mtp_graph) {
                    SmqaLaneBatch& msb = scratch_.h_pin_smqa_lane_batch[d];
                    msb.num_lanes  = B_d;
                    msb.max_rows   = 1;
                    msb.total_rows = B_d;
                    msb.score_stride = mtp_score_stride;
                    msb.kv_layer_stride_rows = slots_[draft_lanes[0].slot_id].kv_layer_stride_rows;
                    for (int ai = 0; ai < B_d; ++ai) {
                        const auto& ln = draft_lanes[ai];
                        auto& st = slots_[ln.slot_id];
                        msb.row0[ai]       = ai;
                        msb.rows[ai]       = 1;
                        msb.start_pos[ai]  = ln.start_pos;
                        msb.kv_cache[ai]   = st.smqa_kv_cache;
                        msb.idx_cache[ai]  = st.smqa_idx_cache;
                        msb.page_table[ai] = st.smqa_page_table;
                    }
                    int mtp_sids[SmqaLaneBatch::MAX_LANES];
                    for (int ai = 0; ai < B_d; ++ai) mtp_sids[ai] = draft_lanes[ai].slot_id;
                    NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_smqa_lane_batch + d, &msb,
                                                  sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, main_stream_));
                    if (long_ctx_mtp) {
                        build_dsa_shared_plan(msb, mtp_sids, weights_.cfg.dsa_topk, scratch_.h_pin_dsa_shared_plan[d]);
                        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_dsa_shared_plan + d, &scratch_.h_pin_dsa_shared_plan[d],
                                                      sizeof(DsaSharedPlan), cudaMemcpyHostToDevice, main_stream_));
                    }

                    uint64_t mkey = (static_cast<uint64_t>(B_d) << 16) |
                                    (static_cast<uint64_t>(d) << 8) |
                                    (static_cast<uint64_t>(head_mode) << 2) |
                                    (long_ctx_mtp ? 1ULL : 0ULL);
                    auto mit = mtp_draft_graphs_.find(mkey);
                    if (mit == mtp_draft_graphs_.end()) {
                        cudaGraph_t graph = nullptr;
                        NC_CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
                        launch_gather_draft_tokens(scratch_.d_verify_window, d_map_d, scratch_.d_tokens, B_d, main_stream_);
                        emit_mtp_dev_kernels(B_d, long_ctx_mtp, scratch_.d_smqa_lane_batch + d, scratch_.d_dsa_shared_plan + d);
                        if (head_mode == 0) {
                            launch_pca_draft_batched(
                                scratch_.mtp_hidden, B_d,
                                weights_.pca_draft_head, weights_.lm_head,
                                d_dd_d, env_pca_k,
                                scratch_.pca_h_proj, scratch_.pca_short_ids, scratch_.pca_short_logits,
                                scratch_.draft_arena, scratch_.d_verify_window, main_stream_, nullptr);
                        } else if (head_mode == 1) {
                            launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head_draft,
                                                  scratch_.logits_f32, B_d, main_stream_);
                            launch_dense_logits_to_sparse_draft(
                                scratch_.logits_f32, B_d, V, d_dd_d,
                                scratch_.pv_scratch, scratch_.draft_arena, scratch_.d_verify_window, main_stream_);
                        } else {
                            launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head,
                                                  scratch_.logits_f32, B_d, main_stream_);
                            launch_dense_logits_to_sparse_draft(
                                scratch_.logits_f32, B_d, V, d_dd_d,
                                scratch_.pv_scratch, scratch_.draft_arena, scratch_.d_verify_window, main_stream_);
                        }
                        NC_CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
                        cudaGraphExec_t exec = nullptr;
                        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                        NC_CUDA_CHECK(cudaGraphDestroy(graph));
                        mit = mtp_draft_graphs_.emplace(mkey, exec).first;
                    }
                    NC_CUDA_CHECK(cudaGraphLaunch(mit->second, main_stream_));
                } else {
                    launch_gather_draft_tokens(scratch_.d_verify_window, d_map_d, scratch_.d_tokens, B_d, main_stream_);
                    forward_mtp_lanes(scratch_.d_tokens, scratch_.mtp_hidden,
                                      draft_lanes.data(), B_d, B_d, scratch_.mtp_hidden);
                    if (B_d >= 2) moe_small_dedup_warmed_ = true;
                    if (use_pca_d) {
                        launch_pca_draft_batched(
                            scratch_.mtp_hidden, B_d,
                            weights_.pca_draft_head, weights_.lm_head,
                            d_dd_d, env_pca_k,
                            scratch_.pca_h_proj, scratch_.pca_short_ids, scratch_.pca_short_logits,
                            scratch_.draft_arena, scratch_.d_verify_window, main_stream_,
                            want_stop_gate ? scratch_.d_draft_stats : nullptr);
                    } else if (has_mxfp4_draft) {
                        launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head_draft,
                                              scratch_.logits_f32, B_d, main_stream_);
                        launch_dense_logits_to_sparse_draft(
                            scratch_.logits_f32, B_d, V, d_dd_d,
                            scratch_.pv_scratch, scratch_.draft_arena, scratch_.d_verify_window, main_stream_);
                    } else {
                        launch_linear_f32_out(scratch_.mtp_hidden, weights_.lm_head,
                                              scratch_.logits_f32, B_d, main_stream_);
                        launch_dense_logits_to_sparse_draft(
                            scratch_.logits_f32, B_d, V, d_dd_d,
                            scratch_.pv_scratch, scratch_.draft_arena, scratch_.d_verify_window, main_stream_);
                    }
                }

                // Round 3 Bet 3.4 (Opt-In): Exact Stopping-Time Confidence Gate after d=0!
                // Keeps sampled x_1 in verified prefix, stops drafting x_2..x_k when p_max < threshold (TV = 0 exact!).
                if (want_stop_gate) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(
                        scratch_.h_pin_draft_stats, scratch_.d_draft_stats,
                        static_cast<size_t>(B_d) * sizeof(DraftRowStats),
                        cudaMemcpyDeviceToHost, main_stream_));
                    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                    if (B == 1) {
                        int b0 = active_b[0];
                        if (use_stochastic_spec[b0] && used_k[b0] > 1 &&
                            scratch_.h_pin_draft_stats[0].p_max < env_stop_gate_pmax) {
                            used_k[b0] = 1;
                            max_gpu_draft_k = 1;
                        }
                    } else {
                        // Lockstep wave gate for B > 1 so no lane becomes a straggler
                        float mean_pmax = 0.0f;
                        int n_stoch = 0;
                        for (int ai = 0; ai < B_d; ++ai) {
                            int b = active_b[ai];
                            if (use_stochastic_spec[b] && used_k[b] > 1) {
                                mean_pmax += scratch_.h_pin_draft_stats[ai].p_max;
                                n_stoch++;
                            }
                        }
                        if (n_stoch > 0 && (mean_pmax / n_stoch) < env_stop_gate_pmax) {
                            for (int ai = 0; ai < B_d; ++ai) {
                                int b = active_b[ai];
                                if (used_k[b] > 1) used_k[b] = 1;
                            }
                            max_gpu_draft_k = 1;
                        }
                    }
                }

                for (int ai = 0; ai < B_d; ++ai) {
                    int b = active_b[ai];
                    if (d + 1 < used_k[b]) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.mtp_prev_h + static_cast<size_t>(b) * D,
                            scratch_.mtp_hidden + static_cast<size_t>(ai) * D,
                            dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                    }
                }
            }
        }

        // 3.3 Single-Pass Ragged Multi-Stream Verify (ONE weight read across ALL R <= 16 rows!)
        std::vector<SpecLane> verify_lanes(B);
        int32_t* h_pack_map = scratch_.h_pin_map + 3 * stride_map;
        int32_t* d_pack_map = scratch_.d_idx_map + 3 * stride_map;
        int total_rows = 0;
        for (int b = 0; b < B; ++b) {
            int w = used_k[b] + 1;
            verify_lanes[b] = SpecLane{dec_slots[b], total_rows, w, pos_before[b]};
            for (int i = 0; i < w; ++i) {
                h_pack_map[total_rows + i] = b * 4 + i;
            }
            total_rows += w;
        }

        // 3.4 Prepare P0.1 Parallel Verify descriptors BEFORE trunk launch so Extended Trunk+LM+PV Graph
        //     captures pack_verify_tokens + 40-block Trunk + LM_head + pv_k1/k2/k3 in ONE single graph!
        int verify_max_rows = 0;
        int verify_max_valid = 0;
        for (int b = 0; b < B; ++b) {
            auto& sess = *active[dec_slots[b]];
            const auto& params = sess.req.params;
            int r0 = verify_lanes[b].row0;
            int k  = used_k[b];
            if (verify_lanes[b].rows > verify_max_rows) verify_max_rows = verify_lanes[b].rows;
            int mv = verify_lanes[b].start_pos + verify_lanes[b].rows;
            if (mv > verify_max_valid) verify_max_valid = mv;
            bool is_greedy = params.greedy || (params.temperature <= 1e-6f);
            int prop_mode = 0;
            if (!is_greedy && k > 0) {
                prop_mode = used_copy_draft[b] ? 1 : (use_stochastic_spec[b] ? 2 : 0);
            }

            ParallelVerifyLaneDesc ld{};
            ld.row0        = r0;
            ld.k           = k;
            ld.prop_mode   = prop_mode;
            ld.prop_base   = b * 3;
            ld.win_base    = b * 4;
            ld.temperature = params.temperature;
            ld.min_p       = params.min_p;
            ld.greedy      = is_greedy ? 1 : 0;
            ld.rng_key     = params.seed;
            ld.rng_step    = lane_rng_step[b];
            scratch_.h_pin_pv_lanes[b] = ld;

            for (int i = 0; i <= k; ++i) {
                ParallelVerifyRowDesc rd{};
                rd.lane_idx      = b;
                rd.row_pos       = i;
                rd.prop_mode     = (i < k) ? prop_mode : 0;
                rd.prop_slot     = (i < k && prop_mode == 2) ? (b * 3 + i) : -1;
                rd.draft_win_idx = (i < k) ? (b * 4 + i + 1) : -1;
                rd.temperature   = params.temperature;
                rd.min_p         = params.min_p;
                rd.greedy        = is_greedy ? 1 : 0;
                rd.rng_key       = params.seed;
                rd.rng_step      = lane_rng_step[b];
                scratch_.h_pin_pv_rows[r0 + i] = rd;
            }
        }

        const bool ext_long_ctx = (verify_max_valid > weights_.cfg.dsa_topk);
        const int64_t ext_score_cap = static_cast<int64_t>(scratch_.max_score_rows) * slots_[verify_lanes[0].slot_id].max_seq_len;
        const int ext_score_stride = static_cast<int>((ext_score_cap / std::max(1, total_rows)) & ~int64_t(15));
        const bool can_ext_graph = trunk_graph_enabled_ && !env_pv_telemetry &&
            (total_rows >= 1 && total_rows <= 32) &&
            (B >= 1 && B <= SmqaLaneBatch::MAX_LANES) &&
            (!ext_long_ctx || verify_max_valid <= ext_score_stride) &&
            (total_rows == 1 || moe_small_dedup_warmed_);

        if (can_ext_graph) {
            GdpRingLaneBatch& gb = *scratch_.h_pin_gdp_lane_batch;
            gb.num_lanes = B;
            SmqaLaneBatch& sb = scratch_.h_pin_smqa_lane_batch[3];
            sb.num_lanes  = B;
            sb.max_rows   = verify_max_rows;
            sb.total_rows = total_rows;
            sb.score_stride = ext_score_stride;
            sb.kv_layer_stride_rows = slots_[verify_lanes[0].slot_id].kv_layer_stride_rows;
            for (int l = 0; l < B; ++l) {
                const auto& ln = verify_lanes[l];
                auto& st = slots_[ln.slot_id];
                gb.row0[l]          = ln.row0;
                gb.rows[l]          = ln.rows;
                gb.committed_buf[l] = st.gdp_committed_buf;
                gb.write_ring[l]    = (any_spec && ln.rows > 1) ? 1 : 0;
                gb.pending_tau[l]   = st.gdp_pending_tau;
                gb.read_bank[l]     = st.gdp_replay_read_bank;
                gb.conv_ring[l]     = st.gdp_conv_ring;
                gb.ssm_anchor[l]    = st.gdp_ssm_anchor;
                gb.ssm_replay[l]    = st.gdp_ssm_replay;

                sb.row0[l]       = ln.row0;
                sb.rows[l]       = ln.rows;
                sb.start_pos[l]  = ln.start_pos;
                sb.kv_cache[l]   = st.smqa_kv_cache;
                sb.idx_cache[l]  = st.smqa_idx_cache;
                sb.page_table[l] = st.smqa_page_table;
            }
            int ext_sids[SmqaLaneBatch::MAX_LANES];
            for (int l = 0; l < B; ++l) ext_sids[l] = verify_lanes[l].slot_id;
            NC_CUDA_CHECK(cudaMemcpyAsync(d_pack_map, h_pack_map,
                                          static_cast<size_t>(total_rows) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, main_stream_));
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_gdp_lane_batch, scratch_.h_pin_gdp_lane_batch,
                                          sizeof(GdpRingLaneBatch), cudaMemcpyHostToDevice, main_stream_));
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_smqa_lane_batch + 3, &sb,
                                          sizeof(SmqaLaneBatch), cudaMemcpyHostToDevice, main_stream_));
            if (ext_long_ctx) {
                build_dsa_shared_plan(sb, ext_sids, weights_.cfg.dsa_topk, scratch_.h_pin_dsa_shared_plan[3]);
                NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_dsa_shared_plan + 3, &scratch_.h_pin_dsa_shared_plan[3],
                                              sizeof(DsaSharedPlan), cudaMemcpyHostToDevice, main_stream_));
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_pv_rows, scratch_.h_pin_pv_rows,
                                          static_cast<size_t>(total_rows) * sizeof(ParallelVerifyRowDesc),
                                          cudaMemcpyHostToDevice, main_stream_));
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_pv_lanes, scratch_.h_pin_pv_lanes,
                                          static_cast<size_t>(B) * sizeof(ParallelVerifyLaneDesc),
                                          cudaMemcpyHostToDevice, main_stream_));

            uint64_t ekey = (static_cast<uint64_t>(B) << 28) |
                            (static_cast<uint64_t>(verify_max_rows) << 20) |
                            (static_cast<uint64_t>(total_rows) << 8) |
                            (ext_long_ctx ? 2ULL : 0ULL) |
                            (env_block_verify ? 1ULL : 0ULL);
            auto eit = ext_trunk_graphs_.find(ekey);
            if (eit == ext_trunk_graphs_.end()) {
                cudaGraph_t graph = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
                launch_pack_verify_tokens(scratch_.d_verify_window, d_pack_map, scratch_.d_tokens, total_rows, main_stream_);
                emit_trunk_dev_kernels(B, verify_max_rows, total_rows, ext_long_ctx,
                                       scratch_.d_smqa_lane_batch + 3, scratch_.d_dsa_shared_plan + 3);
                launch_linear_f32_out(scratch_.final_hidden, weights_.lm_head,
                                      scratch_.logits_f32, total_rows, main_stream_);
                launch_parallel_block_verify(
                    scratch_.logits_f32, total_rows, B, V,
                    scratch_.d_pv_rows, scratch_.d_pv_lanes,
                    scratch_.draft_arena, scratch_.d_verify_window,
                    scratch_.pv_scratch, scratch_.d_pv_accepted, scratch_.d_pv_next_tok,
                    env_block_verify, main_stream_, scratch_.d_pv_sw, nullptr);
                NC_CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                NC_CUDA_CHECK(cudaGraphDestroy(graph));
                eit = ext_trunk_graphs_.emplace(ekey, exec).first;
            }
            NC_CUDA_CHECK(cudaGraphLaunch(eit->second, main_stream_));
            for (int l = 0; l < B; ++l) {
                auto& st = slots_[verify_lanes[l].slot_id];
                st.cur_pos += verify_lanes[l].rows;
                if (!(any_spec && verify_lanes[l].rows > 1)) {
                    st.gdp_pending_tau = 0;
                }
            }
        } else {
            NC_CUDA_CHECK(cudaMemcpyAsync(d_pack_map, h_pack_map,
                                          static_cast<size_t>(total_rows) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, main_stream_));
            launch_pack_verify_tokens(scratch_.d_verify_window, d_pack_map, scratch_.d_tokens, total_rows, main_stream_);

            if (env_pv_telemetry) {
                NC_CUDA_CHECK(cudaMemsetAsync(scratch_.d_moe_uniq_sum, 0, sizeof(int32_t), main_stream_));
                set_moe_small_uniq_counter(scratch_.d_moe_uniq_sum);
            }
            if (B == 1 && (!trunk_graph_enabled_ || env_pv_telemetry)) {
                forward_trunk(scratch_.d_tokens, total_rows, any_spec, scratch_.final_hidden,
                              nullptr, nullptr, dec_slots[0]);
            } else {
                forward_trunk_lanes(scratch_.d_tokens, verify_lanes.data(), B, total_rows,
                                    any_spec, scratch_.final_hidden);
            }
            if (env_pv_telemetry) {
                set_moe_small_uniq_counter(nullptr);
            }
            launch_linear_f32_out(scratch_.final_hidden, weights_.lm_head,
                                  scratch_.logits_f32, total_rows, main_stream_);

            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_pv_rows, scratch_.h_pin_pv_rows,
                                          static_cast<size_t>(total_rows) * sizeof(ParallelVerifyRowDesc),
                                          cudaMemcpyHostToDevice, main_stream_));
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_pv_lanes, scratch_.h_pin_pv_lanes,
                                          static_cast<size_t>(B) * sizeof(ParallelVerifyLaneDesc),
                                          cudaMemcpyHostToDevice, main_stream_));

            launch_parallel_block_verify(
                scratch_.logits_f32, total_rows, B, V,
                scratch_.d_pv_rows, scratch_.d_pv_lanes,
                scratch_.draft_arena, scratch_.d_verify_window,
                scratch_.pv_scratch, scratch_.d_pv_accepted, scratch_.d_pv_next_tok,
                env_block_verify, main_stream_, scratch_.d_pv_sw,
                env_pv_telemetry ? scratch_.d_pv_oracle : nullptr);
        }

        // ONE SINGLE CPU-GPU synchronization per entire multi-draft decode step (piggybacks exact s_w[1..3]!)
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_pv_accepted, scratch_.d_pv_accepted,
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, main_stream_));
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_pv_next_tok, scratch_.d_pv_next_tok,
                                      static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, main_stream_));
        NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_pv_sw, scratch_.d_pv_sw,
                                      static_cast<size_t>(B * 3) * sizeof(float),
                                      cudaMemcpyDeviceToHost, main_stream_));
        if (env_pv_telemetry) {
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_pv_oracle, scratch_.d_pv_oracle,
                                          static_cast<size_t>(B) * sizeof(PvOracleStats),
                                          cudaMemcpyDeviceToHost, main_stream_));
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_moe_uniq_sum, scratch_.d_moe_uniq_sum,
                                          sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
        }
        if (max_gpu_draft_k > 0) {
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.h_pin_win, scratch_.d_verify_window,
                                          static_cast<size_t>(B * 4) * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, main_stream_));
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        auto t_prof_sync = env_step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (env_pv_telemetry) {
            struct TelBucket {
                int64_t waves = 0;
                int64_t rows_sum = 0;
                int64_t uniq_sum = 0;
                int64_t sparse_lanes = 0;
                int64_t k2_lanes = 0;
                int64_t k3_lanes = 0;
                double w1_sum = 0.0, w2_sum = 0.0, w3_sum = 0.0;
                double d0_sum = 0.0, d0_out_sum = 0.0;
                double g_top2_sum = 0.0, g_oracle_sum = 0.0, g_cond_sum = 0.0;
                double g_top2_k3_sum = 0.0, g_oracle_k3_sum = 0.0;
                double g_top2_k2_sum = 0.0, g_oracle_k2_sum = 0.0;
            };
            static TelBucket tel[5];
            int bi = std::min(4, std::max(1, B));
            auto& tb = tel[bi];
            tb.waves++;
            tb.rows_sum += total_rows;
            tb.uniq_sum += scratch_.h_pin_moe_uniq_sum[0];
            for (int b = 0; b < B; ++b) {
                const auto& os = scratch_.h_pin_pv_oracle[b];
                if (os.d0 >= 0.0f) {
                    tb.sparse_lanes++;
                    tb.w1_sum       += os.w1;
                    tb.d0_sum       += os.d0;
                    tb.d0_out_sum   += os.d0_out;
                    tb.g_top2_sum   += os.g_top2;
                    tb.g_oracle_sum += os.g_oracle_in;
                    tb.g_cond_sum   += os.g_cond_s;
                    if (os.w2 >= 0.0f) {
                        tb.k2_lanes++;
                        tb.w2_sum        += os.w2;
                        tb.g_top2_k2_sum += os.g_top2;
                        tb.g_oracle_k2_sum += os.g_oracle_in;
                    }
                    if (os.w3 >= 0.0f) {
                        tb.k3_lanes++;
                        tb.w3_sum        += os.w3;
                        tb.g_top2_k3_sum += os.g_top2;
                        tb.g_oracle_k3_sum += os.g_oracle_in;
                    }
                }
            }
            if ((tb.waves % 100) == 0 && tb.sparse_lanes > 0) {
                double n  = static_cast<double>(tb.sparse_lanes);
                double n2 = std::max(1.0, static_cast<double>(tb.k2_lanes));
                double n3 = std::max(1.0, static_cast<double>(tb.k3_lanes));
                std::fprintf(stderr,
                    "[PV_TEL B=%d waves=%lld avg_R=%.2f uniq28L=%.1f/step (%.2f/L) sparse=%lld] "
                    "w1=%.4f w2=%.4f(n=%lld) w3=%.4f(n=%lld) | D0=%.4f Dout=%.4f | "
                    "G_top2=%.4f G_cond=%.4f G_ora_in=%.4f | "
                    "dE_R4(top2)=%+.4f dE_R4(ora)=%+.4f | dE_R3(top2)=%+.4f dE_R3(ora)=%+.4f\n",
                    bi, (long long)tb.waves,
                    static_cast<double>(tb.rows_sum) / tb.waves,
                    static_cast<double>(tb.uniq_sum) / tb.waves,
                    static_cast<double>(tb.uniq_sum) / (tb.waves * 28.0),
                    (long long)tb.sparse_lanes,
                    tb.w1_sum / n, tb.w2_sum / n2, (long long)tb.k2_lanes,
                    tb.w3_sum / n3, (long long)tb.k3_lanes,
                    tb.d0_sum / n, tb.d0_out_sum / n,
                    tb.g_top2_sum / n, tb.g_cond_sum / n, tb.g_oracle_sum / n,
                    (tb.g_top2_k3_sum - tb.w3_sum) / n3, (tb.g_oracle_k3_sum - tb.w3_sum) / n3,
                    (tb.g_top2_k2_sum - tb.w2_sum) / n2, (tb.g_oracle_k2_sum - tb.w2_sum) / n2);
                std::fflush(stderr);
            }
        }

        if (max_gpu_draft_k > 0) {
            for (int b = 0; b < B; ++b) {
                if (!used_copy_draft[b]) {
                    for (int i = 1; i <= used_k[b]; ++i) {
                        verify_window[b][i] = scratch_.h_pin_win[b * 4 + i];
                    }
                }
            }
        }

        // 3.5 Commit Tokens, Roll Back Per-Slot GDP Snapshots & Build Unified MTP KV Catch-Up Batch!
        std::vector<int> last_commit_slot(B, 0);
        std::vector<int> committed_count(B, 1);
        std::vector<bool> lane_stopped(B, false);
        std::vector<SpecLane> catchup_lanes;
        std::vector<int> h_catchup_toks;
        int total_catchup_rows = 0;
        int total_newly_emitted = 0;

        for (int b = 0; b < B; ++b) {
            int s = dec_slots[b];
            auto& sess = *active[s];
            auto& st   = slots_[s];
            const auto& params = sess.req.params;
            int r0 = verify_lanes[b].row0;
            int k  = used_k[b];

            int tau      = std::max(0, std::min(k, static_cast<int>(scratch_.h_pin_pv_accepted[b])));
            int32_t ntok = scratch_.h_pin_pv_next_tok[b];

            int accepted  = 0;
            bool stopped  = false;
            int last_slot = 0;

            for (int i = 0; i < tau; ++i) {
                accepted++;
                last_slot = i + 1;
                sess.stats.generated_tokens++;
                total_newly_emitted++;
                bool ok = sess.req.on_token ? sess.req.on_token(verify_window[b][i + 1]) : true;
                if (!ok || sess.is_stop(verify_window[b][i + 1]) ||
                    sess.stats.generated_tokens >= params.max_tokens) {
                    stopped = true;
                    break;
                }
            }

            if (!stopped) {
                last_slot = tau;
                sess.cur_tok = ntok;
                sess.stats.generated_tokens++;
                total_newly_emitted++;
                bool ok = sess.req.on_token ? sess.req.on_token(sess.cur_tok) : true;
                if (!ok || sess.is_stop(sess.cur_tok) ||
                    sess.stats.generated_tokens >= params.max_tokens) {
                    stopped = true;
                }
            }

            last_commit_slot[b] = last_slot;
            committed_count[b]  = last_slot + 1;
            lane_stopped[b]     = stopped;

            sess.stats.mtp_cycles++;
            if (k > 0) {
                if (used_copy_draft[b]) {
                    sess.stats.copy_draft_proposed += k;
                    sess.stats.copy_draft_accepted += accepted;
                    copy_draft_accepted_total_.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
                    if (env_hier_copy && copy_match_lens[b] >= 4) {
                        // Independent cooldown for high-confidence >=4-gram matches
                        if (accepted == 0) {
                            sess.copy_long_miss++;
                            if (sess.copy_long_miss >= 2) {
                                sess.copy_long_cooldown = 3;
                                sess.copy_long_miss = 0;
                            }
                        } else {
                            sess.copy_long_miss = 0;
                        }
                    } else {
                        if (accepted == 0) {
                            sess.copy_miss_streak++;
                            if (sess.copy_miss_streak >= 2) {
                                sess.copy_cooldown = 4;
                                sess.copy_miss_streak = 0;
                            }
                        } else {
                            sess.copy_miss_streak = 0;
                        }
                    }
                } else {
                    sess.stats.mtp_drafted += k;
                    sess.stats.mtp_accepted += accepted;
                    mtp_drafted_total_.fetch_add(static_cast<uint64_t>(k), std::memory_order_relaxed);
                    mtp_accepted_total_.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
                    int trials = std::min(k, accepted + 1);
                    float obs_p = static_cast<float>(accepted) / static_cast<float>(trials);
                    sess.mtp_p_ema = 0.78f * sess.mtp_p_ema + 0.22f * obs_p;
                    // Round 3 Step 0: Update per-depth Rao-Blackwellized survival trackers from exact s_w[1..3]!
                    // Smoothly infer unattempted deeper depths from observed lower depth so k=2..3 never latch off!
                    for (int d = 0; d < 3; ++d) {
                        if (d < k) {
                            float sw_d = scratch_.h_pin_pv_sw[b * 3 + d];
                            if (sw_d >= 0.0f) {
                                sess.sw_ema[d] = 0.80f * sess.sw_ema[d] + 0.20f * sw_d;
                            }
                        } else if (d > 0) {
                            float cond_ratio = (d == 1) ? 0.64f : 0.66f;
                            sess.sw_ema[d] = 0.85f * sess.sw_ema[d] + 0.15f * (sess.sw_ema[d - 1] * cond_ratio);
                        }
                    }
                }
            }

            for (int c = 0; c < committed_count[b]; ++c) {
                sess.committed_tokens.push_back(verify_window[b][c]);
            }

            if (k > 0) {
                // Zero-copy GDP ring buffer rotation (always rotate when write_ring=1 i.e. rows = k+1 > 1!)
                commit_gdp_spec_snapshot(last_slot, s);
            }
            st.cur_pos = pos_before[b] + committed_count[b];

            // Schedule exact MTP KV catch-up rows (so smqa_kv_cache[8] has ZERO holes & NEVER desyncs!)
            if (sess.mtp_synced && max_mtp_k > 0) {
                if (!stopped) {
                    if (used_copy_draft[b]) {
                        int c = committed_count[b];
                        catchup_lanes.push_back(SpecLane{s, total_catchup_rows, c, mtp_base_pos[b]});
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.mtp_prev_h + static_cast<size_t>(total_catchup_rows) * D,
                            sess.d_mtp_hidden, dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                        if (c > 1) {
                            NC_CUDA_CHECK(cudaMemcpyAsync(
                                scratch_.mtp_prev_h + static_cast<size_t>(total_catchup_rows + 1) * D,
                                scratch_.final_hidden + static_cast<size_t>(r0) * D,
                                static_cast<size_t>(c - 1) * dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                        }
                        for (int j = 0; j < c; ++j) h_catchup_toks.push_back(verify_window[b][j]);
                        total_catchup_rows += c;
                    } else if (k == 0) {
                        catchup_lanes.push_back(SpecLane{s, total_catchup_rows, 1, mtp_base_pos[b]});
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.mtp_prev_h + static_cast<size_t>(total_catchup_rows) * D,
                            sess.d_mtp_hidden, dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                        h_catchup_toks.push_back(verify_window[b][0]);
                        total_catchup_rows += 1;
                    } else if (last_slot == k) {
                        // All k GPU drafts accepted: write the (k+1)-th MTP KV row (final_hidden[r0+k-1], verify_window[k])!
                        catchup_lanes.push_back(SpecLane{s, total_catchup_rows, 1, mtp_base_pos[b] + k});
                        NC_CUDA_CHECK(cudaMemcpyAsync(
                            scratch_.mtp_prev_h + static_cast<size_t>(total_catchup_rows) * D,
                            scratch_.final_hidden + static_cast<size_t>(r0 + k - 1) * D,
                            dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                        h_catchup_toks.push_back(verify_window[b][k]);
                        total_catchup_rows += 1;
                    }
                    st.mtp_pos = mtp_base_pos[b] + committed_count[b];
                } else {
                    if (used_copy_draft[b] || k == 0 || last_slot == k) {
                        sess.mtp_synced = false; // Terminal stop skipped catch-up; mark unsynced for gen_ckpt safety
                    } else {
                        st.mtp_pos = mtp_base_pos[b] + committed_count[b];
                    }
                }
            }
        }

        generation_tokens_total_.fetch_add(static_cast<uint64_t>(total_newly_emitted), std::memory_order_relaxed);

        // Execute ONE single batched MTP KV catch-up pass across ALL lanes that need it!
        // Round 2 Step 2.2: Cache-only MTP skips Q[0..4095], DSA scoring, SMQA attn, wo, shared & routed MoE!
        if (total_catchup_rows > 0) {
            for (int i = 0; i < total_catchup_rows; ++i) scratch_.h_pin_toks[i] = h_catchup_toks[i];
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_tokens, scratch_.h_pin_toks,
                                          static_cast<size_t>(total_catchup_rows) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, main_stream_));
            if (env_mtp_cache_only) {
                forward_mtp_cache_only_lanes(scratch_.d_tokens, scratch_.mtp_prev_h,
                                             catchup_lanes.data(), static_cast<int>(catchup_lanes.size()),
                                             total_catchup_rows);
            } else {
                forward_mtp_lanes(scratch_.d_tokens, scratch_.mtp_prev_h,
                                  catchup_lanes.data(), static_cast<int>(catchup_lanes.size()),
                                  total_catchup_rows, scratch_.mtp_hidden);
            }
        }

        // Update each lane's d_mtp_hidden and finalize any completed streams
        for (int b = 0; b < B; ++b) {
            int s = dec_slots[b];
            auto& sess = *active[s];
            int r0 = verify_lanes[b].row0;
            NC_CUDA_CHECK(cudaMemcpyAsync(
                sess.d_mtp_hidden,
                scratch_.final_hidden + static_cast<size_t>(r0 + last_commit_slot[b]) * D,
                dim_bytes, cudaMemcpyDeviceToDevice, main_stream_));
            if (lane_stopped[b]) {
                finish_session(s);
            }
        }
        auto t_prof_end = std::chrono::steady_clock::now();
        {
            double dec_ms = std::chrono::duration<double, std::milli>(t_prof_end - t_prof_0).count();
            if (env_adm_credit_pct >= 100) {
                adm_credit_ms = std::max(adm_credit_ms, 1.0);
            } else {
                double earn = dec_ms * (static_cast<double>(env_adm_credit_pct) / static_cast<double>(100 - env_adm_credit_pct));
                adm_credit_ms = std::min(40.0, adm_credit_ms + earn);
            }
        }
        if (env_step_prof) {
            struct ProfAcc { int64_t n = 0; double gpu_ms = 0.0, post_ms = 0.0, rows = 0.0, tok = 0.0; };
            static ProfAcc pacc[33];
            int bi = std::min(32, std::max(1, B));
            pacc[bi].n++;
            pacc[bi].gpu_ms  += std::chrono::duration<double, std::milli>(t_prof_sync - t_prof_0).count();
            pacc[bi].post_ms += std::chrono::duration<double, std::milli>(t_prof_end - t_prof_sync).count();
            pacc[bi].rows    += static_cast<double>(total_rows);
            pacc[bi].tok     += static_cast<double>(total_newly_emitted);
            if ((pacc[bi].n % 50) == 0) {
                double n = static_cast<double>(pacc[bi].n);
                std::fprintf(stderr,
                    "[STEP_PROF B=%2d n=%lld avg_R=%.2f avg_tok=%.2f | gpu_to_sync=%.2f ms | host_ipc_catchup=%.2f ms | tot=%.2f ms | graph=%d]\n",
                    bi, (long long)pacc[bi].n, pacc[bi].rows / n, pacc[bi].tok / n,
                    pacc[bi].gpu_ms / n, pacc[bi].post_ms / n,
                    (pacc[bi].gpu_ms + pacc[bi].post_ms) / n, can_ext_graph ? 1 : 0);
                std::fflush(stderr);
            }
        }
    }

    for (int s = 0; s < num_slots; ++s) finish_session(s);
}

} // namespace nc
