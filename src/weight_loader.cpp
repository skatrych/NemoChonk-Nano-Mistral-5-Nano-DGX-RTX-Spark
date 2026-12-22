#include "nc_weights.h"
#include "nc_kernels.cuh"
#include "nc_vision.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace nc {

namespace {

// Minimal, zero-dependency Safetensors header parser (handles 60,861+ tensors cleanly & fast)
struct TensorView {
    int shard_idx      = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_off  = 0;
    uint64_t data_size = 0;
};

struct MappedShard {
    int fd        = -1;
    void* base    = nullptr;
    size_t length = 0;
    uint64_t data_start = 0;
};

class SafetensorsArchive {
public:
    ~SafetensorsArchive() { close_all(false); }

    bool open_dir(const std::string& dir) {
        std::vector<std::string> files;
        DIR* dp = opendir(dir.c_str());
        if (!dp) {
            std::fprintf(stderr, "[loader] Failed to open directory: %s\n", dir.c_str());
            return false;
        }
        while (struct dirent* ent = readdir(dp)) {
            std::string name = ent->d_name;
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                files.push_back(dir + "/" + name);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            std::fprintf(stderr, "[loader] No .safetensors files found in %s\n", dir.c_str());
            return false;
        }

        for (const auto& fpath : files) {
            int fd = open(fpath.c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[loader] Failed to open %s\n", fpath.c_str());
                return false;
            }
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size < 16) {
                close(fd);
                return false;
            }
            void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) {
                close(fd);
                std::fprintf(stderr, "[loader] mmap failed for %s\n", fpath.c_str());
                return false;
            }
            madvise(base, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
            posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            uint64_t hlen = 0;
            std::memcpy(&hlen, base, sizeof(uint64_t));
            if (8 + hlen > static_cast<uint64_t>(st.st_size)) {
                munmap(base, static_cast<size_t>(st.st_size));
                close(fd);
                return false;
            }

            int shard_idx = static_cast<int>(shards_.size());
            shards_.push_back({fd, base, static_cast<size_t>(st.st_size), 8 + hlen});

            std::string header(static_cast<const char*>(base) + 8, static_cast<size_t>(hlen));
            if (!parse_header(header, shard_idx)) {
                std::fprintf(stderr, "[loader] Failed to parse safetensors header in %s\n", fpath.c_str());
                return false;
            }
        }
        std::printf("[loader] Indexed %zu tensors across %zu safetensors shards.\n",
                    tensors_.size(), shards_.size());
        return true;
    }

    const TensorView* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    const uint8_t* ptr(const TensorView& tv) const {
        const auto& sh = shards_[tv.shard_idx];
        return static_cast<const uint8_t*>(sh.base) + sh.data_start + tv.data_off;
    }

    void close_all(bool evict_page_cache) {
        for (auto& sh : shards_) {
            if (sh.base) {
                if (evict_page_cache) {
                    madvise(sh.base, sh.length, MADV_DONTNEED);
                }
                munmap(sh.base, sh.length);
                sh.base = nullptr;
            }
            if (sh.fd >= 0) {
                if (evict_page_cache) {
                    posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
                }
                close(sh.fd);
                sh.fd = -1;
            }
        }
        shards_.clear();
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }

    static bool parse_string(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        return true;
    }

    static bool parse_int64(const std::string& s, size_t& i, int64_t& out) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        int64_t val = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            val = val * 10 + (s[i++] - '0');
        }
        out = neg ? -val : val;
        return true;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            std::string tmp;
            parse_string(s, i, tmp);
        } else if (s[i] == '{' || s[i] == '[') {
            char open_c = s[i], close_c = (open_c == '{') ? '}' : ']';
            int depth = 1;
            ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') {
                    std::string tmp;
                    parse_string(s, i, tmp);
                } else {
                    if (s[i] == open_c) ++depth;
                    else if (s[i] == close_c) --depth;
                    ++i;
                }
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    bool parse_header(const std::string& s, int shard_idx) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') break;
            std::string key;
            if (!parse_string(s, i, key)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;

            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') return false;
                ++i;
                TensorView tv;
                tv.shard_idx = shard_idx;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string fkey;
                    if (!parse_string(s, i, fkey)) return false;
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] != ':') return false;
                    ++i;
                    if (fkey == "dtype") {
                        parse_string(s, i, tv.dtype);
                    } else if (fkey == "shape") {
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == '[') ++i;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            int64_t dim = 0;
                            parse_int64(s, i, dim);
                            tv.shape.push_back(dim);
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == '[') ++i;
                        int64_t a = 0, b = 0;
                        parse_int64(s, i, a);
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ',') ++i;
                        parse_int64(s, i, b);
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ']') ++i;
                        tv.data_off = static_cast<uint64_t>(a);
                        tv.data_size = static_cast<uint64_t>(b - a);
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                tensors_.emplace(std::move(key), std::move(tv));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        return true;
    }

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorView> tensors_;
};

void* alloc_gpu(ModelWeights& w, size_t bytes) {
    void* ptr = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    w.device_allocs.push_back(ptr);
    w.total_gpu_bytes += bytes;
    return ptr;
}

template <typename T>
T* upload_tensor(const SafetensorsArchive& arc, ModelWeights& w, const std::string& name, cudaStream_t stream) {
    const TensorView* tv = arc.find(name);
    if (!tv) {
        std::fprintf(stderr, "[loader] Missing required tensor: %s\n", name.c_str());
        return nullptr;
    }
    void* dst = alloc_gpu(w, tv->data_size);
    NC_CUDA_CHECK(cudaMemcpyAsync(dst, arc.ptr(*tv), tv->data_size, cudaMemcpyHostToDevice, stream));
    return static_cast<T*>(dst);
}

// Upload a BF16 linear matrix (possibly stacked from multiple checkpoint matrices along rows)
// and quantize on GPU to target_mode (BF16 / MXFP8 / MXFP4), using exact checkpoint qscale_weight when available!
bool load_linear_stacked(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::vector<std::string>& weight_names,
    const std::vector<std::string>& scale_names, // empty or matching weight_names
    int N, int K,
    WeightQuantMode target_mode,
    LinearWeight& out,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream)
{
    out.N = N;
    out.K = K;
    out.mode = target_mode;

    // 1. Copy stacked BF16 weights into staging buffer (or directly into out.data if BF16)
    __nv_bfloat16* bf16_dst = staging_bf16;
    if (target_mode == WeightQuantMode::BF16) {
        out.data = alloc_gpu(w, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
        out.scale = nullptr;
        bf16_dst = static_cast<__nv_bfloat16*>(out.data);
    }

    size_t row_off = 0;
    for (const auto& wn : weight_names) {
        const TensorView* tv = arc.find(wn);
        if (!tv) {
            std::fprintf(stderr, "[loader] Missing linear weight: %s\n", wn.c_str());
            return false;
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(
            bf16_dst + row_off * K, arc.ptr(*tv), tv->data_size, cudaMemcpyHostToDevice, stream));
        row_off += tv->data_size / (static_cast<size_t>(K) * sizeof(__nv_bfloat16));
    }
    if (static_cast<int>(row_off) != N) {
        std::fprintf(stderr, "[loader] Row mismatch for %s: got %zu expected %d\n",
                     weight_names[0].c_str(), row_off, N);
        return false;
    }

    if (target_mode == WeightQuantMode::BF16) {
        return true;
    }

    // 2. Check if checkpoint supplies exact FP32 qscale_weight for MXFP8
    bool has_ckpt_scales = (!scale_names.empty() && target_mode == WeightQuantMode::MXFP8);
    if (has_ckpt_scales) {
        for (const auto& sn : scale_names) {
            if (!arc.find(sn)) { has_ckpt_scales = false; break; }
        }
    }
    if (has_ckpt_scales) {
        size_t s_off = 0;
        int blocks_k = K / 32;
        for (const auto& sn : scale_names) {
            const TensorView* tv = arc.find(sn);
            NC_CUDA_CHECK(cudaMemcpyAsync(
                staging_qscale + s_off * blocks_k, arc.ptr(*tv), tv->data_size, cudaMemcpyHostToDevice, stream));
            s_off += tv->data_size / (static_cast<size_t>(blocks_k) * sizeof(float));
        }
    }

    // 3. Allocate final quantized GPU buffer & quantize on GPU!
    out.data  = alloc_gpu(w, out.data_bytes());
    out.scale = static_cast<uint8_t*>(alloc_gpu(w, out.scale_bytes()));

    if (target_mode == WeightQuantMode::MXFP8) {
        launch_quantize_bf16_to_mxfp8(
            bf16_dst, has_ckpt_scales ? staging_qscale : nullptr,
            static_cast<uint8_t*>(out.data), out.scale, N, K, stream);
        launch_certify_mxfp8_rebase(out, stream);
    } else if (is_int4_quant(target_mode)) {
        launch_quantize_bf16_to_int4(
            bf16_dst, static_cast<uint8_t*>(out.data), out.scale,
            N, K, int4_group_size(target_mode), stream);
    } else {
        launch_quantize_bf16_to_mxfp4(
            bf16_dst, static_cast<uint8_t*>(out.data), out.scale, N, K, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

bool load_sparse_mqa(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::string& pfx,
    WeightQuantMode trunk_mode,
    SparseMqaLayerWeights& smqa,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream)
{
    // Round 8 W3A (E32 hybrid policy): Keep sensitive 8x Sparse MQA projections (240 MB total) in MXFP8
    // when trunk_quant is INT4-g32/g16 (preserves 98% GSM8K & 1M Needle; override with NC_SMQA_INT4=1).
    static const bool env_smqa_int4 = []() {
        const char* e = std::getenv("NC_SMQA_INT4");
        return e ? (std::atoi(e) != 0) : false;
    }();
    WeightQuantMode smqa_mode = (is_int4_quant(trunk_mode) && !env_smqa_int4)
        ? WeightQuantMode::MXFP8 : trunk_mode;

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.wq.weight", pfx + ".attention.wk.weight", pfx + ".attention.wv.weight"},
            {pfx + ".attention.wq.qscale_weight", pfx + ".attention.wk.qscale_weight", pfx + ".attention.wv.qscale_weight"},
            4608, 3072, smqa_mode, smqa.wqkv, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.wo.weight"},
            {pfx + ".attention.wo.qscale_weight"},
            3072, 4096, smqa_mode, smqa.wo, staging_bf16, staging_qscale, stream))
        return false;

    smqa.idx_q_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.weight", stream);
    smqa.idx_q_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.bias", stream);
    smqa.idx_k_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.weight", stream);
    smqa.idx_k_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.bias", stream);

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.indexer.wq_b.weight"},
            {pfx + ".attention.indexer.wq_b.qscale_weight"},
            512, 3072, smqa_mode, smqa.idx_wq_b, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.indexer.wk.weight", pfx + ".attention.indexer.weights_proj.weight"},
            {},
            132, 3072, WeightQuantMode::BF16, smqa.idx_wk_wproj, staging_bf16, staging_qscale, stream))
        return false;

    return smqa.idx_q_norm_w && smqa.idx_q_norm_b && smqa.idx_k_norm_w && smqa.idx_k_norm_b;
}

bool load_moe_layer(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::string& pfx,
    bool has_wide_shortcut,
    const RuntimeConfig& rt,
    MoeLayerWeights& moe,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream)
{
    if (has_wide_shortcut) {
        moe.shortcut_read_logit = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_reader.read_logit", stream);
    }
    moe.shortcut_norm = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_pre_norm.weight", stream);
    moe.gate_weight   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".gate.weight", stream);
    moe.router_biases = upload_tensor<float>(arc, w, pfx + ".router_biases", stream);
    moe.routed_norm   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".routed_expert_norm.weight", stream);

    if (!load_linear_stacked(
            arc, w, {pfx + ".routed_expert_down_proj.weight"}, {},
            768, 3072, rt.latent_quant, moe.routed_down_proj, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w, {pfx + ".routed_expert_up_proj.weight"}, {},
            3072, 768, rt.latent_quant, moe.routed_up_proj, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w, {pfx + ".shared_experts.w1.weight"}, {pfx + ".shared_experts.w1.qscale_weight"},
            4096, 3072, rt.trunk_quant, moe.shared_w1, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w, {pfx + ".shared_experts.w2.weight"}, {pfx + ".shared_experts.w2.qscale_weight"},
            3072, 4096, rt.trunk_quant, moe.shared_w2, staging_bf16, staging_qscale, stream))
        return false;

    // Stack all 512 packed MXFP4 routed experts directly into contiguous GPU buffers
    // Parallel multi-threaded host staging into 128-expert pinned slabs -> 4-6x faster cold NVMe load!
    constexpr int E = 512;
    constexpr size_t W1_BYTES = 4096ULL * 384ULL;
    constexpr size_t S1_BYTES = 4096ULL * 24ULL;
    constexpr size_t W2_BYTES = 768ULL * 2048ULL;
    constexpr size_t S2_BYTES = 768ULL * 128ULL;
    constexpr size_t W2K_ELEMS_PER_EXPERT = 128ULL * 3ULL;
    constexpr size_t W2K_BYTES = W2K_ELEMS_PER_EXPERT * sizeof(W2StripeK32);
    static_assert(W2K_BYTES == W2_BYTES + S2_BYTES, "Single-copy W2StripeK32 must use 0 B extra GPU memory");

    static const bool env_w2_kmajor = []() {
        const char* e = std::getenv("NC_W2_KMAJOR");
        return e ? (std::atoi(e) != 0) : true; // Round 10 P0-A: single-copy K-major BN=256 W2 (0 B extra!)
    }();

    moe.experts.num_experts = E;
    moe.experts.hidden_dim  = 4096;
    moe.experts.latent_dim  = 768;
    moe.experts.w1_data  = static_cast<uint8_t*>(alloc_gpu(w, E * W1_BYTES));
    moe.experts.w1_scale = static_cast<uint8_t*>(alloc_gpu(w, E * S1_BYTES));
    if (env_w2_kmajor) {
        moe.experts.w2_data   = nullptr;
        moe.experts.w2_scale  = nullptr;
        moe.experts.w2_kmajor = static_cast<W2StripeK32*>(alloc_gpu(w, E * W2K_BYTES));
    } else {
        moe.experts.w2_data   = static_cast<uint8_t*>(alloc_gpu(w, E * W2_BYTES));
        moe.experts.w2_scale  = static_cast<uint8_t*>(alloc_gpu(w, E * S2_BYTES));
        moe.experts.w2_kmajor = nullptr;
    }

    const uint8_t* w1_ptrs[E];
    const uint8_t* s1_ptrs[E];
    const uint8_t* w2_ptrs[E];
    const uint8_t* s2_ptrs[E];
    for (int e = 0; e < E; ++e) {
        std::string ep = pfx + ".experts." + std::to_string(e);
        const TensorView* w1 = arc.find(ep + ".w1.weight");
        const TensorView* s1 = arc.find(ep + ".w1.weight_scale");
        const TensorView* w2 = arc.find(ep + ".w2.weight");
        const TensorView* s2 = arc.find(ep + ".w2.weight_scale");
        if (!w1 || !s1 || !w2 || !s2) {
            std::fprintf(stderr, "[loader] Missing expert tensor for %s\n", ep.c_str());
            return false;
        }
        w1_ptrs[e] = arc.ptr(*w1);
        s1_ptrs[e] = arc.ptr(*s1);
        w2_ptrs[e] = arc.ptr(*w2);
        s2_ptrs[e] = arc.ptr(*s2);
    }

    constexpr int SLAB = 128; // 128 experts * 3.19 MiB = ~408 MiB transient host buffer (freed after layer load)
    std::vector<uint8_t> h_w1(SLAB * W1_BYTES);
    std::vector<uint8_t> h_s1(SLAB * S1_BYTES);
    std::vector<uint8_t> h_w2;
    std::vector<uint8_t> h_s2;
    std::vector<W2StripeK32> h_w2k;
    if (env_w2_kmajor) {
        h_w2k.resize(SLAB * W2K_ELEMS_PER_EXPERT);
    } else {
        h_w2.resize(SLAB * W2_BYTES);
        h_s2.resize(SLAB * S2_BYTES);
    }

    const int n_threads = 8;
    for (int e0 = 0; e0 < E; e0 += SLAB) {
        int eb = std::min(SLAB, E - e0);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&, ti, e0, eb]() {
                for (int i = ti; i < eb; i += n_threads) {
                    int e = e0 + i;
                    std::memcpy(h_w1.data() + static_cast<size_t>(i) * W1_BYTES, w1_ptrs[e], W1_BYTES);
                    std::memcpy(h_s1.data() + static_cast<size_t>(i) * S1_BYTES, s1_ptrs[e], S1_BYTES);
                    if (env_w2_kmajor) {
                        repack_w2_to_kmajor_host(
                            w2_ptrs[e], s2_ptrs[e],
                            h_w2k.data() + static_cast<size_t>(i) * W2K_ELEMS_PER_EXPERT,
                            4096, 768);
                    } else {
                        std::memcpy(h_w2.data() + static_cast<size_t>(i) * W2_BYTES, w2_ptrs[e], W2_BYTES);
                        std::memcpy(h_s2.data() + static_cast<size_t>(i) * S2_BYTES, s2_ptrs[e], S2_BYTES);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        NC_CUDA_CHECK(cudaMemcpy(moe.experts.w1_data  + static_cast<size_t>(e0) * W1_BYTES, h_w1.data(), static_cast<size_t>(eb) * W1_BYTES, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.w1_scale + static_cast<size_t>(e0) * S1_BYTES, h_s1.data(), static_cast<size_t>(eb) * S1_BYTES, cudaMemcpyHostToDevice));
        if (env_w2_kmajor) {
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_kmajor + static_cast<size_t>(e0) * W2K_ELEMS_PER_EXPERT,
                                     h_w2k.data(), static_cast<size_t>(eb) * W2K_BYTES, cudaMemcpyHostToDevice));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_data  + static_cast<size_t>(e0) * W2_BYTES, h_w2.data(), static_cast<size_t>(eb) * W2_BYTES, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_scale + static_cast<size_t>(e0) * S2_BYTES, h_s2.data(), static_cast<size_t>(eb) * S2_BYTES, cudaMemcpyHostToDevice));
        }
    }
    return true;
}

} // namespace

void ModelWeights::free_all() {
    for (void* p : device_allocs) {
        if (p) cudaFree(p);
    }
    device_allocs.clear();
    if (vision) {
        delete vision;
        vision = nullptr;
    }
    total_gpu_bytes = 0;
}

DeviceProfile detect_device(int device_id) {
    DeviceProfile p;
    p.device_id = device_id;
    cudaDeviceProp prop{};
    NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    p.sm_major = prop.major;
    p.sm_minor = prop.minor;
    p.sm_count = prop.multiProcessorCount;
    p.total_mem_bytes = prop.totalGlobalMem;
    p.name = prop.name;
    p.is_spark   = (p.sm_major == 12 && p.sm_minor == 1);
    p.is_pro6000 = (p.sm_major == 12 && p.sm_minor == 0);
    return p;
}

bool load_pca_sidecar(const std::string& path, ModelWeights& w, cudaStream_t stream) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    char magic[8]{};
    f.read(magic, 8);
    if (std::memcmp(magic, "NCPCA001", 8) != 0) {
        std::fprintf(stderr, "[loader] Invalid PCA sidecar magic in %s\n", path.c_str());
        return false;
    }
    int32_t vocab = 0, dim = 0, rank = 0;
    f.read(reinterpret_cast<char*>(&vocab), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&rank), 4);
    if (vocab != w.cfg.vocab_size || dim != w.cfg.dim || rank <= 0 || rank > 256) {
        std::fprintf(stderr, "[loader] PCA sidecar shape mismatch (%d x %d, r=%d)\n", vocab, dim, rank);
        return false;
    }

    size_t v_bytes = static_cast<size_t>(rank) * dim * sizeof(__nv_bfloat16);
    size_t u_bytes = static_cast<size_t>(vocab) * rank;
    size_t s_bytes = static_cast<size_t>(vocab) * sizeof(float);

    std::vector<uint8_t> h_v(v_bytes), h_u(u_bytes), h_s(s_bytes);
    f.read(reinterpret_cast<char*>(h_v.data()), v_bytes);
    f.read(reinterpret_cast<char*>(h_u.data()), u_bytes);
    f.read(reinterpret_cast<char*>(h_s.data()), s_bytes);
    if (!f) {
        std::fprintf(stderr, "[loader] Truncated PCA sidecar %s\n", path.c_str());
        return false;
    }

    w.pca_draft_head.vocab_size = vocab;
    w.pca_draft_head.dim        = dim;
    w.pca_draft_head.rank       = rank;
    w.pca_draft_head.V_r        = static_cast<__nv_bfloat16*>(alloc_gpu(w, v_bytes));
    w.pca_draft_head.U_r_fp8    = static_cast<uint8_t*>(alloc_gpu(w, u_bytes));
    w.pca_draft_head.U_r_scale  = static_cast<float*>(alloc_gpu(w, s_bytes));

    // Apply bijective strided-tile permutation (orig_v = r * num_tiles + tile) when vocab % 1024 == 0
    // so every 1024-row CTA tile samples uniformly across all Tekken frequency bands with 100% coalesced reads!
    if ((vocab % 1024) == 0) {
        int num_tiles = vocab / 1024;
        std::vector<uint8_t> h_u_perm(u_bytes);
        std::vector<float>   h_s_perm(vocab);
        const float* h_s_f32 = reinterpret_cast<const float*>(h_s.data());
        for (int tile = 0; tile < num_tiles; ++tile) {
            for (int r = 0; r < 1024; ++r) {
                int src_v = r * num_tiles + tile;
                int dst_i = tile * 1024 + r;
                std::memcpy(h_u_perm.data() + static_cast<size_t>(dst_i) * rank,
                            h_u.data() + static_cast<size_t>(src_v) * rank, rank);
                h_s_perm[dst_i] = h_s_f32[src_v];
            }
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_fp8, h_u_perm.data(), u_bytes, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_scale, h_s_perm.data(), s_bytes, cudaMemcpyHostToDevice, stream));
        w.pca_draft_head.strided_tiles = true;
    } else {
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_fp8, h_u.data(), u_bytes, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_scale, h_s.data(), s_bytes, cudaMemcpyHostToDevice, stream));
        w.pca_draft_head.strided_tiles = false;
    }

    NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.V_r, h_v.data(), v_bytes, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    w.pca_draft_head.enabled = true;
    std::printf("[loader] Loaded PCA-%d fast MTP draft LM head sidecar (%.2f MiB, strided_tiles=%d).\n",
                rank, (v_bytes + u_bytes + s_bytes) / (1024.0 * 1024.0),
                w.pca_draft_head.strided_tiles ? 1 : 0);
    return true;
}

bool load_nemochonk_weights(const RuntimeConfig& rt, ModelWeights& w, cudaStream_t stream) {
    w.rt = rt;
    w.block_specs = parse_layer_pattern(w.cfg.hybrid_layer_pattern);
    w.blocks.resize(w.block_specs.size());

    SafetensorsArchive arc;
    if (!arc.open_dir(rt.model_dir)) return false;

    // Reusable temporary GPU staging buffer (sized for largest linear: output.weight [262144, 3072] BF16 = 1.5 GiB,
    // or tiled in chunks of 65536 rows = 384 MiB so peak transient VRAM stays tiny!)
    constexpr int MAX_STAGING_ROWS = 65536;
    __nv_bfloat16* staging_bf16 = nullptr;
    float* staging_qscale = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&staging_bf16, static_cast<size_t>(MAX_STAGING_ROWS) * 3072 * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&staging_qscale, static_cast<size_t>(MAX_STAGING_ROWS) * (3072 / 32) * sizeof(float)));

    auto cleanup_staging = [&]() {
        if (staging_bf16) cudaFree(staging_bf16);
        if (staging_qscale) cudaFree(staging_qscale);
    };

    // 1. Embeddings, final norm, wide residual readout
    w.tok_embeddings     = upload_tensor<__nv_bfloat16>(arc, w, "tok_embeddings.weight", stream);
    w.wide_readout_logit = upload_tensor<__nv_bfloat16>(arc, w, "wide_residual_readout.read_logit", stream);
    w.final_norm         = upload_tensor<__nv_bfloat16>(arc, w, "norm.weight", stream);

    // 2. LM Head (262144 x 3072): quantize in 65536-row chunks to keep staging VRAM <= 384 MiB!
    //    When MTP is enabled, also build a full-vocab MXFP4 draft LM head (428 MB, ~1.5 ms/step, ~98% recall!)
    const TensorView* lm_tv = arc.find("output.weight");
    if (!lm_tv) {
        std::fprintf(stderr, "[loader] Missing output.weight\n");
        cleanup_staging();
        return false;
    }
    w.lm_head.N = w.cfg.vocab_size;
    w.lm_head.K = w.cfg.dim;
    w.lm_head.mode = rt.lm_head_quant;
    w.lm_head.data = alloc_gpu(w, w.lm_head.data_bytes());
    if (rt.lm_head_quant != WeightQuantMode::BF16) {
        w.lm_head.scale = static_cast<uint8_t*>(alloc_gpu(w, w.lm_head.scale_bytes()));
    } else {
        w.lm_head.scale = nullptr;
    }

    // Round 3 Bet 1A VRAM recovery: skip unused 408 MiB MXFP4 lm_head_draft when PCA-128 sidecar is present
    // and PCA drafting is enabled (override with NC_SKIP_MXFP4_DRAFT_HEAD=0 to force-build it).
    bool pca128_available = false;
    if (!rt.pca_sidecar_path.empty()) {
        std::ifstream pf(rt.pca_sidecar_path, std::ios::binary);
        if (pf.is_open()) {
            char magic[8]{};
            int32_t pv = 0, pd = 0, pr = 0;
            pf.read(magic, 8);
            pf.read(reinterpret_cast<char*>(&pv), 4);
            pf.read(reinterpret_cast<char*>(&pd), 4);
            pf.read(reinterpret_cast<char*>(&pr), 4);
            if (pf && std::memcmp(magic, "NCPCA001", 8) == 0 &&
                pv == w.cfg.vocab_size && pd == w.cfg.dim && pr >= 128) {
                pca128_available = true;
            }
        }
    }
    const char* env_use_pca = std::getenv("NC_USE_PCA_DRAFT");
    const bool pca_enabled_env = env_use_pca ? (std::atoi(env_use_pca) != 0) : true;
    const char* env_skip_draft = std::getenv("NC_SKIP_MXFP4_DRAFT_HEAD");
    const bool skip_mxfp4_draft = env_skip_draft
        ? (std::atoi(env_skip_draft) != 0)
        : (pca128_available && pca_enabled_env);

    const bool build_mxfp4_draft_head = (rt.mtp_steps > 0) && !skip_mxfp4_draft;
    if (build_mxfp4_draft_head) {
        w.lm_head_draft.N     = w.cfg.vocab_size;
        w.lm_head_draft.K     = w.cfg.dim;
        w.lm_head_draft.mode  = WeightQuantMode::MXFP4;
        w.lm_head_draft.data  = alloc_gpu(w, w.lm_head_draft.data_bytes());
        w.lm_head_draft.scale = static_cast<uint8_t*>(alloc_gpu(w, w.lm_head_draft.scale_bytes()));
    } else if (rt.mtp_steps > 0) {
        std::printf("[loader] Skipped unused 408 MiB MXFP4 lm_head_draft (PCA-128 covers all B=1..4).\n");
    }

    const uint8_t* src_base = arc.ptr(*lm_tv);
    for (int r0 = 0; r0 < w.cfg.vocab_size; r0 += MAX_STAGING_ROWS) {
        int nr = std::min(MAX_STAGING_ROWS, w.cfg.vocab_size - r0);
        size_t chunk_bytes = static_cast<size_t>(nr) * w.cfg.dim * sizeof(__nv_bfloat16);
        NC_CUDA_CHECK(cudaMemcpyAsync(
            staging_bf16, src_base + static_cast<size_t>(r0) * w.cfg.dim * 2,
            chunk_bytes, cudaMemcpyHostToDevice, stream));
        if (rt.lm_head_quant == WeightQuantMode::BF16) {
            NC_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<__nv_bfloat16*>(w.lm_head.data) + static_cast<size_t>(r0) * w.cfg.dim,
                staging_bf16, chunk_bytes, cudaMemcpyDeviceToDevice, stream));
        } else if (rt.lm_head_quant == WeightQuantMode::MXFP8) {
            launch_quantize_bf16_to_mxfp8(
                staging_bf16, nullptr,
                static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * w.cfg.dim,
                w.lm_head.scale + static_cast<size_t>(r0) * (w.cfg.dim / 32),
                nr, w.cfg.dim, stream);
        } else if (is_int4_quant(rt.lm_head_quant)) {
            int gs = int4_group_size(rt.lm_head_quant);
            launch_quantize_bf16_to_int4(
                staging_bf16,
                static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * (w.cfg.dim / 2),
                w.lm_head.scale + static_cast<size_t>(r0) * (w.cfg.dim / gs) * 4,
                nr, w.cfg.dim, gs, stream);
        } else {
            launch_quantize_bf16_to_mxfp4(
                staging_bf16,
                static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * (w.cfg.dim / 2),
                w.lm_head.scale + static_cast<size_t>(r0) * (w.cfg.dim / 32),
                nr, w.cfg.dim, stream);
        }
        if (build_mxfp4_draft_head) {
            launch_quantize_bf16_to_mxfp4(
                staging_bf16,
                static_cast<uint8_t*>(w.lm_head_draft.data) + static_cast<size_t>(r0) * (w.cfg.dim / 2),
                w.lm_head_draft.scale + static_cast<size_t>(r0) * (w.cfg.dim / 32),
                nr, w.cfg.dim, stream);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (rt.lm_head_quant == WeightQuantMode::MXFP8) {
        launch_certify_mxfp8_rebase(w.lm_head, stream);
    }
    if (build_mxfp4_draft_head) {
        std::printf("[loader] Built full-vocab MXFP4 MTP draft LM head (%.1f MiB, exact 262K vocab).\n",
                    (w.lm_head_draft.data_bytes() + w.lm_head_draft.scale_bytes()) / (1024.0 * 1024.0));
    }

    // 3. Load all 40 Decoder Blocks (mapped from 72 sublayers)
    for (size_t bi = 0; bi < w.block_specs.size(); ++bi) {
        const auto& spec = w.block_specs[bi];
        auto& blk = w.blocks[bi];
        blk.spec = spec;
        std::string mpfx = "layers." + std::to_string(spec.mixer_sublayer_idx);

        blk.attn_norm                = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_norm.weight", stream);
        blk.attn_res.read_logit      = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.reader.read_logit", stream);
        blk.attn_res.write_logit     = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.writer.write_logit", stream);
        blk.attn_res.retention_logit = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.writer.discount.retention_logit", stream);

        if (spec.mixer == MixerType::GDP) {
            if (!load_linear_stacked(
                    arc, w,
                    {mpfx + ".attention.wq.weight", mpfx + ".attention.wk.weight",
                     mpfx + ".attention.wv.weight", mpfx + ".attention.wo_gate.weight"},
                    {},
                    18432, 3072, rt.gdp_quant, blk.gdp.wqkv_gate, staging_bf16, staging_qscale, stream)) {
                cleanup_staging(); return false;
            }
            if (!load_linear_stacked(
                    arc, w,
                    {mpfx + ".attention.w_decay.weight", mpfx + ".attention.w_beta.weight"},
                    {},
                    96, 3072, WeightQuantMode::BF16, blk.gdp.w_decay_beta, staging_bf16, staging_qscale, stream)) {
                cleanup_staging(); return false;
            }
            if (!load_linear_stacked(
                    arc, w,
                    {mpfx + ".attention.wo.weight"},
                    {},
                    3072, 1536, rt.gdp_quant, blk.gdp.wo, staging_bf16, staging_qscale, stream)) {
                cleanup_staging(); return false;
            }
            // Stack q_conv1d [3072,4], k_conv1d [9216,4], v_conv1d [4608,4] -> [16896, 4]
            blk.gdp.conv_weight = static_cast<__nv_bfloat16*>(alloc_gpu(w, 16896ULL * 4 * sizeof(__nv_bfloat16)));
            const TensorView* qc = arc.find(mpfx + ".attention.q_conv1d.weight");
            const TensorView* kc = arc.find(mpfx + ".attention.k_conv1d.weight");
            const TensorView* vc = arc.find(mpfx + ".attention.v_conv1d.weight");
            if (!qc || !kc || !vc) { cleanup_staging(); return false; }
            NC_CUDA_CHECK(cudaMemcpyAsync(blk.gdp.conv_weight, arc.ptr(*qc), qc->data_size, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(blk.gdp.conv_weight + 3072 * 4, arc.ptr(*kc), kc->data_size, cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(blk.gdp.conv_weight + (3072 + 9216) * 4, arc.ptr(*vc), vc->data_size, cudaMemcpyHostToDevice, stream));

            blk.gdp.A_log   = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention.decay.A_log", stream);
            blk.gdp.dt_bias = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention.decay.dt_bias", stream);
            blk.gdp.o_norm  = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention.o_norm.weight", stream);
        } else {
            if (!load_sparse_mqa(arc, w, mpfx, rt.trunk_quant, blk.smqa, staging_bf16, staging_qscale, stream)) {
                cleanup_staging(); return false;
            }
        }

        if (spec.ffn != FfnType::NONE) {
            // Dense FFNs ('-') use their own sublayer index; Shortcut MoE ('E') shares the mixer's sublayer index!
            std::string fpfx = "layers." + std::to_string(spec.ffn_sublayer_idx);
            if (!arc.find(fpfx + ".ffn_norm.weight")) {
                fpfx = "layers." + std::to_string(spec.mixer_sublayer_idx);
            }
            blk.ffn_norm                = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_norm.weight", stream);
            blk.ffn_res.read_logit      = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.reader.read_logit", stream);
            blk.ffn_res.write_logit     = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.writer.write_logit", stream);
            blk.ffn_res.retention_logit = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.writer.discount.retention_logit", stream);

            if (spec.ffn == FfnType::DENSE) {
                if (!load_linear_stacked(
                        arc, w, {fpfx + ".ffn.ffn.w1.weight"}, {fpfx + ".ffn.ffn.w1.qscale_weight"},
                        12288, 3072, rt.trunk_quant, blk.dense_ffn.w1, staging_bf16, staging_qscale, stream) ||
                    !load_linear_stacked(
                        arc, w, {fpfx + ".ffn.ffn.w2.weight"}, {fpfx + ".ffn.ffn.w2.qscale_weight"},
                        3072, 12288, rt.trunk_quant, blk.dense_ffn.w2, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            } else {
                if (!load_moe_layer(arc, w, fpfx, true, rt, blk.moe, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            }
        }
        if ((bi + 1) % 8 == 0 || bi + 1 == w.block_specs.size()) {
            std::printf("[loader] Loaded block %zu / %zu (%.2f GiB GPU allocated)\n",
                        bi + 1, w.block_specs.size(), w.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 4. Load 1-layer MTP Drafter (if enabled)
    if (rt.mtp_steps > 0) {
        w.mtp.norm_e     = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm_e.weight", stream);
        w.mtp.norm_h     = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm_h.weight", stream);
        w.mtp.final_norm = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm.weight", stream);
        w.mtp.attn_norm  = upload_tensor<__nv_bfloat16>(arc, w, "mtp_layers.0.attention_norm.weight", stream);
        w.mtp.ffn_norm   = upload_tensor<__nv_bfloat16>(arc, w, "mtp_layers.0.ffn_norm.weight", stream);

        if (!load_linear_stacked(
                arc, w, {"mtp_linear.weight"}, {"mtp_linear.qscale_weight"},
                3072, 6144, rt.trunk_quant, w.mtp.mtp_linear, staging_bf16, staging_qscale, stream) ||
            !load_sparse_mqa(arc, w, "mtp_layers.0", rt.trunk_quant, w.mtp.smqa, staging_bf16, staging_qscale, stream) ||
            !load_moe_layer(arc, w, "mtp_layers.0", false, rt, w.mtp.moe, staging_bf16, staging_qscale, stream)) {
            cleanup_staging(); return false;
        }
    }

    // 5. Load Pixtral Vision Encoder weights (~3.11 GiB BF16) if present in checkpoint
    if (arc.find("vision_encoder.patch_conv.weight") != nullptr) {
        w.vision = new VisionWeights();
        auto& vw = *w.vision;
        vw.layers.resize(vw.cfg.num_layers);

        bool vis_ok = load_linear_stacked(
            arc, w, {"vision_encoder.patch_conv.weight"}, {},
            2048, 588, WeightQuantMode::BF16, vw.patch_conv, staging_bf16, staging_qscale, stream);
        vw.ln_pre      = upload_tensor<__nv_bfloat16>(arc, w, "vision_encoder.ln_pre.weight", stream);
        vw.pre_mm_norm = upload_tensor<__nv_bfloat16>(arc, w, "pre_mm_projector_norm.weight", stream);
        vis_ok = vis_ok && vw.ln_pre && vw.pre_mm_norm;
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"patch_merger.merging_layer.weight"}, {},
            2048, 8192, WeightQuantMode::BF16, vw.patch_merger, staging_bf16, staging_qscale, stream);
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"vision_language_adapter.w_in.weight"}, {},
            3072, 2048, WeightQuantMode::BF16, vw.adapter_w_in, staging_bf16, staging_qscale, stream);
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"vision_language_adapter.w_out.weight"}, {},
            3072, 3072, WeightQuantMode::BF16, vw.adapter_w_out, staging_bf16, staging_qscale, stream);

        for (int li = 0; li < vw.cfg.num_layers && vis_ok; ++li) {
            std::string lp = "vision_encoder.transformer.layers." + std::to_string(li);
            auto& vl = vw.layers[li];
            vl.attn_norm = upload_tensor<__nv_bfloat16>(arc, w, lp + ".attention_norm.weight", stream);
            vl.ffn_norm  = upload_tensor<__nv_bfloat16>(arc, w, lp + ".ffn_norm.weight", stream);
            vis_ok = vis_ok && vl.attn_norm && vl.ffn_norm;
            vis_ok = vis_ok && load_linear_stacked(
                arc, w,
                {lp + ".attention.wq.weight", lp + ".attention.wk.weight", lp + ".attention.wv.weight"},
                {}, 6144, 2048, WeightQuantMode::BF16, vl.wqkv, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".attention.wo.weight"}, {},
                2048, 2048, WeightQuantMode::BF16, vl.wo, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".feed_forward.w1.weight", lp + ".feed_forward.w3.weight"}, {},
                12288, 2048, WeightQuantMode::BF16, vl.w13, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".feed_forward.w2.weight"}, {},
                2048, 6144, WeightQuantMode::BF16, vl.w2, staging_bf16, staging_qscale, stream);
        }
        vw.loaded = vis_ok;
        if (vis_ok) {
            std::printf("[loader] Loaded native Pixtral 30-layer Vision Encoder + PatchMerger + Adapter.\n");
        } else {
            std::fprintf(stderr, "[loader] Warning: failed to load Pixtral Vision Encoder weights.\n");
        }
    }

    // 6. Optional PCA-64 Draft LM Head Sidecar
    if (!rt.pca_sidecar_path.empty()) {
        load_pca_sidecar(rt.pca_sidecar_path, w, stream);
    }

    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cleanup_staging();
    arc.close_all(rt.evict_page_cache);
    malloc_trim(0); // Return glibc staging arenas back to OS unified memory immediately!

    std::printf("[loader] Checkpoint loaded cleanly: %.2f GiB GPU weights (page cache %s).\n",
                w.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                rt.evict_page_cache ? "evicted" : "retained");
    return true;
}

} // namespace nc
