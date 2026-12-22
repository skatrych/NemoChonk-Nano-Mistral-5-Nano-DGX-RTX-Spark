#include "nc_config.h"
#include "nc_engine.h"
#include "nc_shm_ring.h"
#include "nc_weights.h"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

nc::WeightQuantMode parse_quant(const std::string& s) {
    if (s == "bf16")     return nc::WeightQuantMode::BF16;
    if (s == "mxfp4")    return nc::WeightQuantMode::MXFP4;
    if (s == "int4_g32") return nc::WeightQuantMode::INT4_G32;
    if (s == "int4_g16") return nc::WeightQuantMode::INT4_G16;
    return nc::WeightQuantMode::MXFP8;
}

std::vector<int> parse_int_list(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

// Simple JSON field extractors for the Unix-socket IPC daemon protocol
std::string extract_json_str(const std::string& line, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return "";
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = line.find('"', p + 1);
    if (p == std::string::npos) return "";
    auto e = line.find('"', p + 1);
    if (e == std::string::npos) return "";
    return line.substr(p + 1, e - p - 1);
}

double extract_json_num(const std::string& line, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    return std::strtod(line.c_str() + p + 1, nullptr);
}

std::vector<int> extract_json_int_array(const std::string& line, const std::string& key) {
    std::vector<int> out;
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return out;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    auto e = line.find(']', p + 1);
    if (e == std::string::npos) return out;
    return parse_int_list(line.substr(p + 1, e - p - 1));
}

std::vector<nc::ImageInput> extract_json_images(const std::string& line, nc_shm_ring_t* shm_ring) {
    std::vector<nc::ImageInput> imgs;
    std::string pat = "\"images\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return imgs;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return imgs;
    auto end = line.find(']', p + 1);
    if (end == std::string::npos) return imgs;
    std::string arr = line.substr(p + 1, end - p - 1);

    size_t pos = 0;
    while (pos < arr.size()) {
        auto ob = arr.find('{', pos);
        if (ob == std::string::npos) break;
        auto cb = arr.find('}', ob + 1);
        if (cb == std::string::npos) break;
        std::string obj = arr.substr(ob, cb - ob + 1);
        pos = cb + 1;

        int h = static_cast<int>(extract_json_num(obj, "height", 0));
        int w = static_cast<int>(extract_json_num(obj, "width", 0));
        int shm_slot = static_cast<int>(extract_json_num(obj, "shm_slot", -1));
        uint64_t shm_gen = static_cast<uint64_t>(extract_json_num(obj, "shm_gen", 0));
        std::string fpath = extract_json_str(obj, "path");
        if (h > 0 && w > 0 && shm_slot >= 0 && shm_ring != nullptr) {
            nc::ImageInput img;
            img.height = h;
            img.width  = w;
            size_t n_floats = static_cast<size_t>(3) * h * w;
            uint32_t byte_len = static_cast<uint32_t>(n_floats * sizeof(float));
            img.rgb_chw.resize(n_floats);
            if (nc_shm_ring_consume_copy(shm_ring, shm_slot, shm_gen,
                                         static_cast<uint32_t>(h), static_cast<uint32_t>(w),
                                         img.rgb_chw.data(), byte_len) == 0) {
                img.content_hash = img.ensure_hash();
                imgs.push_back(std::move(img));
                continue;
            }
        }
        if (h > 0 && w > 0 && !fpath.empty()) {
            nc::ImageInput img;
            img.height = h;
            img.width  = w;
            size_t n_floats = static_cast<size_t>(3) * h * w;
            img.rgb_chw.resize(n_floats);
            std::ifstream f(fpath, std::ios::binary);
            if (f.read(reinterpret_cast<char*>(img.rgb_chw.data()), n_floats * sizeof(float))) {
                img.content_hash = img.ensure_hash();
                imgs.push_back(std::move(img));
            }
        }
    }
    return imgs;
}

bool send_all(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

// Round 7 Frontier 6: Nonblocking epoll Async IPC Writer!
// Decouples GPU continuous-batching scheduler from client socket backpressure/stalls:
//   - on_token() appends into bounded per-connection buffer (<0.5 us, zero blocking send()!)
//   - Dedicated epoll thread drains all sockets nonblockingly & detects disconnects immediately
//   - A stalled or dead client can NEVER stall unrelated GPU slots!
class AsyncIpcWriter {
public:
    static constexpr size_t MAX_QUEUE_BYTES = 4ULL * 1024 * 1024;

    struct Conn {
        int fd = -1;
        std::mutex mu;
        std::string buf;
        size_t off = 0;
        bool eof_after_flush = false;
        bool epollout_armed  = false;
        bool registered      = false;
        std::atomic<bool> dead{false};
    };

    AsyncIpcWriter() {
        ep_fd_   = epoll_create1(EPOLL_CLOEXEC);
        wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (ep_fd_ >= 0 && wake_fd_ >= 0) {
            epoll_event ev{};
            ev.events  = EPOLLIN;
            ev.data.fd = wake_fd_;
            epoll_ctl(ep_fd_, EPOLL_CTL_ADD, wake_fd_, &ev);
            io_thread_ = std::thread([this]() { run_loop(); });
        }
    }

    ~AsyncIpcWriter() {
        stop_.store(true, std::memory_order_release);
        wake();
        if (io_thread_.joinable()) io_thread_.join();
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            for (auto& kv : conns_) {
                if (kv.second && kv.second->fd >= 0) close(kv.second->fd);
            }
            conns_.clear();
        }
        if (wake_fd_ >= 0) close(wake_fd_);
        if (ep_fd_ >= 0)   close(ep_fd_);
    }

    bool ok() const { return ep_fd_ >= 0 && wake_fd_ >= 0; }

    std::shared_ptr<Conn> register_conn(int fd) {
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        auto c = std::make_shared<Conn>();
        c->fd = fd;
        c->buf.reserve(4096);
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            conns_[fd] = c;
            pending_add_.push_back(c);
        }
        wake();
        return c;
    }

    bool enqueue(const std::shared_ptr<Conn>& c, const char* data, size_t len, bool is_eof) {
        if (!c || c->dead.load(std::memory_order_acquire)) return false;
        bool need_wake = false;
        {
            std::lock_guard<std::mutex> lk(c->mu);
            if (c->dead.load(std::memory_order_relaxed)) return false;
            size_t queued = c->buf.size() - c->off;
            if (!is_eof && queued + len > MAX_QUEUE_BYTES) {
                c->dead.store(true, std::memory_order_release);
                need_wake = true;
            } else {
                bool was_idle = (queued == 0 && !c->eof_after_flush);
                if (c->off > 0 && c->off == c->buf.size()) {
                    c->buf.clear();
                    c->off = 0;
                }
                c->buf.append(data, len);
                if (is_eof) c->eof_after_flush = true;
                need_wake = was_idle || is_eof;
            }
        }
        if (need_wake) {
            {
                std::lock_guard<std::mutex> lk(map_mu_);
                dirty_fds_.push_back(c->fd);
            }
            wake();
        }
        return !c->dead.load(std::memory_order_acquire);
    }

private:
    void wake() {
        if (wake_fd_ >= 0) {
            uint64_t one = 1;
            ssize_t r = write(wake_fd_, &one, sizeof(one));
            (void)r;
        }
    }

    void close_conn(int fd, std::shared_ptr<Conn>& c) {
        if (c) {
            c->dead.store(true, std::memory_order_release);
            if (c->registered) {
                epoll_ctl(ep_fd_, EPOLL_CTL_DEL, fd, nullptr);
                c->registered = false;
            }
            if (c->fd >= 0) {
                close(c->fd);
                c->fd = -1;
            }
        }
        std::lock_guard<std::mutex> lk(map_mu_);
        conns_.erase(fd);
    }

    void flush_conn(int fd, std::shared_ptr<Conn>& c) {
        if (!c) return;
        std::unique_lock<std::mutex> lk(c->mu);
        if (c->dead.load(std::memory_order_relaxed)) {
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        while (c->off < c->buf.size()) {
            ssize_t n = send(c->fd, c->buf.data() + c->off, c->buf.size() - c->off, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                c->off += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (!c->epollout_armed && c->registered) {
                    epoll_event ev{};
                    ev.events  = EPOLLOUT | EPOLLERR | EPOLLHUP | EPOLLRDHUP;
                    ev.data.fd = fd;
                    epoll_ctl(ep_fd_, EPOLL_CTL_MOD, fd, &ev);
                    c->epollout_armed = true;
                }
                return;
            }
            // Peer closed or fatal socket error
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        // Buffer completely drained
        c->buf.clear();
        c->off = 0;
        if (c->eof_after_flush) {
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        if (c->epollout_armed && c->registered) {
            epoll_event ev{};
            ev.events  = EPOLLERR | EPOLLHUP | EPOLLRDHUP;
            ev.data.fd = fd;
            epoll_ctl(ep_fd_, EPOLL_CTL_MOD, fd, &ev);
            c->epollout_armed = false;
        }
    }

    void run_loop() {
        epoll_event events[64];
        while (!stop_.load(std::memory_order_acquire)) {
            int n = epoll_wait(ep_fd_, events, 64, 50);
            if (n < 0 && errno == EINTR) continue;

            // Drain wake_fd & process newly registered or dirty connections
            std::vector<std::shared_ptr<Conn>> adds;
            std::vector<int> dirties;
            {
                std::lock_guard<std::mutex> lk(map_mu_);
                adds.swap(pending_add_);
                dirties.swap(dirty_fds_);
            }
            for (auto& c : adds) {
                if (!c || c->fd < 0) continue;
                epoll_event ev{};
                ev.events  = EPOLLERR | EPOLLHUP | EPOLLRDHUP;
                ev.data.fd = c->fd;
                if (epoll_ctl(ep_fd_, EPOLL_CTL_ADD, c->fd, &ev) == 0) {
                    c->registered = true;
                }
                flush_conn(c->fd, c);
            }
            for (int fd : dirties) {
                std::shared_ptr<Conn> c;
                {
                    std::lock_guard<std::mutex> lk(map_mu_);
                    auto it = conns_.find(fd);
                    if (it != conns_.end()) c = it->second;
                }
                if (c) flush_conn(fd, c);
            }

            for (int i = 0; i < n; ++i) {
                int fd = events[i].data.fd;
                uint32_t evf = events[i].events;
                if (fd == wake_fd_) {
                    uint64_t val = 0;
                    while (read(wake_fd_, &val, sizeof(val)) > 0) {}
                    continue;
                }
                std::shared_ptr<Conn> c;
                {
                    std::lock_guard<std::mutex> lk(map_mu_);
                    auto it = conns_.find(fd);
                    if (it != conns_.end()) c = it->second;
                }
                if (!c) continue;
                if (evf & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) {
                    close_conn(fd, c);
                } else if (evf & EPOLLOUT) {
                    flush_conn(fd, c);
                }
            }
        }
    }

    int ep_fd_ = -1;
    int wake_fd_ = -1;
    std::atomic<bool> stop_{false};
    std::thread io_thread_;
    std::mutex map_mu_;
    std::unordered_map<int, std::shared_ptr<Conn>> conns_;
    std::vector<std::shared_ptr<Conn>> pending_add_;
    std::vector<int> dirty_fds_;
};

void run_unix_socket_server(nc::NemoChonkEngine& engine, const std::string& sock_path) {
    std::signal(SIGPIPE, SIG_IGN);
    unlink(sock_path.c_str());
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        std::exit(EXIT_FAILURE);
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        close(srv);
        std::exit(EXIT_FAILURE);
    }
    if (listen(srv, 256) != 0) {
        std::perror("listen");
        close(srv);
        std::exit(EXIT_FAILURE);
    }
    char shm_name[128] = {};
    nc_shm_ring_name_from_sock(sock_path.c_str(), shm_name, sizeof(shm_name));
    nc_shm_ring_t* shm_ring = nc_shm_ring_create(shm_name);
    std::printf("[daemon] Listening on Unix socket: %s (max_slots=%d concurrent sessions, shm_ring=%s)\n",
                sock_path.c_str(), engine.max_slots(), shm_ring ? shm_name : "disabled");
    std::fflush(stdout);

    std::atomic<bool> stop_flag{false};
    static const bool env_async_ipc = []() {
        const char* e = std::getenv("NC_ASYNC_IPC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    AsyncIpcWriter async_writer;
    const bool use_async = env_async_ipc && async_writer.ok();
    std::printf("[daemon] IPC writer mode: %s\n", use_async ? "nonblocking epoll async" : "legacy blocking");
    std::fflush(stdout);

    // Dedicated acceptor thread: handles /health immediately and dispatches generation requests
    // concurrently into the continuous-batching scheduler (zero head-of-line blocking!).
    std::thread accept_thread([&]() {
        while (!stop_flag.load(std::memory_order_relaxed)) {
            int cli = accept(srv, nullptr, nullptr);
            if (cli < 0) continue;

            // Spawn lightweight reader thread so large prompt uploads never block accept() or /health!
            std::thread([&, cli]() {
                std::string req;
                char buf[8192];
                while (true) {
                    ssize_t n = read(cli, buf, sizeof(buf));
                    if (n <= 0) break;
                    req.append(buf, static_cast<size_t>(n));
                    if (req.find('\n') != std::string::npos) break;
                }

                if (req.empty()) {
                    close(cli);
                    return;
                }

                if (req.find("\"health\"") != std::string::npos) {
                    auto m = engine.metrics_snapshot();
                    std::ostringstream os;
                    os << "{\"status\":\"ok\",\"device\":\"" << engine.device().name
                       << "\",\"sm\":\"" << engine.device().sm_major << "." << engine.device().sm_minor
                       << "\",\"vision\":" << ((engine.weights().vision && engine.weights().vision->loaded) ? "true" : "false")
                       << ",\"max_slots\":" << m.max_slots
                       << ",\"active_sessions\":" << m.active_sessions
                       << ",\"pending_requests\":" << m.pending_requests
                       << ",\"max_seq_len\":" << m.max_seq_len
                       << ",\"kv_used_tokens\":" << m.kv_used_tokens
                       << ",\"kv_capacity_tokens\":" << m.kv_capacity_tokens
                       << ",\"kv_paged\":" << (m.kv_paged ? "true" : "false")
                       << ",\"kv_used_pages\":" << m.kv_used_pages
                       << ",\"kv_total_pages\":" << m.kv_total_pages
                       << ",\"prompt_tokens_total\":" << m.prompt_tokens_total
                       << ",\"cached_tokens_total\":" << m.cached_tokens_total
                       << ",\"generation_tokens_total\":" << m.generation_tokens_total
                       << ",\"prefix_cache_hits\":" << m.prefix_cache_hits
                       << ",\"prefix_cache_queries\":" << m.prefix_cache_queries
                       << ",\"mtp_drafted_total\":" << m.mtp_drafted_total
                       << ",\"mtp_accepted_total\":" << m.mtp_accepted_total
                       << ",\"copy_draft_accepted_total\":" << m.copy_draft_accepted
                       << "}\n";
                    send_all(cli, os.str());
                    close(cli);
                    return;
                }

                nc::ConcurrentRequest creq;
                creq.prompt_ids     = extract_json_int_array(req, "prompt_ids");
                creq.prediction_ids = extract_json_int_array(req, "prediction_ids");
                creq.images         = extract_json_images(req, shm_ring);
                creq.params.temperature = static_cast<float>(extract_json_num(req, "temperature", 1.0));
                creq.params.top_p       = static_cast<float>(extract_json_num(req, "top_p", 1.0));
                creq.params.min_p       = static_cast<float>(extract_json_num(req, "min_p", 0.005));
                creq.params.max_tokens  = static_cast<int>(extract_json_num(req, "max_tokens", 512));
                creq.params.seed        = static_cast<uint64_t>(extract_json_num(req, "seed", 42));
                creq.params.greedy      = (creq.params.temperature <= 1e-6f);
                creq.params.stop_token_ids = extract_json_int_array(req, "stop_ids");

                if (use_async) {
                    auto conn = async_writer.register_conn(cli);
                    creq.on_token = [&async_writer, conn](int tok) -> bool {
                        char tmp[48];
                        int n = std::snprintf(tmp, sizeof(tmp), "{\"token\":%d}\n", tok);
                        return async_writer.enqueue(conn, tmp, static_cast<size_t>(n), false);
                    };
                    creq.on_done = [&async_writer, conn](const nc::GenerationStats& stats) {
                        std::ostringstream done;
                        done << "{\"done\":true,\"prompt_tokens\":" << stats.prompt_tokens
                             << ",\"cached_tokens\":" << stats.cached_tokens
                             << ",\"generated_tokens\":" << stats.generated_tokens
                             << ",\"prefill_ms\":" << stats.prefill_ms
                             << ",\"decode_ms\":" << stats.decode_ms
                             << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                             << ",\"decode_tok_s\":" << stats.decode_tok_s()
                             << ",\"mtp_accept_pct\":" << stats.mtp_accept_rate()
                             << ",\"mtp_cycles\":" << stats.mtp_cycles
                             << ",\"mtp_drafted\":" << stats.mtp_drafted
                             << ",\"mtp_accepted\":" << stats.mtp_accepted
                             << ",\"copy_draft_accepted\":" << stats.copy_draft_accepted << "}\n";
                        std::string s = done.str();
                        async_writer.enqueue(conn, s.data(), s.size(), true);
                    };
                } else {
                    creq.on_token = [cli](int tok) -> bool {
                        std::string msg = "{\"token\":" + std::to_string(tok) + "}\n";
                        return send_all(cli, msg);
                    };
                    creq.on_done = [cli](const nc::GenerationStats& stats) {
                        std::ostringstream done;
                        done << "{\"done\":true,\"prompt_tokens\":" << stats.prompt_tokens
                             << ",\"cached_tokens\":" << stats.cached_tokens
                             << ",\"generated_tokens\":" << stats.generated_tokens
                             << ",\"prefill_ms\":" << stats.prefill_ms
                             << ",\"decode_ms\":" << stats.decode_ms
                             << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                             << ",\"decode_tok_s\":" << stats.decode_tok_s()
                             << ",\"mtp_accept_pct\":" << stats.mtp_accept_rate()
                             << ",\"mtp_cycles\":" << stats.mtp_cycles
                             << ",\"mtp_drafted\":" << stats.mtp_drafted
                             << ",\"mtp_accepted\":" << stats.mtp_accepted
                             << ",\"copy_draft_accepted\":" << stats.copy_draft_accepted << "}\n";
                        send_all(cli, done.str());
                        close(cli);
                    };
                }

                engine.enqueue_request(std::move(creq));
            }).detach();
        }
    });

    // Main thread owns the GPU continuous-batching scheduler loop!
    engine.run_concurrent_scheduler(stop_flag);
    accept_thread.join();
    close(srv);
    if (shm_ring) nc_shm_ring_destroy(shm_ring);
}

void print_usage(const char* prog) {
    std::printf(
        "NemoChonk-Nano-95B-A7B-Preview Custom SM120/SM121 CUDA Engine\n"
        "Usage: %s --model-dir <path> [options]\n\n"
        "Options:\n"
        "  --model-dir <path>      Directory containing consolidated-*.safetensors & params.json\n"
        "  --pca-sidecar <path>    Optional PCA-64 draft LM head sidecar (from scripts/build_pca_head.py)\n"
        "  --gdp-quant <mode>      GDP projection precision: bf16 | mxfp8 (default) | mxfp4\n"
        "  --lm-head-quant <mode>  LM head precision: bf16 | mxfp8 (default)\n"
        "  --trunk-quant <mode>    Shared/Dense/SparseMQA precision: bf16 | mxfp8 (default)\n"
        "  --max-seq-len <N>       KV cache length (default: 131072, max: 1048576)\n"
        "  --max-batch <N>         Prefill macro-chunk size (default: 4096)\n"
        "  --slots <N>             Max concurrent sequence slots (default: 4)\n"
        "  --mtp <0..3>            MTP speculative tokens per cycle (default: 3)\n"
        "  --no-overlap            Disable dual-stream Shortcut MoE overlap\n"
        "  --serve-socket <path>   Run persistent Unix-domain NDJSON IPC daemon\n"
        "  --prompt-ids <csv>      Run single CLI generation from comma-separated token IDs\n"
        "  --bench [prompt_len]    Run synthetic prefill + decode + MTP throughput benchmark\n"
        "  --max-tokens <N>        Tokens to generate (default: 128)\n"
        "  --temperature <T>       Sampling temperature (default: 1.0, 0 for greedy)\n"
        "  --min-p <P>             Min-p threshold (default: 0.005)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nc::RuntimeConfig rt;
    nc::SamplingParams sp;
    std::string sock_path;
    std::string prompt_csv;
    bool run_bench = false;
    int bench_prompt_len = 2048;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model-dir")           rt.model_dir = next_arg();
        else if (a == "--pca-sidecar")    rt.pca_sidecar_path = next_arg();
        else if (a == "--gdp-quant")      rt.gdp_quant = parse_quant(next_arg());
        else if (a == "--lm-head-quant")  rt.lm_head_quant = parse_quant(next_arg());
        else if (a == "--trunk-quant")    rt.trunk_quant = parse_quant(next_arg());
        else if (a == "--max-seq-len")    rt.max_seq_len = std::stoi(next_arg());
        else if (a == "--max-batch")      rt.max_batch_tokens = std::stoi(next_arg());
        else if (a == "--slots")          rt.max_slots = std::stoi(next_arg());
        else if (a == "--mtp")            rt.mtp_steps = std::stoi(next_arg());
        else if (a == "--no-overlap")     rt.enable_shortcut_overlap = false;
        else if (a == "--serve-socket")   sock_path = next_arg();
        else if (a == "--prompt-ids")     prompt_csv = next_arg();
        else if (a == "--max-tokens")     sp.max_tokens = std::stoi(next_arg());
        else if (a == "--temperature")    sp.temperature = std::stof(next_arg());
        else if (a == "--min-p")          sp.min_p = std::stof(next_arg());
        else if (a == "--bench") {
            run_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') bench_prompt_len = std::stoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (rt.model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    sp.greedy = (sp.temperature <= 1e-6f);

    nc::NemoChonkEngine engine;
    if (!engine.init(rt)) {
        std::fprintf(stderr, "[error] Engine initialization failed.\n");
        return 1;
    }

    if (!sock_path.empty()) {
        run_unix_socket_server(engine, sock_path);
        return 0;
    }

    std::vector<int> prompt_ids;
    if (run_bench) {
        prompt_ids.resize(bench_prompt_len);
        for (int i = 0; i < bench_prompt_len; ++i) prompt_ids[i] = 100 + (i % 5000);
    } else if (!prompt_csv.empty()) {
        prompt_ids = parse_int_list(prompt_csv);
    } else {
        prompt_ids = {1, 1000, 2000, 3000};
    }

    auto stats = engine.generate(prompt_ids, sp, [&](int tok) -> bool {
        if (!run_bench) {
            std::printf("%d ", tok);
            std::fflush(stdout);
        }
        return true;
    });
    if (!run_bench) std::printf("\n");

    std::printf("\n=== NemoChonk-Nano Performance ===\n"
                "  Prompt tokens    : %d  (%.1f tok/s, TTFT %.1f ms)\n"
                "  Generated tokens : %d  (%.1f tok/s, %.1f ms)\n"
                "  MTP stats        : %d cycles, %d/%d accepted (%.1f%%)\n",
                stats.prompt_tokens, stats.prefill_tok_s(), stats.prefill_ms,
                stats.generated_tokens, stats.decode_tok_s(), stats.decode_ms,
                stats.mtp_cycles, stats.mtp_accepted, stats.mtp_drafted, stats.mtp_accept_rate());
    return 0;
}
