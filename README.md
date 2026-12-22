<h1 align="center">NemoChonk Nano for DGX &amp; RTX Spark</h1>

<p align="center">
  <img src="assets/hero.gif" alt="NemoChonk Nano for DGX & RTX Spark" width="100%">
</p>

<p align="center">
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="42" /></a>
</p>

<p align="center"><strong>Powered by <code>nemochonk-engine</code> — created by <a href="https://github.com/MiaAI-Lab">MiaAI-Lab</a>.</strong></p>

A custom, bare-metal **C++17 / C11 / CUDA 13** inference engine built from scratch for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **NVIDIA DGX Spark (`SM121` / GB10)** and **NVIDIA RTX PRO 6000 Blackwell (`SM120`)**.

---

## Why this engine exists & why it beats other engines for NemoChonk-Nano

General-purpose serving frameworks (`vLLM`, `SGLang`, `llama.cpp`) treat NemoChonk-Nano as a generic transformer/MoE graph. **`nemochonk-engine` is built specifically around NemoChonk-Nano's exact math, memory layout, and Blackwell SM120/SM121 hardware limits**, removing every layer of framework overhead:

| Engine | How `nemochonk-engine` compares on SM120 / SM121 |
|---|---|
| **vLLM / SGLang** | Mistral's reference vLLM fork only whitelists `SM100`/`SM103` for its CuTe-DSL MXFP4 MoE and FlashMLA kernels — leaving `SM120`/`SM121` blocked. `nemochonk-engine` compiles natively as a dual-arch **`sm_120a` + `sm_121a`** fatbin with **zero Python, PyTorch, or vLLM runtime dependencies**, while still supporting paged KV with COW prefix sharing, 32-slot concurrent batching, MTP=3 speculative decoding, and an OpenAI-compatible HTTP API. |
| **TensorFold** | Closest in philosophy (compiled native runtime + bespoke SM121 CUDA kernels + CUDA Graphs). TensorFold is a multi-model/EXL3 engine suited for multi-Spark TP=2 (e.g., NemoChonk-Flash-422B); `nemochonk-engine` is a single-GPU C++/CUDA engine specialized directly for Nano's exact MXFP8/MXFP4 weights, `ReLU²` activation sparsity, and PCA-256 MTP=3 draft head. |
| **`llama.cpp`** | Similar minimal native footprint, but without Nano-specific Blackwell `m16n8k32` MXFP8/MXFP4 kernels, `W2StripeK32` sparse MoE execution, register-resident Rank-3 Householder GDP with exact rollback, 1M-context FP8 DSA sparse MQA, or dual-stream shortcut MoE overlap. |

---

## What Is Unique to `nemochonk-engine`

1. **Single-Copy `W2StripeK32` Activation-Sparse Clamped-`ReLU²` MoE W2 (`0 B` extra VRAM)**
   - Repacks routed MoE W2 (`[E=512, N=768, K=4096]`) at load into `W2StripeK32` and exploits empirical clamped-`ReLU²` joint-zero sparsity (**78–86% dead at `C=1`, 74–77% at `C=32`, ~40.5% on `BM=96` prefill**).
   - Non-atomic W1 zero masks drive predicated 2-stage 16 B `cp.async.cg.L2::256B` loads in W2 with UE8M0 pre-scaling and `split_k = 4` across `T=2..32` — eliminating hot-expert straggler tails and dropping `C=1` step latency by **`-4.0 ms/step`**.
2. **Register-Resident Rank-3 Householder GDP with Exact MTP Rollback**
   - On-the-fly load-time quantization of the 32 BF16 GDP layers to **MXFP8** (`2.04 GB`) or **MXFP4** (`1.05 GB`).
   - Single-pass kernel keeps `24` heads × `64×128` FP32 state in registers across all 3 Householder updates and 4-token MTP verification, with exact `conv_state` & `ssm_state` rollback.
3. **Two-Stage PCA-256 MTP=3 Speculative Draft LM Head**
   - Keeps target verification **exact** (full 262,144-vocab MXFP8/BF16 FP32 logits via 64-tile multi-SM parallel verification), while the 3 MTP draft steps run through a tiny **`66.5 MiB` PCA-256 sidecar** (`nc_pca256.bin`, or `nc_pca64.bin` via `scripts/build_pca_head.py`), cutting draft LM-head DRAM traffic dramatically with zero loss in target distribution exactness.
4. **1M-Context Paged FP8 Sparse MQA + Shared-Prefix Flattened-Queue DSA**
   - **`528 B/tok` FP8 Sparse MQA KV** + **`132 B/tok` FP8 DSA Lightning Indexer** with exact radix Top-2048 selection (scaling up to **1M context** across 16,384 physical pages = **4M shared tokens** with copy-on-write prefix sharing).
   - **CUDA-graph-safe shared-prefix DSA (`NC_DSA_SHARED_PREFIX=1`):** Groups up to 4 query rows sharing `>= 8` immutable prefix pages to cut redundant `IndexPage` DRAM reads and prevent L2 thrashing at `128K–256K` concurrency.
   - **Dense causal `BQ=4` Flash-MQA prefill (`NC_DSA_DENSE_BQ4=1`):** 4 query rows share 1 double-buffered `BK=16` FP8 KV tile with `exp2f` base-2 online softmax and `L2::256B` prefetch (**`1.50×` faster** than 4-warp dense prefill, `cos = 0.99999993`).
5. **Hardware-Tuned Dual-Stream Overlap & Zero-Spill Fatbin**
   - **Dual-stream Shortcut MoE overlap** (`shortcut_moe_pos1` runs the 512-expert MXFP4 `768 ↔ 4096` routed MoE concurrently with GDP/Sparse-MQA + shared experts) with **`cudaStreamCreateWithPriority`** (`NC_STREAM_PRIO=1`: high-priority main stream, low-priority MoE stream).
   - **Fused cross-block 3-stream wide residual** write + dual read + RMSNorm.
   - **`cp.async.cg.shared.global.L2::256B` / `L2::128B`** cache-fetch hints across MoE weights, `W2StripeK32`, FP8 KV, and `IndexPage` loads.
   - **Native Pixtral 30-layer Vision Encoder** (`vision_kernels.cu`) + POSIX shared-memory image ring (`src/shm_ring.c`) for zero-copy multimodal serving.
   - **Lightweight multiprocess OpenAI HTTP frontend** (`server/http_server.py`) with `SO_REUSEPORT`, `TCP_NODELAY`, SSE streaming, and the official `mistral_common` Tekken tokenizer (no PyTorch/vLLM/SGLang deps).
   - Automatic `POSIX_FADV_DONTNEED` OS page-cache eviction on load (critical for DGX Spark unified memory).
   - Compiles cleanly with **`0` warnings, `0` stack frames, and `0` register spills** across both `sm_120a` and `sm_121a`.

---

## Verified GB10 (`SM121`) Performance

Strict lossless **8-bit MXFP8** default (`gdp=mxfp8, trunk=mxfp8, lm_head=mxfp8`, `mtp=3`, `slots=32`, `ctx=1048576`, `kv_paged=true`, **`55.18 GiB`** GPU weights, **`33 / 33` kernel tests passing**):

| Workload | Throughput / Latency | Notes |
|---|---|---|
| **Decode `C=1`** | **`71.0 – 79.2 tok/s`** | `STEP_PROF: 32.67 ms/step` |
| **Decode `C=4`** | **`141.3 – 156.9 agg tok/s`** | `155.3–156.4 sum tok/s` |
| **Decode `C=16`** | **`232.1 agg tok/s`** | `247.4–251.4 sum tok/s` |
| **Decode `C=28`** | **`273.0 agg tok/s`** | `NC_PARTIAL_SPEC_MAX_B=28` |
| **Decode `C=32`** | **`287.4 – 291.0 agg tok/s`** | `300.35 agg` with opt-in `INT4-g32` trunk |
| **Track A Prefill (`32K – 256K`)** | **`3,430 – 3,500 tok/s`** | `256K` Needle **PASS** (`73.66s` TTFT) |
| **Track B Prefill (opt-in)** | **`4,272 tok/s` @ `64K`** | `NC_DENSE_PREFILL_MX8=15 NC_MOE_PREFILL_QMMA=1` |
| **Dense Causal MQA (`T=2048`, 8L)** | **`10.05 ms` (`1.50×`)** | `BQ=4` + `L2::256B` + `exp2f` (vs `15.08 ms` legacy) |
| **Decode MQA Split-K (`B=16..32`)** | **`0.0767 ms/layer` (`-8.4%`)** | `L2::256B` + `exp2f` (vs `0.0837 ms`) |
| **Measured Restart (`ctx=524288`, `slots=8`)** | **`17m 10s`** (`1,030s`) | `86.79 GiB` resident GPU mem (`55.18 GiB` weights, `23.20 GiB` paged FP8 KV+Idx pool / `4,194,304` tok, `5.95 GiB` BF16 shadows) |

### sparkDash live benchmarks (`ctx=524288`, `slots=8`)

**Decode** (Prose, `temperature=1`, thinking on):

| Concurrency | Aggregate | Per-stream | TTFT |
|---|---:|---:|---:|
| **`×1`** | **`72.3 tok/s`** | `72.3 tok/s` | `47 ms` |
| **`×2`** | **`109.8 tok/s`** | `55.4 tok/s` | `80 ms` |
| **`×4`** | **`162.6 tok/s`** | `42.5 tok/s` | `273 ms` |
| **`×8`** | **`281.4 tok/s`** | `37.3 tok/s` | `309 ms` |

**Prefill**:

| Context | Throughput | TTFT | Prompt tokens |
|---|---:|---:|---:|
| **`4k`** | **`3,901.7 tok/s`** | `1.27 s` | `4,126` |
| **`8k`** | **`3,700.3 tok/s`** | `2.44 s` | `8,223` |
| **`16k`** | **`3,596.8 tok/s`** | `4.78 s` | `16,414` |
| **`32k`** | **`3,556.4 tok/s`** | `9.44 s` | `32,798` |
| **`64k`** | **`3,512.0 tok/s`** | `18.89 s` | `65,567` |
| **`128k`** | **`3,494.1 tok/s`** | `37.74 s` | `131,102` |
| **`256k`** | **`3,440.1 tok/s`** | `76.43 s` | `262,172` |

*Trade-offs worth noting:* `nemochonk-engine` is intentionally **single-GPU** and **model-specific** (multi-GPU TP/EP and general multi-model serving are out of scope). Initial cold startup performs on-the-fly quantization and `W2StripeK32` repacking from safetensors (~17 min measured on RTX Spark N1X / SM121), which takes longer than pre-quantized checkpoint formats.

---

## Build

```bash
# Build dual-architecture fatbin for BOTH RTX PRO 6000 (sm_120a) and DGX Spark (sm_121a):
make -j$(nproc)

# Or build for a single GPU target:
make -j$(nproc) TARGET=spark     # DGX Spark (GB10, sm_121a)
make -j$(nproc) TARGET=pro6000   # RTX PRO 6000 Blackwell (sm_120a)

# Run GPU numerical parity & microbenchmark suite (33/33 suites, < 200 MiB VRAM):
make test
```

## Quick Start

```bash
# 1. Download checkpoint (~59 GiB; includes low-RAM safety guard for DGX Spark)
./scripts/download_model.sh ~/models/hf/NemoChonk-Nano-95B-A7B-Preview

# 2. (Optional, auto-run by start.sh) Build the PCA MTP draft head sidecar
python3 scripts/build_pca_head.py \
  --model-dir ~/models/hf/NemoChonk-Nano-95B-A7B-Preview \
  --out ~/models/hf/NemoChonk-Nano-95B-A7B-Preview/nc_pca256.bin

# 3. Launch engine daemon + OpenAI HTTP server (keyless 0.0.0.0:8888 by default)
./start.sh

# Check status / preview animated banner / dry-run / stop services
./start.sh status
./start.sh banner
DRY_RUN=1 ./start.sh
./stop.sh
```

## Windows RTX Spark (`start.bat`)

NVIDIA **RTX Spark** uses the same Blackwell `SM121` chip as DGX Spark, running Windows. Because `nemochonk_engine` uses Linux/POSIX APIs (`epoll`, `AF_UNIX`, `shm_open`, `mmap`, `posix_fadvise`), [`start.bat`](start.bat) runs the full native CUDA 13 engine end-to-end inside **WSL2 (Ubuntu)** with direct GPU pass-through.

### Prerequisites
1. **NVIDIA RTX Spark Windows driver** with WSL2 CUDA support enabled.
2. **WSL2 Ubuntu** (from Administrator PowerShell, then reboot):
   ```powershell
   wsl --install -d Ubuntu
   ```
3. **WSL2 unified memory budget** — NemoChonk-Nano needs ~90+ GiB. If WSL2 reports less, add `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`:
   ```ini
   [wsl2]
   memory=116GB
   ```

### Usage
```bat
REM First run checks GPU/CUDA, installs OS + Python deps (.venv),
REM downloads NemoChonk-Nano (~59 GiB), builds the engine + PCA-256 head,
REM and starts serving on http://0.0.0.0:8888
start.bat

REM Optional: auto-install CUDA Toolkit inside WSL2 Ubuntu if nvcc is missing
set AUTO_INSTALL_CUDA=1 && start.bat

REM Management commands
start.bat status
start.bat banner
start.bat restart
start.bat stop
set DRY_RUN=1 && start.bat
```

### LAN Access on Windows
`start.bat` binds to `0.0.0.0:8888` inside WSL2. Under default WSL2 NAT mode, Windows Firewall alone does **not** forward LAN traffic to WSL2 — pick one option:

1. **Recommended (mirrored networking):** add to `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown`:
   ```ini
   [wsl2]
   networkingMode=mirrored
   ```
2. **Or NAT port forwarding** (Administrator PowerShell):
   ```powershell
   netsh interface portproxy add v4tov4 listenport=8888 listenaddress=0.0.0.0 connectport=8888 connectaddress=<WSL_IP>
   ```

Then allow inbound TCP `8888` through Windows Firewall (Administrator PowerShell):
```powershell
New-NetFirewallRule -DisplayName "NemoChonk 8888" -Direction Inbound -Protocol TCP -LocalPort 8888 -Action Allow
```

*Overrides work via `set KEY=VALUE` before `start.bat` (e.g. `WSL_DISTRO`, `PORT`, `MAX_SEQ_LEN`, `MAX_SLOTS`, `GDP_QUANT`, `TRUNK_QUANT`, `MTP_STEPS`, `HF_TOKEN`, `DRY_RUN=1`, `NO_ANIM=1`, `NO_COLOR=1`) or persistently in `scripts/local.sh` / `.env`.*

### Common Runtime Overrides

| Env Flag | Default | Purpose |
|---|---|---|
| `GDP_QUANT` / `TRUNK_QUANT` / `LM_HEAD_QUANT` | `mxfp8` | `bf16` \| `mxfp8` \| `mxfp4` (opt-in `int4_g32` trunk for max decode) |
| `MAX_SEQ_LEN` / `MAX_SLOTS` | `524288` / `8` | Max context length & concurrent slots (override in `scripts/local.sh` or `.env`) |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | HTTP bind host & port (keyless by default) |
| `API_KEY` | *(unset)* | Optional opt-in Bearer token for `/v1/*` endpoints (keyless when unset) |
| `NC_ALLOW_LOCAL_IMAGES` | `0` | Opt-in to allow local filesystem image paths in `image_url` |
| `NC_ALLOW_REMOTE_IMAGES` | `1` | Allow fetching `http://`/`https://` URLs in `image_url` (`0` to disable) |
| `NC_W2_KMAJOR` | `1` | Single-copy `W2StripeK32` sparse ReLU² MoE W2 |
| `NC_DSA_SHARED_PREFIX` | `1` | CUDA-graph-safe 4-query shared-prefix DSA scorer |
| `NC_DSA_DENSE_BQ4` | `1` | Dense causal `BQ=4` Flash-MQA prefill (`exp2f`, `L2::256B`) |
| `NC_STREAM_PRIO` | `1` | High-priority main stream / low-priority MoE stream |
| `NC_PARTIAL_SPEC_MAX_B` | `28` | Max concurrency for partial speculative drafting (`R <= 32`) |

## Query Example

```bash
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk-Nano",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "stream": true
  }'
```

---

## Credits

- **Engine & launcher:** created by **[MiaAI-Lab](https://github.com/MiaAI-Lab)** (`nemochonk-engine`, custom SM120/SM121 CUDA kernels, speculative PCA draft head, paged FP8 DSA stack, serving runtime, and DGX/RTX Spark launchers).
- **Model & tokenizer:** **[Mistral AI](https://mistral.ai/)** for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and `mistral_common` (downloaded/installed at runtime, subject to their respective licenses).
- **Inspiration:** thanks to **Ash Hart / [TensorFold](https://github.com/ashhart/TensorFold)** for the roofline multi-stream draft-depth allocator idea referenced in `src/engine.cu`.

## License

Code in this repository is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE). Model weights and third-party runtime packages are governed by their own licenses.
