#!/usr/bin/env bash
# opt_loop.sh — Sequential unattended optimization loop for nemochonk-engine.
# Chains handoff_v<N-1>.md -> handoff_v<N>.md using agy + Codex CLI (gpt-6.3-astra).
#
# Primary targets:
#   1. Non-greedy PROSE thinking decode tok/s at temperature=1.0 across C=1, C=2, C=3, C=4
#   2. Prefill tok/s (2K, 4K, 8K+ cold & cached)
#
# Usage:
#   ./scripts/opt_loop.sh
#   NUM_ROUNDS=5 EFFORT=high CODEX_EVERY=1 CODEX_MODEL="gpt-6.3-astra" ./scripts/opt_loop.sh
#   tmux new -s nemochonk-opt 'cd /home/zurih/models/nemochonk-engine && NUM_ROUNDS=5 EFFORT=high CODEX_EVERY=1 CODEX_MODEL="gpt-6.3-astra" CODEX_TURNS=3 ./scripts/opt_loop.sh'
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
  ROOT_DIR="$(dirname "$SCRIPT_DIR")"
else
  ROOT_DIR="$SCRIPT_DIR"
fi
cd "$ROOT_DIR"
mkdir -p logs docs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"
check_stop() {
  if [[ -f "$STOP_FILE" ]]; then
    echo "[$(date '+%F %T')] Stop requested via ${STOP_FILE}; exiting gracefully."
    rm -f "$STOP_FILE"
    exit 0
  fi
}

# Default START_ROUND to (highest existing handoff_v*.md number + 1)
if [[ -z "${START_ROUND:-}" ]]; then
  latest_num=0
  for f in handoff_v*.md; do
    [[ -f "$f" ]] || continue
    n="${f#handoff_v}"
    n="${n%.md}"
    if [[ "$n" =~ ^[0-9]+$ ]] && (( n > latest_num )); then
      latest_num=$n
    fi
  done
  START_ROUND=$((latest_num + 1))
fi

NUM_ROUNDS="${NUM_ROUNDS:-5}"
END_ROUND=$((START_ROUND + NUM_ROUNDS - 1))
PRINT_TIMEOUT="${PRINT_TIMEOUT:-0s}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-high}"
REPORT_PREFIX="${REPORT_PREFIX:-docs/opt_round}"
OBJECTIVE="${OBJECTIVE:-improve **non-greedy prose thinking decode tok/s at temperature=1.0 across C=1..C=4** and **prefill tok/s**}"
EXTRA_NOTE="${EXTRA_NOTE:-}"
CONSULT_EXTRA="${CONSULT_EXTRA:-}"
PROMPT_FILE="${PROMPT_FILE:-}"
if [[ -n "$PROMPT_FILE" && ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: PROMPT_FILE '${PROMPT_FILE}' does not exist." >&2
  exit 1
fi

CODEX_EVERY="${CODEX_EVERY:-1}"
CODEX_MODEL="${CODEX_MODEL:-gpt-6.3-astra}"
CODEX_EFFORT="${CODEX_EFFORT:-high}"
CODEX_TURNS="${CODEX_TURNS:-3}"
CODEX_BEFORE_FIRST="${CODEX_BEFORE_FIRST:-$( (( CODEX_EVERY == 1 )) && echo 1 || echo 0 )}"

if (( CODEX_EVERY > 0 )) && ! command -v codex >/dev/null 2>&1; then
  echo "WARN: 'codex' CLI not found in PATH. Install Codex CLI (or add it to PATH) before running, or set CODEX_EVERY=0 to disable." >&2
fi

AGY_FLAGS=(
  --dangerously-skip-permissions
  --print-timeout "$PRINT_TIMEOUT"
)
[[ -n "$MODEL" ]]  && AGY_FLAGS+=(--model "$MODEL")
[[ -n "$EFFORT" ]] && AGY_FLAGS+=(--effort "$EFFORT")

PENDING_CONSULT=""

# Optional pre-round-1 consultation so Codex CLI feeds directly into Round 1 too (default when CODEX_EVERY=1)
if (( CODEX_EVERY > 0 && CODEX_BEFORE_FIRST == 1 )); then
  INIT_HANDOFF="handoff_v$((START_ROUND - 1)).md"
  [[ -f "$INIT_HANDOFF" ]] || INIT_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  INIT_CONSULT_OUT="docs/codex_consult_v$((START_ROUND - 1)).md"
  INIT_CONSULT_LOG="logs/codex_consult_v$((START_ROUND - 1)).log"

  echo "============================================================"
  echo "[$(date '+%F %T')] Running initial Codex CLI consultation before Round 1 (v${START_ROUND})"
  echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns, effort=${CODEX_EFFORT})"
  echo "  Input handoff : ${INIT_HANDOFF:-<none>}"
  echo "  Output notes  : ${INIT_CONSULT_OUT}"
  echo "============================================================"

  INIT_CONSULT_PROMPT=$(cat <<C0_EOF
You are doing an initial deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) before optimization round v${START_ROUND} on nemochonk-engine.

Read ${INIT_HANDOFF:-README.md} and inspect the codebase (Makefile, include/nc_*.h, src/engine.cu, src/kernels/*.cu, scripts/start.sh, server/http_server.py) so you know the exact architecture: custom C++17 / CUDA 13.0 dual-arch (sm_120a RTX PRO 6000 + sm_121a DGX Spark GB10) engine for mistralai/NemoChonk-Nano-95B-A7B-Preview (32x Rank-3 Householder GDP + 8x FP8 Sparse MQA + 28x 512E/top-10 MXFP4 latent MoE + 12x Dense FFN + 3-step MTP + Pixtral Vision, 1M context, 4 concurrent slots, live on 0.0.0.0:8888).

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL} -c model_reasoning_effort="${CODEX_EFFORT}"\` (if \`codex\` is not local, check SSH to \`spark1\` where \`codex\` CLI is installed, and use \`codex exec resume --last\` or thread ID for follow-up turns):
- **Turn 1:** Send Codex a concise summary of the current architecture, GB10 245 GB/s DRAM bandwidth math, current live numbers (decode prose T=1.0 thinking C=1..C=4, MTP acceptance, prefill tok/s), and already-retired ideas from ${INIT_HANDOFF:-README.md}. ${CONSULT_EXTRA} Ask for 5–8 highest-ROI CUDA / algorithmic / systems / architectural optimization ideas targeting the stated Phase objectives.
- **Turns 2..${CODEX_TURNS}:** Fact-check every Codex suggestion against the real CUDA kernels, register/SMEM budgets, exact Mistral5 math, and live GB10/Pro-6000 roofline. Push back on anything infeasible, lossy, or already implemented; converge on the sharpest, highest-ROI ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, roofline math, risks, and expected impact on T=1.0 thinking prose C=1..C=4 and prefill) into ${INIT_CONSULT_OUT}.
C0_EOF
)
  set +e
  agy -p "$INIT_CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$INIT_CONSULT_LOG"
  crc0=${PIPESTATUS[0]}
  set -e
  if (( crc0 == 0 )) && [[ -f "$INIT_CONSULT_OUT" ]]; then
    PENDING_CONSULT="$INIT_CONSULT_OUT"
    echo "[$(date '+%F %T')] Initial Codex consultation saved to ${INIT_CONSULT_OUT}; will feed into round v${START_ROUND}."
  else
    echo "[$(date '+%F %T')] WARN: Initial Codex consultation failed (exit ${crc0}); continuing to round v${START_ROUND}." >&2
  fi
fi

for (( idx=1; idx<=NUM_ROUNDS; idx++ )); do
  check_stop
  r=$((START_ROUND + idx - 1))
  PREV_HANDOFF="handoff_v$((r - 1)).md"
  if [[ ! -f "$PREV_HANDOFF" ]]; then
    PREV_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  fi

  NEXT_HANDOFF="handoff_v${r}.md"
  REPORT="${REPORT_PREFIX}_${r}.md"
  LOG="logs/opt_round_${r}.log"

  CONSULT_NOTE=""
  if [[ -n "$PENDING_CONSULT" && -f "$PENDING_CONSULT" ]]; then
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent Codex CLI ${CODEX_MODEL} brainstorm) and prioritize the strongest verified ideas from it alongside your own findings."
  fi

  if [[ -n "$PREV_HANDOFF" && -f "$PREV_HANDOFF" ]]; then
    START_CTX="Read ${PREV_HANDOFF}, then your objective is to find and implement ways to ${OBJECTIVE}."
  else
    START_CTX="Explore the repository (starting with README.md), then your objective is to find and implement ways to ${OBJECTIVE}."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting Round ${idx}/${NUM_ROUNDS} (v${r})"
  echo "  Input handoff : ${PREV_HANDOFF:-<none (round 1)>}"
  [[ -n "$PENDING_CONSULT" ]] && echo "  Codex notes   : ${PENDING_CONSULT}"
  echo "  Report output : ${REPORT}"
  echo "  Next handoff  : ${NEXT_HANDOFF}"
  echo "  Log file      : ${LOG}"
  echo "============================================================"

  if [[ -n "$PROMPT_FILE" && -f "$PROMPT_FILE" ]]; then
    PROMPT="$(cat "$PROMPT_FILE")

Input handoff: ${PREV_HANDOFF:-none}
${CONSULT_NOTE}
${EXTRA_NOTE}
Write your report in ${REPORT}.
After the job is complete end to end, write the results in ${NEXT_HANDOFF}, what worked, what didnt."
  else
    PROMPT=$(cat <<P_EOF
${START_CTX}
${CONSULT_NOTE}
${EXTRA_NOTE}

Your goal is to find and implement ways to ${OBJECTIVE} in \`/home/zurih/models/nemochonk-engine\`.

## Priorities
1. **PRIMARY — Non-greedy PROSE thinking decode tok/s at \`temperature=1.0\`** (model naturally emits \`[THINK]...[/THINK]\` reasoning + prose) across **C=1, C=2, C=3, and C=4** concurrent sessions.
   - Must keep target sampling **100% mathematically lossless/unbiased** (never distort \`T=1.0\` target distribution to fake acceptance).
   - Measure across **multiple seeds** (e.g. 3–5 seeds for C=1, full concurrent runs for C=2..C=4) and report both **aggregate tok/s**, **per-stream tok/s**, **MTP acceptance rate**, and **E[committed]/step**.
2. **PRIMARY — Prefill tok/s** across realistic prompt lengths (**2K, 4K, 8K+ cold prefill** as well as cached prefix hits).
   - Profile every stage of prefill (chunked GDP recurrence vs parallel chunkwise GDP, MXFP8/MXFP4 linear GEMM / dequant, Direct TC MoE prefill, Sparse MQA + DSA indexer, MTP prefill).
3. **CONSTRAINTS:**
   - Maintain **dual-arch fatbin** (\`sm_120a\` RTX PRO 6000 + \`sm_121a\` DGX Spark GB10), **0 compiler warnings**, **0 register spills**.
   - Keep **all \`./build/test_kernels\` parity tests passing** (add unit tests for every new kernel).
   - Keep live server healthy on \`0.0.0.0:8888\` via \`./scripts/start.sh\` with **1M context (\`1048576\`)**, **4 concurrent slots**, **Pixtral Vision**, **3-step MTP**, and \`/metrics\`.
   - **Clean revert rule:** If a change does not deliver a clear, repeatable win (or regresses quality/other buckets), revert it cleanly and document why in ${NEXT_HANDOFF}.

## High-Leverage Areas to Explore
- **Decode \`T=1.0\` thinking prose (C=1..C=4):**
  - Multiplying \`E[committed]\` at \`T=1.0\` (e.g. lossless multi-branch/sibling tree verification or SpecInfer/Sequoia residual sampling across sibling drafts, faster draft LM head via optimized coalesced PCA/shortlist or exact top-k draft calibration, multi-draft lane packing/roofline).
  - Eliminating remaining per-step overhead (CUDA Graphs for T=1..16 decode, fused/multi-block \`sample_token_kernel\` & \`spec_verify_token_kernel\` over 262K vocab instead of 1-SM scan, overlapping MTP catch-up / rollback, optimizing \`gemv_mxfp4_tc_kernel\` & \`moe_grouped_mxfp4_w2_dedup_accum_kernel\`).
  - Evaluating MXFP4 dense options (\`GDP_QUANT=mxfp4\`, \`TRUNK_QUANT=mxfp4\`) ONLY if strictly quality-verified (Needle + reasoning + code parity) and clearly separated from lossless MXFP8 numbers.
- **Prefill (2K–16K):**
  - Parallel/chunkwise Rank-3 Householder GDP prefill (WY representation / Tensor Core chunked scan vs serial token-by-token recurrence!), direct-from-MXFP8 Tensor Core prefill GEMMs (eliminating \`w_dequant\` BF16 scratch DRAM roundtrip!), faster DSA Indexer & Sparse MQA prefill, and faster multi-tile MoE prefill.

Write your full profiling analysis, ceiling math, and implementation plan in ${REPORT}.
Then execute end-to-end unattended: build, verify \`./build/test_kernels\`, deploy via \`./scripts/start.sh\`, and run live before/after benchmarks (\`T=1.0\` thinking prose C=1..C=4 + cold/cached prefill 2K/4K/8K).
After the round is complete, write the results in ${NEXT_HANDOFF} (before/after tables, what worked, what was reverted, and the top remaining bottlenecks for the next round).
P_EOF
)
  fi

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] Round v${r} exited non-zero (${rc}); stopping loop." >&2
    exit "$rc"
  fi

  check_stop

  PENDING_CONSULT=""

  # After every CODEX_EVERY rounds (except after the final round), consult Codex CLI back-and-forth
  if (( CODEX_EVERY > 0 && idx % CODEX_EVERY == 0 && idx < NUM_ROUNDS )); then
    LATEST_HANDOFF="$NEXT_HANDOFF"
    [[ -f "$LATEST_HANDOFF" ]] || LATEST_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
    CONSULT_OUT="docs/codex_consult_v${r}.md"
    CONSULT_LOG="logs/codex_consult_v${r}.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] Running Codex CLI consultation after round ${idx} (v${r})"
    echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns, effort=${CODEX_EFFORT})"
    echo "  Input handoff : ${LATEST_HANDOFF:-<none>}"
    echo "  Output notes  : ${CONSULT_OUT}"
    echo "============================================================"

    CONSULT_PROMPT=$(cat <<C_EOF
You are doing a deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) after completing optimization round v${r} on nemochonk-engine.

Read ${LATEST_HANDOFF:-README.md} and ${REPORT} first so you know every optimization already landed, the exact decode (\`T=1.0\` thinking prose C=1..C=4) and prefill (2K–8K) numbers, per-stage profiling, and what was already rejected/reverted.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL} -c model_reasoning_effort="${CODEX_EFFORT}"\` (if \`codex\` is not local, check SSH to \`spark1\` where \`codex\` CLI is installed, and use \`codex exec resume --last\` or thread ID for follow-up turns):
- **Turn 1:** Send Codex a concise summary of the architecture, current benchmark numbers (\`T=1.0\` prose thinking C=1..C=4/16 + prefill 2K–64K), per-stage latency breakdown, and failed attempts from ${LATEST_HANDOFF:-README.md}. ${CONSULT_EXTRA} Ask for 5–8 concrete, high-ROI ideas strictly focused on UNEXPLORED frontiers (banning sub-0.5 ms micro-tweaks on already-saturated kernels).
- **Turns 2..${CODEX_TURNS}:** Inspect the actual source files in \`/home/zurih/models/nemochonk-engine\` to fact-check Codex's ideas (register/SMEM limits, exact Mistral5 math, lossless \`T=1.0\` verification, GB10/Pro-6000 hardware limits), push back on anything infeasible or already done, share exact code/numbers back with Codex, and converge on the top 2–3 highest-ROI bets for Round v$((r + 1)).

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, roofline math, risks, and expected impact) into ${CONSULT_OUT}.
C_EOF
)

    set +e
    agy -p "$CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$CONSULT_LOG"
    crc=${PIPESTATUS[0]}
    set -e

    if (( crc == 0 )) && [[ -f "$CONSULT_OUT" ]]; then
      PENDING_CONSULT="$CONSULT_OUT"
      echo "[$(date '+%F %T')] Codex consultation saved to ${CONSULT_OUT}; will feed into round v$((r + 1))."
    else
      echo "[$(date '+%F %T')] WARN: Codex consultation failed (exit ${crc}); continuing to next round without it." >&2
    fi
  fi
done

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} rounds (${START_ROUND}..${END_ROUND}) complete."
