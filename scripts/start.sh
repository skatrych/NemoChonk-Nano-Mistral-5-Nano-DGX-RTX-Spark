#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"
# shellcheck source=scripts/banner.sh
source "${ROOT}/scripts/banner.sh"

resolve_model_dir

USE_SYSTEMD=0
if command -v systemd-run >/dev/null 2>&1 && systemctl --user is-system-running >/dev/null 2>&1; then
  USE_SYSTEMD=1
fi

ENGINE_ARGS=(
  --model-dir "${MODEL_DIR}"
  --gdp-quant "${GDP_QUANT}"
  --trunk-quant "${TRUNK_QUANT}"
  --lm-head-quant "${LM_HEAD_QUANT}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --slots "${MAX_SLOTS}"
  --mtp "${MTP_STEPS}"
  --serve-socket "${SOCK_PATH}"
)
if [[ "${MTP_STEPS}" -gt 0 && "${SKIP_PCA}" != "1" && -f "${PCA_SIDECAR}" ]]; then
  ENGINE_ARGS+=(--pca-sidecar "${PCA_SIDECAR}")
fi

HTTP_ARGS=(
  --socket "${SOCK_PATH}"
  --model-dir "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --workers "${HTTP_WORKERS}"
)

ENV_VARS=(
  NC_USE_PCA_DRAFT NC_PCA_K NC_PCA_MAX_B NC_USE_BLOCK_VERIFY NC_STOCHASTIC_COPY
  NC_MTP_CACHE_ONLY NC_USE_BATCHED_SMQA NC_DRAFT_TEMP_SCALE NC_DRAFT_MIN_P
  NC_DRAFT_TEMP_D0 NC_DRAFT_TEMP_D1 NC_DRAFT_TEMP_D2
  NC_DRAFT_MINP_D0 NC_DRAFT_MINP_D1 NC_DRAFT_MINP_D2
  NC_ALLOC_V2 NC_ALLOC_V3 NC_HIER_COPY NC_STOP_GATE_PMAX
  NC_PREFILL_BF16_SHADOW NC_SKIP_MXFP4_DRAFT_HEAD
  NC_DENSE_PREFILL_MX8 NC_DENSE_PREFILL_FUSE
  NC_MOE_PREFILL_V2 NC_MOE_PREFILL_QMMA
  NC_GDP_WY_SCAN NC_GDP_WY_PREP NC_GDP_WY_MACRO16
  NC_GDP_WY_IO NC_GDP_WY_INV NC_GDP_WY_UBAR NC_GDP_WY_MACRO NC_GDP_WY_PERSIST NC_GDP_WY_FUSE_CONV
  NC_MOE_QMMA_EPI NC_MOE_TC_COMPACT NC_MOE_COHORT_ROWS NC_MOE_PERSIST_L2 NC_MOE_W2_BN
  NC_DSA_PERSIST NC_DSA_NATIVE_FP8 NC_DECODE_DSA_WIDE NC_DECODE_ATTN_SPLITK NC_VISION_TC
  NC_KV_PAGED NC_KV_POOL_PAGES NC_PREFIX_GLOBAL_LRU NC_ALLOW_K0 NC_FORCE_K0
  NC_MTP_CACHE_ONLY_GRAPH NC_ASYNC_IPC NC_STEP_PROFILE
  NC_DENSE_BF16_TC NC_MXFP8_TC_V2 NC_MXFP8_REBASE NC_MXFP8_BN
  NC_PACKED_PREFILL NC_PACKED_MAX_ROWS NC_PACKED_MAX_LANE_LEN NC_PACKED_MAX_CAUSAL_PAIRS NC_PACKED_COALESCE_MS
  NC_MAX_VERIFY_ROWS NC_PARTIAL_SPEC_BUCKETS NC_PARTIAL_SPEC_MAX_B NC_SMQA_INT4
  NC_PREFILL_CURSOR NC_PREFILL_QUANTUM_MS NC_PREFILL_MIXED_CHUNK NC_PREFILL_CURSOR_MIN_LEN NC_VISION_CURSOR NC_ADMISSION_CREDIT_PCT
  NC_W2_KMAJOR NC_DSA_SHARED_PREFIX NC_DSA_DENSE_BQ4 NC_STREAM_PRIO
  NC_PV_TELEMETRY NC_TRUNK_GRAPH NC_MTP_GRAPH NC_ALLOC_R_BASE NC_ALLOC_R_EXTRA
)

HTTP_ENV_VARS=(
  API_KEY NC_API_KEY NC_ALLOW_LOCAL_IMAGES NC_ALLOW_REMOTE_IMAGES NC_MAX_BODY_BYTES NC_MAX_IMAGE_BYTES
)

archive_previous_logs() {
  local has_logs=0 f
  for f in "${RUN_DIR}/engine.log" "${RUN_DIR}/http.log"; do
    [[ -s "${f}" ]] && has_logs=1
  done
  if (( has_logs == 0 )); then
    return 0
  fi
  local ts dest
  ts="$(date -u +%Y%m%dT%H%M%SZ)-$$"
  dest="${LOG_ARCHIVE_DIR}/run-${ts}"
  mkdir -p "${dest}"
  for f in engine.log http.log; do
    if [[ -s "${RUN_DIR}/${f}" ]]; then
      mv "${RUN_DIR}/${f}" "${dest}/${f}"
    fi
  done
  ln -sfn "${dest}" "${LOG_ARCHIVE_DIR}/latest"
  echo "[start] Archived previous logs to ${dest}"
}

run_smoke_test() {
  local hurl="$1"
  if [[ "${SMOKE_TEST}" != "1" ]] || ! command -v curl >/dev/null 2>&1; then
    return 0
  fi
  local payload
  payload="$("${PY_BIN}" -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 8, "temperature": 0}))' "${MODEL_NAME}")"
  local auth_hdr=()
  local tok="${API_KEY:-${NC_API_KEY:-}}"
  if [[ -n "${tok}" ]]; then
    auth_hdr=(-H "Authorization: Bearer ${tok}")
  fi
  local t0 t1 resp
  t0="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  if ! resp="$(curl -fsS --max-time "${SMOKE_TIMEOUT}" \
      -H 'Content-Type: application/json' \
      "${auth_hdr[@]}" \
      -d "${payload}" \
      "${hurl}/v1/chat/completions" 2>&1)"; then
    echo "[WARN] Smoke test failed (${hurl}/v1/chat/completions): ${resp}" >&2
    return 1
  fi
  t1="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  local summary
  summary="$(printf '%s' "${resp}" | "${PY_BIN}" -c '
import json, sys
d = json.load(sys.stdin)
msg = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
msg = " ".join(msg.split())[:60]
toks = (d.get("usage") or {}).get("completion_tokens", "?")
print(f"tokens={toks} reply={msg!r}")
' 2>/dev/null || echo "ok")"
  echo "[start] Smoke test passed in $((t1 - t0)) ms (${summary})"
}

LAN_IP="$(primary_lan_addr)"
HEALTH_HOST="$(health_host)"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}"

if [[ "${DRY_RUN}" == "1" ]]; then
  print_banner 1
  echo "[dry-run] Plan (no changes made):"
  echo "  MODEL_DIR       = ${MODEL_DIR} (${MODEL_DIR_SOURCE})"
  echo "  MODEL_COMPLETE  = $(model_dir_complete "${MODEL_DIR}" && echo yes || echo no-would-download)"
  echo "  PCA_SIDECAR     = ${PCA_SIDECAR} ($([[ -f "${PCA_SIDECAR}" ]] && echo present || echo missing))"
  echo "  QUANT           = gdp=${GDP_QUANT} trunk=${TRUNK_QUANT} lm_head=${LM_HEAD_QUANT} mtp=${MTP_STEPS}"
  echo "  CAPACITY        = max_seq_len=${MAX_SEQ_LEN} slots=${MAX_SLOTS} kv_pool_pages=${NC_KV_POOL_PAGES:-16384(default)}"
  echo "  SUPERVISOR      = $([[ "${USE_SYSTEMD}" == "1" ]] && echo 'systemd-run --user' || echo 'setsid + pidfiles')"
  echo "  TIMEOUTS        = engine=${ENGINE_TIMEOUT}s http=${HTTP_TIMEOUT}s smoke=${SMOKE_TEST}(${SMOKE_TIMEOUT}s)"
  echo "  LISTEN          = http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT}, workers=${HTTP_WORKERS})"
  echo "  LOCK_FILE       = ${LOCK_FILE}"
  echo "  LOGS            = ${RUN_DIR}/{engine,http}.log (archive -> ${LOG_ARCHIVE_DIR}/run-*)"
  echo "  ENGINE_CMD      = ${ROOT}/build/nemochonk_engine ${ENGINE_ARGS[*]}"
  echo "  HTTP_CMD        = ${PY_BIN} ${ROOT}/server/http_server.py ${HTTP_ARGS[*]}"
  for var in "${ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      echo "  ENV             = ${var}=${!var}"
    fi
  done
  echo "[dry-run] DRY_RUN=1 — nothing stopped, built, or started."
  exit 0
fi

mkdir -p "${RUN_DIR}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[ERROR] Another start/stop is already in progress (lock: ${LOCK_FILE})." >&2
  exit 1
fi

print_banner

if [[ "${MODEL_DIR_SOURCE}" == "hf-cache" ]]; then
  echo "[start] Using Hugging Face cached model: ${MODEL_DIR}"
fi

archive_previous_logs
NC_HOLDING_LOCK=1 "${ROOT}/scripts/stop.sh" >/dev/null 2>&1 || true

if [[ ! -x "${ROOT}/build/nemochonk_engine" ]]; then
  echo "[start] Building nemochonk_engine (SM120 + SM121 fatbin with native Pixtral Vision)..."
  make -C "${ROOT}" -j"$(nproc)"
fi

if ! model_dir_complete "${MODEL_DIR}"; then
  echo "[start] Model directory not found or incomplete: ${MODEL_DIR}"
  echo "[start] Downloading ${HF_REPO_ID} via scripts/download_model.sh..."
  "${ROOT}/scripts/download_model.sh" "${MODEL_DIR}"
  if ! model_dir_complete "${MODEL_DIR}"; then
    echo "[ERROR] Model download did not produce a complete checkpoint in: ${MODEL_DIR}"
    exit 1
  fi
fi

if [[ "${MTP_STEPS}" -gt 0 && ! -f "${PCA_SIDECAR}" && "${SKIP_PCA}" != "1" ]]; then
  echo "[start] Building PCA-256 draft LM head sidecar (~66.5 MiB)..."
  "${PY_BIN}" "${ROOT}/scripts/build_pca_head.py" --model-dir "${MODEL_DIR}" --out "${PCA_SIDECAR}" --rank 256
  if [[ -f "${PCA_SIDECAR}" ]]; then
    ENGINE_ARGS+=(--pca-sidecar "${PCA_SIDECAR}")
  fi
fi

echo "[start] Launching nemochonk_engine (gdp=${GDP_QUANT}, trunk=${TRUNK_QUANT}, lm_head=${LM_HEAD_QUANT}, mtp=${MTP_STEPS}, ctx=${MAX_SEQ_LEN}, slots=${MAX_SLOTS})..."
rm -f "${SOCK_PATH}"

if [[ "${USE_SYSTEMD}" == "1" ]]; then
  ENV_ARGS=()
  for var in "${ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      ENV_ARGS+=(--setenv="${var}=${!var}")
    fi
  done
  systemd-run --user --unit=nemochonk-engine --collect \
    "${ENV_ARGS[@]}" \
    --property="StandardOutput=file:${RUN_DIR}/engine.log" \
    --property="StandardError=file:${RUN_DIR}/engine.log" \
    "${ROOT}/build/nemochonk_engine" \
    "${ENGINE_ARGS[@]}" 9>&-
else
  setsid "${ROOT}/build/nemochonk_engine" \
    "${ENGINE_ARGS[@]}" \
    >"${RUN_DIR}/engine.log" 2>&1 </dev/null 9>&- &
  echo $! > "${RUN_DIR}/engine.pid"
fi

echo "[start] Waiting for engine socket ${SOCK_PATH} (timeout ${ENGINE_TIMEOUT}s)..."
for _ in $(seq 1 "${ENGINE_TIMEOUT}"); do
  if [[ -S "${SOCK_PATH}" ]]; then
    break
  fi
  if [[ "${USE_SYSTEMD}" == "1" ]]; then
    if ! systemctl --user is-active --quiet nemochonk-engine; then
      echo "[ERROR] Engine unit exited early. Log:"
      tail -n 40 "${RUN_DIR}/engine.log" || true
      exit 1
    fi
  elif [[ -f "${RUN_DIR}/engine.pid" ]] && ! kill -0 "$(cat "${RUN_DIR}/engine.pid")" 2>/dev/null; then
    echo "[ERROR] Engine exited early. Log:"
    tail -n 40 "${RUN_DIR}/engine.log" || true
    exit 1
  fi
  sleep 1
done
if [[ ! -S "${SOCK_PATH}" ]]; then
  echo "[ERROR] Timed out waiting for engine socket ${SOCK_PATH}. Log:"
  tail -n 40 "${RUN_DIR}/engine.log" || true
  exit 1
fi

echo "[start] Launching OpenAI multimodal HTTP server on http://${HOST}:${PORT}..."
if [[ "${USE_SYSTEMD}" == "1" ]]; then
  HTTP_ENV_ARGS=()
  for var in "${HTTP_ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      HTTP_ENV_ARGS+=(--setenv="${var}=${!var}")
    fi
  done
  systemd-run --user --unit=nemochonk-http --collect \
    "${HTTP_ENV_ARGS[@]}" \
    --property="StandardOutput=file:${RUN_DIR}/http.log" \
    --property="StandardError=file:${RUN_DIR}/http.log" \
    "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" 9>&-
else
  setsid "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" \
    >"${RUN_DIR}/http.log" 2>&1 </dev/null 9>&- &
  echo $! > "${RUN_DIR}/http.pid"
fi

if command -v curl >/dev/null 2>&1; then
  READY=0
  for _ in $(seq 1 "${HTTP_TIMEOUT}"); do
    if curl -fsS --max-time 2 "${HEALTH_URL}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    if [[ "${USE_SYSTEMD}" == "1" ]]; then
      if ! systemctl --user is-active --quiet nemochonk-http; then
        echo "[ERROR] HTTP unit exited early. Log:"
        tail -n 40 "${RUN_DIR}/http.log" || true
        exit 1
      fi
    elif [[ -f "${RUN_DIR}/http.pid" ]] && ! kill -0 "$(cat "${RUN_DIR}/http.pid")" 2>/dev/null; then
      echo "[ERROR] HTTP server exited early. Log:"
      tail -n 40 "${RUN_DIR}/http.log" || true
      exit 1
    fi
    sleep 1
  done
  if [[ "${READY}" != "1" ]]; then
    echo "[ERROR] HTTP server did not become healthy on ${HEALTH_URL}/health. Log:"
    tail -n 40 "${RUN_DIR}/http.log" || true
    exit 1
  fi
else
  sleep 2
fi

run_smoke_test "${HEALTH_URL}" || true

echo "[start] Ready on http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT})"
echo "[start] Logs: ${RUN_DIR}/engine.log and ${RUN_DIR}/http.log"
