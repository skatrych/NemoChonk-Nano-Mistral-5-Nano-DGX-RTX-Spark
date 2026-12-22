#!/usr/bin/env bash
# Run NemoChonk Nano in Docker with the same config as scripts/start.sh.
#   ./docker/start.sh [start|restart|status|logs|build|download]   (DRY_RUN=1 prints commands)
# Config precedence (scripts/config.sh): exported env > scripts/local.sh > .env > defaults.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"
resolve_model_dir

case "$(uname -m)" in
  aarch64|arm64) _def_target=spark ;;
  *) _def_target=pro6000 ;;
esac
TARGET="${TARGET:-${_def_target}}"            # both | spark | pro6000
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
IMAGE="${IMAGE:-nemochonk-nano:${TARGET}}"
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-nano}"
IPC_MODE="${IPC_MODE:-host}"                   # host | private | shareable
SHM_SIZE="${SHM_SIZE:-256m}"                   # only used when IPC_MODE != host

log() { echo "[docker] $*"; }
run() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

image_exists() { [[ "${DRY_RUN}" != "1" ]] && docker image inspect "${IMAGE}" >/dev/null 2>&1; }
container_running() {
  [[ "${DRY_RUN}" != "1" ]] && [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null)" == "true" ]]
}

do_build() {
  log "building ${IMAGE} (TARGET=${TARGET}, CUDA_VERSION=${CUDA_VERSION})"
  run docker build -f "${ROOT}/docker/Dockerfile" \
    --build-arg TARGET="${TARGET}" --build-arg CUDA_VERSION="${CUDA_VERSION}" \
    -t "${IMAGE}" "${ROOT}"
}
ensure_image() {
  image_exists && return 0
  [[ "${DRY_RUN}" == "1" ]] && log "image check skipped in dry-run; would build if missing:"
  do_build
}

# Weights: mount MODEL_DIR at the same path. An HF cache snapshot is symlinks into
# ../../blobs, so mount the whole HF cache then.
MOUNTS=()
if [[ "${MODEL_DIR_SOURCE}" == "hf-cache" ]]; then
  MOUNTS+=(-v "${HF_CACHE_DIR}:${HF_CACHE_DIR}")
else
  MOUNTS+=(-v "${MODEL_DIR}:${MODEL_DIR}")
fi

PASS_VARS=(
  HOST PORT MODEL_NAME HF_REPO_ID HF_TOKEN AUTO_DOWNLOAD
  GDP_QUANT TRUNK_QUANT LM_HEAD_QUANT MAX_SEQ_LEN MAX_SLOTS HTTP_WORKERS MTP_STEPS SKIP_PCA
  ENGINE_TIMEOUT ALLOW_LOW_RAM ALLOW_LOW_DISK
  API_KEY NC_API_KEY NC_ALLOW_LOCAL_IMAGES NC_ALLOW_REMOTE_IMAGES NC_MAX_BODY_BYTES NC_MAX_IMAGE_BYTES NC_IPC_TIMEOUT
)
ENV_ARGS=(-e "MODEL_DIR=${MODEL_DIR}")
for v in "${PASS_VARS[@]}"; do
  [[ -n "${!v:-}" ]] && ENV_ARGS+=(-e "${v}=${!v}")
done
# every NC_* engine tuning knob (NC_KV_POOL_PAGES, ...), as scripts/start.sh forwards them
while IFS= read -r v; do
  case "${v}" in NC_NO_LOCAL|NC_API_KEY|NC_ALLOW_*|NC_MAX_BODY_BYTES|NC_MAX_IMAGE_BYTES|NC_IPC_TIMEOUT) continue ;; esac
  [[ -n "${!v:-}" ]] && ENV_ARGS+=(-e "${v}=${!v}")
done < <(compgen -v NC_ || true)

IPC_ARGS=(--ipc "${IPC_MODE}")
# --ipc=host shares the host /dev/shm, so --shm-size does not apply; only pass it otherwise.
[[ "${IPC_MODE}" != "host" ]] && IPC_ARGS+=(--shm-size "${SHM_SIZE}")

do_start() {
  if container_running; then
    log "${CONTAINER_NAME} already running (./docker/start.sh restart to replace it)"
    return 0
  fi
  ensure_image
  [[ "${MODEL_DIR_SOURCE}" == "hf-cache" ]] || run mkdir -p "${MODEL_DIR}"
  run docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  log "starting ${CONTAINER_NAME} (model ${MODEL_DIR}, ${MODEL_DIR_SOURCE})"
  run docker run -d --name "${CONTAINER_NAME}" --init --gpus all \
    "${IPC_ARGS[@]}" --network host --ulimit memlock=-1 \
    "${MOUNTS[@]}" "${ENV_ARGS[@]}" "${IMAGE}" serve
  [[ "${DRY_RUN}" == "1" ]] && return 0

  local url total
  url="http://$(health_host):${PORT}"
  total=$(( ENGINE_TIMEOUT + HTTP_TIMEOUT ))
  log "waiting for ${url}/health (up to ${total}s; cold start quantizes weights). logs: ./docker/start.sh logs"
  for _ in $(seq 1 "${total}"); do
    if curl -fsS --max-time 2 "${url}/health" >/dev/null 2>&1; then
      log "ready on ${url} (LAN: http://$(primary_lan_addr):${PORT})"
      [[ "${SMOKE_TEST}" == "1" ]] && smoke_test "${url}"
      return 0
    fi
    if ! container_running; then
      log "ERROR: container exited. last log lines:"
      docker logs --tail 40 "${CONTAINER_NAME}" || true
      return 1
    fi
    sleep 1
  done
  log "ERROR: timed out waiting for /health"
  docker logs --tail 40 "${CONTAINER_NAME}" || true
  return 1
}

smoke_test() {
  local auth=()
  [[ -n "${API_KEY:-${NC_API_KEY:-}}" ]] && auth=(-H "Authorization: Bearer ${API_KEY:-${NC_API_KEY:-}}")
  if curl -fsS --max-time "${SMOKE_TIMEOUT}" "${auth[@]}" -H 'Content-Type: application/json' \
       -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK\"}],\"max_tokens\":8,\"temperature\":0}" \
       "$1/v1/chat/completions" >/dev/null; then
    log "smoke test ok"
  else
    log "WARN: smoke test failed (server is up; check logs)"
  fi
}

do_download() {
  ensure_image
  run mkdir -p "${MODEL_DIR}"
  local tty=()
  [[ -t 0 && -t 1 ]] && tty=(-it)
  run docker run --rm "${tty[@]}" --name "${CONTAINER_NAME}-download" \
    -v "${MODEL_DIR}:${MODEL_DIR}" "${ENV_ARGS[@]}" "${IMAGE}" download
}

do_status() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    run docker ps -a --filter "name=^${CONTAINER_NAME}$"
    return 0
  fi
  docker ps -a --filter "name=^${CONTAINER_NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
  if curl -fsS --max-time 2 "http://$(health_host):${PORT}/health" >/dev/null 2>&1; then
    log "health: ok (http://$(health_host):${PORT})"
  else
    log "health: not responding"
  fi
}

cmd="${1:-start}"
case "${cmd}" in
  start)    do_start ;;
  restart)  "${ROOT}/docker/stop.sh"; do_start ;;
  status)   do_status ;;
  logs)     run docker logs -f --tail "${LOG_TAIL:-200}" "${CONTAINER_NAME}" ;;
  build)    do_build ;;
  download) do_download ;;
  -h|--help|help) sed -n '2,4p' "${BASH_SOURCE[0]}" ;;
  *) log "unknown command: ${cmd}"; exit 2 ;;
esac
