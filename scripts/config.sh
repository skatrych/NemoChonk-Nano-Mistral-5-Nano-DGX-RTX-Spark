#!/usr/bin/env bash
# Shared configuration and helper functions for start.sh / stop.sh.
#
# Precedence (highest wins):
#   1. Exported environment variables
#   2. scripts/local.sh (trusted Bash, gitignored)
#   3. .env (literal KEY=value lines, never executed, gitignored)
#   4. Defaults below
#
# Safe to source: runs no GPU, systemd, network, or mutating commands.
[[ "${_NC_CONFIG_LOADED:-0}" == "1" ]] && return 0
_NC_CONFIG_LOADED=1

ROOT="${ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"

# 1. Load scripts/local.sh without clobbering already-exported environment vars.
if [[ "${NC_NO_LOCAL:-0}" != "1" && -f "${ROOT}/scripts/local.sh" ]]; then
  declare -A _nc_saved_env=()
  while IFS= read -r _nc_k; do
    _nc_saved_env["${_nc_k}"]="${!_nc_k}"
  done < <(compgen -e)
  # shellcheck source=/dev/null
  source "${ROOT}/scripts/local.sh"
  for _nc_k in "${!_nc_saved_env[@]}"; do
    export "${_nc_k}=${_nc_saved_env[${_nc_k}]}"
  done
  unset _nc_saved_env _nc_k
fi

# 2. Load .env literally (KEY=value, no command substitution or code execution).
if [[ "${NC_NO_LOCAL:-0}" != "1" && -f "${ROOT}/.env" ]]; then
  while IFS= read -r _nc_line || [[ -n "${_nc_line}" ]]; do
    [[ "${_nc_line}" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _nc_key="${BASH_REMATCH[2]}"
    _nc_val="${BASH_REMATCH[3]}"
    if [[ "${_nc_val}" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "${_nc_val}" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _nc_val="${BASH_REMATCH[1]}"
    else
      _nc_val="${_nc_val%%#*}"
      _nc_val="${_nc_val%"${_nc_val##*[![:space:]]}"}"
    fi
    [[ -n "${!_nc_key+set}" ]] || export "${_nc_key}=${_nc_val}"
  done < "${ROOT}/.env"
  unset _nc_line _nc_key _nc_val
fi

# 3. Defaults
HF_REPO_ID="${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
HF_CACHE_DIR="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
DEFAULT_MODEL_DIR="${DEFAULT_MODEL_DIR:-${HOME}/models/hf/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_NAME="${MODEL_NAME:-NemoChonk-Nano}"

GDP_QUANT="${GDP_QUANT:-mxfp8}"          # bf16 | mxfp8 (recommended) | mxfp4 (max speed on Spark)
TRUNK_QUANT="${TRUNK_QUANT:-mxfp8}"      # bf16 | mxfp8 (recommended) | mxfp4 (max speed on Spark)
LM_HEAD_QUANT="${LM_HEAD_QUANT:-mxfp8}"  # bf16 | mxfp8
MAX_SEQ_LEN="${MAX_SEQ_LEN:-524288}"     # 512k context per slot (shared dynamic Paged FP8 KV+Idx pool)
MAX_SLOTS="${MAX_SLOTS:-8}"              # Concurrent sequence slots (continuous batching, R<=32)
HTTP_WORKERS="${HTTP_WORKERS:-4}"        # Multiprocess SO_REUSEPORT HTTP/tokenizer workers
MTP_STEPS="${MTP_STEPS:-3}"              # MTP speculative draft steps
SKIP_PCA="${SKIP_PCA:-0}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
ENGINE_TIMEOUT="${ENGINE_TIMEOUT:-1800}" # Seconds to wait for /tmp/nemochonk_engine.sock
HTTP_TIMEOUT="${HTTP_TIMEOUT:-30}"       # Seconds to wait for /health
SMOKE_TEST="${SMOKE_TEST:-1}"            # 1 = send a tiny /v1/chat/completions probe after /health
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-60}"
DRY_RUN="${DRY_RUN:-0}"
ANIM_FRAMES="${ANIM_FRAMES:-50}"         # 50 * 0.10s = 5s animated cat banner

SOCK_PATH="${SOCK_PATH:-/tmp/nemochonk_engine.sock}"
RUN_DIR="${RUN_DIR:-${ROOT}/run}"
LOG_ARCHIVE_DIR="${LOG_ARCHIVE_DIR:-${ROOT}/logs}"
LOCK_FILE="${LOCK_FILE:-${RUN_DIR}/lifecycle.lock}"

PY_BIN="${PY_BIN:-${ROOT}/.venv/bin/python}"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="python3"
fi
[[ -d "${ROOT}/.venv/bin" ]] && export PATH="${ROOT}/.venv/bin:${PATH}"
[[ -d /usr/local/cuda/bin ]] && export PATH="/usr/local/cuda/bin:${PATH}"
[[ -d /usr/local/cuda/lib64 ]] && export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# 4. Shared helpers
model_dir_complete() {
  local dir="$1"
  [[ -f "${dir}/params.json" && -f "${dir}/tekken.json" ]] || return 1
  local shard
  for shard in consolidated-00001-of-00004.safetensors \
               consolidated-00002-of-00004.safetensors \
               consolidated-00003-of-00004.safetensors \
               consolidated-00004-of-00004.safetensors; do
    [[ -f "${dir}/${shard}" ]] || return 1
  done
  return 0
}

find_hf_cached_model() {
  local repo_key="models--${HF_REPO_ID//\//--}"
  local repo_dir="${HF_CACHE_DIR}/${repo_key}"
  [[ -d "${repo_dir}/snapshots" ]] || return 1

  if [[ -f "${repo_dir}/refs/main" ]]; then
    local rev
    rev="$(tr -d '[:space:]' < "${repo_dir}/refs/main")"
    if [[ -n "${rev}" ]] && model_dir_complete "${repo_dir}/snapshots/${rev}"; then
      printf '%s\n' "${repo_dir}/snapshots/${rev}"
      return 0
    fi
  fi

  local snap
  while IFS= read -r snap; do
    if [[ -d "${snap}" ]] && model_dir_complete "${snap}"; then
      printf '%s\n' "${snap}"
      return 0
    fi
  done < <(ls -1dt "${repo_dir}/snapshots/"* 2>/dev/null || true)

  return 1
}

resolve_model_dir() {
  MODEL_DIR_SOURCE="env"
  if [[ -z "${MODEL_DIR:-}" ]]; then
    local cached
    if cached="$(find_hf_cached_model)"; then
      MODEL_DIR="${cached}"
      MODEL_DIR_SOURCE="hf-cache"
    else
      MODEL_DIR="${DEFAULT_MODEL_DIR}"
      MODEL_DIR_SOURCE="default"
    fi
  fi
  PCA_SIDECAR="${PCA_SIDECAR:-${MODEL_DIR}/nc_pca256.bin}"
}

is_private_ipv4() {
  local ip="$1"
  [[ "${ip}" =~ ^10\. ]] && return 0
  [[ "${ip}" =~ ^192\.168\. ]] && return 0
  [[ "${ip}" =~ ^172\.(1[6-9]|2[0-9]|3[0-1])\. ]] && return 0
  return 1
}

detect_listen_addrs() {
  local iface ip
  if command -v ip >/dev/null 2>&1; then
    while read -r _ iface _ addr _; do
      case "${iface}" in
        lo|docker*|br-*|veth*|virbr*|cni*|flannel*|tun*|tap*) continue ;;
      esac
      ip="${addr%%/*}"
      [[ "${ip}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
      [[ "${ip}" == 127.* || "${ip}" == 169.254.* ]] && continue
      printf '%s\n' "${ip}"
    done < <(ip -4 -o addr show scope global 2>/dev/null || true)
    return 0
  fi
  local raw
  raw="$(hostname -I 2>/dev/null || true)"
  for ip in ${raw}; do
    [[ "${ip}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
    [[ "${ip}" == 127.* || "${ip}" == 169.254.* ]] && continue
    printf '%s\n' "${ip}"
  done
}

primary_lan_addr() {
  local ip first=""
  while IFS= read -r ip; do
    [[ -n "${first}" ]] || first="${ip}"
    if is_private_ipv4 "${ip}"; then
      printf '%s\n' "${ip}"
      return 0
    fi
  done < <(detect_listen_addrs)
  if [[ -n "${first}" ]]; then
    printf '%s\n' "${first}"
  else
    printf '127.0.0.1\n'
  fi
}

health_host() {
  local h="${HOST}"
  if [[ "${h}" == "0.0.0.0" || "${h}" == "::" ]]; then
    h="127.0.0.1"
  elif [[ "${h}" == *:* && "${h}" != \[*\] ]]; then
    h="[${h}]"
  fi
  printf '%s\n' "${h}"
}
