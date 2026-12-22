#!/usr/bin/env bash
set -euo pipefail

HF_REPO_ID="${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
DEST="${1:-${HOME}/models/hf/NemoChonk-Nano-95B-A7B-Preview}"
MIN_FREE_GIB=12
MIN_DISK_GIB=65

# Safety guard: protect any live server (e.g. tensorfold-dsv41 on DGX Spark) from page-cache OOM!
AVAIL_GIB=$(awk '/MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo)
if [[ "${ALLOW_LOW_RAM:-0}" != "1" && "${AVAIL_GIB}" -lt "${MIN_FREE_GIB}" ]]; then
  echo "[ERROR] Only ${AVAIL_GIB} GiB MemAvailable right now (another LLM server is likely running)."
  echo "        Downloading ~59 GiB while another full-memory model is active can trigger OOM."
  echo "        Stop the other server first, or set ALLOW_LOW_RAM=1 to override."
  exit 1
fi

mkdir -p "${DEST}"

# Safety guard: verify disk space before fetching ~59 GiB
if command -v df >/dev/null 2>&1 && [[ "${ALLOW_LOW_DISK:-0}" != "1" ]]; then
  FREE_DISK_GIB=$(df -BG --output=avail "${DEST}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)
  if [[ -n "${FREE_DISK_GIB}" && "${FREE_DISK_GIB}" -lt "${MIN_DISK_GIB}" ]]; then
    echo "[ERROR] Only ${FREE_DISK_GIB} GiB free disk space at ${DEST} (need ~${MIN_DISK_GIB} GiB)."
    echo "        Free space, pass a different destination path, or set ALLOW_LOW_DISK=1."
    exit 1
  fi
fi

echo "[download] Downloading ${HF_REPO_ID} (~59 GiB) -> ${DEST}"

if command -v hf >/dev/null 2>&1; then
  hf download "${HF_REPO_ID}" --local-dir "${DEST}"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${HF_REPO_ID}" --local-dir "${DEST}"
else
  BASE="https://huggingface.co/${HF_REPO_ID}/resolve/main"
  FILES=(
    params.json
    tekken.json
    consolidated.safetensors.index.json
    consolidated-00001-of-00004.safetensors
    consolidated-00002-of-00004.safetensors
    consolidated-00003-of-00004.safetensors
    consolidated-00004-of-00004.safetensors
  )
  CURL_AUTH=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  for f in "${FILES[@]}"; do
    out="${DEST}/${f}"
    echo "[download] Fetching ${f}..."
    remote_len="$(curl -fsSLI --connect-timeout 30 "${CURL_AUTH[@]}" "${BASE}/${f}" 2>/dev/null \
      | awk 'tolower($1)=="content-length:" {val=$2} END {gsub("\r","",val); print val}' || true)"
    if [[ -f "${out}" && -n "${remote_len}" ]]; then
      local_len="$(stat -c%s "${out}" 2>/dev/null || echo 0)"
      if [[ "${local_len}" == "${remote_len}" ]]; then
        echo "[download] Already complete: ${f} (${local_len} bytes)"
        continue
      fi
    fi
    curl -fL -C - --retry 5 --retry-delay 5 --connect-timeout 30 "${CURL_AUTH[@]}" -o "${out}" "${BASE}/${f}"
  done
fi

echo "[download] Done! Next: python3 scripts/build_pca_head.py --model-dir ${DEST} --out ${DEST}/nc_pca256.bin --rank 256"
