#!/usr/bin/env bash
# End-to-end Linux / WSL2 prerequisite bootstrap for nemochonk-engine (DGX Spark & Windows RTX Spark).
# Safe and idempotent: checks GPU, OS packages, CUDA Toolkit (nvcc), and Python .venv deps.
# Honors DRY_RUN=1 (checks and reports without installing anything).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
DRY_RUN="${DRY_RUN:-0}"
PY_VENV="${ROOT}/.venv"
IS_WSL=0
if grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then
  IS_WSL=1
fi

log()  { echo "[setup] $*"; }
warn() { echo "[setup][WARN] $*" >&2; }
fail() { echo "[setup][ERROR] $*" >&2; exit 1; }

# 1. Ensure standard CUDA & WSL2 NVIDIA library paths are visible
if [[ -d /usr/lib/wsl/lib ]]; then
  export PATH="/usr/lib/wsl/lib:${PATH}"
fi
if [[ -d /usr/local/cuda/bin ]]; then
  export PATH="/usr/local/cuda/bin:${PATH}"
fi
if [[ -d /usr/local/cuda/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# 2. Check NVIDIA GPU access
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  if (( IS_WSL == 1 )); then
    fail "NVIDIA GPU is not visible inside WSL2. Install/update the Windows NVIDIA RTX Spark driver (with WSL2 support) and run 'wsl --shutdown' from PowerShell."
  else
    fail "NVIDIA GPU is not visible (nvidia-smi failed). Check your NVIDIA driver installation."
  fi
fi
log "GPU: $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1)"

# Warn on WSL2 if memory limit is lower than what NemoChonk-Nano-95B needs
if (( IS_WSL == 1 )); then
  MEM_TOTAL_GIB="$(awk '/MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo)"
  if (( MEM_TOTAL_GIB < 96 )); then
    warn "WSL2 sees only ${MEM_TOTAL_GIB} GiB RAM. NemoChonk-Nano needs ~90+ GiB unified memory."
    warn "Increase memory in %USERPROFILE%\\.wslconfig (e.g. [wsl2] memory=116GB) and run 'wsl --shutdown'."
  fi
fi

# 3. Check / install OS build & runtime packages (Debian/Ubuntu)
MISSING_PKGS=()
command -v g++    >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v gcc    >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v make   >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v curl   >/dev/null 2>&1 || MISSING_PKGS+=(curl)
command -v git    >/dev/null 2>&1 || MISSING_PKGS+=(git)
command -v flock  >/dev/null 2>&1 || MISSING_PKGS+=(util-linux)
command -v python3 >/dev/null 2>&1 || MISSING_PKGS+=(python3)
if ! python3 -c "import venv" >/dev/null 2>&1; then
  MISSING_PKGS+=(python3-venv)
fi

# Deduplicate
if (( ${#MISSING_PKGS[@]} > 0 )); then
  mapfile -t MISSING_PKGS < <(printf '%s\n' "${MISSING_PKGS[@]}" | sort -u)
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] Would install OS packages: ${MISSING_PKGS[*]}"
  elif command -v apt-get >/dev/null 2>&1; then
    log "Installing OS packages: ${MISSING_PKGS[*]}"
    if [[ "$(id -u)" -eq 0 ]]; then
      apt-get update -y && apt-get install -y "${MISSING_PKGS[@]}"
    else
      sudo apt-get update -y && sudo apt-get install -y "${MISSING_PKGS[@]}"
    fi
  else
    fail "Missing packages (${MISSING_PKGS[*]}) and apt-get is unavailable. Install them manually."
  fi
else
  log "OS packages: ok"
fi

# 4. Check CUDA Toolkit (nvcc) for compiling nemochonk_engine (SM120/SM121 requires CUDA 13+)
if ! command -v nvcc >/dev/null 2>&1; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] CUDA Toolkit (nvcc) not found — required to build nemochonk_engine."
  elif [[ "${AUTO_INSTALL_CUDA:-0}" == "1" ]] && (( IS_WSL == 1 )) && command -v apt-get >/dev/null 2>&1; then
    log "Installing CUDA Toolkit 13.x for WSL-Ubuntu via NVIDIA repo..."
    TMP_DEB="$(mktemp /tmp/cuda-keyring.XXXXXX.deb)"
    trap 'rm -f "${TMP_DEB:-}"' EXIT
    ARCH_DIR="x86_64"
    [[ "$(uname -m)" == "aarch64" ]] && ARCH_DIR="sbsa"
    curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/${ARCH_DIR}/cuda-keyring_1.1-1_all.deb" -o "${TMP_DEB}"
    if [[ "$(id -u)" -eq 0 ]]; then
      dpkg -i "${TMP_DEB}" && apt-get update -y && (apt-get install -y cuda-toolkit-13 || apt-get install -y cuda-toolkit)
    else
      sudo dpkg -i "${TMP_DEB}" && sudo apt-get update -y && (sudo apt-get install -y cuda-toolkit-13 || sudo apt-get install -y cuda-toolkit)
    fi
    rm -f "${TMP_DEB}"
    trap - EXIT
    export PATH="/usr/local/cuda/bin:${PATH}"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  else
    cat >&2 <<'MSG'
[setup][ERROR] CUDA Toolkit (nvcc) was not found inside Linux/WSL2.
Install CUDA Toolkit 13.x for WSL-Ubuntu (https://developer.nvidia.com/cuda-downloads)
or re-run with AUTO_INSTALL_CUDA=1 (WSL2 Ubuntu only).
After installing, ensure /usr/local/cuda/bin is on PATH and re-run start.bat.
MSG
    exit 1
  fi
else
  NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
  NVCC_MAJOR="${NVCC_VER%%.*}"
  if [[ -n "${NVCC_MAJOR}" ]] && (( NVCC_MAJOR < 13 )); then
    warn "Detected CUDA ${NVCC_VER}, but SM120/SM121 kernels target CUDA 13+. Build may fail."
  fi
  log "CUDA: $(nvcc --version | tail -n 1 | xargs)"
fi

# 5. Create Python .venv and install lightweight tokenizer / PCA / HF download deps
VENV_OK=0
if [[ -x "${PY_VENV}/bin/python" ]]; then
  if "${PY_VENV}/bin/python" -c "import numpy, PIL, mistral_common, huggingface_hub" >/dev/null 2>&1; then
    VENV_OK=1
  fi
fi

if (( VENV_OK == 1 )); then
  log "Python .venv: ok (numpy, pillow, mistral_common, huggingface_hub)"
elif [[ "${DRY_RUN}" == "1" ]]; then
  log "[dry-run] Would create/update ${PY_VENV} with: numpy, pillow, huggingface_hub, mistral_common"
else
  if [[ ! -x "${PY_VENV}/bin/python" ]]; then
    log "Creating Python virtual environment at ${PY_VENV}..."
    python3 -m venv "${PY_VENV}"
  fi
  if command -v uv >/dev/null 2>&1; then
    log "Installing Python dependencies with uv..."
    uv pip install --python "${PY_VENV}/bin/python" --upgrade numpy pillow huggingface_hub
    uv pip install --python "${PY_VENV}/bin/python" --upgrade --pre "mistral-common>=2.0.0rc1" || \
      uv pip install --python "${PY_VENV}/bin/python" --upgrade mistral-common
  else
    log "Installing Python dependencies with pip..."
    "${PY_VENV}/bin/python" -m pip install --upgrade pip
    "${PY_VENV}/bin/python" -m pip install --upgrade numpy pillow huggingface_hub
    "${PY_VENV}/bin/python" -m pip install --upgrade --pre "mistral-common>=2.0.0rc1" || \
      "${PY_VENV}/bin/python" -m pip install --upgrade mistral-common
  fi
  # Add .venv/bin so scripts/download_model.sh picks up `hf` CLI automatically
  export PATH="${PY_VENV}/bin:${PATH}"
  log "Python .venv ready."
fi
