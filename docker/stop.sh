#!/usr/bin/env bash
# Stop and remove the NemoChonk Nano container.   DRY_RUN=1 prints commands.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-nano}"
STOP_TIMEOUT="${STOP_TIMEOUT:-60}"

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '[dry-run] docker stop -t %q %q\n' "${STOP_TIMEOUT}" "${CONTAINER_NAME}"
  printf '[dry-run] docker rm %q\n' "${CONTAINER_NAME}"
  exit 0
fi

if ! docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  echo "[docker] ${CONTAINER_NAME} not present"
  exit 0
fi
echo "[docker] stopping ${CONTAINER_NAME} (grace ${STOP_TIMEOUT}s)"
docker stop -t "${STOP_TIMEOUT}" "${CONTAINER_NAME}" >/dev/null || true
docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
echo "[docker] stopped"
