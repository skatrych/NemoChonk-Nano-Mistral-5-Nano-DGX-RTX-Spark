#!/usr/bin/env bash
# Stop the NemoChonk-Nano LLM engine and HTTP server.
#
# Usage:
#   ./stop.sh               Stop engine + HTTP server and remove socket
#   ./stop.sh -h|--help     Show this help
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

exec "${ROOT}/scripts/stop.sh" "$@"
