#!/usr/bin/env bash
# Gracefully stop opt_loop.sh after the current round finishes.
#
# Usage:
#   ./scripts/opt_stop.sh           # Arm graceful stop after current round finishes
#   ./scripts/opt_stop.sh --cancel  # Cancel a pending graceful stop
#   ./scripts/opt_stop.sh --status  # Check loop & stop status
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
  ROOT_DIR="$(dirname "$SCRIPT_DIR")"
else
  ROOT_DIR="$SCRIPT_DIR"
fi
cd "$ROOT_DIR"
mkdir -p logs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"

find_loop_pids() {
  pgrep -f "opt_loop\.sh" 2>/dev/null | while read -r pid; do
    [[ "$pid" == "$$" ]] && continue
    local comm cwd
    comm="$(ps -o comm= -p "$pid" 2>/dev/null | tr -d " ")" || continue
    [[ "$comm" == "bash" ]] || continue
    cwd="$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)"
    [[ -z "$cwd" || "$cwd" == "$ROOT_DIR" ]] && echo "$pid"
  done || true
}

MODE="arm"
case "${1:-}" in
  ""|--arm) MODE="arm" ;;
  --cancel) MODE="cancel" ;;
  --status) MODE="status" ;;
  -h|--help)
    sed -n "2,7p" "$0" | sed "s/^# \{0,1\}//"
    exit 0
    ;;
  *)
    echo "Unknown option: $1 (use --status, --cancel, or --help)" >&2
    exit 1
    ;;
esac

mapfile -t LOOP_PIDS < <(find_loop_pids)

if [[ "$MODE" == "status" ]]; then
  if (( ${#LOOP_PIDS[@]} == 0 )); then
    echo "opt_loop.sh: not running"
  else
    for pid in "${LOOP_PIDS[@]}"; do
      stat_str="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d " ")"
      kids="$(pgrep -P "$pid" 2>/dev/null | tr "\n" " " || true)"
      echo "opt_loop.sh: running (PID ${pid}, STAT=${stat_str}, children=[${kids% }])"
    done
  fi
  if [[ -f "$STOP_FILE" ]]; then
    echo "Graceful stop: ARMED (${STOP_FILE})"
  else
    echo "Graceful stop: not armed"
  fi
  exit 0
fi

if [[ "$MODE" == "cancel" ]]; then
  rm -f "$STOP_FILE"
  echo "Graceful stop cancelled."
  exit 0
fi

if (( ${#LOOP_PIDS[@]} == 0 )); then
  echo "No running opt_loop.sh found in ${ROOT_DIR}."
  exit 0
fi

touch "$STOP_FILE"
echo "Graceful stop ARMED (${STOP_FILE}). opt_loop.sh will exit cleanly after the current round finishes."
