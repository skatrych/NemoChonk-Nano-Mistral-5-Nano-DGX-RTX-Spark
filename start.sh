#!/usr/bin/env bash
# Start (or restart) the NemoChonk-Nano LLM engine + OpenAI HTTP server.
#
# Usage:
#   ./start.sh              Start (restarts if already running)
#   ./start.sh restart      Same as ./start.sh
#   ./start.sh status       Show service status, /health, and /metrics summary
#   ./start.sh banner       Preview the animated startup banner
#   DRY_RUN=1 ./start.sh    Print the resolved launch plan without changing anything
#   ./start.sh -h|--help    Show this help
#
# Overrides (exported env > scripts/local.sh > .env > scripts/config.sh defaults):
#   HOST=0.0.0.0            Bind host
#   PORT=8888               HTTP port
#   MODEL_DIR=...           Override model dir (default: HF cache, else downloads)
#   GDP_QUANT=mxfp8         bf16 | mxfp8 | mxfp4
#   TRUNK_QUANT=mxfp8       bf16 | mxfp8 | mxfp4
#   LM_HEAD_QUANT=mxfp8     bf16 | mxfp8
#   MAX_SEQ_LEN=524288      Max context length
#   MAX_SLOTS=8             Max concurrent sequence slots
#   MTP_STEPS=3             MTP speculative draft steps
#   HTTP_WORKERS=4          Number of HTTP/tokenizer worker processes
#   ENGINE_TIMEOUT=1800     Seconds to wait for engine socket
#   SMOKE_TEST=1            Run tiny /v1/chat/completions probe after startup
#   NO_ANIM=1 / NO_COLOR=1  Static / monochrome banner
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

show_status() {
  # shellcheck source=scripts/config.sh
  source "${ROOT}/scripts/config.sh"
  local hhost lan_ip url
  hhost="$(health_host)"
  lan_ip="$(primary_lan_addr)"
  url="http://${hhost}:${PORT}"

  if command -v systemctl >/dev/null 2>&1 && systemctl --user is-system-running >/dev/null 2>&1; then
    for unit in nemochonk-engine nemochonk-http; do
      local state
      state=$(systemctl --user is-active "${unit}" 2>/dev/null || true)
      echo "${unit}: ${state:-inactive}"
    done
  else
    for svc in engine http; do
      local pid_file="${RUN_DIR}/${svc}.pid"
      if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
        echo "${svc}: active (PID $(cat "${pid_file}"))"
      else
        echo "${svc}: inactive"
      fi
    done
  fi
  echo "endpoint: http://${HOST}:${PORT} (LAN: http://${lan_ip}:${PORT})"

  if ! command -v curl >/dev/null 2>&1; then
    return 0
  fi

  local health metrics
  if ! health=$(curl -fsS --max-time 3 "${url}/health" 2>/dev/null); then
    echo "health (${url}/health): unreachable"
    return 1
  fi
  metrics=$(curl -fsS --max-time 3 "${url}/metrics" 2>/dev/null || true)

  "${PY_BIN}" - "${health}" "${metrics}" <<'PY'
import json, re, sys

h = json.loads(sys.argv[1])
metrics_raw = sys.argv[2]

def fmt_int(n):
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "?"

def pct(num, den):
    return f"{(100.0 * num / den):.1f}%" if den else "n/a"

kv_used = h.get("kv_used_tokens", 0)
kv_cap = h.get("kv_capacity_tokens", 0)
pg_used = h.get("kv_used_pages", 0)
pg_tot = h.get("kv_total_pages", 0)
p_tok = h.get("prompt_tokens_total", 0)
c_tok = h.get("cached_tokens_total", 0)
g_tok = h.get("generation_tokens_total", 0)
ph = h.get("prefix_cache_hits", 0)
pq = h.get("prefix_cache_queries", 0)
md = h.get("mtp_drafted_total", 0)
ma = h.get("mtp_accepted_total", 0)
ca = h.get("copy_draft_accepted_total", 0)

print(f"health: {h.get('status', '?')} | {h.get('device', '?')} (SM {h.get('sm', '?')}) | vision={h.get('vision', False)}")
print(f"slots : {h.get('active_sessions', 0)}/{h.get('max_slots', '?')} active, {h.get('pending_requests', 0)} queued | max_seq_len={fmt_int(h.get('max_seq_len'))}")
print(f"kv    : {fmt_int(kv_used)}/{fmt_int(kv_cap)} tok ({pct(kv_used, kv_cap)}) | {fmt_int(pg_used)}/{fmt_int(pg_tot)} pages (paged={h.get('kv_paged', False)})")
print(f"tokens: prompt={fmt_int(p_tok)} (cached={fmt_int(c_tok)}, {pct(c_tok, p_tok)}) | gen={fmt_int(g_tok)}")
print(f"cache : prefix_hits={fmt_int(ph)}/{fmt_int(pq)} ({pct(ph, pq)}) | mtp_acc={fmt_int(ma)}/{fmt_int(md)} ({pct(ma, md)}) | copy_acc={fmt_int(ca)}")

if metrics_raw:
    m = {}
    for line in metrics_raw.splitlines():
        if not line or line.startswith("#"):
            continue
        mm = re.match(r'^([A-Za-z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$', line)
        if mm:
            m[mm.group(1)] = float(mm.group(2))
    if "vllm:gpu_cache_usage_perc" in m:
        print(f"metric: up={int(m.get('nemochonk_up', 0))} running={int(m.get('vllm:num_requests_running', 0))} waiting={int(m.get('vllm:num_requests_waiting', 0))} kv_util={m['vllm:gpu_cache_usage_perc']*100:.1f}%")
PY
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
  status)
    show_status
    exit $?
    ;;
  banner)
    # shellcheck source=scripts/config.sh
    source "${ROOT}/scripts/config.sh"
    # shellcheck source=scripts/banner.sh
    source "${ROOT}/scripts/banner.sh"
    resolve_model_dir
    print_banner
    exit 0
    ;;
  restart)
    shift
    ;;
esac

exec "${ROOT}/scripts/start.sh" "$@"
