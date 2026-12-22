#!/usr/bin/env bash
# Animated NemoChonk-Nano startup banner for nemochonk-engine (MiaAI-Lab).
#
# Uses the exact 24-bit RGB palette sampled from the NemoChonk artwork (with a
# 256-color fallback). Respects NO_COLOR (even empty), TERM=dumb, non-TTY
# outputs/logs, narrow terminals (<80 cols), and NO_ANIM=1.
#
# Sourced by start.sh and scripts/start.sh.

_banner_colors() {
  local frame="${1:-0}"
  local animate="${2:-0}"

  c_reset="" c_bold="" c_dim=""
  c_fur_l="" c_fur_m="" c_fur_d="" c_crm="" c_ear="" c_nose="" c_col="" c_eye="" c_glint=""
  c_t0="" c_t1="" c_t2="" c_t3="" c_t4=""
  c_b0="" c_b1="" c_b2="" c_b3=""
  c_s0="" c_s1="" c_s2="" c_s3=""
  c_lbl="" c_sep="" c_val="" c_ok=""

  if [[ -t 1 && ! ${NO_COLOR+x} && "${TERM:-}" != "dumb" ]]; then
    c_reset=$'\033[0m'
    c_bold=$'\033[1m'
    c_dim=$'\033[2m'

    local -a top_pal bot_pal
    if [[ "${COLORTERM:-}" == *"truecolor"* || "${COLORTERM:-}" == *"24bit"* ]]; then
      # Exact RGB palette sampled from the NemoChonk reference image
      c_fur_l=$'\033[38;2;241;192;124m'   # #f1c07c light ginger fur
      c_fur_m=$'\033[38;2;209;140;82m'    # #d18c52 warm tabby fur
      c_fur_d=$'\033[38;2;173;112;55m'    # #ad7037 dark tabby stripes
      c_crm=$'\033[38;2;246;221;184m'     # cream muzzle/belly (lifted for dark bg)
      c_ear=$'\033[38;2;228;155;124m'     # #e49b7c inner ears
      c_nose=$'\033[1;38;2;235;132;120m'  # soft rose-pink nose
      c_col=$'\033[1;38;2;139;168;50m'    # olive-green collar (from #696f20)
      c_eye=$'\033[1;38;2;253;184;0m'     # amber cat eyes (#fdb800)
      c_glint=$'\033[1;38;2;255;241;200m' # bright eye highlight
      c_lbl=$'\033[1;38;2;251;186;99m'    # #fbba63 amber labels
      c_sep=$'\033[38;2;173;112;55m'      # russet divider
      c_val=$'\033[38;2;247;241;223m'     # #f7f1df cream text
      c_ok=$'\033[1;38;2;152;195;75m'     # olive-lime URL

      # Mistral M logo gradient
      top_pal=(
        $'\033[1;38;2;253;184;0m'   # #fdb800 golden yellow
        $'\033[1;38;2;252;144;0m'   # #fc9000 amber orange
        $'\033[1;38;2;255;91;5m'    # #ff5b05 fiery orange
        $'\033[1;38;2;239;42;26m'   # #ef2a1a scarlet
        $'\033[1;38;2;220;5;9m'     # #dc0509 Mistral red
      )
      # Horizontal background stripe palette
      bot_pal=(
        $'\033[1;38;2;248;224;161m' # #f8e0a1 butter cream
        $'\033[1;38;2;251;186;99m'  # #fbba63 sunset amber
        $'\033[1;38;2;245;141;83m'  # #f58d53 tangerine
        $'\033[1;38;2;236;100;80m'  # #ec6450 coral
      )
      c_s0=$'\033[38;2;248;224;161m'
      c_s1=$'\033[38;2;251;186;99m'
      c_s2=$'\033[38;2;245;141;83m'
      c_s3=$'\033[38;2;236;100;80m'
    else
      # 256-color fallback matching the same NemoChonk palette
      c_fur_l=$'\033[38;5;222m'
      c_fur_m=$'\033[38;5;173m'
      c_fur_d=$'\033[38;5;130m'
      c_crm=$'\033[38;5;223m'
      c_ear=$'\033[38;5;216m'
      c_nose=$'\033[1;38;5;210m'
      c_col=$'\033[1;38;5;107m'
      c_eye=$'\033[1;38;5;214m'
      c_glint=$'\033[1;38;5;230m'
      c_lbl=$'\033[1;38;5;215m'
      c_sep=$'\033[38;5;130m'
      c_val=$'\033[38;5;230m'
      c_ok=$'\033[1;38;5;149m'

      top_pal=(
        $'\033[1;38;5;220m'
        $'\033[1;38;5;214m'
        $'\033[1;38;5;208m'
        $'\033[1;38;5;202m'
        $'\033[1;38;5;196m'
      )
      bot_pal=(
        $'\033[1;38;5;223m'
        $'\033[1;38;5;215m'
        $'\033[1;38;5;209m'
        $'\033[1;38;5;203m'
      )
      c_s0=$'\033[38;5;223m'
      c_s1=$'\033[38;5;215m'
      c_s2=$'\033[38;5;209m'
      c_s3=$'\033[38;5;203m'
    fi

    if [[ "${animate}" == "1" ]]; then
      c_t0="${top_pal[$(( (frame + 0) % 5 ))]}"
      c_t1="${top_pal[$(( (frame + 1) % 5 ))]}"
      c_t2="${top_pal[$(( (frame + 2) % 5 ))]}"
      c_t3="${top_pal[$(( (frame + 3) % 5 ))]}"
      c_t4="${top_pal[$(( (frame + 4) % 5 ))]}"
      c_b0="${bot_pal[$(( (frame + 0) % 4 ))]}"
      c_b1="${bot_pal[$(( (frame + 1) % 4 ))]}"
      c_b2="${bot_pal[$(( (frame + 2) % 4 ))]}"
      c_b3="${bot_pal[$(( (frame + 3) % 4 ))]}"
    else
      c_t0="${top_pal[0]}"
      c_t1="${top_pal[1]}"
      c_t2="${top_pal[2]}"
      c_t3="${top_pal[3]}"
      c_t4="${top_pal[4]}"
      c_b0="${bot_pal[0]}"
      c_b1="${bot_pal[1]}"
      c_b2="${bot_pal[2]}"
      c_b3="${bot_pal[3]}"
    fi
  fi
}

_banner_cat_state() {
  local frame="${1:-0}"
  local animate="${2:-0}"

  ears_l="^" ears_r="^"
  eye_l="=" eye_r="="
  fur_l="~" fur_r="~"
  t0="      " t1="      " t2=" ___  " t3="/_  ) " t4="(___)"
  c_t_tip="${c_crm}" c_t_mid="${c_fur_l}" c_t_base="${c_fur_d}"
  dots="."
  if [[ "${animate}" == "1" ]]; then
    case $(( frame % 16 )) in
      5|6) eye_l="-"; eye_r="-" ;;
      11)  ears_l=">"; ears_r="<" ;;
    esac
    case $(( frame % 8 )) in
      0) t0="      "; t1="      "; t2=" ___  "; t3="/_  ) "; t4="(___)"; dots=".  " ;;
      1) t0="      "; t1="      "; t2="  ___ "; t3=" /_  )"; t4="(___)"; dots=".. " ;;
      2) t0="      "; t1="   __ "; t2="  /  )"; t3=" /_ / "; t4="(___)"; dots="..." ;;
      3) t0="  __  "; t1=" (  ) "; t2=" / /  "; t3="/_/   "; t4="(___)"; dots=".. " ;;
      4) t0="   __ "; t1="  (_ )"; t2=" / /  "; t3="/_/   "; t4="(___)"; dots=".  " ;;
      5) t0="  __  "; t1=" (  ) "; t2=" / /  "; t3="/_/   "; t4="(___)"; dots=".. " ;;
      6) t0="      "; t1="   __ "; t2="  /  )"; t3=" /_ / "; t4="(___)"; dots="..." ;;
      7) t0="      "; t1=" ___  "; t2="/  _) "; t3="/_ /  "; t4="(___)"; dots=".. " ;;
    esac
    if (( frame % 2 == 1 )); then
      fur_l="*"; fur_r="*"
      c_t_mid="${c_fur_d}"
    fi
  fi
}

render_banner_wide() {
  local frame="${1:-0}"
  local animate="${2:-0}"
  _banner_colors "${frame}" "${animate}"
  _banner_cat_state "${frame}" "${animate}"

  local model_label="${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
  local rule_seg="━━━━━━━━━━━━━━━━━━━"
  local rule_tail="━━━━━━━━━━━━━━━━━━━━"
  local subrule="──────────────────────────────────────────────"
  printf '%s%s%s%s%s%s%s%s%s\n' "${c_s0}" "${rule_seg}" "${c_s1}" "${rule_seg}" "${c_s2}" "${rule_seg}" "${c_s3}" "${rule_tail}" "${c_reset}"
  printf '%s███╗ ██╗███████╗███╗   ███╗ ██████╗  ██████╗██╗  ██╗ ██████╗ ███╗ ██╗██╗  ██╗%s\n' "${c_t0}" "${c_reset}"
  printf '%s████╗██║██╔════╝████╗ ████║██╔═══██╗██╔════╝██║  ██║██╔═══██╗████╗██║██║ ██╔╝%s\n' "${c_t1}" "${c_reset}"
  printf '%s██╔████║█████╗  ██╔████╔██║██║   ██║██║     ███████║██║   ██║██╔████║█████╔╝ %s\n' "${c_t2}" "${c_reset}"
  printf '%s██║╚███║██╔══╝  ██║╚██╔╝██║██║   ██║██║     ██╔══██║██║   ██║██║╚███║██╔═██╗ %s\n' "${c_t3}" "${c_reset}"
  printf '%s██║ ╚██║███████╗██║ ╚═╝ ██║╚██████╔╝╚██████╗██║  ██║╚██████╔╝██║ ╚██║██║  ██╗%s\n' "${c_t4}" "${c_reset}"
  printf '%s╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝%s\n' "${c_t4}" "${c_reset}"
  printf '\n'
  printf '        %s/\\_______/\\%s\n' "${c_fur_m}" "${c_reset}"
  printf '       %s/%s %s %s| | |%s %s %s\\%s            %s[ E N G I N E ]%s  %s·%s  %sSM120 / SM121 CUDA 13%s\n' \
    "${c_fur_m}" "${c_ear}" "${ears_l}" "${c_fur_d}" "${c_ear}" "${ears_r}" "${c_fur_m}" "${c_reset}" \
    "${c_t0}" "${c_reset}" "${c_sep}" "${c_reset}" "${c_b2}" "${c_reset}"
  printf '      %s/  %s__     __%s  \\%s           %s%s%s\n' \
    "${c_fur_l}" "${c_fur_d}" "${c_fur_l}" "${c_reset}" "${c_sep}" "${subrule}" "${c_reset}"
  printf '     %s|%s  %s(%s%s %s.%s %sv%s %s.%s %s%s)%s  %s|%s          %sModel %s: %s%s%s\n' \
    "${c_fur_l}" "${c_reset}" \
    "${c_eye}" "${eye_l}" "${c_reset}" \
    "${c_glint}" "${c_reset}" \
    "${c_nose}" "${c_reset}" \
    "${c_glint}" "${c_reset}" \
    "${c_eye}" "${eye_r}" "${c_reset}" \
    "${c_fur_l}" "${c_reset}" \
    "${c_lbl}" "${c_reset}" "${c_val}" "${model_label}" "${c_reset}"
  printf "    %s(   %s'--(_._)--'%s   )%s         %sEngine%s: %snemochonk-engine%s  %s|%s  %sMiaAI-Lab%s\n" \
    "${c_fur_m}" "${c_crm}" "${c_fur_m}" "${c_reset}" \
    "${c_lbl}" "${c_reset}" "${c_val}" "${c_reset}" "${c_sep}" "${c_reset}" "${c_b1}" "${c_reset}"
  printf "     %s\\    %s\`-----'%s    /%s          %sQuant %s: %sgdp=%s  trunk=%s  lm_head=%s%s\n" \
    "${c_fur_m}" "${c_crm}" "${c_fur_m}" "${c_reset}" \
    "${c_lbl}" "${c_reset}" "${c_val}" "${GDP_QUANT:-mxfp8}" "${TRUNK_QUANT:-mxfp8}" "${LM_HEAD_QUANT:-mxfp8}" "${c_reset}"
  printf "      %s\`%s=============%s'%s           %sCache %s: %sPaged FP8 KV+Idx%s  %s|%s  %sMTP=%s  ctx=%s%s\n" \
    "${c_fur_d}" "${c_col}" "${c_fur_d}" "${c_reset}" \
    "${c_lbl}" "${c_reset}" "${c_val}" "${c_reset}" "${c_sep}" "${c_reset}" "${c_val}" "${MTP_STEPS:-3}" "${MAX_SEQ_LEN:-524288}" "${c_reset}"
  printf "    %s.'   %s%s%s       %s%s%s   '.%s         %sBatch %s: %sslots=%s%s  %s|%s  %sHTTP workers=%s%s\n" \
    "${c_fur_l}" "${c_fur_d}" "${fur_l}" "${c_crm}" "${c_fur_d}" "${fur_r}" "${c_fur_l}" "${c_reset}" \
    "${c_lbl}" "${c_reset}" "${c_val}" "${MAX_SLOTS:-8}" "${c_reset}" "${c_sep}" "${c_reset}" "${c_val}" "${HTTP_WORKERS:-4}" "${c_reset}"
  printf '   %s/   / %s:       :%s \\   \\%s %s%s%s %sListen%s: %shttp://%s:%s%s\n' \
    "${c_fur_m}" "${c_crm}" "${c_fur_m}" "${c_reset}" "${c_t_tip}" "${t0}" "${c_reset}" "${c_lbl}" "${c_reset}" "${c_ok}" "${HOST:-0.0.0.0}" "${PORT:-8888}" "${c_reset}"
  printf '  %s|   |  %s:       :%s  |   |%s%s%s %s%s%s\n' \
    "${c_fur_m}" "${c_crm}" "${c_fur_m}" "${c_t_mid}" "${t1}" "${c_reset}" "${c_sep}" "${subrule}" "${c_reset}"
  printf "  %s|   |  %s|       |%s  |   |%s%s%s %sOh lawd he inferencin'%s%s\n" \
    "${c_fur_d}" "${c_crm}" "${c_fur_d}" "${c_t_base}" "${t2}" "${c_reset}" "${c_fur_l}" "${dots}" "${c_reset}"
  printf '  %s|   |  %s|       |%s  |   |%s%s%s\n' \
    "${c_fur_d}" "${c_crm}" "${c_fur_d}" "${c_t_mid}" "${t3}" "${c_reset}"
  printf '  %s\\___(%s____%s) (%s____%s)___/(%s%s%s)%s\n' \
    "${c_fur_d}" "${c_crm}" "${c_fur_d}" "${c_crm}" "${c_fur_d}" "${c_t_base}" "${t4:1:3}" "${c_fur_d}" "${c_reset}"
  printf '\n'
  printf '%s      ███╗   ███╗██╗ █████╗      █████╗ ██╗    ██╗      █████╗ ██████╗ %s\n' "${c_b0}" "${c_reset}"
  printf '%s      ████╗ ████║██║██╔══██╗    ██╔══██╗██║    ██║     ██╔══██╗██╔══██╗%s\n' "${c_b0}" "${c_reset}"
  printf '%s      ██╔████╔██║██║███████║    ███████║██║    ██║     ███████║██████╔╝%s\n' "${c_b1}" "${c_reset}"
  printf '%s      ██║╚██╔╝██║██║██╔══██║    ██╔══██║██║    ██║     ██╔══██║██╔══██╗%s\n' "${c_b2}" "${c_reset}"
  printf '%s      ██║ ╚═╝ ██║██║██║  ██║    ██║  ██║██║    ███████╗██║  ██║██████╔╝%s\n' "${c_b3}" "${c_reset}"
  printf '%s      ╚═╝     ╚═╝╚═╝╚═╝  ╚═╝    ╚═╝  ╚═╝╚═╝    ╚══════╝╚═╝  ╚═╝╚═════╝ %s\n' "${c_b3}" "${c_reset}"
  printf '%s%s%s%s%s%s%s%s%s\n' "${c_s3}" "${rule_seg}" "${c_s2}" "${rule_seg}" "${c_s1}" "${rule_seg}" "${c_s0}" "${rule_tail}" "${c_reset}"
}

render_banner_narrow() {
  local frame="${1:-0}"
  local animate="${2:-0}"
  _banner_colors "${frame}" "${animate}"
  _banner_cat_state "${frame}" "${animate}"

  local mt="~~"
  if [[ "${animate}" == "1" ]]; then
    case $(( frame % 4 )) in
      0) mt="__" ;;
      1) mt="_/" ;;
      2) mt="/~" ;;
      3) mt="\\_" ;;
    esac
  fi

  printf '%s  /\\___/\\%s   %sNEMOCHONK-ENGINE%s %s· MiaAI-Lab%s\n' "${c_fur_m}" "${c_reset}" "${c_t0}" "${c_reset}" "${c_b1}" "${c_reset}"
  printf '%s (%s %s %sv%s %s %s)%s  %s%s%s\n' "${c_fur_l}" "${c_eye}" "${eye_l}" "${c_nose}" "${c_eye}" "${eye_r}" "${c_fur_l}" "${c_reset}" "${c_val}" "${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}" "${c_reset}"
  printf "%s \`%s=======%s'%s   %sgdp=%s trunk=%s lm=%s mtp=%s%s\n" "${c_fur_d}" "${c_col}" "${c_fur_d}" "${c_reset}" "${c_lbl}" "${GDP_QUANT:-mxfp8}" "${TRUNK_QUANT:-mxfp8}" "${LM_HEAD_QUANT:-mxfp8}" "${MTP_STEPS:-3}" "${c_reset}"
  printf '%s (__) (__%s%s%s) %sctx=%s slots=%s :%s%s\n' "${c_fur_m}" "${c_fur_d}" "${mt}" "${c_fur_m}" "${c_ok}" "${MAX_SEQ_LEN:-524288}" "${MAX_SLOTS:-8}" "${PORT:-8888}" "${c_reset}"
}

print_banner() {
  local force_static="${1:-0}"
  local can_color=0
  if [[ -t 1 && ! ${NO_COLOR+x} && "${TERM:-}" != "dumb" ]]; then
    can_color=1
  fi

  local cols=80
  if (( can_color == 1 )); then
    cols="$(tput cols 2>/dev/null || echo 80)"
    [[ "${cols}" =~ ^[0-9]+$ ]] || cols=80
  fi

  local renderer="render_banner_wide"
  local banner_lines=29
  if (( cols < 80 )); then
    renderer="render_banner_narrow"
    banner_lines=4
  fi

  if (( can_color == 1 )) && [[ "${force_static}" != "1" && "${NO_ANIM:-0}" != "1" ]]; then
    local prev_trap
    prev_trap="$(trap -p INT TERM || true)"
    trap 'printf "\033[?25h\033[0m"; exit 130' INT TERM
    printf '\033[?25l'
    local f frames="${ANIM_FRAMES:-50}"
    for f in $(seq 0 $(( frames - 1 ))); do
      if (( f > 0 )); then
        printf '\033[%dA' "${banner_lines}"
      fi
      "${renderer}" "${f}" 1
      sleep 0.10
    done
    printf '\033[%dA' "${banner_lines}"
    "${renderer}" 0 0
    printf '\033[?25h'
    trap - INT TERM
    if [[ -n "${prev_trap}" ]]; then
      eval "${prev_trap}"
    fi
  else
    "${renderer}" 0 0
  fi
}
