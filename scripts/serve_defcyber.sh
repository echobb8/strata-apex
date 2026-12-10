#!/usr/bin/env zsh
# Strata Apex — OpenAI-Compatible Server for OpenCode & Real-Time Defensive Cyber Runtime: Qwen4-DefCyber-35B (Qwen4-35B-A3B Defensive SFT+RLVR MoE + GPU-UMA/NVMe PLE + Native MTP K=3 + VCAP + Exact BV + Bitplane-Head + Vision + SQFOVLY2)
# Endpoint: http://127.0.0.1:8080/v1 (defaults: 256K ctx [override up to 1M via --max-seq-len 1048576], Q8_0 KV, max-batch 16, K=3 MTP+VCAP+BV, INT8 prefill, effort=high, min_p=0.05, served-model-name=qwen4-defcyber)
# Override any default via trailing flags, e.g.:
#   ./scripts/serve_defcyber.sh --port 18099 --max-seq-len 1048576 --max-batch 1 --ple-nvme --effort low
# Auto-enables `--no-refusal` when `<bundle>/qwen4_norefusal.strata` is present (pass `--stock-only` to disable).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

STRATA_BIN="./build/strata-apex"
if [[ ! -x "$STRATA_BIN" ]]; then
  if [[ -x ./build/strata_cli ]]; then
    STRATA_BIN="./build/strata_cli"
  elif command -v strata-apex >/dev/null 2>&1; then
    STRATA_BIN="$(command -v strata-apex)"
  else
    echo "[strata-apex] Building ./build/strata-apex..."
    make -j8 cli
  fi
fi

STRATA_CACHE="${STRATA_APEX_CACHE_DIR:-${STRATA_CACHE_DIR:-$HOME/.cache/strata-apex}}"
[[ ! -d "$STRATA_CACHE" && -d "$HOME/.cache/strata" ]] && STRATA_CACHE="$HOME/.cache/strata"

BUNDLE_ARGS=()
MODEL_NAME_ARGS=()
MIN_P_ARGS=()
FORWARD_ARGS=()
RESOLVED_BUNDLE=""
HAS_BUNDLE_ARG=0
HAS_MODEL_NAME_ARG=0
HAS_NOREFUSAL_ARG=0
HAS_MIN_P_ARG=0
STOCK_ONLY=0

while (( $# > 0 )); do
  case "$1" in
    --stock-only)
      STOCK_ONLY=1
      shift
      ;;
    --bundle)
      HAS_BUNDLE_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        RESOLVED_BUNDLE="$2"
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --bundle=*)
      HAS_BUNDLE_ARG=1
      RESOLVED_BUNDLE="${1#--bundle=}"
      FORWARD_ARGS+=(--bundle "$RESOLVED_BUNDLE")
      shift
      ;;
    --served-model-name)
      HAS_MODEL_NAME_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --served-model-name=*)
      HAS_MODEL_NAME_ARG=1
      FORWARD_ARGS+=(--served-model-name "${1#--served-model-name=}")
      shift
      ;;
    --min-p)
      HAS_MIN_P_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --min-p=*)
      HAS_MIN_P_ARG=1
      FORWARD_ARGS+=(--min-p "${1#--min-p=}")
      shift
      ;;
    --no-refusal|--norefusal)
      HAS_NOREFUSAL_ARG=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --no-refusal-overlay|--norefusal-overlay|--no-refusal-bundle|--norefusal-bundle)
      HAS_NOREFUSAL_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --no-refusal-overlay=*|--norefusal-overlay=*|--no-refusal-bundle=*|--norefusal-bundle=*)
      HAS_NOREFUSAL_ARG=1
      FLAG_NAME="${1%%=*}"
      FLAG_VAL="${1#*=}"
      FORWARD_ARGS+=("$FLAG_NAME" "$FLAG_VAL")
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if (( ! HAS_BUNDLE_ARG )); then
  for candidate in \
    "$HOME/.cache/strata/qwen4-defcyber-fast" \
    "$STRATA_CACHE/qwen4-defcyber-fast" \
    "$HOME/.cache/strata-apex/qwen4-defcyber-fast" \
    "$HOME/.cache/strata/qwen4-defcyber" \
    "$STRATA_CACHE/qwen4-defcyber"; do
    if [[ -f "$candidate/uma_part0.strata" ]]; then
      RESOLVED_BUNDLE="$candidate"
      BUNDLE_ARGS=(--bundle "$candidate")
      break
    fi
  done
  if (( ${#BUNDLE_ARGS[@]} == 0 )); then
    RESOLVED_BUNDLE="$HOME/.cache/strata/qwen4-defcyber-fast"
    BUNDLE_ARGS=(--bundle "$RESOLVED_BUNDLE")
  fi
fi

if (( ! HAS_MODEL_NAME_ARG )); then
  MODEL_NAME_ARGS=(--served-model-name qwen4-defcyber)
fi

if (( ! HAS_MIN_P_ARG )); then
  MIN_P_ARGS=(--min-p 0.05)
fi

NOREFUSAL_ARGS=()
if (( ! HAS_NOREFUSAL_ARG && ! STOCK_ONLY )) && [[ -n "$RESOLVED_BUNDLE" && -f "$RESOLVED_BUNDLE/qwen4_norefusal.strata" ]]; then
  NOREFUSAL_ARGS=(--no-refusal)
  echo "[serve_defcyber] Auto-enabling --no-refusal (found $RESOLVED_BUNDLE/qwen4_norefusal.strata; pass --stock-only to disable)"
fi

exec caffeinate -dimsu "$STRATA_BIN" serve \
  --model qwen4 \
  "${MODEL_NAME_ARGS[@]}" \
  "${BUNDLE_ARGS[@]}" \
  --host 127.0.0.1 \
  --port 8080 \
  --max-seq-len 262144 \
  --kv-cache q8 \
  --max-batch 16 \
  --draft-k 3 \
  --vcap \
  --bv \
  --bitplane-head \
  --int8-prefill \
  --effort high \
  "${MIN_P_ARGS[@]}" \
  "${NOREFUSAL_ARGS[@]}" \
  "${FORWARD_ARGS[@]}"
