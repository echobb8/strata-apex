#!/usr/bin/env zsh
# Strata Apex — Qwen4-35B-A3B Long-Context, Causal DFlash2 & MFlashKV Benchmark Wrapper
# Usage:
#   ./scripts/bench_qwen4.sh                           # Q4 (default), 512..262144 + K=0/6 DFlash2 (or K=0/3 MTP) + Q8 KV
#   ./scripts/bench_qwen4.sh --q8                      # Q8_0 bundle (`qwen4-35b-a3b-q8`) + Causal DFlash2 + VCAP+BV
#   ./scripts/bench_qwen4.sh --q8 --mflashkv           # Q8_0 + Causal DFlash2 + Apple Silicon MFlashKV (shared 4 KiB pool)
#   ./scripts/bench_qwen4.sh --q8 --mflashkv --1m      # Q8_0 + MFlashKV native 1M (1,048,576-tok) NIAH benchmark
#   ./scripts/bench_qwen4.sh --q8 --mflashkv --quick   # Fast 512,4096,16384,32768 sweep on Q8_0 + MFlashKV
#   ./scripts/bench_qwen4.sh --q8 --mflashkv --showcase [args]  # Full STRATA // APEX card + Swarm (1,4,8,16x)
#   ./scripts/bench_qwen4.sh --q8 --mflashkv --mflashkv-pool-mb 2048 --verify-ple-nvme --int8-prefill
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
ROOT_DIR="${SCRIPT_DIR:h}"
cd "$ROOT_DIR"

STRATA_BIN="./build/strata-apex"
if [[ ! -x "$STRATA_BIN" ]]; then
  if [[ -x ./build/strata_cli ]]; then
    STRATA_BIN="./build/strata_cli"
  elif command -v strata-apex >/dev/null 2>&1; then
    STRATA_BIN="$(command -v strata-apex)"
  else
    echo "[strata-apex] Building ./build/strata-apex..." >&2
    make -j8 cli >&2
  fi
fi

STRATA_CACHE="${STRATA_APEX_CACHE_DIR:-${STRATA_CACHE_DIR:-$HOME/.cache/strata-apex}}"
[[ ! -d "$STRATA_CACHE" && -d "$HOME/.cache/strata" ]] && STRATA_CACHE="$HOME/.cache/strata"

BUNDLE_DIR=""
USE_Q8=0
CONTEXTS="512,4096,16384,32768,65536,131072,262144"
CONTEXTS_SET=0
ONE_M=0
SHOWCASE=0
KV_SET=0
DRAFT_SET=0
NO_DFLASH2=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --q8|--q8_0|--q8-0)
      USE_Q8=1; shift
      ;;
    --showcase)
      SHOWCASE=1; shift
      ;;
    --1m|--1M)
      ONE_M=1; shift
      ;;
    --quick|-q)
      if (( ! CONTEXTS_SET )); then
        CONTEXTS="512,4096,16384,32768"
      fi
      shift
      ;;
    --contexts)
      if [[ $# -lt 2 ]]; then
        echo "[bench_qwen4] ERROR: Missing value for --contexts" >&2
        exit 1
      fi
      CONTEXTS="$2"; CONTEXTS_SET=1; shift 2
      ;;
    --bundle)
      if [[ $# -lt 2 ]]; then
        echo "[bench_qwen4] ERROR: Missing value for --bundle" >&2
        exit 1
      fi
      BUNDLE_DIR="$2"; shift 2
      ;;
    --kv-cache)
      if [[ $# -lt 2 ]]; then
        echo "[bench_qwen4] ERROR: Missing value for --kv-cache" >&2
        exit 1
      fi
      KV_SET=1; EXTRA_ARGS+=("$1" "$2"); shift 2
      ;;
    --draft-k|--draft-ks|--mtp-k)
      if [[ $# -lt 2 ]]; then
        echo "[bench_qwen4] ERROR: Missing value for $1" >&2
        exit 1
      fi
      DRAFT_SET=1; EXTRA_ARGS+=("$1" "$2"); shift 2
      ;;
    --no-dflash2)
      NO_DFLASH2=1; EXTRA_ARGS+=("$1"); shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1"); shift
      ;;
  esac
done

if [[ -z "$BUNDLE_DIR" ]]; then
  if (( USE_Q8 )); then
    for candidate in \
      "$HOME/.cache/strata/qwen4-35b-a3b-q8" \
      "$STRATA_CACHE/qwen4-35b-a3b-q8" \
      "$HOME/.cache/strata-apex/qwen4-35b-a3b-q8"; do
      if [[ -f "$candidate/uma_part0.strata" ]]; then
        BUNDLE_DIR="$candidate"
        break
      fi
    done
    [[ -z "$BUNDLE_DIR" ]] && BUNDLE_DIR="$HOME/.cache/strata/qwen4-35b-a3b-q8"
  else
    for candidate in \
      "$HOME/.cache/strata/qwen4-35b-a3b-fast" \
      "$STRATA_CACHE/qwen4-35b-a3b-fast" \
      "$HOME/.cache/strata-apex/qwen4-35b-a3b-fast" \
      "$HOME/.cache/strata/qwen4-35b-a3b" \
      "$STRATA_CACHE/qwen4-35b-a3b"; do
      if [[ -f "$candidate/uma_part0.strata" ]]; then
        BUNDLE_DIR="$candidate"
        break
      fi
    done
    [[ -z "$BUNDLE_DIR" ]] && BUNDLE_DIR="$HOME/.cache/strata/qwen4-35b-a3b-fast"
  fi
fi

if (( SHOWCASE )); then
  SHOW_MODEL="qwen4"
  (( USE_Q8 )) && SHOW_MODEL="qwen4-q8"
  SHOW_ARGS=(--model "$SHOW_MODEL" --bundle "$BUNDLE_DIR")
  if (( ONE_M && ! CONTEXTS_SET )); then
    SHOW_ARGS+=(--contexts "512,4096,32768,131072,262144,1048576")
  elif (( CONTEXTS_SET )); then
    SHOW_ARGS+=(--contexts "$CONTEXTS")
  fi
  exec "$SCRIPT_DIR/bench_showcase.sh" "${SHOW_ARGS[@]}" "${EXTRA_ARGS[@]}"
fi

HAS_DF2=0
if (( ! NO_DFLASH2 )); then
  if [[ -f "$BUNDLE_DIR/qwen4_dflash2.strata" || -f "$STRATA_CACHE/qwen4_dflash2.strata" || \
        -f "$HOME/.cache/strata/qwen4_dflash2.strata" || -f "$HOME/.cache/strata-apex/qwen4_dflash2.strata" ]]; then
    HAS_DF2=1
  fi
fi

CMD=(caffeinate -dimsu "$STRATA_BIN" bench-qwen4 --bundle "$BUNDLE_DIR")
if (( ONE_M )); then
  if (( CONTEXTS_SET )); then
    CMD+=(--contexts "$CONTEXTS")
  else
    CMD+=(--1m)
  fi
else
  CMD+=(--contexts "$CONTEXTS")
fi
(( ! KV_SET )) && CMD+=(--kv-cache q8)
if (( ! DRAFT_SET )); then
  if (( HAS_DF2 )); then
    CMD+=(--draft-ks 0,6)
  else
    CMD+=(--draft-ks 0,3)
  fi
fi
CMD+=(--verify-k0 "${EXTRA_ARGS[@]}")

exec "${CMD[@]}"
