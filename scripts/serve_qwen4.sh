#!/usr/bin/env zsh
# Strata Apex — OpenAI-Compatible Server for OpenCode & Agent Swarms: Qwen4-35B-A3B (35B-A3B MoE + GPU-UMA/NVMe PLE + Causal DFlash2 / Native MTP + VCAP + Exact BV + Bitplane-Head)
# Endpoint: http://127.0.0.1:8080/v1 (defaults: 256K ctx, Q8_0 KV, max-batch 16, K=6 Causal DFlash2 + VCAP+BV when sidecar present or K=3 Native MTP, INT8 prefill, effort=high)
# Override any default via trailing flags, e.g.:
#   ./scripts/serve_qwen4.sh --q8 --mflashkv --mflashkv-pool-mb 2048 --max-batch 8
#   ./scripts/serve_qwen4.sh --port 8081 --max-seq-len 1048576 --max-batch 1 --ple-nvme --effort xhigh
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
FORWARD_ARGS=()
RESOLVED_BUNDLE=""
HAS_BUNDLE_ARG=0
HAS_NOREFUSAL_ARG=0
HAS_MAX_BATCH_ARG=0
HAS_NO_DFLASH2_ARG=0
HAS_MFLASHKV_ARG=0
MFLASHKV_POOL_MIB=4096
USE_Q8=0
STOCK_ONLY=0

while (( $# > 0 )); do
  case "$1" in
    --q8|--q8_0|--q8-0)
      USE_Q8=1
      shift
      ;;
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
      FORWARD_ARGS+=("$1")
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
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --max-batch)
      HAS_MAX_BATCH_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --max-batch=*)
      HAS_MAX_BATCH_ARG=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --no-dflash2)
      HAS_NO_DFLASH2_ARG=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --mflashkv)
      HAS_MFLASHKV_ARG=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --mflashkv-pool-mb)
      HAS_MFLASHKV_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        MFLASHKV_POOL_MIB="$2"
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --mflashkv-pool-mb=*)
      HAS_MFLASHKV_ARG=1
      MFLASHKV_POOL_MIB="${1#--mflashkv-pool-mb=}"
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --mflashkv-dir|--mflashkv-disk-gb)
      HAS_MFLASHKV_ARG=1
      FORWARD_ARGS+=("$1")
      if (( $# > 1 )); then
        FORWARD_ARGS+=("$2")
        shift 2
      else
        shift
      fi
      ;;
    --mflashkv-dir=*|--mflashkv-disk-gb=*)
      HAS_MFLASHKV_ARG=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if (( ! HAS_BUNDLE_ARG )); then
  if (( USE_Q8 )); then
    for candidate in \
      "$HOME/.cache/strata/qwen4-35b-a3b-q8" \
      "$STRATA_CACHE/qwen4-35b-a3b-q8" \
      "$HOME/.cache/strata-apex/qwen4-35b-a3b-q8"; do
      if [[ -f "$candidate/uma_part0.strata" ]]; then
        RESOLVED_BUNDLE="$candidate"
        BUNDLE_ARGS=(--bundle "$candidate")
        break
      fi
    done
    if (( ${#BUNDLE_ARGS[@]} == 0 )); then
      RESOLVED_BUNDLE="$HOME/.cache/strata/qwen4-35b-a3b-q8"
      BUNDLE_ARGS=(--bundle "$RESOLVED_BUNDLE")
    fi
  else
    for candidate in \
      "$HOME/.cache/strata/qwen4-35b-a3b-fast" \
      "$STRATA_CACHE/qwen4-35b-a3b-fast" \
      "$HOME/.cache/strata-apex/qwen4-35b-a3b-fast" \
      "$HOME/.cache/strata/qwen4-35b-a3b" \
      "$STRATA_CACHE/qwen4-35b-a3b"; do
      if [[ -f "$candidate/uma_part0.strata" ]]; then
        RESOLVED_BUNDLE="$candidate"
        BUNDLE_ARGS=(--bundle "$candidate")
        break
      fi
    done
    if (( ${#BUNDLE_ARGS[@]} == 0 )); then
      RESOLVED_BUNDLE="$HOME/.cache/strata/qwen4-35b-a3b-fast"
      BUNDLE_ARGS=(--bundle "$RESOLVED_BUNDLE")
    fi
  fi
fi

NOREFUSAL_ARGS=()
if (( ! HAS_NOREFUSAL_ARG && ! STOCK_ONLY )) && [[ -n "$RESOLVED_BUNDLE" && -f "$RESOLVED_BUNDLE/qwen4_norefusal.strata" ]]; then
  NOREFUSAL_ARGS=(--no-refusal)
  echo "[serve_qwen4] Auto-enabling --no-refusal (found $RESOLVED_BUNDLE/qwen4_norefusal.strata; pass --stock-only to disable)"
fi

MAX_BATCH_ARGS=()
if (( ! HAS_MAX_BATCH_ARG )); then
  # Pick a RAM-safe default --max-batch based on physical UMA and bundle weight size
  # (slots are lazily allocated starting at 2, so this only caps peak concurrent swarm growth).
  DEFAULT_MAX_BATCH=16
  if [[ -n "$RESOLVED_BUNDLE" && -f "$RESOLVED_BUNDLE/uma_part0.strata" ]]; then
    RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 137438953472)"
    BUNDLE_BYTES=0
    for f in "$RESOLVED_BUNDLE/uma_part0.strata" "$RESOLVED_BUNDLE/uma_part1.strata" "$RESOLVED_BUNDLE/ple_ngram.strata"; do
      if [[ -f "$f" ]]; then
        SZ="$(stat -f%z "$f" 2>/dev/null || echo 0)"
        BUNDLE_BYTES=$(( BUNDLE_BYTES + SZ ))
      fi
    done
    # Target peak GPU wired <= 58% of physical RAM (leaves headroom for macOS/desktop so IOGPU wired collector stays idle).
    # Account for ~5.5 GiB workspace/vision (+ ~0.5 GiB Causal DFlash2 when present) + ~3.0 GiB per 256K Q8_0 KV slot (slot 0 reuses engine default_slot).
    DF2_MIB=0
    if (( ! HAS_NO_DFLASH2_ARG )); then
      if [[ -f "$RESOLVED_BUNDLE/qwen4_dflash2.strata" || -f "$STRATA_CACHE/qwen4_dflash2.strata" || -f "$HOME/.cache/strata/qwen4_dflash2.strata" || -f "$HOME/.cache/strata-apex/qwen4_dflash2.strata" ]]; then
        DF2_MIB=512
      fi
    fi
    SAFE_BUDGET_MIB=$(( (RAM_BYTES / 1048576) * 58 / 100 ))
    if (( HAS_MFLASHKV_ARG )); then
      BASE_MIB=$(( (BUNDLE_BYTES / 1048576) + 5632 + DF2_MIB + MFLASHKV_POOL_MIB ))
      SLOT_MIB=192
    else
      BASE_MIB=$(( (BUNDLE_BYTES / 1048576) + 5632 + DF2_MIB ))
      SLOT_MIB=3072
    fi
    if (( SAFE_BUDGET_MIB > BASE_MIB )); then
      CALC_BATCH=$(( (SAFE_BUDGET_MIB - BASE_MIB) / SLOT_MIB ))
      if (( CALC_BATCH < 4 )); then CALC_BATCH=4; fi
      if (( CALC_BATCH > 16 )); then CALC_BATCH=16; fi
      DEFAULT_MAX_BATCH=$CALC_BATCH
    else
      DEFAULT_MAX_BATCH=4
    fi
  fi
  MAX_BATCH_ARGS=(--max-batch "$DEFAULT_MAX_BATCH")
fi

exec caffeinate -dimsu "$STRATA_BIN" serve \
  --model qwen4 \
  "${BUNDLE_ARGS[@]}" \
  --host 127.0.0.1 \
  --port 8080 \
  --max-seq-len 262144 \
  --kv-cache q8 \
  "${MAX_BATCH_ARGS[@]}" \
  --vcap \
  --bv \
  --bitplane-head \
  --int8-prefill \
  --effort high \
  "${NOREFUSAL_ARGS[@]}" \
  "${FORWARD_ARGS[@]}"
