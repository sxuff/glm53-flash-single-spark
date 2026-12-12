#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${GLM53_EXL3_MODEL_DIR:-}" ]]; then
  MODEL_DIR="$GLM53_EXL3_MODEL_DIR"
elif [[ -n "${MODEL_ROOT:-}" ]]; then
  MODEL_DIR="$MODEL_ROOT"
elif [[ -d "$HOME/models/GLM-5.3-Flash-EXL3-91GB" ]]; then
  MODEL_DIR="$HOME/models/GLM-5.3-Flash-EXL3-91GB"
elif [[ -d "$HOME/exl3-next/outputs/GLM-5.3-Flash-EXL3-K2K3" ]]; then
  MODEL_DIR="$HOME/exl3-next/outputs/GLM-5.3-Flash-EXL3-K2K3"
else
  MODEL_DIR="$HOME/models/GLM-5.3-Flash-EXL3-91GB"
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif [[ -x "$HOME/exl3-next/.venv/bin/python" ]]; then
  PY="$HOME/exl3-next/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED_NAME="${SERVED_NAME:-glm-5.3-flash-exl3}"
CPU_LIST="${CPU_LIST:-5-9}"
DECODE_CPU="${DECODE_CPU:-5}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-393216}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-4}"
MAX_CHUNK_SIZE="${MAX_CHUNK_SIZE:-6144}"
MAX_HISTORY="${MAX_HISTORY:-16}"
DRAFT_TOKENS="${DRAFT_TOKENS:-3}"
HYBRID_DRAFT_TOKENS="${HYBRID_DRAFT_TOKENS:-4}"
ADAPTIVE_HYBRID_TOKENS="${ADAPTIVE_HYBRID_TOKENS:-15}"
DYNAMIC_DRAFT="${DYNAMIC_DRAFT:-1}"
DRAFT_CONFIDENCE="${DRAFT_CONFIDENCE:-0.40}"
DRAFT_MAX_ROWS="${DRAFT_MAX_ROWS:-16}"
SPARSE_DRAFT_HEAD="${SPARSE_DRAFT_HEAD:-2048}"
RECURRENT_CACHE_MB="${RECURRENT_CACHE_MB:-1024}"
IMAGE_CACHE_MB="${IMAGE_CACHE_MB:-256}"
ENABLE_VISION="${ENABLE_VISION:-1}"

export EXL3_HC_PREFILL_MR="${EXL3_HC_PREFILL_MR:-1}"
export EXL3_STRIDE_DRAFT="${EXL3_STRIDE_DRAFT:-1}"
export EXL3_HC_FOLD="${EXL3_HC_FOLD:-1}"
export EXL3_INT8_GEMV="${EXL3_INT8_GEMV:-0}"
export EXL3_MOE_SHARED_COOP="${EXL3_MOE_SHARED_COOP:-0}"
export EXL3_MOE_FUSED_DET="${EXL3_MOE_FUSED_DET:-1}"
export EXL3_RECURRENT_DEVICE_POOL="${EXL3_RECURRENT_DEVICE_POOL:-1}"

cmd=(
  "$PY" -u "$ROOT/scripts/serve_exl3.py"
  --model "$MODEL_DIR"
  --served-model-name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --max-num-tokens "$MAX_NUM_TOKENS"
  --max-batch-size "$MAX_BATCH_SIZE"
  --max-chunk-size "$MAX_CHUNK_SIZE"
  --max-history "$MAX_HISTORY"
  --draft-tokens "$DRAFT_TOKENS"
  --hybrid-draft-tokens "$HYBRID_DRAFT_TOKENS"
  --adaptive-hybrid-tokens "$ADAPTIVE_HYBRID_TOKENS"
  --draft-confidence "$DRAFT_CONFIDENCE"
  --draft-max-rows "$DRAFT_MAX_ROWS"
  --sparse-draft-head "$SPARSE_DRAFT_HEAD"
  --recurrent-cache-mb "$RECURRENT_CACHE_MB"
  --image-cache-mb "$IMAGE_CACHE_MB"
  --decode-cpu "$DECODE_CPU"
)

if [[ "$DYNAMIC_DRAFT" == "0" ]]; then
  cmd+=(--no-dynamic-draft)
else
  cmd+=(--dynamic-draft)
fi

if [[ "$ENABLE_VISION" == "0" ]]; then
  cmd+=(--no-vision)
fi
cmd+=("$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'taskset -c %s env EXL3_HC_PREFILL_MR=%s EXL3_STRIDE_DRAFT=%s EXL3_HC_FOLD=%s EXL3_INT8_GEMV=%s EXL3_MOE_SHARED_COOP=%s EXL3_MOE_FUSED_DET=%s EXL3_RECURRENT_DEVICE_POOL=%s ' \
    "$CPU_LIST" "$EXL3_HC_PREFILL_MR" "$EXL3_STRIDE_DRAFT" "$EXL3_HC_FOLD" "$EXL3_INT8_GEMV" "$EXL3_MOE_SHARED_COOP" "$EXL3_MOE_FUSED_DET" "$EXL3_RECURRENT_DEVICE_POOL"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

if command -v taskset >/dev/null 2>&1 && [[ -n "$CPU_LIST" ]]; then
  exec taskset -c "$CPU_LIST" "${cmd[@]}"
else
  exec "${cmd[@]}"
fi
