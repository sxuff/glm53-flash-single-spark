#!/usr/bin/env bash
# Export a persistent native HyperFlare core from tekosML/GLM-5.3-Flash-EXL3-91GB on 1x GB10.
# Requires ~95 GiB free disk under ~/.cache/flare/cores and LimitMEMLOCK=infinity (ulimit -l unlimited).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IGNITION_BIN="${IGNITION_BIN:-$ROOT/.venv/bin/ignition}"
MODEL_DIR="${GLM53_EXL3_MODEL_DIR:-$HOME/models/GLM-5.3-Flash-EXL3-91GB}"
REPO_ID="${FLARE_REPO_ID:-tekosML/GLM-5.3-Flash-EXL3-91GB}"
DENSE_MODE="${HYPERFLARE_GLM53_EXL3_DENSE:-nvfp4}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-1}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-2048}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-5}"
SPEC_CAPACITY="${SPECULATIVE_TOKEN_CAPACITY:-32}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
COMPILE_WORKERS="${COMPILE_WORKERS:-1}"

if [[ ! -x "$IGNITION_BIN" ]]; then
  echo "ERROR: ignition binary not found at $IGNITION_BIN" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: checkpoint directory not found at $MODEL_DIR" >&2
  exit 1
fi

export HYPERFLARE_GLM53_EXL3_DENSE="$DENSE_MODE"

CMD=(
  "$IGNITION_BIN" export "$MODEL_DIR"
  --repo-id "$REPO_ID"
  --gpus "$GPUS"
  --max-concurrency "$MAX_CONCURRENCY"
  --image-concurrency "$IMAGE_CONCURRENCY"
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --speculative-token-capacity "$SPEC_CAPACITY"
  --autotune-effort "$AUTOTUNE_EFFORT"
  --compile-workers "$COMPILE_WORKERS"
  --draft-head-quantization nvfp4
  --draft-projection-quantization nvfp4
  --verbose
)

if [[ "$(ulimit -l)" != "unlimited" ]] && command -v systemd-run >/dev/null 2>&1; then
  exec systemd-run --user --wait --pipe -p LimitMEMLOCK=infinity \
    -p "Environment=HYPERFLARE_GLM53_EXL3_DENSE=$DENSE_MODE" \
    "${CMD[@]}"
fi

exec "${CMD[@]}"
