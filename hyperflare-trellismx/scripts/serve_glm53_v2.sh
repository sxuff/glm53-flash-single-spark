#!/usr/bin/env bash
# Launch the exported GLM-5.3-Flash TrellisMX 2.375bpw QEC + DFlash2 TP=1 native core via Dec 30 `flare run`.
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPUS="${GPUS:-0}"
CORE_ROOT="${FLARE_CORE_ROOT:-$HOME/.cache/flare/cores/models/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-balanced}"
MEMORY_LIMIT="${MEMORY_LIMIT:-110G}"
KV_CACHE_EXTEND="${KV_CACHE_EXTEND:-off}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-glm-5.3-flash}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare || echo "$HOME/glm53-v2/bin/flare")}"

if [[ -n "${FLARE_PACKAGE:-}" ]]; then
  PACKAGE="$FLARE_PACKAGE"
else
  PACKAGE="$(ls -dt "$CORE_ROOT"/*/model.safetensors 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$PACKAGE" || ! -f "$PACKAGE" ]]; then
  echo "ERROR: No exported model.safetensors found under $CORE_ROOT" >&2
  exit 1
fi

CMD=(
  "$FLARE_BIN" run "$PACKAGE"
  --offline
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --scheduler-policy "$SCHEDULER_POLICY"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --kv-cache-extend "$KV_CACHE_EXTEND"
)
if [[ -n "$MAX_CONCURRENCY" && "$MAX_CONCURRENCY" != "auto" ]]; then
  CMD+=(--max-concurrency "$MAX_CONCURRENCY")
fi
if [[ -n "$MEMORY_LIMIT" ]]; then
  CMD+=(--memory-limit "$MEMORY_LIMIT")
fi
if [[ -n "${EXTRA_FLARE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_FLARE_ARGS})
fi

exec "${CMD[@]}"
