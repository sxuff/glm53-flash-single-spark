#!/usr/bin/env bash
# Launch the exported GLM-5.3-Flash EXL3+NVFP4 native core via pure-Rust `flare run`.
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPUS="${GPUS:-0}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-3}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare || true)}"

if [[ -z "${FLARE_CORE_NAME:-}" ]]; then
  if [[ -d "$HOME/.cache/flare/cores/models/GLM-5.3-Flash-EXL3-91GB" ]]; then
    CORE_NAME="GLM-5.3-Flash-EXL3-91GB"
  elif [[ -d "$HOME/.cache/flare/cores/models/GLM-5.3-Flash-EXL3-K2K3" ]]; then
    CORE_NAME="GLM-5.3-Flash-EXL3-K2K3"
  else
    CORE_NAME="GLM-5.3-Flash-EXL3-91GB"
  fi
else
  CORE_NAME="$FLARE_CORE_NAME"
fi

if [[ -z "$FLARE_BIN" ]]; then
  for cand in \
    "$HOME/hillclimb/glm53-flare-exl3/hyperflare/flare-cli/target/release/flare" \
    "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.build/hyperflare/flare-cli/target/release/flare" \
    "$HOME/.cargo/bin/flare"
  do
    if [[ -x "$cand" ]]; then
      FLARE_BIN="$cand"
      break
    fi
  done
fi

CMD=(
  "${FLARE_BIN:-flare}" run "$CORE_NAME"
  --offline
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY_RUN command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if [[ -z "$FLARE_BIN" || ! -x "$FLARE_BIN" ]]; then
  echo "ERROR: flare binary not found. Set FLARE_BIN or run bash run.sh --build-only." >&2
  exit 1
fi

exec "${CMD[@]}"
