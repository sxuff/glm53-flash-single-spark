#!/usr/bin/env bash
# One-command build, export, and pure-Rust `flare run` launcher for GLM-5.3-Flash EXL3 on 1x NVIDIA GB10.
# Usage:
#   bash run.sh                # verify patch, build stack & export core if missing, serve on :8000
#   bash run.sh --check        # read-only preflight check (GPU, RAM, disk, patch SHA-256, dry-run command)
#   bash run.sh --build-only   # clone pinned repos, apply patch, build venv + Rust `flare` binary only
#   bash run.sh --export-only  # build if needed and export persistent native core without starting server
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYPERFLARE_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
HYPERFLARE_COMMIT="c9c0c36410adef787062a47f178e0089035dab3e"
RECIPES_REPO="https://github.com/local-inference-lab/hyperflare-recipes.git"
RECIPES_COMMIT="58c86ad8f931b2b603a00323cc8a009b7f67c981"
FLASHINFER_REPO="https://github.com/local-inference-lab/flashinfer.git"
FLASHINFER_COMMIT="03328b4a663864ef233962fa633f28043ef5acdd"

PATCH_FILE="$ROOT/patches/hyperflare_recipes_glm53_exl3.patch"
PATCH_SHA256="e4930aaae0da98ea4f18a6834edaf055cfbf68c70e88b7c2b3397e720dbdba34"
HF_REPO="tekosML/GLM-5.3-Flash-EXL3-91GB"
HF_REV="fccd22498300804272b6eb7df8e3d4b0b4d4ee67"

BUILD_DIR="${HYPERFLARE_BUILD_DIR:-$ROOT/.build}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
MODEL_DIR="${GLM53_EXL3_MODEL_DIR:-$HOME/models/GLM-5.3-Flash-EXL3-91GB}"
CORE_NAME="${FLARE_CORE_NAME:-$(basename "$MODEL_DIR")}"

MODE="serve"
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --build-only) MODE="build-only" ;;
    --export-only) MODE="export-only" ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
  esac
done

verify_patch() {
  local got
  got="$(sha256sum "$PATCH_FILE" | awk '{print $1}')"
  if [[ "$got" != "$PATCH_SHA256" ]]; then
    echo "ERROR: patch SHA-256 mismatch: expected $PATCH_SHA256 got $got" >&2
    exit 1
  fi
}

verify_patch

if [[ "$MODE" == "check" ]]; then
  echo "[OK] Patch SHA-256 verified: $PATCH_SHA256"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || true
  fi
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || true
  df -h "${HOME}/.cache/flare/cores" "${HOME}" 2>/dev/null | head -n 2 || true
  DRY_RUN=1 FLARE_CORE_NAME="$CORE_NAME" "$ROOT/scripts/serve_flare.sh"
  exit 0
fi

clone_pin() {
  local url="$1" commit="$2" dest="$3"
  if [[ ! -d "$dest/.git" ]]; then
    git clone "$url" "$dest"
  fi
  git -C "$dest" fetch --all --tags
  git -C "$dest" checkout -f "$commit"
  git -C "$dest" clean -fd
}

FLARE_BIN="${FLARE_BIN:-$BUILD_DIR/hyperflare/flare-cli/target/release/flare}"
IGNITION_BIN="${IGNITION_BIN:-$VENV_DIR/bin/ignition}"

if [[ ! -x "$FLARE_BIN" || ! -x "$IGNITION_BIN" ]]; then
  mkdir -p "$BUILD_DIR"
  clone_pin "$HYPERFLARE_REPO" "$HYPERFLARE_COMMIT" "$BUILD_DIR/hyperflare"
  clone_pin "$RECIPES_REPO" "$RECIPES_COMMIT" "$BUILD_DIR/recipes"
  clone_pin "$FLASHINFER_REPO" "$FLASHINFER_COMMIT" "$BUILD_DIR/flashinfer"

  git -C "$BUILD_DIR/recipes" apply "$PATCH_FILE"

  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    uv venv "$VENV_DIR" --python 3.12
  fi
  uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation --no-deps \
    -e "$BUILD_DIR/hyperflare" \
    -e "$BUILD_DIR/flashinfer" \
    -e "$BUILD_DIR/recipes"

  if [[ ! -x "$FLARE_BIN" ]]; then
    cargo build --release --manifest-path "$BUILD_DIR/hyperflare/flare-cli/Cargo.toml"
  fi
fi

if [[ "$MODE" == "build-only" ]]; then
  echo "[OK] Built HyperFlare CLI ($FLARE_BIN) and patched recipes venv ($VENV_DIR)."
  exit 0
fi

if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  echo "Downloading $HF_REPO @ $HF_REV -> $MODEL_DIR..."
  "$VENV_DIR/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('$HF_REPO', revision='$HF_REV', local_dir='$MODEL_DIR')
"
fi

if [[ ! -d "$HOME/.cache/flare/cores/models/$CORE_NAME" ]]; then
  IGNITION_BIN="$IGNITION_BIN" GLM53_EXL3_MODEL_DIR="$MODEL_DIR" \
    "$ROOT/scripts/export_core.sh"
fi

if [[ "$MODE" == "export-only" ]]; then
  echo "[OK] Native core ready under ~/.cache/flare/cores/models/$CORE_NAME"
  exit 0
fi

FLARE_BIN="$FLARE_BIN" FLARE_CORE_NAME="$CORE_NAME" exec "$ROOT/scripts/serve_flare.sh"
