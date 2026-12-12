#!/usr/bin/env bash
# One-command setup + launch for GLM-5.3-Flash Native EXL3 Mixed-K2/K3 on NVIDIA GB10 (DGX Spark / GX10).
# Usage:
#   bash run.sh               # verify patch, build patched ExLlamaV3 if needed, download model if needed, serve on :8000
#   bash run.sh --check       # read-only preflight check (GPU, RAM, patch SHA-256, dry-run command)
#   bash run.sh --build-only  # build/install patched ExLlamaV3 1.7.0 into $VENV_DIR without starting the server
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXL3_REPO="https://github.com/turboderp-org/exllamav3.git"
EXL3_COMMIT="1a572759cac402190a9a2b4e0d2cd0bed08c0896"
PATCH_FILE="$ROOT/patches/exllamav3_gb10_glm53.patch"
PATCH_SHA256="6ae1f0ab67b690b198e4399bcfa2640a3206138a0b8d5ad74794c4f9a1e872d4"
HF_REPO="tekosML/GLM-5.3-Flash-EXL3-91GB"

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
SRC_DIR="${EXL3_SRC_DIR:-$ROOT/.build/exllamav3}"
MODEL_DIR="${GLM53_EXL3_MODEL_DIR:-$HOME/models/GLM-5.3-Flash-EXL3-91GB}"

MODE="serve"
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --build-only) MODE="build-only" ;;
    -h|--help)
      sed -n '2,6p' "$0"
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
  DRY_RUN=1 GLM53_EXL3_MODEL_DIR="$MODEL_DIR" "$ROOT/scripts/run_exl3_spark.sh"
  exit 0
fi

# Resolve Python environment (reuse PYTHON_BIN if already patched, otherwise build in $VENV_DIR)
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    PYTHON_BIN="$VENV_DIR/bin/python"
  elif [[ -x "$HOME/exl3-next/.venv/bin/python" ]]; then
    PYTHON_BIN="$HOME/exl3-next/.venv/bin/python"
  else
    python3 -m venv "$VENV_DIR"
    PYTHON_BIN="$VENV_DIR/bin/python"
    "$PYTHON_BIN" -m pip install --upgrade pip wheel setuptools ninja huggingface_hub pillow
    echo "NOTE: Install CUDA 13.0 PyTorch (sm_121 / aarch64) in $VENV_DIR before building if torch is not installed."
  fi
fi

# Build & install patched ExLlamaV3 1.7.0 if adaptive_hybrid_tokens / hc_prefill_partials are not present yet
if ! "$PYTHON_BIN" -c "import inspect, exllamav3; from exllamav3 import Generator; assert 'adaptive_hybrid_tokens' in inspect.signature(Generator.__init__).parameters" 2>/dev/null; then
  echo "Building patched ExLlamaV3 ($EXL3_COMMIT + exllamav3_gb10_glm53.patch) for SM121..."
  mkdir -p "$(dirname "$SRC_DIR")"
  if [[ ! -d "$SRC_DIR/.git" ]]; then
    git clone "$EXL3_REPO" "$SRC_DIR"
  fi
  git -C "$SRC_DIR" fetch --all --tags
  git -C "$SRC_DIR" checkout -f "$EXL3_COMMIT"
  git -C "$SRC_DIR" clean -fd
  git -C "$SRC_DIR" apply "$PATCH_FILE"
  TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1}" \
  MAX_JOBS="${MAX_JOBS:-16}" \
    "$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$SRC_DIR"
fi

if [[ "$MODE" == "build-only" ]]; then
  echo "[OK] Patched ExLlamaV3 ready in $PYTHON_BIN"
  exit 0
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "Downloading $HF_REPO -> $MODEL_DIR (91.02 GiB, 14 shards)..."
  "$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', local_dir='$MODEL_DIR')"
fi

export PYTHON_BIN
export GLM53_EXL3_MODEL_DIR="$MODEL_DIR"
exec "$ROOT/scripts/run_exl3_spark.sh"
