#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_DIR="${SGLANG_DIR:-$ROOT_DIR/third_party/sglang}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_COMMIT="$(cat "$ROOT_DIR/patches/SGLANG_BASE_COMMIT.txt" | tr -d '[:space:]')"

echo "[1/3] Cloning sgl-project/sglang @ $BASE_COMMIT into $SGLANG_DIR ..."
if [ ! -d "$SGLANG_DIR/.git" ]; then
  mkdir -p "$(dirname "$SGLANG_DIR")"
  git clone --no-checkout https://github.com/sgl-project/sglang.git "$SGLANG_DIR"
fi

git -C "$SGLANG_DIR" fetch origin "$BASE_COMMIT" --depth 1 || true
git -C "$SGLANG_DIR" checkout "$BASE_COMMIT"

echo "[2/3] Applying SM120 Hy4-flash Ultrafast patch ..."
git -C "$SGLANG_DIR" apply --check "$ROOT_DIR/patches/sglang-hy4-sm120.patch"
git -C "$SGLANG_DIR" apply "$ROOT_DIR/patches/sglang-hy4-sm120.patch"

echo "[3/3] Installing patched sglang in editable mode ..."
"$PYTHON_BIN" -m pip install --no-build-isolation --no-deps -e "$SGLANG_DIR/python"

echo "Done! Next:"
echo "  1. Download Avifenesh/Hy4-flash-NVFP4 (e.g. hf download Avifenesh/Hy4-flash-NVFP4 --local-dir /data/Hy4-flash-NVFP4)"
echo "  2. Run: $PYTHON_BIN $ROOT_DIR/scripts/prepare_model_config.py --src /data/Hy4-flash-NVFP4 --dst /data/Hy4-flash-NVFP4-sglang"
echo "  3. Launch: MODEL_PATH=/data/Hy4-flash-NVFP4-sglang bash $ROOT_DIR/scripts/serve_dfly.sh"
