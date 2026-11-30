#!/usr/bin/env bash
# Launch Hy4-flash 220B on a single RTX PRO 6000 Blackwell (96 GiB) — DFly2 + FP8-TC Sparse MLA mode.
# Measured on 1x RTX PRO 6000 Blackwell Server Edition (500W, PCIe 5.0 x16):
#   C=1:   113.5 tok/s E2E output
#   C=64:  2,084.5 tok/s E2E output (2,973 tok/s steady decode)
#   C=128: 3,143.5 tok/s E2E output (4,469 tok/s steady decode)
#   C=256: 4,309.9 tok/s E2E output (6,162 tok/s peak / 4,794 tok/s sustained decode)
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your prepared Hy4-flash-NVFP4-sglang directory}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
DFLY_BLOCK_SIZE="${DFLY_BLOCK_SIZE:-4}"
MEM_FRACTION="${MEM_FRACTION:-0.962}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-16384}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-256}"

export HY4_ENGRAM_CPU=1
export HY4_EMBED_CPU=1
export HY4_DENSE_FP8=1
export HY4_NVFP4_EXPERTS=1
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --trust-remote-code \
  --tp 1 \
  --dsa-prefill-backend triton_sparse_mla \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DFLY \
  --speculative-dfly-block-size "$DFLY_BLOCK_SIZE" \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --mem-fraction-static "$MEM_FRACTION" \
  --chunked-prefill-size 2048 \
  --cuda-graph-bs-decode 1 2 4 8 16 32 64 128 192 256 \
  --schedule-conservativeness 0.25 \
  --disable-prefill-cuda-graph \
  --disable-multimodal \
  --context-length "$CONTEXT_LENGTH" \
  --host "$HOST" \
  --port "$PORT"
