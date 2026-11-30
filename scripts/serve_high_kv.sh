#!/usr/bin/env bash
# Launch Hy4-flash 220B on a single RTX PRO 6000 Blackwell (96 GiB) — High-KV mode (no DFly2).
# Allocates ~160,896 FP8 KV tokens (4.96 GiB KV pool) for heavy long-context concurrency.
# Measured on 1x RTX PRO 6000 Blackwell Server Edition (500W, PCIe 5.0 x16):
#   C=256: 5,285 tok/s peak decode / ~3,515–3,617 tok/s E2E output (max_tokens=260–450)
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your prepared Hy4-flash-NVFP4-sglang directory}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MEM_FRACTION="${MEM_FRACTION:-0.975}"
SWA_FULL_TOKENS_RATIO="${SWA_FULL_TOKENS_RATIO:-0.45}"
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
  --swa-full-tokens-ratio "$SWA_FULL_TOKENS_RATIO" \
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
