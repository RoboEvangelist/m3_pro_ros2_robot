#!/bin/bash
set -euo pipefail

SERVER_BIN="${GEMMA_SERVER_BIN:-llama-server}"
MODEL="${GEMMA_HF_MODEL:-ggml-org/gemma-4-12B-it-GGUF:Q4_0}"
ALIAS="${GEMMA_ALIAS:-local-gemma}"
HOST="${GEMMA_BIND_HOST:-0.0.0.0}"
PORT="${GEMMA_PORT:-8080}"
CTX="${GEMMA_CTX:-32768}"
NGL="${GEMMA_NGL:--1}"
REASONING="${GEMMA_REASONING:-off}"

exec "$SERVER_BIN" \
  -hf "$MODEL" \
  --alias "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  -c "$CTX" \
  --n-gpu-layers "$NGL" \
  --reasoning "$REASONING" \
  "$@"
