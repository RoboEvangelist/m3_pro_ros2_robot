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

if ! [[ "$PORT" =~ ^[1-9][0-9]*$ ]]; then
  echo "[start-gemma] ERROR: GEMMA_PORT must be a positive integer, got '$PORT'" >&2
  exit 2
fi
if ! [[ "$CTX" =~ ^[1-9][0-9]*$ ]]; then
  echo "[start-gemma] ERROR: GEMMA_CTX must be a positive integer, got '$CTX'" >&2
  exit 2
fi
case "$REASONING" in
  on|off|auto) ;;
  *)
    echo "[start-gemma] ERROR: GEMMA_REASONING must be on|off|auto, got '$REASONING'" >&2
    exit 2
    ;;
esac
if ! command -v "$SERVER_BIN" >/dev/null 2>&1; then
  echo "[start-gemma] ERROR: server binary not found: $SERVER_BIN" >&2
  exit 2
fi

echo "[start-gemma] server_bin=$SERVER_BIN model=$MODEL alias=$ALIAS bind=$HOST:$PORT ctx=$CTX ngl=$NGL reasoning=$REASONING extra=($*)" >&2

exec "$SERVER_BIN" \
  -hf "$MODEL" \
  --alias "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  -c "$CTX" \
  --n-gpu-layers "$NGL" \
  --reasoning "$REASONING" \
  "$@"
