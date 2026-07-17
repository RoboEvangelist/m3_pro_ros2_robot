#!/bin/bash
# Serve the SAME cached Gemma 4 12B Q4_K_M (multimodal) that was used before.
# The HF repo no longer lists the Q4_K_M tag, so we load the cached local files
# directly (no -hf remote lookup, no re-download).
set -e
REPO="$HOME/.cache/huggingface/hub/models--ggml-org--gemma-4-12B-it-GGUF"
MODEL=$(find "$REPO/snapshots" -name "gemma-4-12B-it-Q4_K_M.gguf" | head -1)
MMPROJ=$(find "$REPO/snapshots" -name "mmproj-gemma-4-12B-it-Q8_0.gguf" | head -1)

if [ -z "$MODEL" ]; then
  echo "ERROR: cached gemma-4-12B-it-Q4_K_M.gguf not found under $REPO" >&2
  exit 1
fi
echo "model:  $MODEL"
echo "mmproj: $MMPROJ"

llama-server \
  --model "$MODEL" \
  --mmproj "$MMPROJ" \
  --alias local-gemma \
  --host 0.0.0.0 \
  --port 8080 \
  -c 32768 \
  --n-gpu-layers -1 \
  --reasoning off
