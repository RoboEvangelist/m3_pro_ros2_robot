#!/bin/bash
llama-server \
  -hf ggml-org/gemma-4-12B-it-GGUF:Q4_K_M --alias local-gemma \
  --host 0.0.0.0 \
  --port 8080 \
  -c 32768 \
  --n-gpu-layers -1 \
  --reasoning off
