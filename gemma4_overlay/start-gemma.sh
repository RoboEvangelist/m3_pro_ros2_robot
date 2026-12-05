#!/bin/bash
set -euo pipefail

# Launch llama-server with defaults from config/gemma.yaml, overridden by
# GEMMA_* env vars and optional leading --config <path> / trailing CLI flags.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--config" ]]; then
  if [[ $# -lt 2 || -z "$2" ]]; then
    echo "[start-gemma] ERROR: --config requires a YAML file path" >&2
    exit 2
  fi
  export GEMMA_CONFIG="$2"
  shift 2
fi

# Resolve and validate YAML + env overrides in one step before mapfile so
# validation failures (exit 2) abort immediately with stderr diagnostics.
RAW="$(python3 "$SCRIPT_DIR/overlay_config.py" --print-server-lines)"
mapfile -t CFG <<< "$RAW"

# Log resolved launch parameters to stderr so stdout stays pure for callers.
echo "[start-gemma] server_bin=${CFG[0]} model=${CFG[1]} alias=${CFG[2]} bind=${CFG[3]}:${CFG[4]} ctx=${CFG[5]} ngl=${CFG[6]} reasoning=${CFG[7]} extra=($*)" >&2

exec "${CFG[0]}" \
  -hf "${CFG[1]}" \
  --alias "${CFG[2]}" \
  --host "${CFG[3]}" \
  --port "${CFG[4]}" \
  -c "${CFG[5]}" \
  --n-gpu-layers "${CFG[6]}" \
  --reasoning "${CFG[7]}" \
  "$@"
