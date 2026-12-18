#!/bin/bash
set -euo pipefail

# Launch llama-server using invariant model/server defaults from config/gemma.yaml.
# Launch-time host, port, and config path are passed via CLI flags (--host, --port,
# --config) or GEMMA_* env vars; remaining flags pass directly to llama-server.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CLI_ARGS=()
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config|--host|--port|--llama-cpp-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "[start-gemma] ERROR: $1 requires a value" >&2
        exit 2
      fi
      CLI_ARGS+=("$1" "$2")
      shift 2
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# Resolve and validate CLI > env > YAML/fallback in one step so exit 2 aborts immediately.
RAW="$(python3 "$SCRIPT_DIR/overlay_config.py" --print-server-lines ${CLI_ARGS[@]+"${CLI_ARGS[@]}"})"
mapfile -t CFG <<< "$RAW"

# Log resolved launch parameters to stderr so stdout stays pure for callers.
echo "[start-gemma] server_bin=${CFG[0]} model=${CFG[1]} alias=${CFG[2]} bind=${CFG[3]}:${CFG[4]} ctx=${CFG[5]} ngl=${CFG[6]} reasoning=${CFG[7]} extra=(${EXTRA_ARGS[*]-})" >&2

# Prepend the resolved binary directory so co-located llama/ggml shared libs load cleanly.
if [[ "${CFG[0]}" == */* ]]; then
  REAL_BIN="$(readlink -f "${CFG[0]}" 2>/dev/null || printf '%s' "${CFG[0]}")"
  BIN_DIR="$(dirname "$REAL_BIN")"
  export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "${CFG[0]}" \
  -hf "${CFG[1]}" \
  --alias "${CFG[2]}" \
  --host "${CFG[3]}" \
  --port "${CFG[4]}" \
  -c "${CFG[5]}" \
  --n-gpu-layers "${CFG[6]}" \
  --reasoning "${CFG[7]}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
