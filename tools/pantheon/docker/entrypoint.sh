#!/usr/bin/env bash
set -euo pipefail

# Bicameral container entrypoint — auto-downloads stock Qwen3.5 GGUF + Bicameral sidecars
# into /models on first run (cached across restarts when /models is volume-mounted) and
# launches `llama-pantheon-server` (OpenAI API + embedded Web UI).

PRESET="${MODEL_PRESET:-0.8b}"      # 0.8b | 9b | custom
QUANT="${MODEL_QUANT:-}"            # default: Q8_0 (0.8b) or Q4_K_XL (9b)
MODELS_DIR="${MODELS_DIR:-/models}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${N_CTX:-}"
NGL="${NGL:-99}"
THREADS="${THREADS:-$(nproc)}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$MODELS_DIR"

dl() {
  local url="$1"
  local dst="$2"
  if [ ! -s "$dst" ]; then
    echo "[bicameral] downloading $(basename "$dst")..."
    curl -fL --retry 5 --retry-delay 3 -o "${dst}.part" "$url"
    mv "${dst}.part" "$dst"
  fi
}

if [ "$PRESET" = "0.8b" ]; then
  QUANT="${QUANT:-Q8_0}"
  CTX="${CTX:-16384}"
  ALIAS="${MODEL_ALIAS:-qwen-3.5-0.8B-Bicameral}"
  BASE_FILE="Qwen3.5-0.8B-${QUANT}.gguf"
  BASE_URL="https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/${BASE_FILE}"
  LOOP_FILE="qwen35-0.8b-loop-shared-gdn.gguf"
  LOOP_URL="https://huggingface.co/Lanilen/qwen-3.5-0.8B-Bicameral/resolve/main/gguf/${LOOP_FILE}"
  PANT_FILE="qwen35-0.8b-pantheon-v2_1.gguf"
  PANT_URL="https://huggingface.co/Lanilen/qwen-3.5-0.8B-Bicameral/resolve/main/gguf/${PANT_FILE}"
elif [ "$PRESET" = "9b" ]; then
  QUANT="${QUANT:-UD-Q4_K_XL}"
  CTX="${CTX:-32768}"
  ALIAS="${MODEL_ALIAS:-qwen-3.5-9B-Bicameral}"
  BASE_FILE="Qwen3.5-9B-${QUANT}.gguf"
  BASE_URL="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/${BASE_FILE}"
  LOOP_FILE="qwen35-9b-loop-drgrpo-v2.gguf"
  LOOP_URL="https://huggingface.co/Lanilen/qwen-3.5-9B-Bicameral/resolve/main/gguf/${LOOP_FILE}"
  PANT_FILE="qwen35-9b-pantheon-v2_2-gates-p45.gguf"
  PANT_URL="https://huggingface.co/Lanilen/qwen-3.5-9B-Bicameral/resolve/main/gguf/${PANT_FILE}"
else
  ALIAS="${MODEL_ALIAS:-bicameral}"
  CTX="${CTX:-16384}"
fi

MODEL_PATH="${MODEL_PATH:-}"
LOOP_PATH="${LOOP_PATH:-}"
PANTHEON_PATH="${PANTHEON_PATH:-}"

if [ -z "$MODEL_PATH" ] && [ -n "${BASE_URL:-}" ]; then
  MODEL_PATH="${MODELS_DIR}/${BASE_FILE}"
  dl "$BASE_URL" "$MODEL_PATH"
fi
if [ -z "$LOOP_PATH" ] && [ -n "${LOOP_URL:-}" ]; then
  LOOP_PATH="${MODELS_DIR}/${LOOP_FILE}"
  dl "$LOOP_URL" "$LOOP_PATH"
fi
if [ -z "$PANTHEON_PATH" ] && [ -n "${PANT_URL:-}" ]; then
  PANTHEON_PATH="${MODELS_DIR}/${PANT_FILE}"
  dl "$PANT_URL" "$PANTHEON_PATH"
fi

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  echo "[bicameral] error: MODEL_PATH not found ('$MODEL_PATH')" >&2
  exit 1
fi

ARGS=(
  -m "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  --alias "$ALIAS"
  -c "$CTX"
  -ngl "$NGL"
  -fa on
  -ctk f16
  -ctv f16
  -b 512
  -ub 512
  -t "$THREADS"
)

if [ -n "$LOOP_PATH" ] && [ -f "$LOOP_PATH" ]; then
  ARGS+=(--loop-adapter "$LOOP_PATH")
fi
if [ -n "$PANTHEON_PATH" ] && [ -f "$PANTHEON_PATH" ]; then
  ARGS+=(--pantheon "$PANTHEON_PATH")
fi
if [ -n "${API_KEY:-}" ]; then
  ARGS+=(--api-key "$API_KEY")
fi

# shellcheck disable=SC2086
exec /usr/local/bin/llama-pantheon-server "${ARGS[@]}" $EXTRA_ARGS "$@"
