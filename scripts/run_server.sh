#!/usr/bin/env bash
# Start the Aiden duplex server. Loopback by default; set PUBLIC_ORIGIN for a proxy.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CODE="$ROOT/code"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8998}

export AIDEN_BASE_MODEL=${AIDEN_BASE_MODEL:-"$ROOT/models/qwen3.5-4b"}
export AIDEN_CKPT=${AIDEN_CKPT:-"$ROOT/checkpoints/stage2_final.pt"}
export AIDEN_TTS_MODEL=${AIDEN_TTS_MODEL:-"$ROOT/models/qwen3-tts"}
export AIDEN_ASR_MODEL=${AIDEN_ASR_MODEL:-"$ROOT/models/whisper"}
MIMI=$(ls "$ROOT/models/mimi"/*.safetensors 2>/dev/null | head -1 || true)
export AIDEN_MIMI=${AIDEN_MIMI:-$MIMI}
export AIDEN_MOSHI_SRC=${AIDEN_MOSHI_SRC:-"$CODE/vendor/personaplex"}
export PYTHONPATH="$CODE:$CODE/stage1:$CODE/duplex"
export AIDEN_VOICE_PYTHON=${AIDEN_VOICE_PYTHON:-"$ROOT/.venv-voice/bin/python"}
# flash-linear-attention compiles Triton kernels on first use; keep them next to the repo
# (persistent on RunPod's /workspace) instead of ~/.triton, which a pod restart wipes.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"$ROOT/.cache/triton"}
mkdir -p "$TRITON_CACHE_DIR"

# Open by default: anyone who can reach HOST:PORT gets the page.
# Set ACCESS_CODE_FILE=/path/to/code to require a code (the file is created with a
# random code, 20+ chars, if it does not exist yet).
# A file named tavily_key next to run.sh enables real web search without any
# environment variable. No key ships in this zip; without one Aiden answers from
# memory and the web_search tool is simply not offered.
if [ -z "${TAVILY_KEY_FILE:-}" ] && [ -s "$ROOT/tavily_key" ]; then
  TAVILY_KEY_FILE="$ROOT/tavily_key"
fi

ARGS=(--host "$HOST" --port "$PORT" --voice-python "$AIDEN_VOICE_PYTHON")
if [ -n "${ACCESS_CODE_FILE:-}" ]; then
  if [ ! -s "$ACCESS_CODE_FILE" ]; then
    python3 -c 'import secrets;print(secrets.token_urlsafe(18))' > "$ACCESS_CODE_FILE"
    chmod 600 "$ACCESS_CODE_FILE"
  fi
  ARGS+=(--access-code-file "$ACCESS_CODE_FILE")
fi
[ -n "${PUBLIC_ORIGIN:-}" ] && ARGS+=(--public-origin "$PUBLIC_ORIGIN")
[ -n "${TAVILY_KEY_FILE:-}" ] && ARGS+=(--tavily-key-file "$TAVILY_KEY_FILE")
[ -n "${AVATAR_ORIGIN:-}" ] && ARGS+=(--avatar-origin "$AVATAR_ORIGIN")

echo "Aiden on http://$HOST:$PORT"
if [ -n "${ACCESS_CODE_FILE:-}" ]; then
  echo "access code: $(cat "$ACCESS_CODE_FILE")"
fi
exec "$ROOT/.venv-thinker/bin/python" -u "$CODE/duplex/server.py" "${ARGS[@]}"
