#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David
#
# Reproduce the round 5 test of Ollama issue #16261: Gemma 4 with partial offload on AMD ROCm.
# Run the whole script: bash scripts/ronda5/ollama_16261.sh
# Requires Linux, Ollama, curl and Python 3. It does not download models.
# Install the models beforehand: ollama pull gemma4:26b and ollama pull gemma4:31b-it-qat.

# Stop on command errors, unset variables, and failures inside pipelines.
set -euo pipefail

# Find the repository root from the location of this script.
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

# EDIT through environment variables: output folder; keep new runs separate from published results.
OUT=$(realpath -m -- "${RONDA5_OUT:-$REPO/results/ronda5-repro}")
if [[ "$OUT" == "$REPO/results/ronda5" ]]; then
  echo "RONDA5_OUT must not be the published results/ronda5 folder." >&2
  exit 2
fi

# EDIT: existing Ollama model store. The default is Ollama's usual user folder.
export OLLAMA_MODELS=$(realpath -m -- "${OLLAMA_MODELS:-$HOME/.ollama/models}")

# EDIT: Ollama executable, local test port, and AMD GPU index.
OLLAMA_BIN=${OLLAMA_BIN:-ollama}
PORT=${RONDA5_OLLAMA_PORT:-11451}
GPU_INDEX=${GPU_INDEX:-0}

# Fail if a required program is missing.
for tool in "$OLLAMA_BIN" curl python3 setsid; do
  command -v "$tool" >/dev/null || { echo "Missing required program: $tool" >&2; exit 1; }
done

# Do not connect to, or stop, a server that is already using this port.
python3 - "$PORT" <<'PY'
import socket, sys
with socket.socket() as s:
    try:
        s.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError:
        sys.exit("Port is busy; choose another RONDA5_OLLAMA_PORT.")
PY

# Store this test in its own subfolder.
D="$OUT/ollama-16261"
mkdir -p "$D"
LOG="$D/ollama-rocm-16261.log"

# Stop only the process group started below, including when the script is interrupted.
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Start a separate server in its own session (setsid), listening only on localhost.
# OLLAMA_VULKAN=false disables Vulkan so the test uses AMD ROCm.
# ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES select the AMD GPU.
# OLLAMA_DEBUG=1 records memory-buffer details. Review logs before sharing them.
OLLAMA_HOST="127.0.0.1:$PORT" \
OLLAMA_VULKAN=false \
GGML_VK_VISIBLE_DEVICES= \
ROCR_VISIBLE_DEVICES="$GPU_INDEX" \
HIP_VISIBLE_DEVICES="$GPU_INDEX" \
OLLAMA_DEBUG=1 \
OLLAMA_KEEP_ALIVE=2m \
  setsid "$OLLAMA_BIN" serve >"$LOG" 2>&1 &
SERVER_PID=$!

# Wait up to 30 seconds for the server to answer.
ready=0
for _ in $(seq 1 30); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Ollama stopped during startup; see $LOG" >&2
    exit 1
  fi
  if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/api/version" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "Ollama did not start; see $LOG" >&2
  exit 1
fi

# Print the server version and list installed models, to check that the required models exist.
curl -fsS "http://127.0.0.1:$PORT/api/version"
echo
curl -fsS "http://127.0.0.1:$PORT/api/tags" | python3 -c \
  'import json,sys; [print(m["name"]) for m in json.load(sys.stdin)["models"]]'

# Generate one response. Arguments: model name and a unique label for output files.
gen() {
  local model=$1 tag=$2 start rc
  # Remember the current log size so only this run's messages are extracted.
  start=$(stat -c %s "$LOG")

  # Send a neutral request with the original settings:
  # disable streaming and thinking, unload the model after the response (keep_alive 0),
  # use a 2048-token context, generate at most 64 tokens, and use deterministic sampling.
  rc=0
  curl -fsS --max-time 900 "http://127.0.0.1:$PORT/api/generate" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"prompt\":\"Write three sentences about a mountain lake.\",\"stream\":false,\"think\":false,\"keep_alive\":\"0\",\"options\":{\"num_ctx\":2048,\"num_predict\":64,\"temperature\":0}}" \
    > "$D/resp-$tag.json" || rc=$?

  # Give Ollama time to unload the model before the next fresh load.
  sleep 3
  # Extract this run's log (tail -c +N starts at byte N, counting from 1).
  tail -c +$((start+1)) "$LOG" > "$D/log-$tag.txt"

  # Print generation speed in tokens/s; Ollama reports eval_duration in nanoseconds.
  python3 - "$D/resp-$tag.json" "$tag" "$rc" <<'PY'
import json, sys
path, tag, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    with open(path) as f:
        d = json.load(f)
except (OSError, ValueError):
    d = {}
duration = d.get("eval_duration") or 0
speed = round(d.get("eval_count", 0) * 1e9 / duration, 2) if duration else None
print(tag, {"curl_exit": rc, "generation_tok_s": speed, "error": d.get("error")})
if rc or d.get("error") or not d.get("done"):
    sys.exit(1)
PY

  # Show where the model was loaded and any crash messages.
  # "signal: killed" after a successful run is the normal unload caused by keep_alive 0.
  grep -E 'offloaded|model buffer size|SIGSEGV|panic|segmentation' "$D/log-$tag.txt" || true
}

# Repeat the main test three times, loading the model from scratch each time.
for i in 1 2 3; do
  gen gemma4:26b "gemma4-26b-ctx2048-run$i"
done

# Run the larger dense model once as an additional offload check.
gen gemma4:31b-it-qat gemma4-31b-ctx2048-run1

echo "Saved in: $D"
# The EXIT trap now stops the server started by this script.
