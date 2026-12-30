#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David
#
# Reproduce the round 5 comparison for llama.cpp issue #33270: mixture-of-experts decoding on Vulkan.
# Run the whole script: bash scripts/ronda5/llamacpp_33270.sh
# Requires Linux, Python 3, a Vulkan build of llama.cpp (original: b13269), and the GGUF models.
# It does not download anything. The diagnostic performance-logger runs are not repeated here.

# Stop on command errors, unset variables, and failures inside pipelines.
set -euo pipefail

# Find the repository root from the location of this script.
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

# EDIT: path to llama-bench, for example /path/to/llama.cpp/build/bin/llama-bench.
LLAMA_BENCH=${LLAMA_BENCH:-}
if [[ -z "$LLAMA_BENCH" || ! -x "$LLAMA_BENCH" ]]; then
  echo "Set LLAMA_BENCH to the executable llama-bench binary." >&2
  exit 2
fi
# Convert to an absolute path, because the script changes directory below.
LLAMA_BENCH=$(realpath -- "$LLAMA_BENCH")
BENCH_DIR=$(dirname -- "$LLAMA_BENCH")

# EDIT: Vulkan device. Check the device list with: llama-cli --list-devices (from the same llama.cpp build).
# On the original machine Vulkan0 was the integrated GPU and Vulkan1 was the RX 9070.
LLAMA_DEV=${LLAMA_DEV:-Vulkan1}

# EDIT: Ollama model store used to find the original model files.
STORE=$(realpath -m -- "${OLLAMA_MODELS:-$HOME/.ollama/models}")

# EDIT: output folder; keep new runs separate from published results.
OUT=$(realpath -m -- "${RONDA5_OUT:-$REPO/results/ronda5-repro}")
if [[ "$OUT" == "$REPO/results/ronda5" ]]; then
  echo "RONDA5_OUT must not be the published results/ronda5 folder." >&2
  exit 2
fi

# Find the GGUF blob of an official Ollama model. Arguments: model name and tag.
ollama_blob() {
  python3 - "$STORE" "$1" "$2" <<'PY'
import json, pathlib, sys
store, name, tag = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
# Newer and older Ollama versions use one of these two manifest locations.
candidates = [
    store / "manifests/registry.ollama.ai/library" / name / tag,
    store / "manifests-v2/ollama.com/library" / name / tag,
]
for manifest in candidates:
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        # The layer whose media type ends in "model" contains the model weights.
        for layer in data["layers"]:
            if layer["mediaType"].endswith(".model"):
                print(store / "blobs" / layer["digest"].replace(":", "-"))
                sys.exit(0)
sys.exit(f"Model {name}:{tag} not found in {store}. Set the corresponding *_GGUF variable.")
PY
}

# EDIT: set GPT_OSS_GGUF or GEMMA4_GGUF to use GGUF files directly without Ollama.
# Defaults: Ollama gpt-oss:20b and gemma4:26b-a4b-it-qat (reported as Q4_0 by llama-bench).
if [[ -n "${GPT_OSS_GGUF:-}" ]]; then
  GPT=$(realpath -- "$GPT_OSS_GGUF")
else
  GPT=$(ollama_blob gpt-oss 20b)
fi
if [[ -n "${GEMMA4_GGUF:-}" ]]; then
  GEM=$(realpath -- "$GEMMA4_GGUF")
else
  GEM=$(ollama_blob gemma4 26b-a4b-it-qat)
fi
for model in "$GPT" "$GEM"; do
  [[ -f "$model" ]] || { echo "Model file not found: $model" >&2; exit 1; }
done

mkdir -p "$OUT"

# Change to the binary's folder and let it find bundled shared libraries, as in the original test.
cd "$BENCH_DIR"
export LD_LIBRARY_PATH="$BENCH_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"


# Run one benchmark. Arguments: output label followed by the llama-bench arguments.
run() {
  local name=$1
  shift
  echo "== $name"
  # Standard output contains the Markdown table; standard error contains device and error messages.
  "$LLAMA_BENCH" "$@" > "$OUT/llamacpp-33270-$name.md" 2> "$OUT/llamacpp-33270-$name.log"
  cat "$OUT/llamacpp-33270-$name.md"
}

# Common settings:
# -dev      select the GPU
# -ngl 99   place all model layers on the GPU
# -p 512    measure prompt processing with 512 tokens
# -n 128    measure generation of 128 tokens
# -r 5      repeat each measurement five times
COMMON=(-dev "$LLAMA_DEV" -ngl 99 -p 512 -n 128 -r 5)

# First configuration: flash attention enabled (-fa 1), with an 8-bit key/value cache.
run gpt-oss-20b-vk-fa-kvq8 -m "$GPT" "${COMMON[@]}" -fa 1 -ctk q8_0 -ctv q8_0
run gemma4-26b-a4b-vk-fa-kvq8 -m "$GEM" "${COMMON[@]}" -fa 1 -ctk q8_0 -ctv q8_0

# Optional: set QWEN_GGUF to retry the Qwen 3.6 35B-A3B model.
# In the original test this failed to load because of a model-metadata error.
failed=0
if [[ -n "${QWEN_GGUF:-}" ]]; then
  QWEN=$(realpath -- "$QWEN_GGUF")
  if ! run qwen3.6-35b-a3b-vk-fa-kvq8 -m "$QWEN" "${COMMON[@]}" -fa 1 -ctk q8_0 -ctv q8_0; then
    echo "Optional Qwen test failed; see $OUT/llamacpp-33270-qwen3.6-35b-a3b-vk-fa-kvq8.log" >&2
    failed=1
  fi
fi

# Second configuration: llama.cpp defaults for flash attention and the key/value cache.
run gpt-oss-20b-vk-default -m "$GPT" "${COMMON[@]}"
run gemma4-26b-a4b-vk-default -m "$GEM" "${COMMON[@]}"

echo "Saved in: $OUT"
exit "$failed"
