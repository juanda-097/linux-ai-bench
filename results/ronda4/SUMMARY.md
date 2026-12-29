# Round 4 — RX 9070 (Dec 29, 2026)

Five tests approved by Juan David. Nothing published. New models and environments are in local folders outside the repository.

## 1. Speech transcription: Whisper large-v3-turbo

Transformers 5.24.1, torch 2.14.1+rocm7.2, RX 9070. whisper.cpp was not used: no system cmake, hipcc or Vulkan headers. The ComfyUI Python was used read-only.

Audio: 6 Spanish clips from Mozilla Common Voice 17.0 (fsicoli/common_voice_17_0 mirror, CC0), 5-6 s each; the first was warmup.

Median 0.086 s per clip, about 61x realtime. Mean WER 0.0 on the 5 measured clips. Load 0.85 s. Peak VRAM 2386 MiB. Average power 92 W. Model license MIT.

## 2. Vision: Gemma 4 26B-A4B QAT describes an image

Synthetic SFW image drawn with PIL: sky, sun, two mountains, lake, house, tree (results/ronda4/vision-test-scene.png). Ollama 0.40.18, ROCm, think=false, temperature 0.

Median 0.544 s per description, 93.1 tok/s generation. Peak VRAM 15755 MiB; loaded model 13938 of 14390 MiB in VRAM.

It described a landscape illustration with blue sky, two grey mountains with a white peak, a brown house, a green tree and a yellow sun: 4 of 5 expected objects, lake not mentioned. Prompt processing fell from 522 ms at warmup to about 41 ms later, probably image caching; generation ran every time.

## 3. Model larger than 16 GB

| Model | Backend | In VRAM | Gen tok/s | Prompt tok/s | Avg power W |
|---|---|---|---|---|---|
| qwen3.6:35b-a3b Q4_K_M (MoE, 22.2 GB loaded) | ROCm short | 64.8% | 56.31 | 230.74 | 89 |
| qwen3.6:35b-a3b Q4_K_M | ROCm long | 64.8% | 55.52 | 1224.00 | 109 |
| qwen3.6:35b-a3b Q4_K_M | Vulkan short | 65.5% | 62.27 | 228.15 | 64 |
| gemma4:31b-it-qat (dense) | ROCm short | 97.0%, 44/61 layers on GPU | 8.15 | 39.56 | 76 |

The 35B MoE loses little generation speed with ~35% outside VRAM because only ~3B parameters are active per token. The dense 31B drops to 8.15 tok/s generation and 39.6 tok/s prompt, about 7x slower than phi4 14B (53.9 tok/s). Outputs coherent.

## 4. Energy efficiency

GPU joules per 1000 generated tokens from power samples; generation window estimated as the last eval_duration_ms of each run. Gross = all GPU power; net = above a 15 W idle baseline. Details in energy.json.

Short-prompt gross J/1000 tokens: SmolLM2 Vulkan 623, SmolLM2 ROCm 751, Gemma 4 26B-A4B Vulkan 1248, gpt-oss Vulkan 1566, Gemma 4 26B-A4B ROCm 1818, OLMo 3 7B Vulkan 1887, gpt-oss ROCm 1920, Qwen3.5 9B ROCm 2537, phi4 Vulkan 3529, Gemma 3 12B ROCm 3579, phi4 ROCm 3942, Qwen3.6 35B-A3B Vulkan (partly in RAM) 1143, Gemma 4 31B ROCm (partly on CPU) 9567.

Vulkan uses less energy per token than ROCm for every compared model. The dense model partly on CPU is the worst.

## 5. Short LoRA training

SmolLM2-135M (Apache-2.0), PEFT 0.22.0, bf16, LoRA r=16 on q/k/v/o (1.84M trainable, 1.35%). Batch 4 x 512, 5 warmup + 30 measured steps. peft and accelerate installed in a separate package folder; ComfyUI torch used read-only; ComfyUI venv not modified.

0.0975 s/step, 10.26 steps/s, 21006 tokens/s. Loss 0.448 -> 0.276. Torch peak allocated 3333 MiB, sysfs peak 4306 MiB. Power avg 172 W, max 222 W. GPU: RX 9070.

## Ways to help (nothing posted)

- Whisper: share a speed/WER note for Whisper large-v3-turbo with Transformers on ROCm gfx1201 using CC0 Spanish Common Voice clips; optionally test whisper.cpp Vulkan after installing cmake and Vulkan headers.
- Vision: report that Gemma 4 26B-A4B describes images correctly on the RX 9070 with Ollama, noting the missed lake; repeat with public-domain photos.
- Large models: share the MoE vs dense comparison when models exceed 16 GB, useful for Ollama partial-offload docs.
- Energy: add joules per 1000 tokens to linux-ai-bench and publish the table.
- LoRA: also measure SmolLM2-360M or 1.7B and compare with other ROCm users in PEFT or Transformers issues for gfx1201.
- Publishing under your name needs your approval.

Made with help from Grok Bot.
