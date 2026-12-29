# Round 3 — RX 9070 (Dec 29, 2026)

Engine: Ollama 0.40.18, ROCm 7.2 and Vulkan (RADV, Mesa 26.3.3), on the RX 9070. Text tests: 1 warmup + 3 measured runs, up to 128 generated tokens. Medians. The prompt is prefixed with a run number to defeat prompt caching.

New models, stored in a local model store: phi4:14b (14.7B, Q4_K_M, MIT, 9.1 GB) and gpt-oss:20b (MoE 20.9B, MXFP4, 13 GB). gpt-oss ran with think=low.

## Text: dense 14B and MoE

| Test | Backend | Prompt tokens | Gen tok/s | Prompt tok/s | In VRAM | Peak VRAM MiB |
|---|---|---|---|---|---|---|
| phi4:14b | ROCm | 32 | 53.93 | 1063.65 | 100% | 9667 |
| phi4:14b | ROCm | 1294 | 52.82 | 1810.26 | 100% | 9668 |
| phi4:14b | Vulkan | 32 | 60.48 | 574.54 | 100% | 9388 |
| phi4:14b | Vulkan | 1294 | 59.14 | 1693.46 | 100% | 9425 |
| gpt-oss:20b | ROCm | 89 | 109.81 | 1152.07 | 100% | 12663 |
| gpt-oss:20b | ROCm | 1319 | 107.71 | 2301.00 | 100% | 12659 |
| gpt-oss:20b | Vulkan | 89 | 126.20 | 1042.91 | 100% | 12339 |
| gpt-oss:20b | Vulkan | 1319 | 126.75 | 4006.35 | 100% | 12359 |

All 8 valid. Vulkan generates faster (+12% phi4, +15% gpt-oss). Outputs were coherent on both backends.

## ComfyUI, SDXL base 1.0

ComfyUI 0.46.3, torch 2.14.1+rocm7.2, gfx1201, 1024x1024, 25 steps, cfg 7, euler/normal, fp32 VAE, port 8199, 1 warmup + 4 images, seed changed per image (42-46).

Median 7.66 s/image, 4.43 it/s. First image including load 11.8 s. Peak VRAM 7975 MiB. Power avg 187 W, max 248 W. Max junction 84 °C. All images non-blank. Temporary images deleted, ComfyUI stopped, install untouched.

The first attempt was invalid: with a fixed seed ComfyUI reused its cached result (0.105 s/image). The script now changes the seed per image.

## Models with known AMD issues

| Model | Issue | RX 9070 result |
|---|---|---|
| gemma4:26b-a4b-it-qat | llama.cpp #33246 Gemma 4 QAT Vulkan regression (closed, fixed by PR #29791) | Not reproduced. Vulkan faster than ROCm: 118.0 vs 88.3 tok/s short, 118.7 vs 86.8 long. Coherent output. 96.9% in VRAM. |
| phi4:14b (embedding 5120) | llama.cpp #26663 Vulkan decode slowdown on gfx1201 for hidden_size >= 4096 | Not reproduced. Vulkan decode 12% faster than ROCm. |
| olmo-3:7b long context | ollama #17895 ROCm wrong output above ~4k tokens on gfx1151 (reported fixed since 0.34.2) | Not reproduced on gfx1201 with 0.40.18. Coherent summaries at 3.2k, 13.5k and 26.9k prompt tokens on both backends. |
| Gemma 4 12B | ollama #17498 corrupted output with ROCm on gfx1151 around 1200 prompt tokens | Not tested: model not downloaded, and reported on a different GPU. |

### OLMo 3 7B context scaling

| Backend | Prompt tokens | Context | Gen tok/s | Prompt tok/s | Peak VRAM MiB |
|---|---|---|---|---|---|
| ROCm | 3216 | 8192 | 79.57 | 2219.64 | 7570 |
| ROCm | 13486 | 20480 | 64.24 | 1808.30 | 8822 |
| ROCm | 26916 | 36864 | 54.53 | 1534.56 | 10887 |
| Vulkan | 3216 | 8192 | 90.97 | 2715.12 | 7351 |
| Vulkan | 13486 | 20480 | 71.39 | 3015.96 | 8587 |
| Vulkan | 26916 | 36864 | 58.48 | 2984.19 | 10643 |

## Incidents

- At 13:40 Bogota time another local llama-server loaded its model during the first OLMo ctx4k ROCm test. That test was discarded (not included here) and the suite stopped as designed.
- That process went to sleep at 13:45 but still reported about 4254 MiB resident VRAM, all purgeable (drm-purgeable-vram); actual VRAM use was about 70 MiB. run_bench.py now counts only non-purgeable resident VRAM. ctx4k was rerun and the remaining context tests completed without interference.

## Ways to help (nothing posted)

- phi4 and gpt-oss: share the RX 9070 (gfx1201) numbers as a data point in an Ollama or llama.cpp performance discussion, with version, backend and driver.
- #26663 and #33246: comment that they do not reproduce on gfx1201 with Ollama 0.40.18 / llama.cpp b13269, with the ROCm vs Vulkan table.
- #17895: add that OLMo 3 7B output on gfx1201 with Ollama 0.40.18 stays correct up to 27k tokens.
- ComfyUI: document that SDXL base with fp32 VAE works on the RX 9070 at about 4.4 it/s, and that repeating the same seed gives false timings because of caching.
- Publishing anything under your name needs your approval first.

Made with help from Grok Bot.
