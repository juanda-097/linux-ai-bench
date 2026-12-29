# Round 2 GPU tests — RX 9070 (29 Dec 2026)

Engine: Ollama 0.40.18. ROCm 7.2 (bundled) and Vulkan (RADV, Mesa 26.3.3), both on the RX 9070 (0000:03:00.0).
Each test: 1 warmup + 3 measured runs, 128 generated tokens, context 4096, temperature 0, seed 42. Medians of the measured runs.
The prompt starts with a run number so Ollama's prompt cache cannot reuse it. Short prompt: 31-60 tokens. Long prompt: 1246-1322 tokens.

The GPU was free before every test (57 MiB VRAM in use). Another local llama-server was idle and held only about 4 MiB of VRAM (its memory was in GTT/system RAM). It never took VRAM during the suite.

## Results

| Test | Model | Backend | Prompt (tokens) | Gen tok/s | Prompt tok/s | Load ms | TTFT ms | Model in VRAM | GPU power avg/max W | GPU junction max °C | Valid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01-smollm2-1.7b-rocm-short | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | rocm | short (52) | 205.13 | 6335.53 | 915.31 | 10.13 | 100% | 124.7 / 190.0 | 61.0 | yes |
| 02-smollm2-1.7b-rocm-long | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | rocm | long (1318) | 193.04 | 9595.89 | 640.51 | 137.92 | 100% | 127.5 / 189.0 | 63.0 | yes |
| 03-olmo3-7b-rocm-short | olmo-3:7b-instruct (7.3B, Q4_K_M) | rocm | short (60) | 101.33 | 1203.12 | 1395.35 | 48.92 | 100% | 174.0 / 220.0 | 72.0 | yes |
| 04-olmo3-7b-rocm-long | olmo-3:7b-instruct (7.3B, Q4_K_M) | rocm | long (1322) | 88.81 | 2463.84 | 903.78 | 536.4 | 100% | 167.9 / 225.0 | 78.0 | yes |
| 05-qwen3.5-9b-rocm-short | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | rocm | short (34) | 82.74 | 645.55 | 1667.51 | 49.99 | 100% | 178.8 / 221.0 | 77.0 | yes |
| 06-qwen3.5-9b-rocm-long | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | rocm | long (1265) | 81.83 | 2968.89 | 1171.7 | 425.84 | 100% | 184.3 / 221.0 | 84.0 | yes |
| 07-gemma3-12b-rocm-short | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | rocm | short (31) | 59.91 | 451.22 | 2201.72 | 67.0 | 100% | 187.2 / 236.0 | 81.0 | yes |
| 08-gemma3-12b-rocm-long | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | rocm | long (1247) | 57.55 | 1776.5 | 1416.41 | 702.04 | 100% | 174.9 / 231.0 | 85.0 | yes |
| 09-smollm2-1.7b-vulkan-short | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | vulkan | short (52) | 257.21 | 3610.63 | 585.27 | 15.14 | 100% | 120.5 / 213.0 | 73.0 | yes |
| 10-olmo3-7b-vulkan-short | olmo-3:7b-instruct (7.3B, Q4_K_M) | vulkan | short (60) | 105.9 | 1001.54 | 1096.14 | 58.57 | 100% | 167.4 / 225.0 | 76.0 | yes |
| 11-olmo3-7b-vulkan-long | olmo-3:7b-instruct (7.3B, Q4_K_M) | vulkan | long (1322) | 102.42 | 2392.88 | 838.08 | 552.31 | 100% | 161.7 / 251.0 | 79.0 | yes |
| 12-qwen3.5-9b-vulkan-short | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | vulkan | short (34) | 85.17 | 501.61 | 1613.43 | 64.18 | 100% | 168.3 / 225.0 | 77.0 | yes |
| 13-gemma3-12b-vulkan-short | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | vulkan | short (31) | 65.01 | 401.11 | 1631.29 | 75.43 | 100% | 186.0 / 231.0 | 78.0 | yes |

## ROCm vs Vulkan (same model)

| Model / prompt | ROCm gen | Vulkan gen | Vulkan vs ROCm | ROCm prompt | Vulkan prompt | Vulkan vs ROCm |
|---|---|---|---|---|---|---|
| smollm2-1.7b short | 205.13 | 257.21 | +25.4 % | 6335.53 | 3610.63 | -43.0 % |
| olmo3-7b short | 101.33 | 105.9 | +4.5 % | 1203.12 | 1001.54 | -16.8 % |
| olmo3-7b long | 88.81 | 102.42 | +15.3 % | 2463.84 | 2392.88 | -2.9 % |
| qwen3.5-9b short | 82.74 | 85.17 | +2.9 % | 645.55 | 501.61 | -22.3 % |
| gemma3-12b short | 59.91 | 65.01 | +8.5 % | 451.22 | 401.11 | -11.1 % |

## Notes

- All 13 tests are valid: every model was 100 % in VRAM, all layers were offloaded (25/25, 33/33, 49/49), no other process used GPU VRAM, and no measured run was an outlier (> 10 % from the median).
- OLMo 3 7B now runs fully on the GPU: 101.3 tok/s generation with ROCm and 105.9 tok/s with Vulkan. This morning it dropped to about 6 tok/s because another local process occupied the VRAM and OLMo spilled to system RAM.
- Vulkan generates faster than ROCm in every comparison: +25 % on SmolLM2 1.7B, +4.5 % on OLMo 3 7B (short), +15 % on OLMo 3 7B (long), +3 % on Qwen3.5 9B, +8.5 % on Gemma 3 12B.
- ROCm processes prompts faster than Vulkan in every comparison: from 3 % (OLMo long) to 43 % (SmolLM2 short).
- Vulkan uses slightly less VRAM (for example OLMo 3: about 6.2 GB vs 6.5 GB).
- Long prompts lower generation speed a little (OLMo ROCm 101.3 -> 88.8 tok/s).
- Power: about 120-190 W average, peaks of 190-250 W. Maximum junction temperature 85 °C (Gemma 3 12B, long prompt, ROCm).
- Model sizes: SmolLM2 1.7B, OLMo 3 7B, Qwen3.5 9B (GGUF from AI Playground, registered in Ollama) and Gemma 3 12B (abliterated variant, local GGUF gemma-3-12b-it-abliterated.Q4_K_M, registered in Ollama as gemma3:12b-q4_K_M; not the official google/gemma-3-12b-it). Missing: about 3B (no ~3B model in the benchmark model store) and 14B (none downloaded).
- Backend switching follows the 25 Dec earlier local backend tests: ROCm with `OLLAMA_VULKAN=false ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0`; Vulkan with `OLLAMA_VULKAN=true ROCR_VISIBLE_DEVICES=-1 GGML_VK_VISIBLE_DEVICES=1`. Without `ROCR_VISIBLE_DEVICES=-1`, Ollama picks ROCm even with Vulkan enabled.

Prepared with help from Grok Bot. Not published.
