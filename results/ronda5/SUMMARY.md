# Round 5: open AMD issues on the RX 9070 (Dec 29, 2026)

Four tests of upstream issues. ComfyUI install not modified; outputs went to temporary folders. See [README.md](README.md) for hardware, software versions and reproduction steps.

An idle local model server held GPU memory (about 4266 MiB resident, 4263 MiB purgeable). Its compute time did not change during the tests, so no run was retried for that reason.

## ComfyUI #15914: Z-Image Turbo bf16, cold vs warm

Setup: split loaders (z_image_turbo_bf16, qwen_3_4b, ae), 1024x1024, 8 steps, cfg 1.0, res_multistep/simple, seed 42, same prompt every run, --cache-none so warm runs recompute. ComfyUI 0.46.3, torch 2.14.1+rocm7.2.

| VAE | cold | warm 0 | warm 1 | warm 2 | outputs |
|---|---:|---:|---:|---:|---|
| bf16 (default) | 17.03 s | 11.23 s | 10.38 s | 10.58 s | all 4 identical pixel hash, std 72.1, not black |
| fp32 (--fp32-vae) | 39.45 s | 38.13 s | 38.22 s | 38.34 s | all 4 identical, std 71.9, not black; tiled VAE fallback after OOM |

Not reproduced: warm reruns gave the same image as the cold run. PNG files cannot hold NaN, so a non-finite decode would show as black or flat pixels; none did. With default caching, identical reruns returned the cached image in about 0.2 s.

## ComfyUI #17436: MIOpen off vs on

Each setting in a fresh server, --fp32-vae, 1 warmup + 3 timed prompts (seeds 43-45). Median of server "Prompt executed".

| Model | MIOpen off | MIOpen on | Speedup | Peak VRAM off -> on |
|---|---:|---:|---:|---|
| SDXL base, 1024x1024, 25 steps | 12.66 s (4.26 it/s) | 7.89 s (4.46 it/s) | 1.60x | 16281 -> 7950 MiB |
| Z-Image Turbo, 1024x1024, 8 steps | 52.17 s (1.37 it/s) | 37.09 s (1.37 it/s) | 1.41x | 16292 -> 14017 MiB |

Sampling speed barely changes; the time and VRAM differences come from outside sampling (VAE decode and memory use). Z-Image timed runs varied widely (off 48.2-66.9 s, on 17.3-59.0 s), so treat its median with care. With MIOpen off, the Z-Image warmup hit a VAE decode OOM and used tiled decode. A first attempt overlapped with a duplicate run and was discarded.

## Ollama #16261: partial offload on ROCm

Ollama 0.40.18, ROCm, Vulkan disabled, gemma4:26b Q4_K_M, num_ctx 2048, 3 fresh loads.

No segfault. All 3 runs loaded and generated (68.6, 69.3, 68.2 tok/s). The log shows 31/31 layers on GPU, with MoE expert tensors partly in CPU_Mapped buffers (about 4.3 GiB) and a 13003 MiB ROCm0 model buffer. gemma4:31b-it-qat (45/61 layers on GPU) also ran without crashing, 8.18 tok/s. The "signal: killed" lines are the normal unload after keep_alive 0. Metrics are in [ollama-16261/metrics.json](ollama-16261/metrics.json); engine logs are not published.

## llama.cpp #33270: MoE decode on Vulkan/RADV

llama.cpp b13269, RX 9070 (RADV GFX1201, Mesa 26.3.3), all layers on GPU, 5 repetitions.

| Model | pp512 tok/s | tg128 tok/s (fa on, KV q8_0) | tg128 tok/s (defaults) |
|---|---:|---:|---:|
| gpt-oss 20B | 4807.44 ± 423.65 | 141.56 ± 0.51 | 131.56 ± 1.02 |
| Gemma 4 26B-A4B Q4_0 | 4461.38 ± 322.95 | 156.80 ± 1.24 | 165.27 ± 0.81 |

These are different models from the issue's Inkling-2-Mini, so they are comparison data, not a direct reproduction. qwen3.6:35b-a3b did not load in b13269 (metadata error), unrelated to the GPU. The performance logger slows the run, so diagnostic speeds are not used; its logs are not published.

Made with help from Grok Bot.
