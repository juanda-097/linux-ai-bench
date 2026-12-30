# Ronda 5: issues abiertos de AMD en la RX 9070 (29 dic 2026)

Cuatro pruebas de incidencias externas. No se modificó la instalación de ComfyUI; las salidas fueron a carpetas temporales. El hardware, las versiones del software y los pasos para reproducirlas están en [README.md](README.md#español).

Un servidor local de modelos, inactivo, tenía memoria de GPU ocupada (unos 4266 MiB residentes, 4263 MiB purgables). Su tiempo de cómputo no cambió durante las pruebas, así que no hubo que repetir ninguna por esa causa.

## ComfyUI #15914: Z-Image Turbo bf16, en frío y en caliente

Configuración: cargadores separados (z_image_turbo_bf16, qwen_3_4b, ae), 1024x1024, 8 pasos, cfg 1.0, res_multistep/simple, seed 42, mismo prompt siempre, --cache-none para que las pasadas en caliente recalculen. ComfyUI 0.46.3, torch 2.14.1+rocm7.2.

| VAE | frío | caliente 0 | caliente 1 | caliente 2 | salidas |
|---|---:|---:|---:|---:|---|
| bf16 (por defecto) | 17,03 s | 11,23 s | 10,38 s | 10,58 s | las 4 con el mismo hash de píxeles, std 72,1, no negras |
| fp32 (--fp32-vae) | 39,45 s | 38,13 s | 38,22 s | 38,34 s | las 4 idénticas, std 71,9, no negras; VAE en mosaicos tras falta de memoria |

No se reprodujo: las pasadas en caliente dieron la misma imagen que la fría. Un PNG no puede guardar NaN, así que una decodificación no finita se vería como píxeles negros o planos; no ocurrió. Con la caché por defecto, repetir el mismo prompt devolvió la imagen guardada en unos 0,2 s.

## ComfyUI #17436: MIOpen apagado vs encendido

Cada ajuste en un servidor nuevo, --fp32-vae, 1 calentamiento + 3 prompts medidos (seeds 43-45). Mediana del "Prompt executed" del servidor.

| Modelo | MIOpen apagado | MIOpen encendido | Mejora | VRAM pico apagado -> encendido |
|---|---:|---:|---:|---|
| SDXL base, 1024x1024, 25 pasos | 12,66 s (4,26 it/s) | 7,89 s (4,46 it/s) | 1,60x | 16281 -> 7950 MiB |
| Z-Image Turbo, 1024x1024, 8 pasos | 52,17 s (1,37 it/s) | 37,09 s (1,37 it/s) | 1,41x | 16292 -> 14017 MiB |

La velocidad de muestreo casi no cambia; la diferencia de tiempo y VRAM viene de fuera del muestreo (decodificación VAE y uso de memoria). En Z-Image los tiempos variaron mucho (apagado 48,2-66,9 s, encendido 17,3-59,0 s), así que su mediana hay que tomarla con cuidado. Con MIOpen apagado, el calentamiento de Z-Image tuvo falta de memoria en el VAE y usó decodificación en mosaicos. Un primer intento se solapó con una ejecución duplicada y se descartó.

## Ollama #16261: offload parcial en ROCm

Ollama 0.40.18, ROCm, Vulkan desactivado, gemma4:26b Q4_K_M, num_ctx 2048, 3 cargas nuevas.

Sin segfault. Las 3 cargas funcionaron y generaron (68,6, 69,3 y 68,2 tok/s). El log muestra 31/31 capas en GPU, con parte de los expertos MoE en buffers CPU_Mapped (unos 4,3 GiB) y 13003 MiB de modelo en ROCm0. gemma4:31b-it-qat (45/61 capas en GPU) también funcionó sin fallar, a 8,18 tok/s. Las líneas "signal: killed" son la descarga normal tras keep_alive 0. Las métricas están en [ollama-16261/metrics.json](ollama-16261/metrics.json); los registros de los motores no se publican.

## llama.cpp #33270: decodificación MoE en Vulkan/RADV

llama.cpp b13269, RX 9070 (RADV GFX1201, Mesa 26.3.3), todas las capas en GPU, 5 repeticiones.

| Modelo | pp512 tok/s | tg128 tok/s (fa on, KV q8_0) | tg128 tok/s (por defecto) |
|---|---:|---:|---:|
| gpt-oss 20B | 4807,44 ± 423,65 | 141,56 ± 0,51 | 131,56 ± 1,02 |
| Gemma 4 26B-A4B Q4_0 | 4461,38 ± 322,95 | 156,80 ± 1,24 | 165,27 ± 0,81 |

Son modelos distintos al Inkling-2-Mini del issue, así que sirven como comparación, no como reproducción directa. qwen3.6:35b-a3b no cargó en b13269 (error de metadatos), sin relación con la GPU. El registrador de rendimiento ralentiza la prueba, así que no se usan sus velocidades; sus registros no se publican.

Hecho con ayuda de Grok Bot.
