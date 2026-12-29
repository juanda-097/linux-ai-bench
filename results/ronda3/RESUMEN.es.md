# Ronda 3 — RX 9070 (29 dic 2026)

Motor: Ollama 0.40.18, ROCm 7.2 y Vulkan (RADV, Mesa 26.3.3), en la RX 9070. Cada prueba de texto: 1 calentamiento + 3 medidas, hasta 128 tokens, temperatura por defecto del modelo. Medianas. El prompt cambia de número en cada corrida para evitar la caché.

Modelos nuevos, guardados en un almacén de modelos local: phi4:14b (14.7B, Q4_K_M, MIT, 9.1 GB) y gpt-oss:20b (MoE 20.9B, MXFP4, 13 GB). gpt-oss se probó con razonamiento bajo (think=low).

## Texto: 14B denso y MoE

| Prueba | Backend | Prompt (tokens) | Gen tok/s | Prompt tok/s | En VRAM | VRAM pico MiB |
|---|---|---|---|---|---|---|
| phi4:14b | ROCm | corto (32) | 53.93 | 1063.65 | 100% | 9667 |
| phi4:14b | ROCm | largo (1294) | 52.82 | 1810.26 | 100% | 9668 |
| phi4:14b | Vulkan | corto (32) | 60.48 | 574.54 | 100% | 9388 |
| phi4:14b | Vulkan | largo (1294) | 59.14 | 1693.46 | 100% | 9425 |
| gpt-oss:20b | ROCm | corto (89) | 109.81 | 1152.07 | 100% | 12663 |
| gpt-oss:20b | ROCm | largo (1319) | 107.71 | 2301.00 | 100% | 12659 |
| gpt-oss:20b | Vulkan | corto (89) | 126.20 | 1042.91 | 100% | 12339 |
| gpt-oss:20b | Vulkan | largo (1319) | 126.75 | 4006.35 | 100% | 12359 |

Las 8 pruebas salieron válidas. Vulkan genera más rápido (+12% en phi4, +15% en gpt-oss). ROCm procesa el prompt corto más rápido; en el prompt largo de gpt-oss, Vulkan fue claramente más rápido (4006 vs 2301 tok/s). Las respuestas fueron coherentes en los dos backends.

## ComfyUI, SDXL base 1.0

ComfyUI 0.46.3, torch 2.14.1+rocm7.2, RX 9070 (gfx1201), 1024x1024, 25 pasos, cfg 7, euler/normal, fp32 VAE, puerto 8199. 1 calentamiento + 4 imágenes, con una semilla distinta en cada imagen (42 a 46).

- Mediana: 7.66 s por imagen, 4.43 it/s.
- Primera imagen, con carga del modelo: 11.8 s.
- VRAM pico: 7975 MiB. Potencia media 187 W, máxima 248 W. Junction máxima 84 °C.
- Las 4 imágenes salieron bien (no negras).
- Las imágenes temporales se borraron y ComfyUI se detuvo. No se modificó la instalación.

El primer intento se descartó: con la misma semilla, ComfyUI reutilizó el resultado en caché (0.105 s por imagen). El script ahora cambia la semilla en cada imagen.

## Modelos con problemas conocidos en AMD

| Modelo | Issue | Resultado en la RX 9070 |
|---|---|---|
| gemma4:26b-a4b-it-qat | llama.cpp #33246: regresión de Vulkan con Gemma 4 QAT (cerrado, corregido en PR #29791) | No se reproduce. Vulkan generó más rápido que ROCm: 118.0 vs 88.3 tok/s en corto, 118.7 vs 86.8 en largo. Respuestas coherentes. El modelo quedó 96.9% en VRAM. |
| phi4:14b (embedding 5120) | llama.cpp #26663: Vulkan lento al generar en gfx1201 con hidden_size >= 4096 | No se reproduce. Vulkan fue un 12% más rápido que ROCm al generar. |
| olmo-3:7b, contexto largo | ollama #17895: ROCm da salida incorrecta por encima de ~4k tokens en gfx1151 (reportado como corregido desde 0.34.2) | No se reproduce en gfx1201 con 0.40.18. Los resúmenes fueron coherentes con 3.2k, 13.5k y 26.9k tokens, en ROCm y en Vulkan. |
| Gemma 4 12B | ollama #17498: salida corrupta con ROCm en gfx1151 hacia 1200 tokens de prompt | No probado: ese modelo no está descargado y el fallo se reportó en otra GPU (gfx1151). |

### Contexto largo, OLMo 3 7B

| Backend | Tokens del prompt | Contexto | Gen tok/s | Prompt tok/s | VRAM pico MiB |
|---|---|---|---|---|---|
| ROCm | 3216 | 8192 | 79.57 | 2219.64 | 7570 |
| ROCm | 13486 | 20480 | 64.24 | 1808.30 | 8822 |
| ROCm | 26916 | 36864 | 54.53 | 1534.56 | 10887 |
| Vulkan | 3216 | 8192 | 90.97 | 2715.12 | 7351 |
| Vulkan | 13486 | 20480 | 71.39 | 3015.96 | 8587 |
| Vulkan | 26916 | 36864 | 58.48 | 2984.19 | 10643 |

## Incidencias

- A las 13:40 (hora de Bogotá), otro llama-server local cargó su modelo durante la primera prueba de contexto de OLMo (ctx4k, ROCm). Esa prueba se descartó (no se incluye aquí) y la suite se detuvo, como estaba previsto.
- Ese proceso entró en reposo a las 13:45. Seguía marcando unos 4254 MiB de VRAM residente, pero esa memoria era liberable (drm-purgeable-vram) y el uso real de VRAM era de unos 70 MiB. Se ajustó run_bench.py para contar solo la VRAM residente no liberable. Después se repitió ctx4k y se completaron las demás pruebas de contexto, sin interferencias.

## Cómo podrías ayudar (nada publicado)

- phi4 y gpt-oss: publicar estos números de la RX 9070 (gfx1201) como punto de datos en una discusión de rendimiento de Ollama o de llama.cpp, indicando versión, backend y driver.
- #26663 y #33246: comentar que en gfx1201 con Ollama 0.40.18 / llama.cpp b13269 no se reproduce, con la tabla ROCm vs Vulkan. Sirve para confirmar que la corrección sigue vigente.
- #17895: aportar que en gfx1201 con Ollama 0.40.18 la salida de OLMo 3 7B es correcta hasta 27k tokens.
- ComfyUI: documentar que SDXL base con fp32 VAE funciona en la RX 9070, a unos 4.4 it/s, y que repetir la misma semilla da tiempos falsos por la caché.
- Antes de publicar cualquier cosa con tu nombre, hace falta tu aprobación.

Hecho con ayuda de Grok Bot.
