# Ronda 2 de pruebas de GPU — RX 9070 (29 dic 2026)

Motor: Ollama 0.40.18. ROCm 7.2 (incluido) y Vulkan (RADV, Mesa 26.3.3), ambos en la RX 9070 (0000:03:00.0).
Cada prueba: 1 calentamiento + 3 medidas, 128 tokens generados, contexto 4096, temperatura 0, semilla 42. Medianas de las medidas.
El prompt empieza con un número de corrida para que la caché de prompts de Ollama no lo reutilice. Prompt corto: 31-60 tokens. Prompt largo: 1246-1322 tokens.

La GPU estaba libre antes de cada prueba (57 MiB de VRAM en uso). Otro llama-server local estaba inactivo y solo tenía unos 4 MiB de VRAM (su memoria estaba en GTT/RAM del sistema). No tomó VRAM durante la suite.

## Resultados

| Prueba | Modelo | Backend | Prompt (tokens) | Gen tok/s | Prompt tok/s | Carga ms | 1er token ms | Modelo en VRAM | Potencia GPU prom/máx W | Temp. junction máx °C | Válida |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01-smollm2-1.7b-rocm-short | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | rocm | short (52) | 205.13 | 6335.53 | 915.31 | 10.13 | 100% | 124.7 / 190.0 | 61.0 | sí |
| 02-smollm2-1.7b-rocm-long | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | rocm | long (1318) | 193.04 | 9595.89 | 640.51 | 137.92 | 100% | 127.5 / 189.0 | 63.0 | sí |
| 03-olmo3-7b-rocm-short | olmo-3:7b-instruct (7.3B, Q4_K_M) | rocm | short (60) | 101.33 | 1203.12 | 1395.35 | 48.92 | 100% | 174.0 / 220.0 | 72.0 | sí |
| 04-olmo3-7b-rocm-long | olmo-3:7b-instruct (7.3B, Q4_K_M) | rocm | long (1322) | 88.81 | 2463.84 | 903.78 | 536.4 | 100% | 167.9 / 225.0 | 78.0 | sí |
| 05-qwen3.5-9b-rocm-short | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | rocm | short (34) | 82.74 | 645.55 | 1667.51 | 49.99 | 100% | 178.8 / 221.0 | 77.0 | sí |
| 06-qwen3.5-9b-rocm-long | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | rocm | long (1265) | 81.83 | 2968.89 | 1171.7 | 425.84 | 100% | 184.3 / 221.0 | 84.0 | sí |
| 07-gemma3-12b-rocm-short | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | rocm | short (31) | 59.91 | 451.22 | 2201.72 | 67.0 | 100% | 187.2 / 236.0 | 81.0 | sí |
| 08-gemma3-12b-rocm-long | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | rocm | long (1247) | 57.55 | 1776.5 | 1416.41 | 702.04 | 100% | 174.9 / 231.0 | 85.0 | sí |
| 09-smollm2-1.7b-vulkan-short | smollm2:1.7b-instruct-q8_0 (1.7B, Q8_0) | vulkan | short (52) | 257.21 | 3610.63 | 585.27 | 15.14 | 100% | 120.5 / 213.0 | 73.0 | sí |
| 10-olmo3-7b-vulkan-short | olmo-3:7b-instruct (7.3B, Q4_K_M) | vulkan | short (60) | 105.9 | 1001.54 | 1096.14 | 58.57 | 100% | 167.4 / 225.0 | 76.0 | sí |
| 11-olmo3-7b-vulkan-long | olmo-3:7b-instruct (7.3B, Q4_K_M) | vulkan | long (1322) | 102.42 | 2392.88 | 838.08 | 552.31 | 100% | 161.7 / 251.0 | 79.0 | sí |
| 12-qwen3.5-9b-vulkan-short | qwen3.5:9b-q4_K_M (9.0B, Q4_K_M) | vulkan | short (34) | 85.17 | 501.61 | 1613.43 | 64.18 | 100% | 168.3 / 225.0 | 77.0 | sí |
| 13-gemma3-12b-vulkan-short | gemma3:12b-q4_K_M, abliterated (11.8B, Q4_K_M) | vulkan | short (31) | 65.01 | 401.11 | 1631.29 | 75.43 | 100% | 186.0 / 231.0 | 78.0 | sí |

## ROCm vs Vulkan (mismo modelo)

| Modelo / prompt | Gen ROCm | Gen Vulkan | Vulkan vs ROCm | Prompt ROCm | Prompt Vulkan | Vulkan vs ROCm |
|---|---|---|---|---|---|---|
| smollm2-1.7b short | 205.13 | 257.21 | +25.4 % | 6335.53 | 3610.63 | -43.0 % |
| olmo3-7b short | 101.33 | 105.9 | +4.5 % | 1203.12 | 1001.54 | -16.8 % |
| olmo3-7b long | 88.81 | 102.42 | +15.3 % | 2463.84 | 2392.88 | -2.9 % |
| qwen3.5-9b short | 82.74 | 85.17 | +2.9 % | 645.55 | 501.61 | -22.3 % |
| gemma3-12b short | 59.91 | 65.01 | +8.5 % | 451.22 | 401.11 | -11.1 % |

## Notas

- Las 13 pruebas son válidas: todos los modelos quedaron 100 % en VRAM, todas las capas se subieron a la GPU (25/25, 33/33, 49/49), ningún otro proceso usó VRAM y ninguna medida fue atípica (más de 10 % de la mediana).
- OLMo 3 7B ahora corre completo en la GPU: 101,3 tok/s generando con ROCm y 105,9 tok/s con Vulkan. Esta mañana bajó a unos 6 tok/s porque otro proceso local ocupaba la VRAM y OLMo se fue a la RAM del sistema.
- Vulkan genera más rápido que ROCm en todas las comparaciones: +25 % en SmolLM2 1.7B, +4,5 % en OLMo 3 7B (corto), +15 % en OLMo 3 7B (largo), +3 % en Qwen3.5 9B y +8,5 % en Gemma 3 12B.
- ROCm procesa el prompt más rápido que Vulkan en todas las comparaciones: desde 3 % (OLMo largo) hasta 43 % (SmolLM2 corto).
- Vulkan usa un poco menos de VRAM (por ejemplo OLMo 3: unos 6,2 GB frente a 6,5 GB).
- Con prompt largo la generación baja un poco (OLMo ROCm 101,3 -> 88,8 tok/s).
- Potencia: unos 120-190 W de promedio, picos de 190-250 W. Temperatura junction máxima 85 °C (Gemma 3 12B, prompt largo, ROCm).
- Tamaños: SmolLM2 1.7B, OLMo 3 7B, Qwen3.5 9B (GGUF de AI Playground, registrado en Ollama) y Gemma 3 12B (variante abliterated, GGUF local gemma-3-12b-it-abliterated.Q4_K_M, registrado en Ollama como gemma3:12b-q4_K_M; no es el google/gemma-3-12b-it oficial). Faltan: unos 3B (no había un modelo de unos 3B en el almacén de pruebas) y 14B (no hay ninguno descargado).
- El cambio de backend sigue las pruebas locales anteriores de backends: ROCm con `OLLAMA_VULKAN=false ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0`; Vulkan con `OLLAMA_VULKAN=true ROCR_VISIBLE_DEVICES=-1 GGML_VK_VISIBLE_DEVICES=1`. Sin `ROCR_VISIBLE_DEVICES=-1`, Ollama escoge ROCm aunque Vulkan esté activado.

Hecho con ayuda de Grok Bot. Sin publicar.
