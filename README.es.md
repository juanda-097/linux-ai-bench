# linux-ai-bench

Suite abierta y reproducible de pruebas y reportes para **IA local en Linux**, en AMD (ROCm, Vulkan), Intel (SYCL, Vulkan) y NVIDIA (CUDA).

Autor: **Juan David Jaramillo Ortiz** · English: [README.md](README.md) · Para agentes y máquinas: [AGENTS.md](AGENTS.md) y [results/summary.json](results/summary.json)

> **Estado: preparado para publicar, todavía sin publicar.** Los resultados son de pruebas reales del 29 dic 2026 en una AMD Radeon RX 9070.

## Objetivo

Medir, documentar y compartir resultados repetibles de IA local en Linux. Los números públicos ayudan a quienes desarrollan los motores (Ollama, llama.cpp, ComfyUI) a mejorar el soporte de AMD e Intel, y permiten comparar backends de forma justa.

## Resumen de resultados (RX 9070 16 GB, gfx1201)

Equipo: Ryzen 5 9600X, 48 GB de RAM, PikaOS 4 (kernel 7.4.0-pikaos), Mesa 26.3.3 (RADV), ROCm 7.2 incluido en Ollama 0.40.18 (llama.cpp b13269). Pruebas de texto: 1 calentamiento + 3 medidas, medianas. Informes para leer: [ronda 2](results/ronda2/RESUMEN.es.md), [ronda 3](results/ronda3/RESUMEN.es.md), [ronda 4](results/ronda4/RESUMEN.es.md), [ronda 5](results/ronda5/README.md#español). Para máquinas: [results/summary.json](results/summary.json).

### Generación de texto, tokens/s (prompt corto)

| Modelo | ROCm | Vulkan | En VRAM |
| --- | ---: | ---: | --- |
| SmolLM2 1.7B Q8_0 | 205,1 | 257,2 | 100% |
| OLMo 3 7B Q4_K_M | 101,3 | 105,9 | 100% |
| Qwen3.5 9B Q4_K_M | 82,7 | 85,2 | 100% |
| Gemma 3 12B Q4_K_M (variante abliterated) | 59,9 | 65,0 | 100% |
| phi4 14B Q4_K_M | 53,9 | 60,5 | 100% |
| gpt-oss 20B MXFP4 (MoE) | 109,8 | 126,2 | 100% |
| Gemma 4 26B-A4B QAT (MoE) | 88,3 | 118,0 | 96,9% |
| Qwen3.6 35B-A3B Q4_K_M (MoE, más de 16 GB) | 56,3 | 62,3 | ~65% |
| Gemma 4 31B QAT (denso, más de 16 GB) | 8,2 | – | 44/61 capas en GPU |

Vulkan generó más rápido que ROCm en todas las comparaciones. El Gemma 3 12B es el GGUF abliterated `gemma-3-12b-it-abliterated.Q4_K_M`, no el google/gemma-3-12b-it oficial.

### Otras cargas

| Carga | Resultado |
| --- | --- |
| ComfyUI 0.46.3, SDXL base 1.0, 1024x1024, 25 pasos | 7,66 s/imagen, 4,43 it/s |
| Whisper large-v3-turbo (Transformers, ROCm), clips en español de Common Voice | 0,086 s/clip, ~61 veces tiempo real, WER 0,0 |
| Visión: Gemma 4 26B-A4B describe una imagen SFW de prueba | 0,54 s, nombró 4 de 5 objetos |
| Entrenamiento LoRA, SmolLM2-135M, PEFT, bf16 | 10,26 pasos/s, pico de ~4,3 GB de VRAM |
| OLMo 3 7B, prompt de 27k tokens | 54,5 tok/s ROCm, 58,5 tok/s Vulkan, salida coherente |
| Energía, julios de GPU por 1000 tokens generados | de 623 (SmolLM2, Vulkan) a 9567 (Gemma 4 31B parcialmente en CPU) |

Issues externos revisados en esta GPU: llama.cpp [#26663](https://github.com/ggml-org/llama.cpp/issues/26663), llama.cpp [#33246](https://github.com/ggml-org/llama.cpp/issues/33246) y Ollama [#17895](https://github.com/ollama/ollama/issues/17895). Ninguno se reprodujo en la RX 9070; ver [ronda 3](results/ronda3/RESUMEN.es.md).

### Prueba adicional: compresión de pesos sin pérdida

[AmaFloat 0.3.0 con Vulkan](results/amafloat-2026-12-29/RESUMEN.es.md) redujo entre un 26 % y un 28 % la VRAM que informa el motor, frente a BF16. Qwen3-8B en BF16 casi llenó la tarjeta y leyó un prompt de 400 tokens a 41,8 tok/s; comprimido, lo leyó a 430,7 tok/s. Prueba aparte con su propio método (promedios); ver [AmaFloat #48](https://github.com/AmaLS367/AmaFloat/issues/48).

## Qué mide

Velocidad de prompt y de generación (tokens/s), latencia, picos de VRAM y RAM, telemetría (potencia, temperaturas, relojes, uso de GPU, GTT) y energía (julios por 1000 tokens generados, `scripts/energy_report.py`).

## Inicio rápido

Los scripts de pruebas usan solo Python 3.9+ y su biblioteca estándar. Los motores y modelos se instalan aparte y no se redistribuyen aquí.

```bash
python3 scripts/collect_sysinfo.py
python3 scripts/run_bench.py --backend ollama --model gemma4:26b-a4b-it-qat --dry-run

export LINUX_AI_BENCH_MODELS=/ruta/a/modelos/ollama
python3 scripts/run_suite.py suites/ronda2.json --out results/mi-prueba
python3 scripts/check_results.py results/mi-prueba
```

| Script | Función |
| --- | --- |
| `scripts/run_bench.py` | Una prueba (Ollama o llama-bench) con telemetría |
| `scripts/run_suite.py` | Ejecuta una suite en secuencia y se detiene si otro proceso toma la GPU |
| `scripts/check_results.py` | Valida resultados y marca problemas |
| `scripts/bench_comfyui.py` | Prueba de imágenes SDXL en una instalación existente de ComfyUI |
| `scripts/bench_whisper.py` | Prueba de transcripción de voz |
| `scripts/bench_vision.py` | Prueba de visión con una imagen SFW generada |
| `scripts/bench_lora.py` | Prueba corta de entrenamiento LoRA (necesita torch y peft) |
| `scripts/energy_report.py` | Julios por 1000 tokens generados |

Privacidad: los resultados no incluyen nombres de equipo, usuarios, números de serie, IP ni MAC. Las carpetas personales se reemplazan por `~` y los demás procesos de GPU se etiquetan de forma genérica. Los logs de los motores no se publican.

## Licencias

- **Código:** GNU GPL versión 3 únicamente (`GPL-3.0-only`). Ver [LICENSE](LICENSE).
- **Datos y resultados:** [CC BY 4.0](DATA_LICENSE.md).
- Los motores y modelos externos conservan sus propias licencias.

## Ayuda de IA

Los scripts, las pruebas y los resúmenes se prepararon con ayuda de **Grok Bot** y fueron revisados por el autor, Juan David Jaramillo Ortiz.
