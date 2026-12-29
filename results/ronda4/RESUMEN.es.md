# Ronda 4 — RX 9070 (29 dic 2026)

Cinco pruebas aprobadas por Juan David. Nada publicado. Los modelos y entornos nuevos están en carpetas locales fuera del repositorio.

## 1. Transcripción de voz: Whisper large-v3-turbo

- Motor: Transformers 5.24.1 con torch 2.14.1+rocm7.2, en la RX 9070. No se usó whisper.cpp: no hay cmake del sistema, ni hipcc, ni cabeceras de Vulkan. Se usó el Python de ComfyUI solo en lectura (PYTHONDONTWRITEBYTECODE=1).
- Audio: 6 clips en español de Mozilla Common Voice 17.0 (espejo fsicoli/common_voice_17_0, CC0), de 5 a 6 s cada uno. El primero fue de calentamiento.
- Resultado: mediana de 0.086 s por clip, unas 61 veces más rápido que tiempo real. WER medio 0.0 en los 5 clips medidos. Carga 0.85 s. VRAM pico 2386 MiB. Potencia media 92 W.
- Licencia del modelo: MIT.

## 2. Visión: Gemma 4 26B-A4B QAT describe una imagen

- Imagen sintética SFW dibujada con PIL: cielo, sol, dos montañas, lago, casa y árbol (results/ronda4/vision-test-scene.png).
- Ollama 0.40.18, ROCm, think=false, temperatura 0.
- Mediana: 0.544 s por descripción, 93.1 tok/s al generar. VRAM pico 15755 MiB. El modelo cargado quedó en 13938 de 14390 MiB en VRAM.
- Descripción: ilustración de un paisaje con cielo azul, dos montañas grises con pico blanco, una casa marrón, un árbol verde y un sol amarillo. Nombró 4 de los 5 objetos esperados; no mencionó el lago.
- El procesamiento del prompt bajó de 522 ms en el calentamiento a unos 41 ms después, probablemente por la caché de la imagen. La generación sí se repitió en cada corrida.

## 3. Modelo más grande que 16 GB

| Modelo | Backend | En VRAM | Gen tok/s | Prompt tok/s | Potencia media W |
|---|---|---|---|---|---|
| qwen3.6:35b-a3b Q4_K_M (MoE, 22.2 GB cargado) | ROCm, corto | 64.8% | 56.31 | 230.74 | 89 |
| qwen3.6:35b-a3b Q4_K_M | ROCm, largo | 64.8% | 55.52 | 1224.00 | 109 |
| qwen3.6:35b-a3b Q4_K_M | Vulkan, corto | 65.5% | 62.27 | 228.15 | 64 |
| gemma4:31b-it-qat (denso) | ROCm, corto | 97.0%, 44/61 capas en GPU | 8.15 | 39.56 | 76 |

- El MoE de 35B pierde poco al generar aunque un 35% esté fuera de la VRAM, porque solo activa unos 3B parámetros por token. Donde más se nota es en el prompt corto: 231 tok/s.
- El denso de 31B sí se desploma: 8.15 tok/s al generar y 39.6 tok/s de prompt, frente a 53.9 tok/s de phi4 14B y 59.9 tok/s de Gemma 3 12B (ROCm, corto, rondas 2 y 3). Es unas 7 veces más lento que phi4.
- Las respuestas fueron coherentes.

## 4. Eficiencia energética

Julios de la GPU por cada 1000 tokens generados, integrando las muestras de potencia. La ventana de generación se estima como los últimos eval_duration_ms de cada corrida. Bruto = toda la potencia de la GPU. Neto = potencia por encima de un reposo de 15 W. Detalle en energy.json.

| Prueba | Gen tok/s | W medios | J/1000 tokens bruto | Neto |
|---|---|---|---|---|
| SmolLM2 1.7B Vulkan corto | 257.2 | 160 | 623 | 566 |
| SmolLM2 1.7B ROCm corto | 205.1 | 157 | 751 | 679 |
| gpt-oss 20B Vulkan corto | 126.2 | 198 | 1566 | 1447 |
| Gemma 4 26B-A4B Vulkan corto | 118.0 | 147 | 1248 | 1121 |
| OLMo 3 7B Vulkan corto | 105.9 | 203 | 1887 | 1748 |
| gpt-oss 20B ROCm corto | 109.8 | 211 | 1920 | 1783 |
| Gemma 4 26B-A4B ROCm corto | 88.3 | 163 | 1818 | 1652 |
| Qwen3.5 9B ROCm corto | 82.7 | 210 | 2537 | 2356 |
| Gemma 3 12B ROCm corto | 59.9 | 215 | 3579 | 3331 |
| phi4 14B Vulkan corto | 60.5 | 213 | 3529 | 3281 |
| phi4 14B ROCm corto | 53.9 | 213 | 3942 | 3664 |
| Qwen3.6 35B-A3B Vulkan corto (parcial en RAM) | 62.3 | 71 | 1143 | 902 |
| Gemma 4 31B ROCm corto (parcial en CPU) | 8.15 | 78 | 9567 | 7728 |

- Vulkan gasta menos energía por token que ROCm en todos los modelos comparados.
- El MoE grande parcialmente en RAM consume poca potencia, pero el denso parcialmente en CPU es el peor: unos 9.6 kJ por 1000 tokens.

## 5. Entrenamiento LoRA corto

- SmolLM2-135M (Apache-2.0), PEFT 0.22.0, bf16, LoRA r=16 en q/k/v/o (1.84M parámetros entrenables, 1.35%). Batch 4 x 512 tokens, 5 pasos de calentamiento + 30 medidos.
- Entorno: paquete peft y accelerate en una carpeta de paquetes aparte, usando el torch del venv de ComfyUI solo en lectura. No se modificó el venv de ComfyUI.
- Resultado: 0.0975 s por paso, 10.26 pasos/s, 21006 tokens/s. La pérdida bajó de 0.448 a 0.276.
- VRAM: 3333 MiB asignados por torch, pico de 4306 MiB en sysfs. Potencia media 172 W, máxima 222 W. GPU: RX 9070.

## Cómo podrías ayudar (nada publicado)

- Whisper: publicar una nota o un resultado de velocidad de Whisper large-v3-turbo con Transformers en ROCm sobre gfx1201, con el WER en clips CC0 de Common Voice en español. También se podría probar whisper.cpp con Vulkan si se instalan cmake y las cabeceras de Vulkan.
- Visión: reportar que Gemma 4 26B-A4B describe bien imágenes en la RX 9070 con Ollama, y anotar que omitió el lago. Se puede repetir con fotos reales de dominio público.
- Modelos grandes: compartir la comparación MoE vs denso cuando no caben en 16 GB, útil para la documentación de Ollama sobre offload parcial.
- Energía: proponer añadir julios por 1000 tokens a linux-ai-bench y publicar la tabla.
- LoRA: medir también SmolLM2-360M o 1.7B y comparar con otros usuarios de ROCm en issues de PEFT o Transformers sobre gfx1201.
- Publicar cualquier cosa con tu nombre requiere tu aprobación.

Hecho con ayuda de Grok Bot.
