# Round 5 — 29 December 2026

Español abajo / [Español](#español).

## What was tested

Four checks of upstream issues on Linux. Detailed reports: [SUMMARY.md](SUMMARY.md) (English), [RESUMEN.es.md](RESUMEN.es.md) (Spanish). Machine-readable overview: [summary.json](summary.json).

| Test | Method | Result |
| --- | --- | --- |
| [ComfyUI #15914](https://github.com/Comfy-Org/ComfyUI/issues/15914) | Z-Image Turbo bf16, 1024x1024, 8 steps; one cold and three warm runs with the same seed, using the bf16 and fp32 VAE | Not reproduced: all images within each test were identical; none were black or flat |
| [ComfyUI #17436](https://github.com/Comfy-Org/ComfyUI/issues/17436) | SDXL base and Z-Image Turbo, fp32 VAE, MIOpen off versus on | MIOpen reduced median time by 1.60x (SDXL) and 1.41x (Z-Image); Z-Image times varied widely |
| [Ollama #16261](https://github.com/ollama/ollama/issues/16261) | Gemma 4 26B and 31B with partial offload on ROCm, context 2048 | No crash |
| [llama.cpp #33270](https://github.com/ggml-org/llama.cpp/issues/33270) | gpt-oss 20B and Gemma 4 26B-A4B on Vulkan, five repetitions | Comparison data only: different models from the issue; see the tables in [SUMMARY.md](SUMMARY.md) |

## Hardware and software

Hardware: AMD Radeon RX 9070 16 GB (gfx1201), AMD Ryzen 5 9600X, 48 GB RAM.

| Component | Recorded version |
| --- | --- |
| OS | PikaOS 4, Linux kernel 7.4.0-pikaos |
| Vulkan driver | Mesa 26.3.3 (RADV) |
| ComfyUI | 0.46.3 |
| PyTorch | 2.14.1+rocm7.2 (ROCm 7.2 bundled) |
| Ollama | 0.40.18 (ROCm 7.2 bundled) |
| llama.cpp | b13269, commit `467be7e23`, Vulkan build |

These are the versions recorded during the tests on 29 December 2026; no system update is recorded between the tests of this round.

## Files

- `comfyui-15914-*.json`: per-run timings, VRAM and image statistics, including the test with default caching.
- `comfyui-17436-miopen.json`: per-run and median results with MIOpen off and on.
- `llamacpp-33270-*.md`: llama-bench tables. The two `-perf.md` files are diagnostic runs with a performance logger, which slows the run; they are not used for the reported speeds.
- `ollama-16261/metrics.json`: loading, generation and timing data extracted from the Ollama responses.
- Engine logs, generated images and the discarded overlapping run are not published.

## How to reproduce

The scripts in [`scripts/ronda5/`](../../scripts/ronda5/) are portable, commented versions of the scripts used for these tests. Run them one at a time on Linux while the GPU is free; do not run two tests together. Each line below runs a complete script. New results go to `results/ronda5-repro/`, which is ignored by git, so the original results are not overwritten.

Install the same engine versions and models to compare directly:

- **ComfyUI** 0.46.3 in its own virtual environment, with:
  - `sd_xl_base_1.0.safetensors` in `ComfyUI/models/checkpoints/`
  - `z_image_turbo_bf16.safetensors` in `ComfyUI/models/diffusion_models/`
  - `qwen_3_4b.safetensors` in `ComfyUI/models/text_encoders/`
  - `ae.safetensors` in `ComfyUI/models/vae/`
- **llama.cpp** b13269 built with Vulkan (`cmake -B build -DGGML_VULKAN=ON`, then `cmake --build build --config Release`).
- **Ollama** 0.40.18.

Run the following block in one Bash shell from the root of this repository. Change every line marked `EDIT` to match your machine.

```bash
# EDIT: clone and enter this repository if you have not already done so.
# git clone https://github.com/juanda-097/linux-ai-bench.git
# cd linux-ai-bench

# Record the kernel and system information before running, so differences can be reported.
uname -r

# EDIT: folder containing your existing ComfyUI installation.
export COMFYUI_DIR="$HOME/ComfyUI"

# EDIT: PCI address of your GPU; list GPUs with: lspci -D | grep -i -E 'vga|3d'
# The original RX 9070 was 0000:03:00.0.
export GPU_PCI=0000:03:00.0

# EDIT: for NVIDIA, Intel or CPU, uncomment this line to leave device selection to ComfyUI.
# export GPU_VENDOR=other

# ComfyUI #15914: default bf16 VAE; caching disabled to force recomputation.
python3 scripts/ronda5/comfyui_15914.py default

# ComfyUI #15914: the same test with the fp32 VAE.
python3 scripts/ronda5/comfyui_15914.py fp32vae

# ComfyUI #15914: control run with ComfyUI's default caching.
python3 scripts/ronda5/comfyui_15914.py cached

# ComfyUI #17436: MIOpen off versus on (AMD ROCm).
python3 scripts/ronda5/comfyui_17436.py

# EDIT: folder where Ollama stores its models.
export OLLAMA_MODELS="$HOME/.ollama/models"

# The next tests need these models in that store (several GB):
# gemma4:26b, gemma4:31b-it-qat, gpt-oss:20b and gemma4:26b-a4b-it-qat.

# Ollama #16261: three fresh loads of Gemma 4 26B and one of Gemma 4 31B on AMD ROCm.
bash scripts/ronda5/ollama_16261.sh

# EDIT: path to the llama-bench binary of your Vulkan build.
export LLAMA_BENCH="$HOME/llama.cpp/build/bin/llama-bench"

# Check which device number belongs to your GPU.
# (Use the llama-cli binary from the same build as llama-bench.)
"$(dirname "$LLAMA_BENCH")/llama-cli" --list-devices

# EDIT: Vulkan device of the GPU you want to test; Vulkan1 was the RX 9070 originally.
export LLAMA_DEV=Vulkan1

# llama.cpp #33270: flash attention with an 8-bit cache, then default settings.
bash scripts/ronda5/llamacpp_33270.sh
```

All scripts work from any current directory; the paths above assume the repository root. Other options, including direct GGUF paths and another GPU index, are documented at the top of each script.

Differences between the published scripts and the original runs: the published scripts use temporary working folders and separate output folders, and the optional Qwen 3.6 load test runs only if `QWEN_GGUF` is set. The Ollama script uses a neutral prompt about a mountain lake instead of the original river prompt; its context size, generation limit and sampling settings are unchanged. The published scripts were checked for syntax and with simulated engines; they were not rerun on the GPU before publication.

Data: [CC BY 4.0](../../DATA_LICENSE.md). Scripts: [GPL-3.0-only](../../LICENSE).

---

## Español

### Qué se probó

Cuatro comprobaciones de incidencias (issues) de proyectos externos en Linux. Informes detallados: [RESUMEN.es.md](RESUMEN.es.md) (español), [SUMMARY.md](SUMMARY.md) (inglés). Resumen legible por máquinas: [summary.json](summary.json).

| Prueba | Método | Resultado |
| --- | --- | --- |
| [ComfyUI #15914](https://github.com/Comfy-Org/ComfyUI/issues/15914) | Z-Image Turbo bf16, 1024x1024, 8 pasos; una ejecución en frío y tres en caliente con la misma semilla (seed), con VAE bf16 y fp32 | No se reprodujo: todas las imágenes de cada prueba fueron idénticas; ninguna salió negra ni plana |
| [ComfyUI #17436](https://github.com/Comfy-Org/ComfyUI/issues/17436) | SDXL base y Z-Image Turbo, VAE fp32, MIOpen desactivado y activado | MIOpen aceleró el tiempo mediano 1,60 veces (SDXL) y 1,41 veces (Z-Image); los tiempos de Z-Image variaron mucho |
| [Ollama #16261](https://github.com/ollama/ollama/issues/16261) | Gemma 4 26B y 31B con descarga parcial (partial offload) en ROCm, contexto 2048 | Sin fallos |
| [llama.cpp #33270](https://github.com/ggml-org/llama.cpp/issues/33270) | gpt-oss 20B y Gemma 4 26B-A4B en Vulkan, cinco repeticiones | Solo datos de comparación: modelos distintos del de la incidencia; ver las tablas de [RESUMEN.es.md](RESUMEN.es.md) |

### Hardware y software

Hardware: AMD Radeon RX 9070 de 16 GB (gfx1201), AMD Ryzen 5 9600X y 48 GB de RAM.

| Componente | Versión registrada |
| --- | --- |
| Sistema operativo | PikaOS 4, kernel de Linux 7.4.0-pikaos |
| Controlador Vulkan | Mesa 26.3.3 (RADV) |
| ComfyUI | 0.46.3 |
| PyTorch | 2.14.1+rocm7.2 (incluye ROCm 7.2) |
| Ollama | 0.40.18 (incluye ROCm 7.2) |
| llama.cpp | b13269, commit `467be7e23`, compilación con Vulkan |

Estas son las versiones registradas durante las pruebas del 29 de diciembre de 2026; no consta ninguna actualización del sistema entre las pruebas de esta ronda.

### Archivos

- `comfyui-15914-*.json`: tiempos, memoria de vídeo (VRAM) y estadísticas de imagen de cada ejecución, incluida la prueba con la caché predeterminada.
- `comfyui-17436-miopen.json`: resultados por ejecución y medianas con MIOpen desactivado y activado.
- `llamacpp-33270-*.md`: tablas de llama-bench. Los dos archivos `-perf.md` son ejecuciones de diagnóstico con un registrador de rendimiento que ralentiza la prueba; no se usan para las velocidades publicadas.
- `ollama-16261/metrics.json`: datos de carga, generación y tiempos extraídos de las respuestas de Ollama.
- No se publican los registros de los motores, las imágenes generadas ni la ejecución superpuesta que se descartó.

### Cómo reproducir las pruebas

Los scripts de [`scripts/ronda5/`](../../scripts/ronda5/) son versiones portátiles y comentadas de los que se usaron en estas pruebas. Ejecútalos de uno en uno en Linux, con la GPU libre; no ejecutes dos pruebas a la vez. Cada línea del bloque anterior ejecuta un script completo. Los resultados nuevos se guardan en `results/ronda5-repro/`, carpeta que git ignora, por lo que no se sobrescriben los originales.

Para comparar directamente, instala las mismas versiones de los motores y los mismos modelos, en las carpetas indicadas en la sección en inglés: ComfyUI 0.46.3, llama.cpp b13269 compilado con Vulkan y Ollama 0.40.18.

Ejecuta el bloque de la sección [How to reproduce](#how-to-reproduce) en una misma sesión de Bash desde la raíz del repositorio, cambiando cada línea marcada como `EDIT` según tu equipo:

1. `uname -r` muestra el kernel actual.
2. `COMFYUI_DIR` indica dónde está ComfyUI y `GPU_PCI` identifica la GPU. Puedes buscar esa dirección con `lspci -D | grep -i -E 'vga|3d'`. En NVIDIA, Intel o CPU, activa `GPU_VENDOR=other`.
3. Los comandos de `comfyui_15914.py` prueban el VAE predeterminado, el VAE fp32 y la caché predeterminada. `comfyui_17436.py` compara MIOpen desactivado y activado en AMD ROCm.
4. `OLLAMA_MODELS` indica el almacén de modelos de Ollama. Antes de empezar, descarga los modelos `gemma4:26b`, `gemma4:31b-it-qat`, `gpt-oss:20b` y `gemma4:26b-a4b-it-qat` en ese almacén. Después, `ollama_16261.sh` carga tres veces Gemma 4 26B y una vez Gemma 4 31B.
5. `LLAMA_BENCH` indica la ruta de llama-bench. Comprueba el número de dispositivo con `llama-cli --list-devices` de la misma compilación, ajusta `LLAMA_DEV` y ejecuta `llamacpp_33270.sh`.

Las demás opciones, como usar archivos GGUF directamente o elegir otro índice de GPU, están documentadas al inicio de cada script.

Diferencias respecto a las pruebas originales: los scripts publicados usan carpetas de trabajo temporales y guardan los resultados por separado, y la prueba opcional de carga de Qwen 3.6 solo se ejecuta si se define `QWEN_GGUF`. El script de Ollama usa una instrucción neutra sobre un lago de montaña en lugar de la instrucción original sobre un río; el contexto, el límite de generación y el muestreo no cambian. Se comprobó la sintaxis de los scripts publicados y se hicieron pruebas con motores simulados; no se volvieron a ejecutar en la GPU antes de publicarlos.

Datos: [CC BY 4.0](../../DATA_LICENSE.md). Scripts: [GPL-3.0-only](../../LICENSE).

_Written with Grok Bot._
