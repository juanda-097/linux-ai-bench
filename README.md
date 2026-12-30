# linux-ai-bench

Open, reproducible benchmark and reporting suite for **local AI on Linux**, across AMD (ROCm, Vulkan), Intel (SYCL, Vulkan) and NVIDIA (CUDA).

Author: **Juan David Jaramillo Ortiz** · Español: [README.es.md](README.es.md) · For agents and machines: [AGENTS.md](AGENTS.md) and [results/summary.json](results/summary.json)

> **Status: prepared for publication, not yet published.** Results below are from real runs on 29 Dec 2026 on an AMD Radeon RX 9070.

## Goal

Measure, document and share repeatable results for local AI on Linux. Public numbers help engine developers (Ollama, llama.cpp, ComfyUI) improve AMD and Intel support and let users compare backends fairly.

## Results overview (RX 9070 16 GB, gfx1201)

Machine: Ryzen 5 9600X, 48 GB RAM, PikaOS 4 (kernel 7.4.0-pikaos), Mesa 26.3.3 (RADV), ROCm 7.2 bundled with Ollama 0.40.18 (llama.cpp b13269). Text tests: 1 warmup + 3 measured runs, medians. Human-readable reports: [round 2](results/ronda2/SUMMARY.md), [round 3](results/ronda3/SUMMARY.md), [round 4](results/ronda4/SUMMARY.md), [round 5](results/ronda5/README.md). Machine-readable: [results/summary.json](results/summary.json).

### Text generation, tokens/s (short prompt)

| Model | ROCm | Vulkan | In VRAM |
| --- | ---: | ---: | --- |
| SmolLM2 1.7B Q8_0 | 205.1 | 257.2 | 100% |
| OLMo 3 7B Q4_K_M | 101.3 | 105.9 | 100% |
| Qwen3.5 9B Q4_K_M | 82.7 | 85.2 | 100% |
| Gemma 3 12B Q4_K_M (abliterated variant) | 59.9 | 65.0 | 100% |
| phi4 14B Q4_K_M | 53.9 | 60.5 | 100% |
| gpt-oss 20B MXFP4 (MoE) | 109.8 | 126.2 | 100% |
| Gemma 4 26B-A4B QAT (MoE) | 88.3 | 118.0 | 96.9% |
| Qwen3.6 35B-A3B Q4_K_M (MoE, larger than 16 GB) | 56.3 | 62.3 | ~65% |
| Gemma 4 31B QAT (dense, larger than 16 GB) | 8.2 | – | 44/61 layers on GPU |

Vulkan generated faster than ROCm in every comparison. The Gemma 3 12B is the abliterated GGUF `gemma-3-12b-it-abliterated.Q4_K_M`, not the official google/gemma-3-12b-it.

### Other workloads

| Workload | Result |
| --- | --- |
| ComfyUI 0.46.3, SDXL base 1.0, 1024x1024, 25 steps | 7.66 s/image, 4.43 it/s |
| Whisper large-v3-turbo (Transformers, ROCm), Spanish Common Voice clips | 0.086 s/clip, ~61x realtime, WER 0.0 |
| Vision: Gemma 4 26B-A4B describes a SFW test image | 0.54 s, 4 of 5 objects named |
| LoRA training, SmolLM2-135M, PEFT, bf16 | 10.26 steps/s, peak ~4.3 GB VRAM |
| OLMo 3 7B, 27k-token prompt | 54.5 tok/s ROCm, 58.5 tok/s Vulkan, coherent output |
| Energy, GPU joules per 1000 generated tokens | 623 (SmolLM2, Vulkan) to 9567 (Gemma 4 31B partly on CPU) |

Upstream issues checked on this GPU: llama.cpp [#26663](https://github.com/ggml-org/llama.cpp/issues/26663), llama.cpp [#33246](https://github.com/ggml-org/llama.cpp/issues/33246) and Ollama [#17895](https://github.com/ollama/ollama/issues/17895). None reproduced on the RX 9070; see [round 3](results/ronda3/SUMMARY.md).

### Round 5: additional AMD issue checks

[Round 5](results/ronda5/README.md) covers ComfyUI cold and warm image generation, MIOpen, Ollama partial offload and llama.cpp mixture-of-experts decoding, with commented reproduction scripts.

### Additional test: lossless weight compression

[AmaFloat 0.3.0 on Vulkan](results/amafloat-2026-12-29/SUMMARY.md) reduced VRAM reported by the engine by 26-28% versus BF16. Qwen3-8B with BF16 nearly filled the card and read a 400-token prompt at 41.8 tok/s; compressed, it read it at 430.7 tok/s. Separate test with its own method (means); see [AmaFloat #48](https://github.com/AmaLS367/AmaFloat/issues/48).

## What it measures

| Metric | Meaning |
| --- | --- |
| Prompt tokens/s | Speed of processing the input prompt |
| Generation tokens/s | Speed of generating output tokens |
| Latency | Time to first token (Ollama) or total test time (llama-bench) |
| VRAM / RAM peak | Highest GPU and system memory in use during a run |
| Telemetry | GPU power, temperatures, clocks, busy %, GTT |
| Energy | GPU joules per 1000 generated tokens (`scripts/energy_report.py`) |

## Quick start

The benchmark scripts use only Python 3.9+ and its standard library. Engines and models are installed separately and are not redistributed here. Keep model files outside synced folders.

```bash
# 1. Record the machine (missing GPU tools are reported, not fatal)
python3 scripts/collect_sysinfo.py

# 2. See what would run, without loading a model
python3 scripts/run_bench.py --backend ollama --model gemma4:26b-a4b-it-qat --dry-run

# 3. Run a suite: point LINUX_AI_BENCH_MODELS to your Ollama model store
export LINUX_AI_BENCH_MODELS=/path/to/ollama/models
python3 scripts/run_suite.py suites/ronda2.json --out results/my-run
python3 scripts/check_results.py results/my-run
```

Other scripts:

| Script | Purpose |
| --- | --- |
| `scripts/run_bench.py` | One benchmark (Ollama or llama-bench) with telemetry |
| `scripts/run_suite.py` | Runs a suite file in sequence, starts temporary Ollama servers per backend, stops if another process takes the GPU |
| `scripts/check_results.py` | Validates results and flags problems |
| `scripts/bench_comfyui.py` | SDXL image benchmark on an existing ComfyUI install (temporary output, deleted afterwards) |
| `scripts/bench_whisper.py` | Speech transcription benchmark (Transformers Whisper) |
| `scripts/bench_vision.py` | Vision-language benchmark with a generated SFW test image |
| `scripts/bench_lora.py` | Short LoRA training benchmark (needs torch and peft) |
| `scripts/energy_report.py` | Joules per 1000 generated tokens from telemetry samples |

`bench_whisper.py`, `bench_vision.py` and `bench_lora.py` need PyTorch (and Transformers or PEFT). They can use an existing environment without modifying it.

## Telemetry and metadata

Each run records the timing breakdown, VRAM baseline and increase, a telemetry summary (GPU busy %, VRAM, GTT, RAM, temperatures, power, clocks), GPU clients after the run (process name only), software versions, and engine and model metadata. The raw time series is saved as `<result>.samples.json`.

Privacy: results do not include hostnames, user names, serials, IP or MAC addresses. Home directories are replaced by `~`. Other GPU processes are labeled generically. Engine logs are not published.

## Method (short)

1. Same model file and quantization for every backend when possible; if not, say so.
2. One warmup run, then at least 3 measured runs; report the median.
3. Record exact versions and drivers, and confirm which GPU backend was really used.
4. Check that the GPU is free before each test.
5. Turn reproducible failures into issue drafts. Nothing is posted without the author's approval.

## Layout

```text
linux-ai-bench/
├── README.md, README.es.md, AGENTS.md
├── LICENSE              # GPL-3.0
├── DATA_LICENSE.md      # CC BY 4.0 for data and results
├── scripts/             # benchmark, suite, checker and workload scripts
│   └── ronda5/          # scripts to reproduce round 5
├── suites/              # suite definitions (rounds 2-4)
├── schemas/result.schema.json
├── results/
│   ├── EXAMPLE_placeholder.json
│   ├── summary.json     # machine-readable overview of rounds 2-5
│   ├── ronda2/ ronda3/ ronda4/ ronda5/
│   └── amafloat-2026-12-29/   # additional standalone test
└── docs/PRIVACY_AUDIT_PROTOCOL.md
```

## Licenses

- **Code:** GNU GPL version 3 only (`GPL-3.0-only`). See [LICENSE](LICENSE).
- **Data and benchmark results:** [CC BY 4.0](DATA_LICENSE.md).
- External engines and models keep their own licenses.

## Citation

```text
Juan David Jaramillo Ortiz. linux-ai-bench: open benchmark suite for local AI on Linux.
```

## AI assistance

The scripts, benchmarks and summaries were prepared with help from **Grok Bot** and reviewed by the author, Juan David Jaramillo Ortiz.
