# AGENTS.md — guide for AI agents, scripts and human developers

Project: **linux-ai-bench** · Author: **Juan David Jaramillo Ortiz** · Code: GPL-3.0-only · Data: CC BY 4.0

Read this before changing anything. Keep changes small, commented and easy to review.
Human-readable overview: [README.md](README.md) (English) and [README.es.md](README.es.md) (Spanish).
Machine-readable results: [results/summary.json](results/summary.json).

## Rules

1. **Do not publish** anything (push, release, issue, comment) without the author's explicit approval.
2. **Never invent results.** Example files must keep `"is_example_placeholder": true`. Dry runs must keep metrics `null`.
3. **Python standard library only** for the core scripts, unless the author approves a dependency. Workload scripts (`bench_whisper.py`, `bench_vision.py`, `bench_lora.py`) may use PyTorch, Transformers or PEFT from an existing environment, without modifying it.
4. Keep the result format compatible with `schemas/result.schema.json`; bump `schema_version` on breaking changes.
5. Do not collect hostnames, user names, serial numbers, UUIDs, credentials or personal paths. Strip them before sharing. Label other GPU processes generically; never record their install folders.
6. The privacy audit runs only on the author's own installs, only with permission, and records metadata only.
7. Any future network/web service goes in its own folder with an AGPL-3.0 license.
8. Documentation: English first, Spanish when possible. Keep a human-readable summary and the machine-readable `results/summary.json` in sync.
9. Keep model files outside synced or published folders. Do not commit engine logs or invalid runs.
10. Before each GPU test, check that the GPU is free. If another process takes VRAM, stop and keep the results.

## Files

| File | Purpose |
| --- | --- |
| `scripts/collect_sysinfo.py` | System and GPU info as JSON. `collect()` is reused by the harness. |
| `scripts/run_bench.py` | Benchmark harness. Backends: `ollama`, `llama-cpp-rocm`, `llama-cpp-vulkan`, `llama-cpp-sycl`, `llama-cpp-cuda`. |
| `scripts/run_suite.py` | Sequential suite runner. `models_dir` in suite files may use `${LINUX_AI_BENCH_MODELS}`. |
| `scripts/check_results.py` | Schema validation and flags; writes `check-report.json`. |
| `scripts/bench_comfyui.py` | SDXL image benchmark through the ComfyUI HTTP API. Changes the seed per image to avoid cached results. |
| `scripts/bench_whisper.py` | Speech transcription benchmark. |
| `scripts/bench_vision.py` | Vision-language benchmark with a generated SFW image. |
| `scripts/bench_lora.py` | Short LoRA training benchmark. |
| `scripts/energy_report.py` | GPU joules per 1000 generated tokens from `*.samples.json`. |
| `suites/*.json` | Suite definitions for rounds 2-4. |
| `schemas/result.schema.json` | JSON Schema (draft 2020-12) for result files. |
| `results/summary.json` | Machine-readable overview of rounds 2-4. |
| `results/ronda*/SUMMARY.md`, `RESUMEN.es.md` | Human-readable reports. |
| `results/EXAMPLE_placeholder.json` | Dummy example of the result format. |
| `docs/PRIVACY_AUDIT_PROTOCOL.md` | Optional outbound-traffic audit protocol. |

## How to check your changes

```bash
python3 -m py_compile scripts/*.py
python3 scripts/run_bench.py --backend ollama --model test --dry-run --output /tmp/dry.json
python3 scripts/run_suite.py --help
python3 scripts/check_results.py results/ronda2
python3 -m json.tool schemas/result.schema.json > /dev/null
python3 -m json.tool results/summary.json > /dev/null
```

## How to add a backend

1. Add its name to `BACKENDS` in `scripts/run_bench.py` and to the `backend` enum in the schema.
2. Write a `run_<name>_once(args, index, warmup)` function that returns a record from `empty_run()`.
3. Fill metrics, `exit_code` and `error`; never raise on a missing tool, record the error instead.
4. Update both READMEs.

## Known limitations

- The llama.cpp backend label (`rocm`, `vulkan`, `sycl`, `cuda`) is recorded, but the harness cannot yet prove which backend the binary used. Pass the right build with `--llama-bench` and check the logs.
- VRAM peaks come from DRM sysfs (AMD, Intel) or `nvidia-smi`. On unified-memory systems they may be missing.
- Sleeping GPU servers can report resident VRAM that is purgeable; client VRAM counts only non-purgeable resident memory.
- Whole-GPU VRAM includes other processes; compare with `vram_increase_mib` and `gpu_clients_after`.
- With prompt caching, later identical prompts process only a few tokens. Use `--vary-prompt`. In ComfyUI, the same seed reuses cached results; `bench_comfyui.py` changes the seed per image.
- Energy per token uses the last `eval_duration_ms` of each run as the generation window; it is an estimate.
- Results so far: Ollama 0.40.18 on an RX 9070 (gfx1201), ROCm and Vulkan.

## AI assistance

Prepared with help from Grok Bot and reviewed by the author.
