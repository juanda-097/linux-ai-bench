#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""
check_results.py — validate benchmark results and flag invalid runs.

Checks each result file in a suite folder:
  * schema: required fields and types of schemas/result.schema.json (stdlib subset)
  * failed runs or missing metrics (generation speed, prompt speed, VRAM)
  * model partly in system RAM / GTT: /api/ps size_vram < size, or the engine process
    holds a large GTT allocation compared with its VRAM
  * other processes using the GPU: a process not belonging to the benchmark engine holds
    more than --max-other-vram MiB of VRAM before, during or after the test
  * wrong GPU backend: engine log does not show the expected backend / full offload
  * outliers: a measured run whose generation speed differs from the median by more than
    --outlier-pct percent
  * prompt caching: measured runs that processed far fewer prompt tokens than the warmup

Writes check-report.json in the suite folder and prints a short table.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

DESKTOP = {"Xwayland", "plasmashell", "firefox", "grok-bot", "Grok", "kwin_wayland"}


def types_ok(v, t) -> bool:
    ts = t if isinstance(t, list) else [t]
    for x in ts:
        if x == "object" and isinstance(v, dict): return True
        if x == "array" and isinstance(v, list): return True
        if x == "string" and isinstance(v, str): return True
        if x == "boolean" and isinstance(v, bool): return True
        if x == "integer" and isinstance(v, int) and not isinstance(v, bool): return True
        if x == "number" and isinstance(v, (int, float)) and not isinstance(v, bool): return True
        if x == "null" and v is None: return True
    return False


def schema_check(v, sch, path, errs) -> None:
    if "type" in sch and not types_ok(v, sch["type"]):
        errs.append(f"{path}: expected {sch['type']}, got {type(v).__name__}")
        return
    if "enum" in sch and v not in sch["enum"]:
        errs.append(f"{path}: {v!r} not in enum")
    if isinstance(v, dict):
        for k in sch.get("required", []):
            if k not in v:
                errs.append(f"{path}: missing required '{k}'")
        for k, sub in sch.get("properties", {}).items():
            if k in v:
                schema_check(v[k], sub, f"{path}.{k}", errs)
    if isinstance(v, list) and "items" in sch:
        for i, item in enumerate(v):
            schema_check(item, sch["items"], f"{path}[{i}]", errs)


def other_users(clients, max_other) -> list[str]:
    out = []
    for c in clients or []:
        if c.get("process") in DESKTOP or c.get("owner") == "ollama-system":
            continue
        if (c.get("vram_mib") or 0) > max_other:
            out.append(f"{c.get('process')} ({c.get('owner')}) {c.get('vram_mib')} MiB VRAM")
    return out


def engine_clients(clients) -> list[dict]:
    return [c for c in clients or [] if c.get("owner") == "ollama-system" and c.get("process") == "llama-server"]


def check_file(path: Path, schema: dict, args) -> dict:
    d = json.loads(path.read_text())
    flags: list[str] = []
    warnings: list[str] = []
    errs: list[str] = []
    schema_check(d, schema, "$", errs)
    if errs:
        flags.append("schema: " + "; ".join(errs[:5]))

    runs = d.get("runs", [])
    measured = [r for r in runs if not r.get("warmup")]
    for r in runs:
        tag = f"{'warmup' if r.get('warmup') else 'run'} {r.get('run_index')}"
        if r.get("error"):
            flags.append(f"{tag}: error {str(r['error'])[:120]}")
            continue
        for key in ("generation_tokens_per_second", "prompt_tokens_per_second", "vram_peak_mib"):
            if r.get(key) is None:
                flags.append(f"{tag}: missing {key}")

    loaded = ((d.get("engine") or {}).get("loaded_model")) or {}
    frac = loaded.get("vram_fraction")
    if frac is None:
        warnings.append("no /api/ps placement info")
    elif frac < 0.99:
        flags.append(f"model partly outside VRAM: {frac:.1%} in VRAM")

    for r in runs:
        for c in engine_clients(r.get("gpu_clients_after")):
            if c.get("gtt_mib", 0) > 0.25 * max(c.get("vram_mib", 0), 1) and c.get("gtt_mib", 0) > 512:
                warnings.append(f"engine process GTT {c['gtt_mib']} MiB vs VRAM {c['vram_mib']} MiB")
                break

    others = set(other_users((d.get("gpu_before") or {}).get("clients"), args.max_other_vram))
    for r in runs:
        others.update(other_users(r.get("gpu_clients_after"), args.max_other_vram))
    if others:
        # Old results (before client owners were recorded) cannot separate the engine from others.
        if any(c.get("owner") is None for c in (d.get("gpu_before") or {}).get("clients", [])) or \
                any(c.get("owner") is None for r in runs for c in (r.get("gpu_clients_after") or [])):
            warnings.append("other llama-server on GPU, owner not recorded: " + ", ".join(sorted(others)))
        else:
            flags.append("other processes using GPU VRAM: " + ", ".join(sorted(others)))

    want = d.get("gpu_backend")
    lines = (((d.get("engine") or {}).get("log_summary")) or {}).get("lines") or []
    text = "\n".join(lines)
    if want == "rocm" and "ROCm0" not in text:
        flags.append("engine log does not show ROCm0")
    if want == "vulkan" and "Vulkan" not in text:
        flags.append("engine log does not show Vulkan")
    offload = [l for l in lines if "offloaded" in l]
    if offload:
        last = offload[-1]
        try:
            part = last.split("offloaded")[1].split("layers")[0].strip()
            a, b = part.split("/")
            if a.strip() != b.strip():
                flags.append(f"partial offload: {part}")
        except (IndexError, ValueError):
            pass
    else:
        warnings.append("no offload line in engine log summary")

    gens = [r["generation_tokens_per_second"] for r in measured
            if r.get("generation_tokens_per_second") is not None and not r.get("error")]
    outliers = []
    if len(gens) >= 2:
        med = statistics.median(gens)
        for r in measured:
            g = r.get("generation_tokens_per_second")
            if g is not None and med and abs(g - med) / med * 100 > args.outlier_pct:
                outliers.append(f"run {r['run_index']}: {g} tok/s vs median {med}")
    if outliers:
        flags.append("outliers: " + "; ".join(outliers))

    warm = [r.get("prompt_eval_count") for r in runs if r.get("warmup") and r.get("prompt_eval_count")]
    if warm:
        for r in measured:
            pc = r.get("prompt_eval_count")
            if pc is not None and pc < 0.5 * warm[0]:
                warnings.append(f"run {r['run_index']}: prompt cache reused ({pc} of {warm[0]} tokens)")

    summary = d.get("summary") or {}
    tel = [r.get("telemetry") or {} for r in measured]

    def tmax(key):
        vals = [(t.get(key) or {}).get("max") for t in tel if isinstance(t.get(key), dict)]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def tavg(key):
        vals = [(t.get(key) or {}).get("avg") for t in tel if isinstance(t.get(key), dict)]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else None

    model = ((d.get("engine") or {}).get("model")) or {}
    return {
        "file": path.name,
        "test_id": d.get("test_id"),
        "model": d.get("model"),
        "gpu_backend": want,
        "prompt_label": (d.get("parameters") or {}).get("prompt_label"),
        "parameter_size": model.get("parameter_size"),
        "quantization": model.get("quantization_level"),
        "prompt_tokens": next((r.get("prompt_eval_count") for r in runs if r.get("prompt_eval_count")), None),
        "generation_tokens_per_second_median": summary.get("generation_tokens_per_second_median"),
        "prompt_tokens_per_second_median": summary.get("prompt_tokens_per_second_median"),
        "load_duration_ms": summary.get("load_duration_ms_first_run"),
        "ttft_ms_median": summary.get("latency_ms_median"),
        "model_size_mib": loaded.get("size_mib"),
        "model_size_vram_mib": loaded.get("size_vram_mib"),
        "vram_fraction": frac,
        "vram_increase_mib": summary.get("vram_increase_mib_first_run"),
        "vram_peak_mib": summary.get("vram_peak_mib_max"),
        "gpu_power_w_avg": tavg("power_w"),
        "gpu_power_w_max": tmax("power_w"),
        "gpu_temp_junction_c_max": tmax("temp_junction_c"),
        "gpu_temp_edge_c_max": tmax("temp_edge_c"),
        "gpu_busy_percent_avg": tavg("gpu_busy_percent"),
        "valid": not flags,
        "flags": flags,
        "warnings": sorted(set(warnings)),
    }


# Checks: schema, failed runs, missing metrics, partial VRAM placement, other GPU users, outliers, cache reuse.
def main() -> int:
    ap = argparse.ArgumentParser(description="Validate benchmark results and flag invalid runs.")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--schema", type=Path, default=Path(__file__).resolve().parent.parent / "schemas" / "result.schema.json")
    ap.add_argument("--outlier-pct", type=float, default=10.0)
    ap.add_argument("--max-other-vram", type=float, default=300.0)
    args = ap.parse_args()
    schema = json.loads(args.schema.read_text())
    files = sorted(p for p in args.folder.glob("*.json")
                   if not p.name.endswith(".samples.json") and "backend" in json.loads(p.read_text()))
    report = [check_file(p, schema, args) for p in files]
    (args.folder / "check-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for r in report:
        print(f"{'OK  ' if r['valid'] else 'FLAG'} {r['file']}: gen {r['generation_tokens_per_second_median']} tok/s, "
              f"pp {r['prompt_tokens_per_second_median']} tok/s, vram frac {r['vram_fraction']}")
        for f in r["flags"]:
            print("     - " + f)
        for w in r["warnings"]:
            print("     ~ " + w)
    return 0 if all(r["valid"] for r in report) else 1


if __name__ == "__main__":
    sys.exit(main())
