#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""energy_report.py - GPU energy per 1000 generated tokens from telemetry samples.

For each Ollama result with a .samples.json file, integrates GPU power (W) over time
(trapezoid) for every measured run. The generation window is estimated as the last
eval_duration_ms of the sampled wall time; prompt processing and loading come before it.
Reports gross joules (all GPU power) and net joules (power above the idle baseline).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


# Integrate power over a time window by linear interpolation on a 50 ms grid (trapezoid rule).
def integrate(samples: list[dict], t_from: float, t_to: float, baseline: float) -> tuple[float, float, float]:
    pts = [(s["t_s"], s["power_w"]) for s in samples if s.get("power_w") is not None]
    if len(pts) < 2:
        return 0.0, 0.0, 0.0
    # Resample by linear interpolation on a fine grid.
    def power_at(t: float) -> float:
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
            if t0 <= t <= t1:
                return p0 if t1 == t0 else p0 + (p1 - p0) * (t - t0) / (t1 - t0)
        return pts[-1][1]
    t_from = max(t_from, pts[0][0])
    t_to = min(t_to, pts[-1][0])
    if t_to <= t_from:
        return 0.0, 0.0, 0.0
    n = max(2, int((t_to - t_from) / 0.05))
    dt = (t_to - t_from) / n
    gross = 0.0
    prev = power_at(t_from)
    for i in range(1, n + 1):
        cur = power_at(t_from + i * dt)
        gross += (prev + cur) / 2 * dt
        prev = cur
    span = t_to - t_from
    return gross, max(0.0, gross - baseline * span), span


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--baseline-w", type=float, default=None, help="idle GPU power; default: median of first samples")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    idle_candidates = []
    pairs = []
    for folder in args.folders:
        for res_path in sorted(folder.glob("*.json")):
            name = res_path.name
            if name.endswith(".samples.json") or name in ("summary.json", "check-report.json", "suite-manifest.json"):
                continue
            sp = res_path.with_name(res_path.stem + ".samples.json")
            if not sp.exists():
                continue
            res = json.loads(res_path.read_text())
            if "runs" not in res or "summary" not in res:
                continue
            samples = json.loads(sp.read_text())
            pairs.append((folder.name + "/" + name, res, samples))
            for sr in samples["runs"]:
                if sr["samples"] and sr["samples"][0].get("power_w") is not None and (sr["samples"][0].get("vram_used_mib") or 0) < 600:
                    idle_candidates.append(sr["samples"][0]["power_w"])
    baseline = args.baseline_w if args.baseline_w is not None else (statistics.median(idle_candidates) if idle_candidates else 0.0)

    for label, res, samples in pairs:
        runs = {r["run_index"]: r for r in res["runs"] if not r.get("warmup") and not r.get("error")}
        per_run = []
        for sr in samples["runs"]:
            if sr.get("warmup") or sr["run_index"] not in runs:
                continue
            run = runs[sr["run_index"]]
            smp = sr["samples"]
            if not smp or not run.get("eval_count"):
                continue
            t_end = smp[-1]["t_s"]
            eval_s = (run.get("eval_duration_ms") or 0) / 1000
            gross_all, net_all, span_all = integrate(smp, 0.0, t_end, baseline)
            gross_gen, net_gen, span_gen = integrate(smp, t_end - eval_s, t_end, baseline)
            tok = run["eval_count"]
            per_run.append({
                "tokens": tok,
                "j_per_1k_gen_gross": gross_gen / tok * 1000,
                "j_per_1k_gen_net": net_gen / tok * 1000,
                "j_per_1k_request_gross": gross_all / tok * 1000,
                "avg_power_gen_w": gross_gen / span_gen if span_gen else None,
                "gen_tok_s": run.get("generation_tokens_per_second"),
            })
        if not per_run:
            continue
        def med(k):
            vals = [p[k] for p in per_run if p[k] is not None]
            return round(statistics.median(vals), 2) if vals else None
        lm = ((res.get("engine") or {}).get("loaded_model") or {})
        rows.append({
            "result": label,
            "model": res.get("model"),
            "gpu_backend": res.get("gpu_backend"),
            "runs": len(per_run),
            "generation_tokens_per_second": med("gen_tok_s"),
            "avg_power_generation_w": med("avg_power_gen_w"),
            "joules_per_1k_generated_tokens_gross": med("j_per_1k_gen_gross"),
            "joules_per_1k_generated_tokens_net": med("j_per_1k_gen_net"),
            "joules_per_1k_tokens_whole_request_gross": med("j_per_1k_request_gross"),
            "tokens_per_joule_gross": round(1000 / med("j_per_1k_gen_gross"), 3) if med("j_per_1k_gen_gross") else None,
            "vram_fraction": lm.get("vram_fraction"),
        })
    out = {"idle_baseline_w": baseline, "method": "trapezoid integration of GPU power samples; generation window = last eval_duration_ms of each run", "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print("baseline", baseline)
    for r in rows:
        print(r["result"], r["generation_tokens_per_second"], r["avg_power_generation_w"], r["joules_per_1k_generated_tokens_gross"], r["joules_per_1k_generated_tokens_net"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
