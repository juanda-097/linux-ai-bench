#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David
"""Reproduce the round 5 test of ComfyUI issue #17436: MIOpen disabled versus enabled.

Usage (run the whole script; configuration is through environment variables, see comfy_common.py):
  python3 scripts/ronda5/comfyui_17436.py

Runs SDXL and Z-Image Turbo, each with MIOpen off and on: 4 fresh servers, 4 images each.
MIOpen is AMD's acceleration library; this comparison is intended for AMD ROCm.
"""
import shutil, statistics, sys
from pathlib import Path

# Import the shared helper from this script's own folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comfy_common as c


def main():
    # Allow --help without starting a benchmark, and reject unexpected arguments.
    if len(sys.argv) > 1:
        print(__doc__)
        return 0 if sys.argv[1:] in (["-h"], ["--help"]) else 2
    c.prepare()

    # Document the method and the model settings in the output file.
    res = {
        "issue": "Comfy-Org/ComfyUI#17436",
        "method": "Each setting in its own fresh server; 1 warm-up prompt (seed 42), then 3 timed prompts with seeds 43, 44, 45. Time = client wall time and server 'Prompt executed'.",
        "models": {
            "sdxl": "sd_xl_base_1.0.safetensors, 1024x1024, 25 steps, cfg 7, euler/normal",
            "zimage": "z_image_turbo_bf16 + qwen_3_4b + ae, 1024x1024, 8 steps, cfg 1, res_multistep/simple, shift 3",
        },
        "flags": ["--fp32-vae"],
        "results": [],
    }

    for model in ("sdxl", "zimage"):
        # An unset variable leaves MIOpen disabled; setting it to 1 enables it.
        for setting, env in (("miopen_off", {}), ("miopen_on", {"COMFYUI_ENABLE_MIOPEN": "1"})):
            # Check that the previous server released GPU memory.
            c.wait_gpu()
            entry = {"model": model, "setting": setting, "env": None, "runs": []}
            # Start a fresh server for every combination; all use the fp32 VAE.
            with c.Server(env, ["--fp32-vae"]) as s:
                entry["env"] = s.env_rec
                # Record software versions once, from the first server.
                if not res.get("comfyui_version"):
                    st = c.bc.get(s.base + "/system_stats")
                    res["comfyui_version"] = st["system"].get("comfyui_version")
                    res["pytorch_version"] = st["system"].get("pytorch_version")
                steps = 25 if model == "sdxl" else 8

                for i, seed in enumerate((42, 43, 44, 45)):
                    # Different seeds prevent ComfyUI from returning a cached image.
                    prefix = f"r5_{model}_{setting}_{i}"
                    wf = c.sdxl(seed, prefix) if model == "sdxl" else c.zimage(seed, prefix)
                    r = s.run(wf, steps)
                    # The first image (seed 42) is only a warm-up and is excluded from timing medians.
                    r["warmup"] = i == 0
                    r["seed"] = seed
                    entry["runs"].append(r)
                    # Keep the image for visual inspection.
                    for f in sorted((s.work / "output").glob(prefix + "_*.png")):
                        shutil.copy2(f, c.OUT / "images" / f"17436_{model}_{setting}_seed{seed}.png")
                    print(model, setting, seed, r["seconds"], r.get("prompt_executed_s"), r["vram_peak_mib"], r["error"], flush=True)
                log = s.logtext()

            # Check whether ComfyUI reported that it disabled the cuDNN/MIOpen backend.
            entry["cudnn_disabled_line_present"] = "torch.backends.cudnn.enabled = False" in log

            # Summarize only successful timed runs. The median reduces the effect of one slow run.
            good = [r for r in entry["runs"] if not r["warmup"] and not r["error"]]
            pe = [r["prompt_executed_s"] for r in good if r.get("prompt_executed_s")]
            ips = [r["iterations_per_second"] for r in good if r.get("iterations_per_second")]
            entry["summary"] = {
                "timed_ok": len(good),
                "seconds_median": round(statistics.median([r["seconds"] for r in good]), 3) if good else None,
                "prompt_executed_s_median": round(statistics.median(pe), 3) if pe else None,
                "iterations_per_second_median": round(statistics.median(ips), 3) if ips else None,
                "warmup_seconds": entry["runs"][0]["seconds"],
                # Peak VRAM includes the warm-up run, as in the original test.
                "vram_peak_mib_max": max((r["vram_peak_mib"] for r in entry["runs"] if r["vram_peak_mib"] is not None), default=None),
            }
            res["results"].append(entry)
            # Save after each combination so completed measurements survive a later failure.
            # Keep each server log separately because every combination starts a new server.
            (c.OUT / f"comfyui-17436-{model}-{setting}.server.log").write_text(c.redact(log))
            (c.OUT / "comfyui-17436-miopen.json").write_text(c.redact(c.json.dumps(res, indent=2) + "\n"))
            print("SUMMARY", model, setting, entry["summary"], flush=True)

    print("Saved in:", c.redact(str(c.OUT)))
    # Return a failure status if any generation failed.
    return 1 if any(r["error"] or "image" not in r for e in res["results"] for r in e["runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
