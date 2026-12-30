#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David
"""Reproduce the round 5 test of ComfyUI issue #15914: cold versus warm Z-Image output.

Usage (run the whole script; configuration is through environment variables, see comfy_common.py):
  python3 scripts/ronda5/comfyui_15914.py default   # default bf16 VAE, caching disabled
  python3 scripts/ronda5/comfyui_15914.py fp32vae   # fp32 VAE, caching disabled
  python3 scripts/ronda5/comfyui_15914.py cached    # default bf16 VAE, default caching enabled

Each command generates four images with the same prompt and seed and saves JSON, a log and PNGs.
"""
import json, re, shutil, sys
from pathlib import Path

# Import the shared helper from this script's own folder, wherever the command is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comfy_common as c

# Map each argument to the ComfyUI flags and the output file name used in the published results.
VARIANTS = {
    # --cache-none forces every warm run to recompute the image.
    "default": (["--cache-none"], "default", "default"),
    # Same test, but decode the image with a 32-bit floating-point VAE.
    "fp32vae": (["--fp32-vae", "--cache-none"], "fp32vae", "fp32vae"),
    # Control run: with normal caching, identical warm runs return the cached image.
    "cached": ([], "default-cached", "default"),
}


def main():
    # Show help or reject unknown arguments before starting anything.
    if len(sys.argv) != 2 or sys.argv[1] not in VARIANTS:
        print(__doc__)
        return 0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 2
    flags, name, recorded_variant = VARIANTS[sys.argv[1]]
    c.prepare()

    # Wait for a free GPU and record the test configuration.
    res = {
        "issue": "Comfy-Org/ComfyUI#15914",
        "variant": recorded_variant,
        "gpu_vram_used_before_mib": c.wait_gpu(),
        "workflow": "Z-Image Turbo split loaders: z_image_turbo_bf16 + qwen_3_4b (lumina2) + ae; 1024x1024; 8 steps; cfg 1.0; res_multistep/simple; ModelSamplingAuraFlow shift 3; seed 42 fixed; identical prompt every run",
        "prompt": c.PROMPT,
        "flags": flags,
        "runs": [],
    }

    # A fresh server makes the first generation a cold start.
    with c.Server({}, flags) as s:
        res["env"] = s.env_rec
        # Read the actual ComfyUI and PyTorch versions and the detected devices from the server.
        stats = c.bc.get(s.base + "/system_stats")
        res["comfyui_version"] = stats["system"].get("comfyui_version")
        res["pytorch_version"] = stats["system"].get("pytorch_version")
        res["devices"] = [d.get("name") for d in stats.get("devices", [])]

        for i, label in enumerate(["cold", "warm_0", "warm_1", "warm_2"]):
            # Use an identical workflow each time; only the output file name changes.
            prefix = f"r5_{name}_{i}"
            r = s.run(c.zimage(42, prefix), 8)
            r["label"] = label
            # Copy the generated image out of the temporary folder before the server exits.
            for f in sorted((s.work / "output").glob(f"{prefix}_*.png")):
                shutil.copy2(f, c.OUT / "images" / f"15914_zimage_{name}_{label}.png")
            res["runs"].append(r)
            print(label, r["seconds"], r.get("iterations_per_second"), r.get("image"), r["error"], flush=True)

        # Read the log while the temporary folder still exists.
        log = s.logtext()

    # Keep a short selection of log lines describing the backend and VAE.
    res["server_log_flags"] = sorted(set(
        l.strip()[:220] for l in log.splitlines()
        if re.search(r"cudnn|miopen|dynamic|vram|vae|pytorch version|amd|nan", l, re.I)
    ))[:25]
    c.save(f"comfyui-15914-zimage-{name}", res, log)

    # Print the pixel hashes together: identical values mean the four images are identical.
    print("Pixel hashes:", json.dumps([r.get("image", {}).get("sha256_pixels") for r in res["runs"]]))
    print("Saved in:", c.redact(str(c.OUT)))
    # Return a failure status if any generation failed.
    return 1 if any(r["error"] or "image" not in r for r in res["runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
