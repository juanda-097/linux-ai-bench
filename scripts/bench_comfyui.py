#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""
bench_comfyui.py — image-generation benchmark for ComfyUI on the RX 9070.

Starts ComfyUI from an existing install (read-only use) on a free port, pinned to one GPU,
with output, temp and user folders in a temporary directory. Runs a standard SDXL
text-to-image workflow through the HTTP API with fixed resolution, steps and seed.
Records seconds per image, it/s (from the ComfyUI progress log), VRAM, power and
temperature with the telemetry sampler of run_bench.py. Deletes the generated images
and stops ComfyUI at the end.

Python standard library only (plus the ComfyUI install itself). No sudo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench  # noqa: E402
import run_suite  # noqa: E402

PROMPT = "A peaceful lake at sunrise, pine forest, mountains in the background, soft light, detailed, landscape photography"
NEGATIVE = "blurry, low quality, text, watermark"


def workflow(ckpt, width, height, steps, cfg, seed, sampler, scheduler) -> dict:
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "bench", "images": ["8", 0]}},
    }


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def get(url: str) -> dict:
    return json.loads(urllib.request.urlopen(url, timeout=30).read())


def wait_ready(base: str, proc: subprocess.Popen, timeout: float = 180) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            get(base + "/system_stats")
            return True
        except Exception:
            time.sleep(1)
    return False


# Pixel mean and std tell whether an image is blank (black images were seen with bf16 VAE on this GPU).
def image_stats(path: Path, python: str) -> dict:
    """Mean and std of pixel values, using the ComfyUI venv (PIL/numpy) in a subprocess."""
    code = (
        "import sys, json\n"
        "from PIL import Image\n"
        "import numpy as np\n"
        "a = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype('float32')\n"
        "print(json.dumps({'width': a.shape[1], 'height': a.shape[0], 'mean': round(float(a.mean()), 2), 'std': round(float(a.std()), 2)}))\n"
    )
    try:
        out = subprocess.run([python, "-c", code, str(path)], capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout.strip()) if out.returncode == 0 else {"error": out.stderr[-300:]}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser(description="ComfyUI image benchmark (SDXL text-to-image).")
    ap.add_argument("--comfyui", type=Path, default=Path.home() / "ComfyUI")
    ap.add_argument("--checkpoint", default="sd_xl_base_1.0.safetensors")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--device", default="0000:03:00.0")
    ap.add_argument("--hip-device", default="0", help="HIP_VISIBLE_DEVICES value that exposes the RX 9070")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="normal")
    ap.add_argument("--images", type=int, default=4, help="measured images (default 4)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--workdir", type=Path, default=Path.home() / ".cache" / "linux-ai-bench" / "comfy-bench-tmp")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--keep-images", action="store_true")
    args = ap.parse_args()

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    work = args.workdir
    for sub in ("output", "temp", "user", "input"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".comfyui.log")

    allowed = {"Xwayland", "plasmashell"}
    free, before = run_suite.check_gpu_free(args.device, 600, 300, allowed)
    result = {
        "schema": "linux-ai-bench comfyui result 0.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": "ComfyUI",
        "checkpoint": args.checkpoint,
        "device": args.device,
        "settings": {k: getattr(args, k) for k in ("width", "height", "steps", "cfg", "seed", "sampler", "scheduler",
                                                    "images", "warmup")},
        "prompt": PROMPT,
        "negative_prompt": NEGATIVE,
        "gpu_before": before,
        "runs": [],
        "summary": None,
        "notes": "",
    }
    if not free:
        result["notes"] = "GPU not free before the test: " + "; ".join(before["reasons"])
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(result["notes"], file=sys.stderr)
        return 2

    python = str(args.comfyui / ".venv" / "bin" / "python")
    env = dict(os.environ)
    env.update({"HIP_VISIBLE_DEVICES": args.hip_device, "MIOPEN_FIND_MODE": "FAST", "COMFYUI_ENABLE_MIOPEN": "1"})
    cmd = [python, "main.py", "--listen", "127.0.0.1", "--port", str(args.port), "--cuda-device", "0",
           "--output-directory", str(work / "output"), "--temp-directory", str(work / "temp"),
           "--user-directory", str(work / "user"), "--input-directory", str(work / "input"),
           "--database-url", "sqlite:///:memory:", "--disable-all-custom-nodes", "--disable-auto-launch", "--fp32-vae"]
    result["launch"] = {"args": [c.replace(str(Path.home()), "~") for c in cmd[1:]],
                        "env": {k: env[k] for k in ("HIP_VISIBLE_DEVICES", "MIOPEN_FIND_MODE", "COMFYUI_ENABLE_MIOPEN")}}
    base = f"http://127.0.0.1:{args.port}"
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(args.comfyui), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rc = 0
    try:
        if not wait_ready(base, proc):
            result["notes"] = "ComfyUI did not start"
            rc = 1
        else:
            stats = get(base + "/system_stats")
            result["comfyui_version"] = stats.get("system", {}).get("comfyui_version")
            result["pytorch_version"] = stats.get("system", {}).get("pytorch_version")
            result["devices"] = [{"name": d.get("name"), "type": d.get("type"),
                                  "vram_total_mib": round((d.get("vram_total") or 0) / 2**20)}
                                 for d in stats.get("devices", [])]
            total = args.warmup + args.images
            for i in range(total):
                warmup = i < args.warmup
                idx = i + 1 if warmup else i - args.warmup + 1
                log_start = log_path.stat().st_size
                seed_i = args.seed + i  # different seed per run so ComfyUI cannot reuse a cached result
                rec_seed = seed_i
                wf = workflow(args.checkpoint, args.width, args.height, args.steps, args.cfg, seed_i,
                              args.sampler, args.scheduler)
                rec = {"run_index": idx, "warmup": warmup, "seed": args.seed + i, "seconds": None, "iterations_per_second": None,
                       "seconds_per_iteration": None, "image": None, "error": None}
                t0 = time.monotonic()
                hist, pid = {}, None
                with run_bench.MemorySampler(interval_s=0.25, device=args.device) as mem:
                    try:
                        pid = post(base + "/prompt", {"prompt": wf, "client_id": "linux-ai-bench"})["prompt_id"]
                        while time.monotonic() - t0 < 900:
                            hist = get(base + f"/history/{pid}")
                            if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
                                break
                            time.sleep(0.1)
                    except Exception as exc:
                        rec["error"] = f"request failed: {exc}"
                rec["seconds"] = round(time.monotonic() - t0, 3)
                status = (hist.get(pid) or {}).get("status", {}) if pid else {}
                if pid and not status.get("completed"):
                    rec["error"] = rec["error"] or f"not completed: {status.get('status_str')}"
                if status.get("status_str") == "error":
                    rec["error"] = "ComfyUI error: " + json.dumps(status.get("messages"))[:500]
                time.sleep(0.3)
                with open(log_path, "rb") as fh:
                    fh.seek(log_start)
                    chunk = fh.read().decode("utf-8", "replace").replace("\r", "\n")
                pattern = rf"{args.steps}/{args.steps} \[(\d+:\d+)<[^\]]*,\s*([\d.]+)(it/s|s/it)\]"
                its = re.findall(pattern, chunk)
                if its:
                    val, unit = float(its[-1][1]), its[-1][2]
                    ips = val if unit == "it/s" else (1 / val if val else None)
                    rec["iterations_per_second"] = round(ips, 3) if ips else None
                    rec["seconds_per_iteration"] = round(1 / ips, 4) if ips else None
                images = []
                for node in ((hist.get(pid) or {}).get("outputs") or {}).values():
                    for im in node.get("images", []):
                        images.append(work / "output" / im.get("subfolder", "") / im["filename"])
                if images and images[0].exists():
                    rec["image"] = image_stats(images[0], python)
                    rec["image_bytes"] = images[0].stat().st_size
                    if isinstance(rec["image"], dict) and rec["image"].get("std") is not None and rec["image"]["std"] < 2:
                        rec["error"] = rec["error"] or "image looks blank (pixel std < 2)"
                rec["vram_baseline_mib"], rec["vram_peak_mib"] = mem.vram_baseline, mem.vram_peak
                rec["vram_increase_mib"] = mem.vram_increase
                rec["telemetry"] = mem.telemetry_summary()
                rec["gpu_clients_after"] = run_bench.read_gpu_clients(run_bench.resolve_card(args.device))
                rec["_samples"] = mem.samples
                result["runs"].append(rec)
                print(f"{'warmup' if warmup else 'image'} {idx}: {rec['seconds']} s, {rec['iterations_per_second']} it/s, "
                      f"image={rec['image']}, error={rec['error']}", flush=True)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        log.close()

    samples = [{"run_index": r["run_index"], "warmup": r["warmup"], "samples": r.pop("_samples", [])} for r in result["runs"]]
    good = [r for r in result["runs"] if not r["warmup"] and not r["error"]]

    def med(key):
        vals = [r[key] for r in good if r.get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None

    def tmax(key):
        vals = [((r.get("telemetry") or {}).get(key) or {}).get("max") for r in good]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def tavg(key):
        vals = [((r.get("telemetry") or {}).get(key) or {}).get("avg") for r in good]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else None

    result["summary"] = {
        "images_ok": len(good),
        "images_failed": len([r for r in result["runs"] if not r["warmup"] and r["error"]]),
        "seconds_per_image_median": med("seconds"),
        "iterations_per_second_median": med("iterations_per_second"),
        "first_image_seconds_including_load": next((r["seconds"] for r in result["runs"] if r["warmup"]), None),
        "vram_peak_mib_max": max((r["vram_peak_mib"] for r in good if r["vram_peak_mib"] is not None), default=None),
        "gpu_power_w_avg": tavg("power_w"),
        "gpu_power_w_max": tmax("power_w"),
        "gpu_temp_junction_c_max": tmax("temp_junction_c"),
        "gpu_busy_percent_avg": tavg("gpu_busy_percent"),
    }
    sp = out.with_name(out.stem + ".samples.json")
    sp.write_text(json.dumps({"result_file": out.name, "runs": samples}, indent=1) + "\n")
    result["raw_samples_file"] = sp.name
    if not args.keep_images:
        shutil.rmtree(work, ignore_errors=True)
        result["outputs_deleted"] = not work.exists()
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
