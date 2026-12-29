#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""bench_vision.py - vision-language benchmark: describe a SFW test image with Ollama.

Draws a simple synthetic SFW scene (sky, sun, mountains, lake, house, tree) with PIL,
sends it to an Ollama vision model and records seconds per description, prompt/eval
rates, VRAM, power and temperature. Checks whether the description mentions the
expected objects.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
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

PROMPT = "Describe this image in two or three sentences in English. Name the main objects you see."
# Objects expected in the synthetic scene and the words that count as naming them.
EXPECTED = {
    "sun": ["sun"],
    "mountain": ["mountain", "hill"],
    "lake/water": ["lake", "water", "river", "pond"],
    "house": ["house", "cabin", "home", "building", "cottage"],
    "tree": ["tree"],
}


def draw(python: str, path: Path) -> None:
    code = (
        "import sys\n"
        "from PIL import Image, ImageDraw\n"
        "im = Image.new('RGB', (768, 512), (135, 190, 235))\n"
        "d = ImageDraw.Draw(im)\n"
        "d.ellipse((600, 40, 700, 140), fill=(255, 215, 0))\n"
        "d.polygon([(0, 330), (200, 120), (380, 330)], fill=(110, 110, 120))\n"
        "d.polygon([(250, 330), (470, 150), (700, 330)], fill=(90, 95, 105))\n"
        "d.polygon([(180, 170), (200, 120), (222, 172)], fill=(245, 245, 245))\n"
        "d.rectangle((0, 330, 768, 512), fill=(40, 110, 170))\n"
        "d.rectangle((90, 300, 210, 380), fill=(150, 80, 50))\n"
        "d.polygon([(75, 305), (150, 240), (225, 305)], fill=(120, 30, 30))\n"
        "d.rectangle((135, 335, 165, 380), fill=(70, 40, 20))\n"
        "d.rectangle((560, 300, 580, 380), fill=(100, 60, 30))\n"
        "d.ellipse((515, 210, 625, 320), fill=(30, 130, 50))\n"
        "im.save(sys.argv[1])\n"
    )
    subprocess.run([python, "-c", code, str(path)], check=True)


def post(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend-label", default="rocm")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--device", default="0000:03:00.0")
    ap.add_argument("--pil-python", default=str(Path.home() / "ComfyUI" / ".venv" / "bin" / "python"))
    ap.add_argument("--workdir", type=Path, default=Path.home() / ".cache" / "linux-ai-bench" / "vision-tmp")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    allowed = {"Xwayland", "plasmashell", "firefox", "grok-bot", "Grok", "kwin_wayland"}
    free, before = run_suite.check_gpu_free(args.device, 600, 300, allowed)
    result = {
        "schema": "linux-ai-bench vision result 0.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": "Ollama",
        "gpu_backend": args.backend_label,
        "model": args.model,
        "prompt": PROMPT,
        "image": "synthetic SFW scene drawn with PIL: blue sky, yellow sun, two grey mountains, blue lake, brown house with red roof, green tree",
        "gpu_before": before,
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not free:
        result["notes"] = "GPU not free before the test: " + "; ".join(before["reasons"])
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(result["notes"], file=sys.stderr)
        return 2
    args.workdir.mkdir(parents=True, exist_ok=True)
    img = args.workdir / "scene.png"
    draw(args.pil_python, img)
    b64 = base64.b64encode(img.read_bytes()).decode()

    for i in range(args.runs + 1):
        rec = {"run_index": i, "warmup": i == 0}
        with run_bench.MemorySampler(interval_s=0.25, device=args.device) as mem:
            t0 = time.monotonic()
            try:
                resp = post(args.ollama_url + "/api/generate", {
                    "model": args.model, "prompt": PROMPT, "images": [b64], "stream": False,
                    "think": False, "options": {"num_predict": 160, "temperature": 0}})
                rec["error"] = None
            except Exception as exc:
                resp = {}
                rec["error"] = str(exc)
            rec["wall_seconds"] = round(time.monotonic() - t0, 3)
        text = (resp.get("response") or "").strip()
        rec["response"] = text
        for k in ("load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "total_duration"):
            rec[k] = resp.get(k)
        if resp.get("eval_duration"):
            rec["generation_tokens_per_second"] = round(resp["eval_count"] / (resp["eval_duration"] / 1e9), 2)
        low = text.lower()
        rec["objects_mentioned"] = {k: any(w in low for w in ws) for k, ws in EXPECTED.items()}
        rec["objects_found"] = sum(rec["objects_mentioned"].values())
        rec["vram_peak_mib"] = mem.vram_peak
        rec["telemetry"] = mem.telemetry_summary()
        rec["gpu_clients_after"] = run_bench.read_gpu_clients(run_bench.resolve_card(args.device))
        result["runs"].append(rec)
        print(f"run {i}{' (warmup)' if i == 0 else ''}: {rec['wall_seconds']} s, objects {rec['objects_found']}/5, error={rec['error']} :: {text[:300]}", flush=True)

    try:
        ps = json.loads(urllib.request.urlopen(args.ollama_url + "/api/ps", timeout=10).read())
        result["loaded_models"] = [{"name": m.get("name"), "size_mib": round(m.get("size", 0) / 2**20, 1),
                                    "size_vram_mib": round(m.get("size_vram", 0) / 2**20, 1)} for m in ps.get("models", [])]
    except Exception as exc:
        result["loaded_models"] = str(exc)
    good = [r for r in result["runs"] if not r["warmup"] and not r["error"]]
    result["summary"] = {
        "runs_ok": len(good),
        "wall_seconds_median": round(statistics.median(r["wall_seconds"] for r in good), 3) if good else None,
        "generation_tokens_per_second_median": round(statistics.median(
            r["generation_tokens_per_second"] for r in good if r.get("generation_tokens_per_second")), 2) if good else None,
        "objects_found_median": statistics.median(r["objects_found"] for r in good) if good else None,
        "vram_peak_mib_max": max((r["vram_peak_mib"] for r in good if r["vram_peak_mib"] is not None), default=None),
    }
    result["gpu_after"] = run_bench.gpu_state(args.device)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
