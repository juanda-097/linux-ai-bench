#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""bench_whisper.py - Spanish speech transcription benchmark (Transformers Whisper on ROCm).

Uses public Common Voice Spanish clips (CC0). Reads 16 kHz mono WAV files with the
standard library. Records load time, seconds per clip, real-time factor, WER against
the reference sentence, VRAM, power and temperature. Run with the ComfyUI Python in
read-only mode (PYTHONDONTWRITEBYTECODE=1); nothing is written into the ComfyUI venv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
import unicodedata
import wave
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench  # noqa: E402
import run_suite  # noqa: E402


def read_wav(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype("float32") / 32768.0
    return data, sr


def norm(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\sáéíóúüñ]", " ", text)
    return text.split()


# Word error rate: word-level edit distance divided by the number of reference words.
def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev = cur
    return round(d[len(h)] / max(1, len(r)), 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--device", default="0000:03:00.0")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    refs = {r["path"].rsplit(".", 1)[0]: r["sentence"] for r in csv.DictReader(open(args.transcripts), delimiter="\t")}
    allowed = {"Xwayland", "plasmashell", "firefox", "grok-bot", "Grok", "kwin_wayland"}
    free, before = run_suite.check_gpu_free(args.device, 600, 300, allowed)
    result = {
        "schema": "linux-ai-bench whisper result 0.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": "transformers WhisperForConditionalGeneration",
        "model": args.model_dir.name,
        "model_license": "MIT (openai/whisper-large-v3-turbo)",
        "audio_source": "Mozilla Common Voice 17.0 Spanish dev split (fsicoli/common_voice_17_0 mirror), CC0-1.0",
        "language": "es",
        "gpu_before": before,
        "clips": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not free:
        result["notes"] = "GPU not free before the test: " + "; ".join(before["reasons"])
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(result["notes"], file=sys.stderr)
        return 2

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    result["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    import transformers
    result["versions"]["transformers"] = transformers.__version__
    t0 = time.monotonic()
    proc = WhisperProcessor.from_pretrained(str(args.model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(args.model_dir), dtype=torch.float16).to("cuda:0").eval()
    torch.cuda.synchronize()
    result["load_seconds"] = round(time.monotonic() - t0, 3)
    result["gpu_name"] = torch.cuda.get_device_name(0)

    files = sorted(args.clips.glob("*.wav"))
    for i, f in enumerate(files):
        audio, sr = read_wav(f)
        dur = len(audio) / sr
        rec = {"clip": f.name, "audio_seconds": round(dur, 2), "warmup": i == 0, "reference": refs.get(f.stem)}
        with run_bench.MemorySampler(interval_s=0.1, device=args.device) as mem:
            t0 = time.monotonic()
            feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features.to("cuda:0", torch.float16)
            with torch.inference_mode():
                ids = model.generate(feats, language="es", task="transcribe", max_new_tokens=128)
            torch.cuda.synchronize()
            rec["seconds"] = round(time.monotonic() - t0, 3)
        text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        rec["hypothesis"] = text
        rec["wer"] = wer(rec["reference"] or "", text)
        rec["real_time_factor"] = round(rec["seconds"] / dur, 3)
        rec["vram_peak_mib"] = mem.vram_peak
        rec["telemetry"] = mem.telemetry_summary()
        rec["gpu_clients_after"] = run_bench.read_gpu_clients(run_bench.resolve_card(args.device))
        result["clips"].append(rec)
        print(f"{f.name}: {rec['seconds']} s for {dur:.1f} s audio, wer={rec['wer']} :: {text}", flush=True)

    good = [c for c in result["clips"] if not c["warmup"]]
    def avg(key):
        vals = [((c.get("telemetry") or {}).get(key) or {}).get("avg") for c in good]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else None
    audio_total = sum(c["audio_seconds"] for c in good)
    time_total = sum(c["seconds"] for c in good)
    result["summary"] = {
        "clips_measured": len(good),
        "load_seconds": result["load_seconds"],
        "seconds_per_clip_median": round(statistics.median(c["seconds"] for c in good), 3) if good else None,
        "real_time_factor_overall": round(time_total / audio_total, 3) if audio_total else None,
        "speed_vs_realtime": round(audio_total / time_total, 1) if time_total else None,
        "wer_mean": round(sum(c["wer"] for c in good) / len(good), 3) if good else None,
        "vram_peak_mib_max": max((c["vram_peak_mib"] for c in good if c["vram_peak_mib"] is not None), default=None),
        "gpu_power_w_avg": avg("power_w"),
    }
    result["gpu_after"] = run_bench.gpu_state(args.device)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
