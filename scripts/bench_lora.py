#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""bench_lora.py - short LoRA training benchmark on AMD ROCm.

Trains a LoRA adapter on a small causal LM (default SmolLM2-135M) for a few steps
with synthetic text, batch size and sequence length fixed. Records seconds per step,
steps/s, tokens/s, peak VRAM (torch allocator and sysfs) and power. Saves nothing
except the result JSON. Run with the ComfyUI Python read-only plus a separate
package folder that contains peft.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench  # noqa: E402
import run_suite  # noqa: E402

# Fixed synthetic training text, repeated so every step has the same batch shape.
TEXT = (
    "The small library on the corner of Maple Street opens every morning at eight. "
    "Marta, the librarian, arranges the returned books on a wooden cart and checks each one for loose pages. "
    "Children from the nearby school visit after lunch to read stories about rivers, mountains and old trains. "
) * 40


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default="0000:03:00.0")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    allowed = {"Xwayland", "plasmashell", "firefox", "grok-bot", "Grok", "kwin_wayland"}
    free, before = run_suite.check_gpu_free(args.device, 600, 300, allowed)
    result = {
        "schema": "linux-ai-bench lora result 0.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_dir.name,
        "settings": {"steps": args.steps, "warmup_steps": args.warmup_steps, "batch": args.batch,
                     "seq": args.seq, "rank": args.rank, "dtype": args.dtype},
        "gpu_before": before,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not free:
        result["notes"] = "GPU not free before the test: " + "; ".join(before["reasons"])
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result["notes"], file=sys.stderr)
        return 2

    import torch
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    result["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                          "transformers": transformers.__version__, "peft": peft.__version__}
    result["gpu_name"] = torch.cuda.get_device_name(0)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), dtype=dtype).to("cuda:0")
    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.0, bias="none",
                     task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, cfg)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    result["parameters"] = {"trainable": trainable, "total": total, "trainable_percent": round(100 * trainable / total, 3)}
    result["load_seconds"] = round(time.monotonic() - t0, 3)

    ids = tok(TEXT, return_tensors="pt").input_ids[0]
    need = args.batch * args.seq
    reps = need // ids.numel() + 1
    ids = ids.repeat(reps)[:need].view(args.batch, args.seq).to("cuda:0")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    torch.cuda.reset_peak_memory_stats()
    step_times, losses = [], []
    with run_bench.MemorySampler(interval_s=0.1, device=args.device) as mem:
        for step in range(args.warmup_steps + args.steps):
            torch.cuda.synchronize()
            t = time.monotonic()
            out = model(input_ids=ids, labels=ids)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.monotonic() - t
            if step >= args.warmup_steps:
                step_times.append(dt)
                losses.append(round(float(out.loss.detach()), 4))
    med = statistics.median(step_times)
    result["step_seconds"] = [round(x, 4) for x in step_times]
    result["losses"] = losses
    result["summary"] = {
        "step_seconds_median": round(med, 4),
        "steps_per_second": round(1 / med, 3),
        "tokens_per_second": round(args.batch * args.seq / med, 1),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "vram_peak_mib_sysfs": mem.vram_peak,
        "gpu_power_w_avg": ((mem.telemetry_summary() or {}).get("power_w") or {}).get("avg"),
        "gpu_power_w_max": ((mem.telemetry_summary() or {}).get("power_w") or {}).get("max"),
    }
    result["telemetry"] = mem.telemetry_summary()
    result["gpu_after"] = run_bench.gpu_state(args.device)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
