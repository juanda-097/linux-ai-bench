#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""
run_bench.py — reproducible local LLM benchmark harness (scaffold, v0.1).

Backends (--backend):
  ollama             Ollama HTTP API on localhost (uses whatever GPU Ollama picks)
  llama-cpp-rocm     llama-bench built with HIP/ROCm (AMD)
  llama-cpp-vulkan   llama-bench built with Vulkan (AMD, Intel, NVIDIA)
  llama-cpp-sycl     llama-bench built with SYCL (Intel)
  llama-cpp-cuda     llama-bench built with CUDA (NVIDIA)

For llama.cpp backends, --model is the path to a GGUF file.
For ollama, --model is the Ollama model name (for example "gemma4:26b-a4b-it-qat").

Each measured run records:
  prompt_tokens_per_second, generation_tokens_per_second, latency_ms
  (time to first token for Ollama; total test time for llama-bench),
  vram_peak_mib, ram_peak_used_mib, exit_code, error.

--dry-run prints the commands and writes a result file with null metrics.
It never loads a model, so it is safe to run anywhere.

Only the Python standard library is used.

Examples:
  python3 scripts/run_bench.py --backend ollama --model gemma4:26b-a4b-it-qat --dry-run
  python3 scripts/run_bench.py --backend llama-cpp-vulkan --model ~/models/small.gguf --runs 3
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_sysinfo  # noqa: E402  (same folder, stdlib-only helper)

HARNESS_VERSION = "0.2.0"
SCHEMA_VERSION = "0.2.0"
AUTHOR = "Juan David Jaramillo Ortiz"

LLAMA_BACKENDS = {
    "llama-cpp-rocm": "rocm",
    "llama-cpp-vulkan": "vulkan",
    "llama-cpp-sycl": "sycl",
    "llama-cpp-cuda": "cuda",
}
BACKENDS = ["ollama", *LLAMA_BACKENDS]

DEFAULT_PROMPT = (
    "Explain in three short paragraphs why reproducible benchmarks matter "
    "for comparing local AI software on Linux."
)


# --------------------------------------------------------------------------- #
# Memory sampling
# --------------------------------------------------------------------------- #

def drm_card_pci(card: Path) -> str | None:
    """PCI address (for example 0000:03:00.0) of a DRM card, from its sysfs symlink."""
    try:
        name = os.path.basename(os.path.realpath(card / "device"))
    except OSError:
        return None
    return name if re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]$", name) else None


def read_vram_by_device() -> dict[str, float]:
    """VRAM in use (MiB) per DRM card, keyed by PCI address or card name."""
    usage: dict[str, float] = {}
    for path in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used")):
        card = path.parent.parent
        if "-" in card.name:
            continue
        try:
            usage[drm_card_pci(card) or card.name] = round(int(path.read_text().strip()) / 2**20, 1)
        except (OSError, ValueError):
            continue
    return usage


def read_vram_used_mib(device: str | None = None) -> float | None:
    """VRAM in use (AMD and Intel expose this in sysfs).

    With device (PCI address such as 0000:03:00.0 or card name such as card1), only that GPU
    is read. Without it, the sum across DRM devices is returned.
    """
    if device:
        by_dev = read_vram_by_device()
        if device in by_dev:
            return by_dev[device]
        for card in Path("/sys/class/drm").glob("card[0-9]*"):
            if card.name == device and "-" not in card.name:
                pci = drm_card_pci(card)
                return by_dev.get(pci) if pci else None
        return None
    total = 0
    found = False
    for path in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"):
        try:
            total += int(path.read_text().strip())
            found = True
        except (OSError, ValueError):
            continue
    if not found and shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            ).stdout
            values = [float(v) for v in out.split() if v.replace(".", "", 1).isdigit()]
            if values:
                return round(sum(values), 1)
        except (OSError, subprocess.TimeoutExpired):
            return None
    return round(total / 2**20, 1) if found else None


def read_ram_used_mib() -> float | None:
    """System RAM in use (total minus available), in MiB."""
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        return None
    if "MemTotal" not in values or "MemAvailable" not in values:
        return None
    return round((values["MemTotal"] - values["MemAvailable"]) / 1024, 1)


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_float(path: Path) -> float | None:
    try:
        return float(path.read_text().strip())
    except (OSError, ValueError):
        return None


def list_drm_cards() -> list[Path]:
    """DRM card directories (card1, card2, ...), without connectors."""
    return [c for c in sorted(Path("/sys/class/drm").glob("card[0-9]*")) if "-" not in c.name]


def resolve_card(device: str | None) -> Path | None:
    """DRM card for a PCI address (0000:03:00.0) or card name (card1)."""
    if not device:
        return None
    for card in list_drm_cards():
        if card.name == device or drm_card_pci(card) == device:
            return card
    return None


def read_cpu_times() -> tuple[int, int] | None:
    """(busy, total) jiffies from the aggregate 'cpu' line of /proc/stat."""
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu "):
                vals = [int(v) for v in line.split()[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
                total = sum(vals[:8])
                return total - idle, total
    except (OSError, ValueError, IndexError):
        return None
    return None


def _hwmon_dir(card: Path) -> Path | None:
    hwmons = sorted((card / "device" / "hwmon").glob("hwmon*"))
    return hwmons[0] if hwmons else None


def read_gpu_sensors(card: Path) -> dict:
    """GPU busy %, temperatures, power and clocks from amdgpu sysfs (no sudo needed)."""
    out: dict = {
        "gpu_busy_percent": _read_float(card / "device" / "gpu_busy_percent"),
        "mem_busy_percent": _read_float(card / "device" / "mem_busy_percent"),
    }
    hw = _hwmon_dir(card)
    if hw is not None:
        for temp in sorted(hw.glob("temp*_input")):
            label = None
            try:
                label = temp.with_name(temp.name.replace("_input", "_label")).read_text().strip()
            except OSError:
                pass
            value = _read_float(temp)
            out[f"temp_{label or temp.name.split('_')[0]}_c"] = round(value / 1000, 1) if value is not None else None
        power = _read_float(hw / "power1_average")
        if power is None:
            power = _read_float(hw / "power1_input")
        out["power_w"] = round(power / 1e6, 1) if power is not None else None
        for freq in sorted(hw.glob("freq*_input")):
            label = None
            try:
                label = freq.with_name(freq.name.replace("_input", "_label")).read_text().strip()
            except OSError:
                pass
            value = _read_float(freq)
            out[f"{label or freq.name.split('_')[0]}_mhz"] = round(value / 1e6, 1) if value is not None else None
    return out


def read_cpu_sensors() -> dict:
    """CPU temperature (k10temp/coretemp/zenpower) and average current core clock."""
    out: dict = {"cpu_temp_c": None, "cpu_freq_mhz": None}
    for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        if name in ("k10temp", "coretemp", "zenpower"):
            value = _read_float(hw / "temp1_input")
            if value is not None:
                out["cpu_temp_c"] = round(value / 1000, 1)
                break
    freqs = []
    for f in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        v = _read_float(f)
        if v is not None:
            freqs.append(v / 1000)
    if freqs:
        out["cpu_freq_mhz"] = round(sum(freqs) / len(freqs), 1)
    return out


def read_gpu_clients(card: Path) -> list[dict]:
    """Per-process memory on one GPU (VRAM and GTT, MiB), from /proc/*/fdinfo.

    Only the process name is recorded, never the command line (which may contain personal paths).
    Shows whether the engine keeps the model in VRAM or spills it to system memory (GTT).
    """
    pci = drm_card_pci(card)
    clients: dict[str, dict] = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            fds = list((proc / "fdinfo").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                text = fd.read_text()
            except OSError:
                continue
            if "drm-driver" not in text or (pci and f"drm-pdev:\t{pci}" not in text):
                continue
            fields = {}
            client_id = None
            for line in text.splitlines():
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "drm-client-id":
                    client_id = value
                elif key in ("drm-resident-vram", "drm-resident-gtt", "drm-memory-vram", "drm-memory-gtt",
                            "drm-purgeable-vram"):
                    try:
                        fields[key] = int(value.split()[0])
                    except (ValueError, IndexError):
                        pass
            if client_id is None:
                continue
            resident = fields.get("drm-resident-vram", fields.get("drm-memory-vram", 0))
            # Sleeping servers (e.g. llama-server --sleep-idle-seconds) keep purgeable VRAM that is
            # already released from the device; count only non-purgeable resident VRAM.
            vram = max(0, resident - fields.get("drm-purgeable-vram", 0))
            gtt = fields.get("drm-resident-gtt", fields.get("drm-memory-gtt", 0))
            try:
                name = (proc / "comm").read_text().strip()
            except OSError:
                name = "?"
            try:
                exe = os.path.realpath(os.readlink(proc / "exe"))
            except OSError:
                exe = ""
            # Which install the process belongs to, without personal paths.
            if "/ollama/" in exe and exe.startswith("/usr/local/lib/ollama"):
                owner = "ollama-system"
            else:
                # Any other GPU process: do not record its install folder, which may name private programs.
                owner = "other-local-server" if name == "llama-server" else "other"
            entry = clients.setdefault(f"{proc.name}:{client_id}", {
                "process": name,
                "owner": owner,
                "vram_mib": round(vram / 1024, 1), "gtt_mib": round(gtt / 1024, 1),
                "vram_resident_mib": round(resident / 1024, 1),
            })
            clients[f"{proc.name}:{client_id}"] = entry
    rows = [c for c in clients.values() if c["vram_mib"] >= 1 or c["gtt_mib"] >= 1]
    return sorted(rows, key=lambda c: -(c["vram_mib"] + c["gtt_mib"]))


class MemorySampler:
    """Poll telemetry in a background thread: peaks plus a raw time series per run."""

    def __init__(self, interval_s: float = 0.25, device: str | None = None) -> None:
        self.interval_s = interval_s
        self.device = device
        self.card = resolve_card(device)
        self.vram_baseline: float | None = None
        self.vram_peak: float | None = None
        self.ram_peak: float | None = None
        self.samples: list[dict] = []
        self._prev_cpu: tuple[int, int] | None = None
        self._t0 = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        vram = read_vram_used_mib(self.device)
        ram = read_ram_used_mib()
        if vram is not None:
            if self.vram_baseline is None:
                self.vram_baseline = vram
            self.vram_peak = vram if self.vram_peak is None else max(self.vram_peak, vram)
        if ram is not None:
            self.ram_peak = ram if self.ram_peak is None else max(self.ram_peak, ram)

        row: dict = {"t_s": round(time.monotonic() - self._t0, 3), "ram_used_mib": ram}
        cpu = read_cpu_times()
        cpu_pct = None
        if cpu is not None and self._prev_cpu is not None:
            d_busy, d_total = cpu[0] - self._prev_cpu[0], cpu[1] - self._prev_cpu[1]
            if d_total > 0:
                cpu_pct = round(100 * d_busy / d_total, 1)
        if cpu is not None:
            self._prev_cpu = cpu
        row["cpu_percent"] = cpu_pct
        row.update(read_cpu_sensors())
        row["vram_used_mib"] = vram
        if self.card is not None:
            gtt = _read_int(self.card / "device" / "mem_info_gtt_used")
            row["gtt_used_mib"] = round(gtt / 2**20, 1) if gtt is not None else None
            row.update(read_gpu_sensors(self.card))
        else:
            row["gpus"] = {}
            for card in list_drm_cards():
                key = drm_card_pci(card) or card.name
                used = _read_int(card / "device" / "mem_info_vram_used")
                gtt = _read_int(card / "device" / "mem_info_gtt_used")
                info = {
                    "vram_used_mib": round(used / 2**20, 1) if used is not None else None,
                    "gtt_used_mib": round(gtt / 2**20, 1) if gtt is not None else None,
                }
                info.update(read_gpu_sensors(card))
                row["gpus"][key] = info
        self.samples.append(row)

    @property
    def vram_increase(self) -> float | None:
        """Peak minus the value just before the run started (approximate memory added by the run)."""
        if self.vram_peak is None or self.vram_baseline is None:
            return None
        return round(self.vram_peak - self.vram_baseline, 1)

    def telemetry_summary(self) -> dict:
        """Min/avg/max of each numeric sample field over this run."""
        def stats(values: list[float]) -> dict | None:
            vals = [v for v in values if v is not None]
            if not vals:
                return None
            return {"min": round(min(vals), 1), "avg": round(sum(vals) / len(vals), 1), "max": round(max(vals), 1)}

        out: dict = {"samples": len(self.samples), "interval_s": self.interval_s}
        keys = set()
        for row in self.samples:
            keys.update(k for k, v in row.items() if k != "gpus" and (isinstance(v, (int, float)) or v is None))
        keys.discard("t_s")
        for key in sorted(keys):
            out[key] = stats([row.get(key) for row in self.samples])
        gpu_keys: dict[str, set] = {}
        for row in self.samples:
            for gpu, info in (row.get("gpus") or {}).items():
                gpu_keys.setdefault(gpu, set()).update(info)
        if gpu_keys:
            out["gpus"] = {
                gpu: {k: stats([((row.get("gpus") or {}).get(gpu) or {}).get(k) for row in self.samples])
                      for k in sorted(fields)}
                for gpu, fields in gpu_keys.items()
            }
        return out

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "MemorySampler":
        self._t0 = time.monotonic()
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sample()


def empty_run(index: int, warmup: bool) -> dict:
    """A run record with all metrics unset."""
    return {
        "run_index": index,
        "warmup": warmup,
        "prompt_tokens_per_second": None,
        "generation_tokens_per_second": None,
        "latency_ms": None,
        "latency_kind": None,
        "vram_peak_mib": None,
        "vram_baseline_mib": None,
        "vram_increase_mib": None,
        "load_duration_ms": None,
        "prompt_eval_duration_ms": None,
        "eval_duration_ms": None,
        "total_duration_ms": None,
        "wall_time_ms": None,
        "prompt_eval_count": None,
        "eval_count": None,
        "prompt_chars": None,
        "response_excerpt": None,
        "thinking_chars": None,
        "ram_peak_used_mib": None,
        "telemetry": None,
        "exit_code": None,
        "error": None,
    }


RAW_SAMPLES: list[dict] = []  # raw time series of every run, written next to the result


def attach_telemetry(record: dict, mem: "MemorySampler", index: int, warmup: bool) -> None:
    """Copy peaks and telemetry summary into the run record; keep raw samples for the sidecar file."""
    record["vram_peak_mib"], record["ram_peak_used_mib"] = mem.vram_peak, mem.ram_peak
    record["vram_baseline_mib"], record["vram_increase_mib"] = mem.vram_baseline, mem.vram_increase
    record["telemetry"] = mem.telemetry_summary()
    if mem.card is not None:
        record["gpu_clients_after"] = read_gpu_clients(mem.card)
    RAW_SAMPLES.append({
        "run_index": index,
        "warmup": warmup,
        "vram_device": mem.device,
        "samples": mem.samples,
    })


def llama_command(args: argparse.Namespace) -> list[str]:
    """Build the llama-bench command. -p = prompt tokens, -n = generated tokens."""
    return [
        args.llama_bench, "-m", args.model,
        "-p", str(args.prompt_tokens), "-n", str(args.gen_tokens),
        "-ngl", str(args.gpu_layers), "-r", "1", "-o", "json",
    ]


def run_llama_once(args: argparse.Namespace, index: int, warmup: bool) -> dict:
    """Run llama-bench once and parse its JSON output."""
    record = empty_run(index, warmup)
    cmd = llama_command(args)
    if shutil.which(cmd[0]) is None and not Path(cmd[0]).exists():
        record["error"] = f"llama-bench not found: {cmd[0]}"
        return record
    t_start = time.monotonic()
    try:
        with MemorySampler(interval_s=args.sample_interval, device=args.vram_device) as mem:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        record["error"] = f"timed out after {args.timeout}s"
        attach_telemetry(record, mem, index, warmup)
        return record
    except OSError as exc:
        record["error"] = f"could not start llama-bench: {exc}"
        return record

    record["exit_code"] = proc.returncode
    record["wall_time_ms"] = round((time.monotonic() - t_start) * 1000, 2)
    attach_telemetry(record, mem, index, warmup)
    if proc.returncode != 0:
        record["error"] = (proc.stderr or proc.stdout).strip()[-2000:] or "llama-bench failed"
        return record
    try:
        rows = json.loads(proc.stdout)
        for row in rows:
            # A prompt-processing test has n_gen == 0; a generation test has n_prompt == 0.
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                record["prompt_tokens_per_second"] = round(float(row["avg_ts"]), 2)
            elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
                record["generation_tokens_per_second"] = round(float(row["avg_ts"]), 2)
            if row.get("avg_ns") is not None:
                total = float(row["avg_ns"]) / 1e6
                record["latency_ms"] = round((record["latency_ms"] or 0) + total, 2)
        record["latency_kind"] = "llama_bench_total_test_time"
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        record["error"] = f"could not parse llama-bench JSON: {exc}"
    return record


def ollama_request(args: argparse.Namespace, payload: dict) -> dict:
    """POST JSON to the local Ollama API and return the decoded response."""
    req = urllib.request.Request(
        args.ollama_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_ollama_once(args: argparse.Namespace, index: int, warmup: bool) -> dict:
    """Generate once with Ollama and read the timing fields it returns (nanoseconds)."""
    record = empty_run(index, warmup)
    prompt = args.prompt
    if args.vary_prompt:
        # Change the beginning of the prompt so Ollama's prompt cache cannot reuse it.
        prompt = f"Request {index}{' warmup' if warmup else ''}. " + prompt
    options = {"num_predict": args.gen_tokens, "temperature": 0, "seed": 42}
    if args.num_ctx:
        options["num_ctx"] = args.num_ctx
    payload = {
        "model": redact_home(args.model),
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if args.think != "default":
        payload["think"] = False if args.think == "off" else args.think
    record["prompt_chars"] = len(prompt)
    t_start = time.monotonic()
    try:
        with MemorySampler(interval_s=args.sample_interval, device=args.vram_device) as mem:
            data = ollama_request(args, payload)
        record["exit_code"] = 0
    except urllib.error.HTTPError as exc:
        record["exit_code"] = exc.code
        record["error"] = f"Ollama HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}"
        return record
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        record["error"] = f"cannot reach Ollama at {args.ollama_url}: {exc}"
        return record
    except json.JSONDecodeError as exc:
        record["error"] = f"invalid JSON from Ollama: {exc}"
        return record
    finally:
        record["wall_time_ms"] = round((time.monotonic() - t_start) * 1000, 2)
        if "mem" in locals():
            attach_telemetry(record, mem, index, warmup)

    def rate(count_key: str, dur_key: str) -> float | None:
        count, dur = data.get(count_key), data.get(dur_key)
        if count and dur:
            return round(count / (dur / 1e9), 2)
        return None

    for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration"):
        if data.get(key) is not None:
            record[f"{key}_ms"] = round(data[key] / 1e6, 2)
    for key in ("prompt_eval_count", "eval_count"):
        if data.get(key) is not None:
            record[key] = data[key]
    record["prompt_tokens_per_second"] = rate("prompt_eval_count", "prompt_eval_duration")
    record["generation_tokens_per_second"] = rate("eval_count", "eval_duration")
    # load_duration + prompt_eval_duration approximates time to first token.
    if data.get("prompt_eval_duration") is not None:
        ttft = (data.get("load_duration") or 0) + data["prompt_eval_duration"]
        record["latency_ms"] = round(ttft / 1e6, 2)
        record["latency_kind"] = "time_to_first_token"
    if args.save_response:
        record["response_excerpt"] = str(data.get("response", ""))[:args.save_response]
        if data.get("thinking"):
            record["thinking_chars"] = len(str(data["thinking"]))
    if data.get("error"):
        record["error"] = str(data["error"])
    return record


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def ollama_get(args: argparse.Namespace, path: str, payload: dict | None = None) -> dict | None:
    """Call a local Ollama API endpoint; return None on any failure."""
    try:
        url = args.ollama_url.rstrip("/") + path
        if payload is None:
            req = urllib.request.Request(url)
        else:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def ollama_metadata(args: argparse.Namespace) -> dict:
    """Ollama version, model metadata (no paths, no templates) and loaded-model placement."""
    meta: dict = {"ollama_version": (ollama_get(args, "/api/version") or {}).get("version")}
    show = ollama_get(args, "/api/show", {"model": args.model}) or {}
    details = show.get("details") or {}
    info = show.get("model_info") or {}
    arch = info.get("general.architecture")
    meta["model"] = {
        "format": details.get("format"),
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "parameter_count": info.get("general.parameter_count"),
        "quantization_level": details.get("quantization_level"),
        "architecture": arch,
        "context_length_train": info.get(f"{arch}.context_length") if arch else None,
        "block_count": info.get(f"{arch}.block_count") if arch else None,
        "embedding_length": info.get(f"{arch}.embedding_length") if arch else None,
        "license": info.get("general.license"),
    }
    return meta


def ollama_loaded(args: argparse.Namespace) -> dict | None:
    """Placement of the loaded model from /api/ps: size, size in VRAM, context length."""
    ps = ollama_get(args, "/api/ps") or {}
    for m in ps.get("models", []):
        if args.model in (m.get("name"), m.get("model")):
            size, vram = m.get("size"), m.get("size_vram")
            return {
                "size_mib": round(size / 2**20, 1) if size else None,
                "size_vram_mib": round(vram / 2**20, 1) if vram is not None else None,
                "vram_fraction": round(vram / size, 3) if size and vram is not None else None,
                "context_length": m.get("context_length"),
                "runner": (m.get("runner") or {}).get("name") if isinstance(m.get("runner"), dict) else m.get("runner"),
            }
    return None


def detect_engine_backends() -> dict:
    """Which GPU backend libraries llama-server processes have loaded (from /proc/*/maps)."""
    found: dict[str, list[str]] = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc / "comm").read_text().strip() != "llama-server":
                continue
            maps = (proc / "maps").read_text()
        except OSError:
            continue
        libs = sorted({
            Path(line.split()[-1]).parent.name + "/" + Path(line.split()[-1]).name
            for line in maps.splitlines()
            if "libggml-" in line and line.split() and "/" in line.split()[-1]
            and not Path(line.split()[-1]).name.startswith("libggml-base")
        })
        # Group by the engine folder (parent of the backend folder), never by pid.
        try:
            exe = os.path.realpath(os.readlink(proc / "exe"))
        except OSError:
            exe = ""
        owner = "ollama" if "/ollama/" in exe or exe.endswith("/ollama") else Path(exe).parent.name or "?"
        found.setdefault(owner, set()).update(libs)
    return {k: sorted(v) for k, v in found.items()}


def engine_log_summary(path: Path | None) -> dict | None:
    """Extract GPU discovery, offload and memory placement lines from an engine log.

    Personal paths are removed: only the text after known markers is kept, and any
    '/home/...' or '/Users/...' path is replaced by '<path>'.
    """
    if path is None:
        return None
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        return {"error": f"cannot read engine log: {exc}"}
    keep = []
    markers = ("inference compute", "offloaded", "offloading", "model buffer size", "KV buffer size",
               "memory breakdown", "ROCm0", "Vulkan0", "using device", "compute buffer size",
               "library=", "load_backend", "n_ctx ")
    for line in text.splitlines():
        if any(m in line for m in markers) and "memory breakdown [MiB]" not in line:
            line = re.sub(r"/(home|Users)/\S+", "<path>", line.strip())
            line = re.sub(r"^time=\S+ level=\S+ source=\S+ ", "", line)
            keep.append(line[:300])
    # Keep only the most recent model load.
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if "load_model: loading model" in l]
    if starts:
        last = set(lines[starts[-1]:])
        keep = [k for k in keep if any(k in l for l in last)] or keep
    # De-duplicate in order.
    seen: list[str] = []
    for line in keep:
        if line not in seen:
            seen.append(line)
    return {"lines": seen[-40:]}


def software_versions() -> dict:
    """Kernel, Mesa and ROCm versions, when readable without sudo."""
    out: dict = {"kernel": platform.release(), "python": platform.python_version()}
    vk = collect_sysinfo.run_tool(["vulkaninfo", "--summary"])
    mesa = None
    if vk.get("output"):
        m = re.search(r"driverInfo\s*=\s*(.+)", vk["output"])
        mesa = m.group(1).strip() if m else None
    if mesa is None:
        glx = collect_sysinfo.run_tool(["glxinfo", "-B"])
        if glx.get("output"):
            m = re.search(r"OpenGL version string:\s*(.+)", glx["output"])
            mesa = m.group(1).strip() if m else None
    out["mesa"] = mesa
    rocm = None
    for cand in sorted(Path("/usr/local/lib/ollama").glob("rocm_v*")):
        rocm = cand.name.replace("rocm_v", "").replace("_", ".") + " (bundled with Ollama)"
    for f in (Path("/opt/rocm/.info/version"), Path("/opt/rocm/.info/version-dev")):
        if f.exists():
            try:
                rocm = f.read_text().strip() + " (/opt/rocm)"
            except OSError:
                pass
            break
    out["rocm"] = rocm
    smi = collect_sysinfo.run_tool(["amd-smi", "version"])
    out["amd_smi"] = smi["output"] if smi.get("available") and smi.get("status") == "ok" else None
    try:
        out["amdgpu_driver"] = Path("/sys/module/amdgpu/version").read_text().strip()
    except OSError:
        out["amdgpu_driver"] = "in-kernel (no version file)"
    return out


def gpu_state(device: str | None) -> dict:
    """VRAM/GTT use, runtime power state and processes on the measured GPU (process names only)."""
    card = resolve_card(device) if device else None
    if card is None:
        cards = list_drm_cards()
        card = max(cards, key=lambda c: _read_int(c / "device" / "mem_info_vram_total") or 0) if cards else None
    if card is None:
        return {}
    vram = _read_int(card / "device" / "mem_info_vram_used")
    gtt = _read_int(card / "device" / "mem_info_gtt_used")
    state = None
    try:
        state = (card / "device" / "power" / "runtime_status").read_text().strip()
    except OSError:
        pass
    return {
        "card": card.name,
        "pci": drm_card_pci(card),
        "vram_used_mib": round(vram / 2**20, 1) if vram is not None else None,
        "gtt_used_mib": round(gtt / 2**20, 1) if gtt is not None else None,
        "runtime_status": state,
        "clients": read_gpu_clients(card),
    }


def redact_home(text: str) -> str:
    """Replace the user's home directory with '~' so results do not contain the user name."""
    home = str(Path.home())
    return text.replace(home, "~") if home and home != "/" else text


def planned_command(args: argparse.Namespace) -> list[str] | dict:
    """Describe what a real run would execute."""
    if args.backend == "ollama":
        return {
            "http": f"POST {args.ollama_url.rstrip('/')}/api/generate",
            "model": args.model,
            "num_predict": args.gen_tokens,
        }
    return llama_command(args)


def summarize(runs: list[dict]) -> dict:
    """Median of each metric over measured (non-warmup) runs without errors."""
    good = [r for r in runs if not r["warmup"] and r["error"] is None]

    def med(key: str) -> float | None:
        vals = [r[key] for r in good if r[key] is not None]
        return round(statistics.median(vals), 2) if vals else None

    return {
        "measured_runs_ok": len(good),
        "measured_runs_failed": len([r for r in runs if not r["warmup"] and r["error"] is not None]),
        "prompt_tokens_per_second_median": med("prompt_tokens_per_second"),
        "generation_tokens_per_second_median": med("generation_tokens_per_second"),
        "latency_ms_median": med("latency_ms"),
        "vram_peak_mib_max": max((r["vram_peak_mib"] for r in good if r["vram_peak_mib"] is not None), default=None),
        "load_duration_ms_first_run": next(
            (r.get("load_duration_ms") for r in runs if r.get("load_duration_ms") is not None), None),
        "prompt_eval_duration_ms_median": med("prompt_eval_duration_ms"),
        "eval_duration_ms_median": med("eval_duration_ms"),
        "total_duration_ms_median": med("total_duration_ms"),
        "wall_time_ms_median": med("wall_time_ms"),
        "vram_increase_mib_first_run": next(
            (r.get("vram_increase_mib") for r in runs if r.get("vram_increase_mib") is not None), None),
    }


def build_result(args: argparse.Namespace) -> dict:
    """Run the benchmark (or simulate it with --dry-run) and return the result record."""
    result = {
        "schema_version": SCHEMA_VERSION,
        "harness_version": HARNESS_VERSION,
        "is_example_placeholder": False,
        "dry_run": bool(args.dry_run),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": AUTHOR,
        "backend": args.backend,
        "llama_cpp_backend": LLAMA_BACKENDS.get(args.backend),
        "model": redact_home(args.model),
        "parameters": {
            "runs": args.runs,
            "warmup_runs": args.warmup,
            "prompt_tokens": args.prompt_tokens,
            "gen_tokens": args.gen_tokens,
            "gpu_layers": args.gpu_layers,
            "vram_device": args.vram_device,
            "num_ctx": args.num_ctx,
            "vary_prompt": bool(args.vary_prompt),
            "think": args.think,
            "prompt_label": args.prompt_label,
            "sample_interval_s": args.sample_interval,
            "timeout_s": args.timeout,
            "prompt": args.prompt if args.backend == "ollama" else None,
            "ollama_options": {"num_predict": args.gen_tokens, "temperature": 0, "seed": 42}
            if args.backend == "ollama" else None,
        },
        "software": software_versions(),
        "engine": None,
        "gpu_backend": args.gpu_backend,
        "test_id": args.test_id,
        "gpu_before": gpu_state(args.vram_device),
        "raw_samples_file": None,
        "planned_command": planned_command(args),
        "system": None if args.no_sysinfo else collect_sysinfo.collect(),
        "runs": [],
        "summary": None,
        "notes": "",
    }

    if args.dry_run:
        for i in range(1, args.runs + 1):
            run = empty_run(i, warmup=False)
            run["error"] = "dry run: not executed"
            result["runs"].append(run)
        result["summary"] = summarize(result["runs"])
        result["notes"] = "Dry run. No model was loaded and no metrics were measured."
        return result

    runner = run_ollama_once if args.backend == "ollama" else run_llama_once
    if args.backend == "ollama":
        result["engine"] = ollama_metadata(args)
    for w in range(args.warmup):
        result["runs"].append(runner(args, w + 1, warmup=True))
    for i in range(1, args.runs + 1):
        result["runs"].append(runner(args, i, warmup=False))
    if args.backend == "ollama" and result["engine"] is not None:
        result["engine"]["loaded_model"] = ollama_loaded(args)
        result["engine"]["llama_server_backends"] = detect_engine_backends()
    log_summary = engine_log_summary(args.engine_log)
    if log_summary is not None:
        result.setdefault("engine", {})
        if result["engine"] is None:
            result["engine"] = {}
        result["engine"]["log_summary"] = log_summary
    result["gpu_after"] = gpu_state(args.vram_device)
    result["summary"] = summarize(result["runs"])
    result["notes"] = (
        "Review before publishing: remove personal paths, check that the backend "
        "really used the GPU (engine logs), and confirm model file and quantization."
    )
    return result


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible local LLM benchmark harness (Python stdlib only)."
    )
    parser.add_argument("--backend", required=True, choices=BACKENDS, help="engine and GPU backend")
    parser.add_argument("--model", required=True, help="Ollama model name, or GGUF path for llama.cpp")
    parser.add_argument("--runs", type=int, default=3, help="measured runs (default: 3)")
    parser.add_argument("--warmup", type=int, default=1, help="warmup runs, excluded from the summary (default: 1)")
    parser.add_argument("--output", type=Path, help="write the result JSON here (default: results/<timestamp>-<backend>.json)")
    parser.add_argument("--dry-run", action="store_true", help="show the plan without loading any model")
    parser.add_argument("--prompt-tokens", type=int, default=512, help="llama-bench prompt length (default: 512)")
    parser.add_argument("--gen-tokens", type=int, default=128, help="tokens to generate (default: 128)")
    parser.add_argument("--gpu-layers", type=int, default=999, help="llama.cpp layers on the GPU (default: 999 = all)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt text used with Ollama")
    parser.add_argument("--llama-bench", default="llama-bench", help="llama-bench binary or path (use a ROCm/Vulkan/SYCL/CUDA build)")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--timeout", type=int, default=900, help="seconds before a single run is aborted")
    parser.add_argument("--no-sysinfo", action="store_true", help="do not embed system information")
    parser.add_argument("--save-response", type=int, default=0,
                        help="store the first N characters of each Ollama response (default 0 = off)")
    parser.add_argument("--think", choices=["default", "low", "medium", "high", "off"], default="default",
                        help="Ollama thinking mode for thinking models (default: model default)")
    parser.add_argument("--num-ctx", type=int, default=None, help="Ollama context size (default: Ollama default)")
    parser.add_argument("--vary-prompt", action="store_true",
                        help="prefix each run's prompt with a run number to defeat prompt caching")
    parser.add_argument("--prompt-label", default=None, help="label for the prompt, e.g. short or long")
    parser.add_argument("--gpu-backend", default=None, help="GPU backend of the engine, e.g. rocm or vulkan")
    parser.add_argument("--test-id", default=None, help="identifier of this test inside a suite")
    parser.add_argument("--sample-interval", type=float, default=0.25,
                        help="seconds between telemetry samples (default: 0.25)")
    parser.add_argument("--engine-log", type=Path, default=None,
                        help="engine log file (e.g. Ollama server log) to summarize GPU backend and offload")
    parser.add_argument("--vram-device", default=None,
                        help="measure VRAM of one GPU only: PCI address (0000:03:00.0) or card name (card1); "
                             "default sums all GPUs")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = build_result(args)

    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = "dryrun-" if args.dry_run else ""
        output = Path(__file__).resolve().parent.parent / "results" / f"{prefix}{stamp}-{args.backend}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if RAW_SAMPLES:
        samples_path = output.with_name(output.stem + ".samples.json")
        samples_path.write_text(json.dumps({
            "schema_version": SCHEMA_VERSION,
            "result_file": output.name,
            "created_at": result["created_at"],
            "runs": RAW_SAMPLES,
        }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        result["raw_samples_file"] = samples_path.name
        print(f"Raw samples written to {samples_path}")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Backend: {args.backend}")
    print("Planned command:", json.dumps(result["planned_command"]))
    print(f"Result written to {output}")
    failed = [r for r in result["runs"] if not r["warmup"] and r["error"] and not args.dry_run]
    if failed:
        print(f"{len(failed)} measured run(s) failed; see the result file.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
