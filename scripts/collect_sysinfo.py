#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""
collect_sysinfo.py — record the machine used for a benchmark run.

Collects, as JSON:
  * Linux distribution (/etc/os-release)
  * kernel and CPU architecture
  * CPU model, physical cores and logical threads
  * RAM total and available
  * GPUs, using whichever tools are installed:
      lspci, rocm-smi (AMD), vulkaninfo (Vulkan), nvidia-smi (NVIDIA),
      sycl-ls (Intel oneAPI), plus the DRM sysfs entries in /sys/class/drm.

Missing tools are reported as "not installed" instead of raising an error.
Only the Python standard library is used.

Privacy: hostnames, user names, serial numbers and UUIDs are NOT collected,
so the output can be shared after a quick review.

Usage:
  python3 scripts/collect_sysinfo.py              # JSON to stdout
  python3 scripts/collect_sysinfo.py -o sys.json  # JSON to a file
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "0.1.0"
TOOL_TIMEOUT_S = 20  # vulkaninfo can be slow on first run


def run_tool(args: list[str]) -> dict:
    """Run an external tool if it exists. Never raises; returns a status dict."""
    exe = shutil.which(args[0])
    if exe is None:
        return {"available": False, "status": "not installed", "output": None}
    try:
        proc = subprocess.run(
            [exe, *args[1:]],
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"available": True, "status": f"timed out after {TOOL_TIMEOUT_S}s", "output": None}
    except OSError as exc:
        return {"available": True, "status": f"could not run: {exc}", "output": None}
    status = "ok" if proc.returncode == 0 else f"exit code {proc.returncode}"
    text = proc.stdout if proc.returncode == 0 else (proc.stdout + proc.stderr)
    return {"available": True, "status": status, "output": text.strip()}


def read_text(path: Path) -> str | None:
    """Read a small text file; return None if it cannot be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def get_distro() -> dict:
    """Distribution name and version from /etc/os-release."""
    info: dict[str, str] = {}
    for line in (read_text(Path("/etc/os-release")) or "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip().strip('"')
    return {
        "name": info.get("NAME"),
        "pretty_name": info.get("PRETTY_NAME"),
        "version_id": info.get("VERSION_ID"),
        "id": info.get("ID"),
    }


def get_cpu() -> dict:
    """CPU model and core counts from /proc/cpuinfo."""
    model = None
    physical: set[tuple[str, str]] = set()
    logical = 0
    phys_id = core_id = None
    for line in (read_text(Path("/proc/cpuinfo")) or "").splitlines():
        if ":" not in line:
            # Blank line separates logical processors; store the pair seen.
            if phys_id is not None and core_id is not None:
                physical.add((phys_id, core_id))
            phys_id = core_id = None
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if key == "processor":
            logical += 1
        elif key == "model name" and model is None:
            model = value
        elif key == "physical id":
            phys_id = value
        elif key == "core id":
            core_id = value
    if phys_id is not None and core_id is not None:
        physical.add((phys_id, core_id))
    return {
        "model": model or platform.processor() or None,
        "physical_cores": len(physical) or None,
        "logical_threads": logical or os.cpu_count(),
        "architecture": platform.machine(),
    }


def get_memory() -> dict:
    """Total and available RAM in MiB from /proc/meminfo."""
    values: dict[str, int] = {}
    for line in (read_text(Path("/proc/meminfo")) or "").splitlines():
        match = re.match(r"(\w+):\s+(\d+) kB", line)
        if match:
            values[match.group(1)] = int(match.group(2))
    to_mib = lambda kb: round(kb / 1024, 1) if kb is not None else None
    return {
        "total_mib": to_mib(values.get("MemTotal")),
        "available_mib": to_mib(values.get("MemAvailable")),
    }


def get_drm_devices() -> list[dict]:
    """GPUs visible through the kernel DRM interface, with VRAM size if exposed."""
    devices = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if "-" in card.name:  # skip connectors such as card0-DP-1
            continue
        device = card / "device"
        vram = read_text(device / "mem_info_vram_total")
        devices.append({
            "card": card.name,
            "vendor_id": read_text(device / "vendor"),
            "device_id": read_text(device / "device"),
            "driver": os.path.basename(os.path.realpath(device / "driver"))
            if (device / "driver").exists() else None,
            "vram_total_mib": round(int(vram) / 2**20, 1) if vram and vram.isdigit() else None,
        })
    return devices


def get_gpus() -> dict:
    """Query every GPU tool that may be installed; keep raw output for review."""
    lspci = run_tool(["lspci", "-nn"])
    if lspci["output"]:
        # Keep only display-related PCI devices.
        lspci["output"] = [
            line for line in lspci["output"].splitlines()
            if re.search(r"VGA compatible controller|3D controller|Display controller", line)
        ]

    vulkan = run_tool(["vulkaninfo", "--summary"])
    if vulkan["output"]:
        # Keep device names, driver and API versions; drop the long extension lists.
        vulkan["output"] = [
            line.strip() for line in vulkan["output"].splitlines()
            if re.match(r"\s*(GPU\d+:|deviceName|driverName|driverInfo|driverVersion|apiVersion|deviceType|conformanceVersion)", line)
        ]

    return {
        "drm": get_drm_devices(),
        "lspci": lspci,
        "rocm_smi": run_tool(["rocm-smi", "--showproductname", "--showdriverversion", "--showmeminfo", "vram"]),
        "vulkaninfo": vulkan,
        "nvidia_smi": run_tool(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]),
        "sycl_ls": run_tool(["sycl-ls"]),
    }


def collect() -> dict:
    """Build the full system-information record."""
    return {
        "schema_version": SCHEMA_VERSION,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "distro": get_distro(),
        "kernel": platform.release(),
        "cpu": get_cpu(),
        "memory": get_memory(),
        "gpus": get_gpus(),
        "python": platform.python_version(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect Linux system and GPU information as JSON (stdlib only)."
    )
    parser.add_argument("-o", "--output", type=Path, help="write JSON to this file instead of stdout")
    args = parser.parse_args(argv)

    text = json.dumps(collect(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
