#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David Jaramillo Ortiz
"""
run_suite.py — run a list of benchmark tests in sequence.

The suite file is JSON:
{
  "name": "round2",
  "servers": {
     "rocm":   {"port": 11434, "env": {"OLLAMA_VULKAN": "false", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"}},
     "vulkan": {"port": 11441, "env": {"OLLAMA_VULKAN": "true", "ROCR_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": "1"}}
  },
  "models_dir": "${LINUX_AI_BENCH_MODELS}",   # folder with the Ollama model store; set the environment variable
  "tests": [
     {"id": "olmo3-rocm-short", "server": "rocm", "model": "olmo-3:7b-instruct", "prompt": "short", "runs": 3, "warmup": 1}
  ]
}

Before every test the runner checks that the measured GPU is free: VRAM used must be below
--max-vram-before MiB and no other compute process may hold more than --max-other-vram MiB.
If the GPU is not free, or another process starts using it during a test, the suite stops,
keeps the results written so far and records why.

Only temporary Ollama servers started by this script are stopped at the end.
Python standard library only. No sudo.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench  # noqa: E402

HERE = Path(__file__).resolve().parent

SHORT_PROMPT = run_bench.DEFAULT_PROMPT
_PARA = (
    "The small library on the corner of Maple Street opens every morning at eight. "
    "Marta, the librarian, arranges the returned books on a wooden cart and checks each one for loose pages. "
    "Children from the nearby school visit after lunch to read stories about rivers, mountains and old trains. "
    "In winter the windows fog up, so Marta wipes them with a cloth and turns on the yellow lamps. "
)
LONG_PROMPT = "Read the following text carefully.\n\n" + _PARA * 16 + "\n\nSummarize the text in three sentences."
# Context-scaling prompts: about 3.3k, 14k and 28k tokens (checked at run time via prompt_eval_count).
CTX4K_PROMPT = "Read the following text carefully.\n\n" + _PARA * 40 + "\n\nSummarize the text in three sentences."
CTX16K_PROMPT = "Read the following text carefully.\n\n" + _PARA * 170 + "\n\nSummarize the text in three sentences."
CTX32K_PROMPT = "Read the following text carefully.\n\n" + _PARA * 340 + "\n\nSummarize the text in three sentences."
PROMPTS = {"short": SHORT_PROMPT, "long": LONG_PROMPT, "ctx4k": CTX4K_PROMPT,
           "ctx16k": CTX16K_PROMPT, "ctx32k": CTX32K_PROMPT}


def gpu_clients(device: str) -> list[dict]:
    return run_bench.gpu_state(device).get("clients", [])


# The GPU is free when total VRAM is low and no other non-desktop process holds much VRAM.
# Sleeping servers are handled in read_gpu_clients(), which ignores purgeable resident memory.
def check_gpu_free(device: str, max_vram_before: float, max_other_vram: float, allowed: set[str]) -> tuple[bool, dict]:
    state = run_bench.gpu_state(device)
    reasons = []
    if state.get("vram_used_mib") is not None and state["vram_used_mib"] > max_vram_before:
        reasons.append(f"VRAM in use {state['vram_used_mib']} MiB > {max_vram_before} MiB")
    for c in state.get("clients", []):
        if c["process"] in allowed or c.get("owner") == "ollama-system":
            continue
        if c["vram_mib"] > max_other_vram:
            reasons.append(f"{c['process']} ({c.get('owner')}) holds {c['vram_mib']} MiB VRAM")
    state["free"] = not reasons
    state["reasons"] = reasons
    return not reasons, state


def wait_http(url: str, timeout: float = 60) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url + "/api/version", timeout=3).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def port_busy(port: int) -> bool:
    out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout
    return any(line.split()[3].endswith(f":{port}") for line in out.splitlines()[1:] if len(line.split()) > 3)


class Server:
    def __init__(self, name: str, cfg: dict, models_dir: str, log_dir: Path) -> None:
        self.name = name
        self.port = int(cfg["port"])
        self.env = dict(cfg.get("env", {}))
        self.models_dir = models_dir
        self.log_path = log_dir / f"ollama-{name}-{self.port}.log"
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        if port_busy(self.port):
            raise RuntimeError(f"port {self.port} already in use; not starting {self.name}")
        env = dict(os.environ)
        env.update({
            "OLLAMA_HOST": f"127.0.0.1:{self.port}",
            "OLLAMA_MODELS": os.path.expanduser(os.path.expandvars(self.models_dir)),
            "OLLAMA_KEEP_ALIVE": "10m",
        })
        env.update(self.env)
        log = open(self.log_path, "a")
        self.proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        if not wait_http(self.url):
            raise RuntimeError(f"Ollama {self.name} did not start on port {self.port}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc = None

    def unload(self, model: str) -> None:
        try:
            req = urllib.request.Request(self.url + "/api/generate",
                                         data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            pass
        for _ in range(30):
            try:
                ps = json.loads(urllib.request.urlopen(self.url + "/api/ps", timeout=10).read())
                if not ps.get("models"):
                    break
            except Exception:
                break
            time.sleep(1)

    def discovery(self) -> list[str]:
        try:
            text = self.log_path.read_text(errors="replace")
        except OSError:
            return []
        return sorted({line.split("msg=", 1)[1][:220] for line in text.splitlines() if 'msg="inference compute"' in line})


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a suite of linux-ai-bench tests in sequence.")
    ap.add_argument("suite", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output folder for this suite run")
    ap.add_argument("--device", default="0000:03:00.0", help="GPU PCI address to measure (default RX 9070)")
    ap.add_argument("--max-vram-before", type=float, default=600, help="MiB of VRAM allowed in use before a test")
    ap.add_argument("--max-other-vram", type=float, default=300, help="MiB of VRAM another process may hold")
    ap.add_argument("--only", nargs="*", help="run only these test ids")
    args = ap.parse_args()

    suite = json.loads(args.suite.read_text())
    # models_dir may use ${VAR}; refuse to run if the variable is missing, so Ollama does not fall back to its default store.
    models_dir = os.path.expandvars(suite.get("models_dir", ""))
    if not models_dir or "$" in models_dir:
        print(f"models_dir is not set: {suite.get('models_dir')!r}. Export LINUX_AI_BENCH_MODELS first.", file=sys.stderr)
        return 2
    suite["models_dir"] = models_dir
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    allowed = {"Xwayland", "plasmashell", "firefox", "grok-bot", "Grok", "kwin_wayland"}

    servers: dict[str, Server] = {}
    manifest = {
        "suite": suite.get("name"),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": args.device,
        "tests": [],
        "stopped_reason": None,
        "servers": {},
    }
    current: Server | None = None
    rc = 0
    try:
        for test in suite["tests"]:
            if args.only and test["id"] not in args.only:
                continue
            sname = test["server"]
            if current is not None and current.name != sname:
                current.stop()
                current = None
                time.sleep(3)
            free, state = check_gpu_free(args.device, args.max_vram_before, args.max_other_vram, allowed)
            entry = {"id": test["id"], "server": sname, "model": test["model"], "prompt": test.get("prompt", "short"),
                     "gpu_before": state}
            if not free:
                entry["status"] = "skipped: GPU not free"
                manifest["tests"].append(entry)
                manifest["stopped_reason"] = f"GPU not free before {test['id']}: {'; '.join(state['reasons'])}"
                print(manifest["stopped_reason"], file=sys.stderr)
                rc = 2
                break
            if current is None:
                current = servers.get(sname) or Server(sname, suite["servers"][sname], suite["models_dir"], out)
                servers[sname] = current
                current.start()
                manifest["servers"][sname] = {"port": current.port, "env": current.env,
                                              "discovery": current.discovery(), "log": current.log_path.name}
            prompt_label = test.get("prompt", "short")
            prompt = PROMPTS.get(prompt_label, prompt_label)
            result_path = out / f"{test['id']}.json"
            cmd = [sys.executable, str(HERE / "run_bench.py"), "--backend", "ollama", "--model", test["model"],
                   "--runs", str(test.get("runs", 3)), "--warmup", str(test.get("warmup", 1)),
                   "--gen-tokens", str(test.get("gen_tokens", 128)), "--vram-device", args.device,
                   "--ollama-url", current.url, "--engine-log", str(current.log_path),
                   "--gpu-backend", sname, "--test-id", test["id"], "--prompt", prompt,
                   "--prompt-label", prompt_label, "--output", str(result_path)]
            if test.get("vary_prompt", True):
                cmd.append("--vary-prompt")
            if test.get("num_ctx"):
                cmd += ["--num-ctx", str(test["num_ctx"])]
            if test.get("save_response"):
                cmd += ["--save-response", str(test["save_response"])]
            if test.get("think"):
                cmd += ["--think", test["think"]]
            if test.get("timeout"):
                cmd += ["--timeout", str(test["timeout"])]
            print(f"== {test['id']} {datetime.now().strftime('%H:%M:%S')} vram={state.get('vram_used_mib')} MiB", flush=True)
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            entry["duration_s"] = round(time.time() - t0, 1)
            entry["exit_code"] = proc.returncode
            entry["result_file"] = result_path.name
            if proc.returncode != 0:
                entry["stderr"] = proc.stderr[-1000:]
            current.unload(test["model"])
            time.sleep(2)
            after = run_bench.gpu_state(args.device)
            entry["gpu_after_unload"] = after
            entry["status"] = "done" if proc.returncode == 0 else "failed"
            manifest["tests"].append(entry)
            # During/after the test: did another process take VRAM?
            intruders = [c for c in after.get("clients", [])
                         if c["process"] not in allowed and c.get("owner") != "ollama-system"
                         and c["vram_mib"] > args.max_other_vram]
            if result_path.exists():
                res = json.loads(result_path.read_text())
                for run in res.get("runs", []):
                    for c in run.get("gpu_clients_after") or []:
                        if c["process"] not in allowed and c.get("owner") != "ollama-system" \
                                and c["vram_mib"] > args.max_other_vram:
                            intruders.append(c)
            if intruders:
                manifest["stopped_reason"] = f"another process used the GPU during {test['id']}: " + \
                    ", ".join(sorted({f"{c['process']} {c['vram_mib']} MiB" for c in intruders}))
                print(manifest["stopped_reason"], file=sys.stderr)
                rc = 3
                break
            (out / "suite-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        for s in servers.values():
            s.stop()
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (out / "suite-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Suite finished rc={rc}; manifest {out / 'suite-manifest.json'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
