#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Juan David
"""Shared helper for the round 5 ComfyUI reproduction tests (Linux).

This is a portable, commented copy of the helper used on 29 Dec 2026. It is imported by
comfyui_15914.py and comfyui_17436.py; run those scripts, not this file.
The existing ComfyUI installation is only read: every server writes to its own temporary folder.
Python standard library only; image analysis uses Pillow and NumPy from the ComfyUI environment.

Environment variables (set these to adapt the test to another machine):
  COMFYUI_DIR     ComfyUI checkout, default ~/ComfyUI.
  COMFYUI_PYTHON  Python interpreter of ComfyUI, default $COMFYUI_DIR/.venv/bin/python.
  RONDA5_OUT      Output folder, default results/ronda5-repro in this repository (ignored by git).
  GPU_PCI         PCI address of the GPU for VRAM/telemetry, for example 0000:03:00.0.
                  On the original RX 9070 it was 0000:03:00.0. Find yours with: lspci -D | grep -i -E 'vga|3d'
                  If unset, VRAM is summed across GPUs by the telemetry reader.
  GPU_INDEX       GPU index for AMD ROCm (HIP_VISIBLE_DEVICES), default 0.
                  Set GPU_VENDOR=other on NVIDIA, Intel or CPU to leave ComfyUI's default device selection.
  GPU_VENDOR      "amd" (default) or "other".
"""
import json, os, re, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path

# Locate the repository from this file: <repo>/scripts/ronda5/comfy_common.py.
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import bench_comfyui as bc  # Existing helpers for HTTP requests and the SDXL workflow.
import run_bench  # Existing background sampler for VRAM and power.

# Configuration: expand ~ so users can write paths such as ~/ComfyUI.
COMFY = Path(os.environ.get("COMFYUI_DIR", str(Path.home() / "ComfyUI"))).expanduser().resolve()
# Do not resolve symlinks in the interpreter path: that could leave the virtual environment.
PY = os.path.abspath(os.path.expanduser(os.environ.get("COMFYUI_PYTHON", str(COMFY / ".venv/bin/python"))))
OUT = Path(os.environ.get("RONDA5_OUT", str(REPO / "results/ronda5-repro"))).expanduser().resolve()
GPU_PCI = os.environ.get("GPU_PCI") or None
GPU_INDEX = os.environ.get("GPU_INDEX", "0")
GPU_VENDOR = os.environ.get("GPU_VENDOR", "amd").lower()

# The same landscape prompt and negative prompt as in the original tests.
PROMPT = bc.PROMPT
NEG = bc.NEGATIVE


def prepare():
    """Check prerequisites and create a separate output folder before using the GPU."""
    # Fail early with a clear message if the ComfyUI location is wrong.
    if not (COMFY / "main.py").is_file():
        sys.exit(f"ComfyUI not found in {COMFY}. Set COMFYUI_DIR.")
    if not Path(PY).is_file():
        sys.exit(f"Python interpreter not found: {PY}. Set COMFYUI_PYTHON.")
    if GPU_VENDOR not in ("amd", "other"):
        sys.exit("GPU_VENDOR must be 'amd' or 'other'.")
    # Protect the published measurements from being overwritten.
    if OUT == (REPO / "results/ronda5").resolve():
        sys.exit("RONDA5_OUT must not be the published results/ronda5 folder.")
    # Images are kept next to the JSON results so they can be inspected afterwards.
    (OUT / "images").mkdir(parents=True, exist_ok=True)


def zimage(seed, prefix):
    """Build the Z-Image Turbo workflow in ComfyUI's API format."""
    # Each numbered entry is a node; links are written as [source node id, output index].
    return {
        # Load the text encoder in the format expected by Z-Image (lumina2).
        "62": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        # Load the VAE, which converts the generated latent representation into pixels.
        "63": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        # Load the bf16 diffusion model using its stored weight type.
        "66": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        # Encode the positive and negative text prompts.
        "67": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["62", 0]}},
        "71": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["62", 0]}},
        # Create an empty 1024x1024 latent image.
        "68": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        # Set the flow-sampling shift used for Z-Image.
        "69": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3, "model": ["66", 0]}},
        # Generate in 8 steps without classifier-free guidance (cfg 1.0).
        "70": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0,
                "model": ["69", 0], "positive": ["67", 0], "negative": ["71", 0], "latent_image": ["68", 0]}},
        # Decode the latent image and save it as a PNG.
        "65": {"class_type": "VAEDecode", "inputs": {"samples": ["70", 0], "vae": ["63", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["65", 0]}},
    }


def sdxl(seed, prefix):
    """Build the SDXL base workflow: 1024x1024, 25 steps, cfg 7, Euler sampler."""
    wf = bc.workflow("sd_xl_base_1.0.safetensors", 1024, 1024, 25, 7.0, seed, "euler", "normal")
    # Give the saved image a name that identifies this run.
    wf["9"]["inputs"]["filename_prefix"] = prefix
    return wf


def pix(path):
    """Return image statistics and a hash of the decoded pixels."""
    # Run inside ComfyUI's Python because Pillow and NumPy are installed there.
    # The image is converted to RGB; a very low standard deviation means a nearly flat image.
    code = """
import sys, json, hashlib
from PIL import Image
import numpy as np
a = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype('float32')
print(json.dumps({
    'mean': round(float(a.mean()), 2),
    'std': round(float(a.std()), 2),
    # Fraction of pixels whose three color channels are all almost black.
    'black_fraction': round(float((a.max(axis=2) < 8).mean()), 4),
    # Hash pixels rather than PNG bytes, so identical images match even if file metadata differs.
    'sha256_pixels': hashlib.sha256(a.tobytes()).hexdigest()[:16],
    'size': list(a.shape)}))
"""
    p = subprocess.run([PY, "-c", code, str(path)], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(p.stdout)
    except Exception:
        # Keep the analysis error in the result instead of losing the whole run.
        return {"error": p.stderr[-300:]}


def redact(text):
    """Replace the current user's home directory before saving logs or errors."""
    return text.replace(str(Path.home()), "~")


def save(name, data, log):
    """Save one test's JSON and the matching engine log (do not publish raw logs)."""
    text = redact(json.dumps(data, indent=2) + "\n")
    (OUT / f"{name}.json").write_text(text)
    (OUT / f"{name}.server.log").write_text(redact(log))


class Server:
    """Context manager: start a fresh local ComfyUI server and always stop it afterwards."""

    def __init__(self, env_extra, flags):
        # A unique temporary directory avoids deleting files left by another run.
        self.tmp = tempfile.TemporaryDirectory(prefix="linux-ai-bench-ronda5-")
        self.work = Path(self.tmp.name)
        # Create the four writable folders that ComfyUI will use.
        for s in ("output", "temp", "user", "input"):
            (self.work / s).mkdir()
        # Ask the operating system for a free local port, so existing servers are not disturbed.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"

        # Start each server from a clean, known MIOpen and device configuration.
        self.env = dict(os.environ)
        for k in ("MIOPEN_FIND_MODE", "COMFYUI_ENABLE_MIOPEN", "CUDA_VISIBLE_DEVICES"):
            self.env.pop(k, None)
        self.env.update(env_extra)
        device_args = []
        if GPU_VENDOR == "amd":
            # Select the AMD GPU; within the server it becomes device 0.
            self.env["HIP_VISIBLE_DEVICES"] = GPU_INDEX
            device_args = ["--cuda-device", "0"]
        else:
            # On other GPUs, leave visibility to the caller and do not force an AMD setting.
            self.env.pop("HIP_VISIBLE_DEVICES", None)
        # Record which settings were active, so the result documents the experiment.
        self.env_rec = {k: self.env.get(k) for k in ("HIP_VISIBLE_DEVICES", "MIOPEN_FIND_MODE", "COMFYUI_ENABLE_MIOPEN")}

        # Listen only on localhost, isolate writable data, and disable custom nodes.
        self.cmd = [PY, "main.py", "--listen", "127.0.0.1", "--port", str(self.port)] + device_args + [
            "--output-directory", str(self.work / "output"), "--temp-directory", str(self.work / "temp"),
            "--user-directory", str(self.work / "user"), "--input-directory", str(self.work / "input"),
            "--database-url", "sqlite:///:memory:", "--disable-all-custom-nodes", "--disable-auto-launch"] + flags
        self.log_path = self.work / "comfy.log"

    def __enter__(self):
        # Combine standard output and errors into one log file.
        self.log = open(self.log_path, "w")
        try:
            # A new session lets us stop the server and any child processes together.
            self.proc = subprocess.Popen(self.cmd, cwd=str(COMFY), env=self.env,
                                         stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            self.log.close()
            self.tmp.cleanup()
            raise
        try:
            # Wait until the HTTP API answers.
            if not bc.wait_ready(self.base, self.proc):
                print(redact(self.logtext()[-3000:]), file=sys.stderr)
                raise RuntimeError("ComfyUI did not start")
        except BaseException:
            # Python does not call __exit__ if __enter__ fails, so clean up here.
            self.__exit__()
            raise
        return self

    def __exit__(self, *a):
        # Ask only the server started by this script to stop.
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Force termination if it does not stop within 30 seconds.
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()
        # Remove the temporary folder; callers save logs and images before leaving the context.
        self.tmp.cleanup()

    def logtext(self, start=0):
        """Read the log from a byte offset; progress bars use carriage returns, so split those too."""
        with open(self.log_path, "rb") as fh:
            fh.seek(start)
            return fh.read().decode("utf-8", "replace").replace("\r", "\n")

    def run(self, wf, steps):
        """Submit one workflow, wait for it, and collect timing, memory and image data."""
        # Remember where the log ends so only this run's messages are analyzed.
        start = self.log_path.stat().st_size
        rec = {"seconds": None, "error": None}
        t0 = time.monotonic()
        hist, pid = {}, None
        # Sample GPU memory four times per second while the image is generated.
        with run_bench.MemorySampler(interval_s=0.25, device=GPU_PCI) as mem:
            try:
                # Queue the workflow and keep the identifier assigned by ComfyUI.
                pid = bc.post(self.base + "/prompt", {"prompt": wf, "client_id": "linux-ai-bench-ronda5"})["prompt_id"]
                # Poll for completion, giving up after 20 minutes.
                while time.monotonic() - t0 < 1200:
                    hist = bc.get(self.base + f"/history/{pid}")
                    if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
                        break
                    time.sleep(0.1)
            except Exception as e:
                rec["error"] = f"request failed: {e}"
        # Client-side wall time, including submission and polling.
        rec["seconds"] = round(time.monotonic() - t0, 3)
        # Record errors reported by the server or a timeout.
        st = (hist.get(pid) or {}).get("status", {}) if pid else {}
        if st.get("status_str") == "error":
            rec["error"] = "ComfyUI error: " + json.dumps(st.get("messages"))[:600]
        elif pid and not st.get("completed"):
            rec["error"] = rec["error"] or "not completed"
        # Allow the server a moment to finish writing its log.
        time.sleep(0.3)
        chunk = self.logtext(start)

        # Extract sampling speed from the final progress-bar line.
        its = re.findall(rf"{steps}/{steps} \[(\d+:\d+)<[^\]]*,\s*([\d.]+)(it/s|s/it)\]", chunk)
        if its:
            v, u = float(its[-1][1]), its[-1][2]
            # Convert seconds per iteration into iterations per second when needed.
            ips = v if u == "it/s" else (1 / v if v else None)
            rec["iterations_per_second"] = round(ips, 3) if ips else None

        # Extract the server's own execution time; this is the time reported in the summary.
        m = re.search(r"Prompt executed in ([\d.]+) seconds", chunk)
        rec["prompt_executed_s"] = float(m.group(1)) if m else None
        # Keep warnings that may indicate invalid pixels or a different acceleration path.
        rec["log_warnings"] = sorted(set(l.strip()[:200] for l in chunk.splitlines() if re.search(r"nan|non-finite|inf\b|black|miopen|warning", l, re.I)))[:15]

        # Find the images produced by the workflow and analyze the first one.
        imgs = [self.work / "output" / im.get("subfolder", "") / im["filename"]
                for node in ((hist.get(pid) or {}).get("outputs") or {}).values() for im in node.get("images", [])]
        if imgs and imgs[0].exists():
            rec["image"] = pix(imgs[0])
            if rec["image"].get("std") is not None and rec["image"]["std"] < 2:
                rec["blank_or_black"] = True

        # Store whole-GPU memory before the run, peak memory, and average power.
        rec["vram_baseline_mib"], rec["vram_peak_mib"] = mem.vram_baseline, mem.vram_peak
        t = mem.telemetry_summary()
        rec["power_w_avg"] = (t.get("power_w") or {}).get("avg")
        return rec


def wait_gpu(max_s=1800):
    """Wait until the GPU uses less than 1500 MiB, and return the initial VRAM usage."""
    t0 = time.time()
    while True:
        used = run_bench.read_vram_used_mib(GPU_PCI)
        if used is None:
            # Without a memory reading, require the user to have checked the GPU manually.
            print("VRAM reading unavailable; make sure no other process is using the GPU.", flush=True)
            return None
        if used < 1500:
            return round(used, 1)
        if time.time() - t0 > max_s:
            raise RuntimeError(f"GPU busy: {used:.0f} MiB")
        # Check again every 30 seconds; never stop another user's process.
        print(f"GPU busy ({used:.0f} MiB), waiting", flush=True)
        time.sleep(30)
