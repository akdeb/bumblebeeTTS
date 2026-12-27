"""Qwen3.5-2B on the Space's own CPU with llama.cpp: no GPU quota, so visitors can chat all day."""

import hashlib
import io
import os
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

BUILD = "b13731"
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-ubuntu-x64.tar.gz"
SHA256 = "c5bc6cea4854fb976cfe0c642f18802ed32f66dd6ba33f745b3f731beeb2d1db"
REPO, FILE, REVISION = "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", "f6d5376be1edb4d416d56da11e5397a961aca8ae"
PORT = 8099


def cpus():
    """CPUs we may really use: the container sees every core of the machine."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 2


def start():
    """Start the server and return its API address."""
    folder = Path("/tmp/llama") / BUILD
    if not folder.exists():
        data = urllib.request.urlopen(RELEASE, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError("llama.cpp download doesn't match its checksum")
        tarfile.open(fileobj=io.BytesIO(data)).extractall(folder, filter="data")
    server = next(folder.rglob("llama-server"))
    model = hf_hub_download(REPO, FILE, revision=REVISION)
    threads = min(cpus(), 8)
    print(f"brain: {cpus()} CPUs available, using {threads}", flush=True)
    process = subprocess.Popen(
        [server, "-m", model, "-t", str(threads), "-c", "4096", "-np", "2", "--host", "127.0.0.1",
         "--port", str(PORT), "--reasoning-budget", "0"],
        env={**os.environ, "LD_LIBRARY_PATH": str(server.parent)}, stdout=subprocess.DEVNULL,
        stderr=open("/tmp/llama.log", "wb"))
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError("llama.cpp stopped: " + Path("/tmp/llama.log").read_text(errors="replace")[-600:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return f"http://127.0.0.1:{PORT}/v1"
        except OSError:
            time.sleep(0.5)
    process.kill()
    raise RuntimeError("llama.cpp didn't start in time")
