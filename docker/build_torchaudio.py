"""Build the pinned TorchAudio CUDA extensions against the invoking Python's Torch.

Run once per serving environment. The upstream source is checksum-verified and
extracted into a fresh temporary directory; no extension wheel is shared between
environments. Only the upstream nvcc build flags are adjusted for GPU-less builds.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import torch


VERSION = "2.11.0"
SOURCE_URL = f"https://github.com/pytorch/audio/archive/refs/tags/v{VERSION}.tar.gz"
SOURCE_SHA256 = "599ec24e7e1eef476ef21f0178e33da00e2434f930ba42e9cc20bf4002220486"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--archive", type=Path,
                        default=Path(tempfile.gettempdir()) / f"torchaudio-{VERSION}.tar.gz")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    cuda = torch.version.cuda
    if cuda is None or cuda.split(".")[0] != "13" or torch.version.hip is not None:
        raise RuntimeError("TorchAudio source build requires a CUDA 13 PyTorch environment")
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    nvcc = cuda_home / "bin" / "nvcc"
    compiler = subprocess.check_output([str(nvcc), "--version"], text=True)
    release = re.search(r"release (\d+\.\d+),", compiler)
    if release is None or release.group(1) != cuda:
        raise RuntimeError(f"nvcc toolkit must match Torch's CUDA {cuda} build: {compiler}")

    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "2",
                        "--connect-timeout", "30", SOURCE_URL,
                        "--output", str(args.archive)], check=True)
    with args.archive.open("rb") as source_file:
        actual_hash = hashlib.file_digest(source_file, "sha256").hexdigest()
    if actual_hash != SOURCE_SHA256:
        raise RuntimeError(f"TorchAudio source SHA-256 mismatch: {args.archive}")

    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv must be available on PATH")
    subprocess.run([uv, "pip", "install", "--python", sys.executable,
                    "setuptools", "wheel", "ninja"], check=True)
    with tempfile.TemporaryDirectory(prefix="tlrc-torchaudio-build-") as temporary:
        with tarfile.open(args.archive) as archive:
            archive.extractall(temporary, filter="data")
        source = Path(temporary) / f"audio-{VERSION}"
        extension = source / "tools" / "setup_helpers" / "extension.py"
        original = extension.read_text()
        flags = 'extra_compile_args["nvcc"] = ["-O2", "-DUSE_CUDA"]'
        if original.count(flags) != 1:
            raise RuntimeError("Unexpected TorchAudio CUDA build configuration")
        # A compiler-native target flag prevents BuildExtension from inspecting
        # visible GPUs or imposing its own architecture table. Keep every CUDA
        # algorithm/source enabled and preserve the upstream runtime unchanged.
        extension.write_text(original.replace(
            flags, 'extra_compile_args["nvcc"] = ["-O2", "-DUSE_CUDA", "-arch=all"]'))
        env = os.environ.copy()
        env.pop("TORCH_CUDA_ARCH_LIST", None)
        env.update(USE_CUDA="1", USE_ROCM="0", BUILD_RNNT="1", BUILD_ALIGN="1",
                   BUILD_CUDA_CTC_DECODER="1", BUILD_CPP_TEST="0",
                   BUILD_VERSION=f"{VERSION}+cu{cuda.replace('.', '')}",
                   MAX_JOBS=str(args.jobs), CUDA_HOME=str(cuda_home))
        print(f"Building TorchAudio {env['BUILD_VERSION']} against Torch {torch.__version__} "
              f"with {sys.executable}; nvcc targets all", flush=True)
        subprocess.run([uv, "pip", "install", "--python", sys.executable,
                        "--no-build-isolation", "--no-deps", "--no-cache",
                        "--reinstall-package", "torchaudio", str(source)],
                       env=env, check=True)


if __name__ == "__main__":
    main()
