#!/usr/bin/env bash
# Build the mounted project against each selected serving environment.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tlrc-build-projects [all|vllm|sglang]

Run explicitly inside the serving container, with the repository at /workspace.
Builds and installs TLRC Python (including its embedded native core) and the
project-owned LMCache. Does not install dependencies or run tests.

Environment:
  TLRC_SOURCE_ROOT                Repository root (default: /workspace)
  TLRC_CUDA_ARCHS                 TLRC CMake targets (default: all; e.g. 86;90)
  TLRC_BUILD_JOBS                 Parallel build jobs (default: 4)
  LMCACHE_TORCH_CUDA_ARCH_LIST     LMCache targets (default: all; e.g. 8.6;9.0+PTX)
  LMCACHE_VERSION_OVERRIDE        Package version (default: 0.5.5+tlrc.local)

Manual build trees: /opt/tlrc/build/<engine>/{python,lmcache}
The image already provides C++/ATen SDKs in /opt/tlrc/native/<engine> and CTest
programs in /opt/tlrc/build/<engine>/native. Those use the image's source snapshot;
this command builds Python packages from the mounted repository independently.
EOF
}

fail() {
    printf 'tlrc-build-projects: %s\n' "$*" >&2
    exit 1
}

[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "${1:-all}" in
    all) engines=(vllm sglang) ;;
    vllm|sglang) engines=("$1") ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

source_root="${TLRC_SOURCE_ROOT:-/workspace}"
[[ -d "$source_root" ]] || fail "Repository directory does not exist: $source_root"
source_root="$(cd -- "$source_root" && pwd -P)"
[[ -f "$source_root/src/tlrc/python/pyproject.toml" ]] || fail "Missing TLRC source in $source_root"
[[ -f "$source_root/src/LMCache-v0.5.5/setup.py" ]] || fail "Missing project LMCache source in $source_root"

tlrc_archs="${TLRC_CUDA_ARCHS:-all}"
build_jobs="${TLRC_BUILD_JOBS:-4}"
lmcache_archs="${LMCACHE_TORCH_CUDA_ARCH_LIST:-all}"
lmcache_version="${LMCACHE_VERSION_OVERRIDE:-0.5.5+tlrc.local}"
[[ "$build_jobs" =~ ^[1-9][0-9]*$ ]] || fail "TLRC_BUILD_JOBS must be a positive integer"
command -v uv >/dev/null || fail "uv is not installed"
command -v flock >/dev/null || fail "flock is not installed (util-linux is required)"

build_engine() (
    engine="$1"
    case "$engine" in
        vllm) venv="${VLLM_VENV:-/opt/venvs/vllm}" ;;
        sglang) venv="${SGLANG_VENV:-/opt/venvs/sglang}" ;;
    esac
    python="$venv/bin/python"
    [[ -x "$python" ]] || fail "Missing interpreter: $python"
    export VIRTUAL_ENV="$venv"
    export PATH="$venv/bin:$PATH"
    export CMAKE_BUILD_PARALLEL_LEVEL="$build_jobs"
    # Only the LMCache invocation receives its Torch architecture selector.
    unset TORCH_CUDA_ARCH_LIST

    build_dir="/opt/tlrc/build/$engine"
    mkdir -p "$build_dir/lmcache"
    exec 9>"$build_dir/.build.lock"
    flock -n 9 || fail "Another build is using $build_dir"

    # Reading build metadata imports Torch but does not probe a GPU or run tests.
    torch_info="$("$python" - <<'PY'
import platform
import torch

print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
print(torch.__version__)
print(torch.version.cuda)
print(platform.python_version())
PY
    )"
    mapfile -t torch_fields <<<"$torch_info"
    torch_abi="${torch_fields[0]}"
    printf '\nBuilding %s: source=%s Python=%s Torch=%s CUDA=%s CXX11_ABI=%s\n' \
        "$engine" "$source_root" "${torch_fields[3]}" "${torch_fields[1]}" \
        "${torch_fields[2]}" "$torch_abi"
    printf 'TLRC architectures=%s; LMCache architectures=%s; jobs=%s\n' \
        "$tlrc_archs" "$lmcache_archs" "$build_jobs"

    # Each interpreter owns its extension. A fresh configure discards generated
    # CMake cache/files so changed checkouts, compilers or Torch installations do
    # not reuse cached discovery results. Source and installed files stay intact.
    uv pip install --python "$python" --no-cache --reinstall \
        --no-build-isolation --no-deps \
        --config-settings="build-dir=$build_dir/python" \
        --config-settings=cmake.args=--fresh \
        --config-settings="cmake.define.Python3_EXECUTABLE=$python" \
        --config-settings="cmake.define.TLRC_CUDA_ARCHITECTURES=$tlrc_archs" \
        --config-settings=cmake.define.TLRC_BUILD_ATEN_ADAPTER=OFF \
        --config-settings=cmake.define.TLRC_BUILD_TESTS=OFF \
        "$source_root/src/tlrc/python"

    # Setuptools writes generated stubs, egg-info and extensions into its source
    # tree. A fresh private copy keeps the mount untouched and prevents one
    # Torch environment from reusing the other's generated files or objects.
    SETUPTOOLS_SCM_PRETEND_VERSION="$lmcache_version" \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="$lmcache_version" \
    TORCH_CUDA_ARCH_LIST="$lmcache_archs" \
    ENABLE_CXX11_ABI="$torch_abi" MAX_JOBS="$build_jobs" BUILD_WITH_CUDA=1 \
    NO_NATIVE_EXT=0 NO_GPU_EXT=0 NO_CUDA_EXT=0 \
    "$python" - "$source_root/src/LMCache-v0.5.5" "$build_dir/lmcache" <<'PY'
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

source = Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="source-", dir=sys.argv[2]) as temporary:
    staged = Path(temporary) / "lmcache"
    shutil.copytree(
        source,
        staged,
        # Materialize symlinks so generated-file writes stay inside this copy.
        symlinks=False,
        ignore=shutil.ignore_patterns(
            ".git", "build", "dist", "__pycache__", "*.pyc", "*.egg-info",
            "*.so", "*.pyd", "*.o",
        ),
    )
    subprocess.run(
        [
            "uv", "pip", "install", "--python", sys.executable,
            "--no-cache", "--reinstall", "--no-build-isolation", "--no-deps", ".",
        ],
        cwd=staged,
        check=True,
    )
PY
    printf 'Installed %s Python projects from %s. Build trees: %s/{python,lmcache}\n' \
        "$engine" "$source_root" "$build_dir"
)

for engine in "${engines[@]}"; do
    build_engine "$engine"
done
