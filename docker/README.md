# Docker Deployment

This directory uses one project-owned deployment image:

- `docker/Dockerfile.tensor_cucomp_e2e`

The image contains two isolated uv-managed Python environments in the same
container:

- `/opt/venvs/vllm`: vLLM + LMCache + TensorCuComp
- `/opt/venvs/sglang`: SGLang + LMCache + TensorCuComp

Do not use upstream vLLM/SGLang Dockerfiles for this deployment path. The
reproducible build entry point is the workspace-level Dockerfile above.

## Why One Container With Two Environments

vLLM and SGLang both need CUDA 13 compatible PyTorch stacks in this workspace,
but their Python dependency stacks are not identical. Installing them into
separate virtual environments avoids silent dependency replacement while still
keeping one portable container image for experiments and deployment. uv manages
the pinned Python runtime and installs packages into each environment; it does
not replace apt for native libraries or the project-owned nvCOMP archive.

This also avoids upstream Dockerfile assumptions that are inconvenient for a
copied source tree, such as BuildKit `.git` bind mounts or helper scripts that
track moving development branches.

## Reproducibility Rules

Do not use Docker recipes that track `main`, `dev`, or `latest` implicitly for
deployment or bug reproduction. Use pinned local source directories, pinned base
images, pinned installer versions, and explicit version overrides.

This Dockerfile uses:

- a CUDA base image selected by `BASE_IMAGE`;
- a fixed uv release copied from Astral's official multi-architecture image;
- a fixed uv-managed CPython patch release shared by two isolated virtual
  environments;
- fixed nvCOMP archive URLs and SHA-256 values selected by Docker
  `TARGETARCH`;
- released vLLM and SGLang wheels installed from Python package indexes;
- local LMCache and TensorCuComp source trees copied from this workspace;
- explicit source-tree version override for LMCache.

Local CUDA/C++ packages are built independently in each environment with the
uv wheel cache disabled for that source-install step. This prevents the SGLang
environment from reusing an extension wheel compiled against the vLLM
environment's Torch installation. Cached downloads and ordinary wheel installs
remain enabled.

The expected source layout is:

```text
src/
  LMCache-v0.5.0/
  tensor_cucomp/
```

Only `src/LMCache-v0.5.0` and `src/tensor_cucomp` are copied into the
image. The root `.dockerignore` excludes `model/`, `dataset/`, `benchmarks/`,
and `ref/` so the build context stays small and reproducible.

## Build

Run from the repository root, referred to as `<workspace>` in this documentation:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tensor_cucomp_e2e:local \
  -f docker/Dockerfile.tensor_cucomp_e2e \
  --build-arg TENSOR_CUCOMP_CUDA_ARCHS="86" \
  .
```

BuildKit provides `TARGETARCH` automatically. Do not pass `--platform
linux/arm64` on an x86_64 server unless the Docker builder has working arm64
emulation configured. Otherwise the first `RUN` step can fail with
`exec /bin/bash: exec format error` because the builder cannot execute the
arm64 image.

For an ARM64/SBSA deployment host, run the build on an ARM64 builder and pass a
real CUDA architecture list for that GPU generation. For example, Grace Hopper
uses Hopper SM 90:

```bash
DOCKER_BUILDKIT=1 docker build \
  --platform linux/arm64 \
  -t tensor_cucomp_e2e:arm64 \
  -f docker/Dockerfile.tensor_cucomp_e2e \
  --build-arg TENSOR_CUCOMP_CUDA_ARCHS="90" \
  .
```

The Dockerfile currently maps nvCOMP archives as follows:

- `linux/amd64` -> nvCOMP `linux-x86_64`
- `linux/arm64` -> nvCOMP `linux-sbsa`

The official uv image and uv-managed Python installation automatically follow
the Docker target architecture.

For multi-GPU fleets, pass the architecture list explicitly:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tensor_cucomp_e2e:local \
  -f docker/Dockerfile.tensor_cucomp_e2e \
  --build-arg TENSOR_CUCOMP_CUDA_ARCHS="80;86;89;90" \
  .
```

Do not use `native` for normal Docker builds. Docker build usually has no stable
view of the final deployment GPU.

vLLM and SGLang are installed from released wheels by default:

```text
vllm==0.24.0
sglang[all]==0.5.14
datasets==4.8.5
fsspec==2026.2.0
aiohttp
```

This Dockerfile intentionally no longer supports compiling vLLM or SGLang from
the local source trees. LMCache and TensorCuComp are still built from this
workspace.

Keep `LMCACHE_TORCH_CUDA_ARCH_LIST` and `TENSOR_CUCOMP_CUDA_ARCHS` aligned with
the same deployment GPU target. `LMCACHE_TORCH_CUDA_ARCH_LIST` is also exported
as `TORCH_CUDA_ARCH_LIST` while building TensorCuComp, because PyTorch's CMake
files otherwise try to autodetect GPU architectures during Docker build and may
add unsupported legacy targets such as `compute_50` on CUDA 13. For example, use
`LMCACHE_TORCH_CUDA_ARCH_LIST="8.6"` with `TENSOR_CUCOMP_CUDA_ARCHS="86"`, or
`LMCACHE_TORCH_CUDA_ARCH_LIST="9.0"` with `TENSOR_CUCOMP_CUDA_ARCHS="90"`.

If `apt-get update` times out on `archive.ubuntu.com`,
`security.ubuntu.com`, or `developer.download.nvidia.com`, the build machine
cannot reach the default Ubuntu/NVIDIA package endpoints from inside Docker.
Use reachable mirrors explicitly. For example:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tensor_cucomp_e2e:local \
  -f docker/Dockerfile.tensor_cucomp_e2e \
  --build-arg TENSOR_CUCOMP_CUDA_ARCHS="86" \
  --build-arg UBUNTU_APT_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/ubuntu" \
  --build-arg PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple" \
  --build-arg NVIDIA_DOWNLOAD_BASE_URL="https://developer.download.nvidia.cn" \
  .
```

uv-managed Python is downloaded from Astral's
`python-build-standalone` release endpoint. If that endpoint is unavailable,
point `UV_PYTHON_INSTALL_MIRROR` at a mirror with the same release layout:

```bash
--build-arg UV_PYTHON_INSTALL_MIRROR="https://your.mirror.example/python-build-standalone/releases/download"
```

If your site provides a dedicated CUDA apt mirror, override only that endpoint:

```bash
--build-arg NVIDIA_CUDA_APT_BASE_URL="https://your.mirror.example/compute/cuda/repos"
```

If downloading the nvCOMP archive from NVIDIA CDN times out during the
`NVCOMP_URL=...` step, use the NVIDIA China download endpoint:

```bash
DOCKER_BUILDKIT=1 docker build --network=host \
  -t tensor_cucomp_e2e:local \
  -f docker/Dockerfile.tensor_cucomp_e2e \
  --build-arg TENSOR_CUCOMP_CUDA_ARCHS="86" \
  --build-arg NVIDIA_DOWNLOAD_BASE_URL="https://developer.download.nvidia.cn" \
  .
```

If uv times out while downloading CUDA Python wheels such as
`cuda-toolkit==13.0.2`, the failing host is usually an NVIDIA Python package
index. Ordinary Python packages use `PYPI_INDEX_URL`; PyTorch CUDA wheels use
`PYTORCH_CUDA_INDEX_BASE_URL`; NVIDIA CUDA Python wheels use
`NVIDIA_PYPI_INDEX_URL` as an extra index. For example:

```bash
--build-arg PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
```

The Dockerfile adds `NVIDIA_PYPI_INDEX_URL` to uv's configured indexes and
defaults it to NVIDIA's NGC PyPI endpoint:

```bash
--build-arg NVIDIA_PYPI_INDEX_URL="https://pypi.ngc.nvidia.com"
```

If your cluster has an internal PyPI mirror for NVIDIA wheels, set
`NVIDIA_PYPI_INDEX_URL` to that mirror. uv uses a fixed 60 second read timeout,
a 30 second connect timeout, and retries transient HTTP failures twice.

The image explicitly uses uv's `unsafe-best-match` multi-index strategy because
the existing CUDA stack resolves packages across the trusted PyPI, PyTorch, and
NVIDIA indexes. This preserves the former pip resolution behavior instead of
silently changing the selected CUDA wheel set during the environment-manager
migration.

## Run

```bash
mkdir -p BM_results

docker run --rm -it --gpus all --ipc=host \
  -v "$PWD/model":/workspace/model \
  -v "$PWD/dataset":/workspace/dataset \
  -v "$PWD/benchmarks":/workspace/benchmarks \
  -v "$PWD/BM_results":/workspace/BM_results \
  tensor_cucomp_e2e:local
```

The `BM_results` bind mount persists all benchmark result files and logs after
the disposable container exits.

Inside the container, run commands through the environment wrappers:

```bash
tensorcucomp-vllm python -c \
  "import vllm, lmcache, tensor_cucomp; print('vllm env ok')"
```

```bash
tensorcucomp-sglang python -c \
  "import sglang, lmcache, tensor_cucomp; print('sglang env ok')"
```

The wrappers set `VIRTUAL_ENV` and `PATH` only for the launched command. Direct
interpreter paths are also available as `/opt/venvs/vllm/bin/python` and
`/opt/venvs/sglang/bin/python`.

For an interactive shell whose unqualified `python`, `vllm`, and related
commands come from one environment:

```bash
tensorcucomp-vllm bash
```

or:

```bash
tensorcucomp-sglang bash
```

## Example Entrypoints

The import checks above only prove that the packages are installed. To route KV
cache traffic through LMCache and TensorCuComp, run an LMCache MP server with
`--tensor-cucomp-mode` and point the serving framework at that server.

Minimal LMCache config:

```bash
cat >/workspace/lmcache_tensor_cucomp.yaml <<'YAML'
mp_host: 127.0.0.1
mp_port: 6555
chunk_size: 256
local_cpu: true
use_layerwise: true
max_local_cpu_size: 20
remote_serde: naive
YAML
```

`chunk_size` is LMCache's token chunk size. TensorCuComp codec options are
passed to the MP server with `--tensor-cucomp-mode`.

Start the LMCache MP server:

```bash
export LMCACHE_CONFIG_FILE=/workspace/lmcache_tensor_cucomp.yaml
tensorcucomp-vllm python -m lmcache.v1.multiprocess.http_server \
  --http-host 127.0.0.1 \
  --http-port 8080 \
  --host 127.0.0.1 \
  --port 6555 \
  --chunk-size 256 \
  --l1-size-gb 20 \
  --l1-init-size-gb 20 \
  --l2-adapter '{"type":"fs","base_path":"/tmp/lmcache_l2_fs"}' \
  --tensor-cucomp-mode '{"type":"tensor_cucomp","algorithm":"ans","execution_mode":"single_stream","batched_codec_backend":"low_level","codec_chunk_size":65536,"workspace_reuse":true,"generate_report":false,"retain_prefetched":false}' &
```

vLLM with LMCache + TensorCuComp:

```bash
tensorcucomp-vllm vllm serve /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6555,"lmcache.mp.mq_timeout":300.0}}'
```

Do not set `kv_connector_extra_config.use_native=true` for this path. In vLLM
0.24.0, `use_native=true` switches to vLLM's bundled LMCache integration and can
bypass the locally installed LMCache package.

SGLang with LMCache + TensorCuComp uses SGLang's LMCache MP connector. Reuse
the LMCache MP server above, then point SGLang at the same YAML file:

```bash
tensorcucomp-sglang python -m sglang.launch_server \
  --model-path /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --enable-lmcache \
  --lmcache-config-file /workspace/lmcache_tensor_cucomp.yaml \
  --page-size 1
```

This Dockerfile installs released vLLM/SGLang wheels. The custom behavior comes
from the locally built LMCache and TensorCuComp packages.

## Build Arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `BASE_IMAGE` | `nvidia/cuda:13.0.2-devel-ubuntu22.04` | CUDA/toolchain base image. |
| `TARGETARCH` | auto from BuildKit | Selects amd64/x86_64 or arm64/SBSA downloads. |
| `UV_VERSION` | `0.11.28` | uv release copied from the official multi-architecture image. |
| `PYTHON_VERSION` | `3.12.13` | Exact uv-managed CPython version used by both isolated environments. |
| `UV_PYTHON_INSTALL_MIRROR` | empty | Optional mirror for uv's `python-build-standalone` downloads. |
| `UBUNTU_APT_MIRROR` | empty | Optional replacement for Ubuntu apt endpoints, useful when `archive.ubuntu.com` or `security.ubuntu.com` is unreachable. |
| `NVIDIA_DOWNLOAD_BASE_URL` | `https://developer.download.nvidia.com` | Base URL for NVIDIA downloads, including nvCOMP tarballs. Can be set to `https://developer.download.nvidia.cn` on networks where that endpoint is faster. |
| `NVIDIA_CUDA_APT_BASE_URL` | empty | Optional explicit replacement for the CUDA apt repo prefix. If unset, it follows `NVIDIA_DOWNLOAD_BASE_URL` when that base URL is changed. |
| `PYPI_INDEX_URL` | `https://pypi.org/simple` | Default Python package index used by uv. Override this for ordinary PyPI mirrors. |
| `PYTORCH_CUDA_INDEX_BASE_URL` | `https://download.pytorch.org/whl` | PyTorch CUDA wheel index root. |
| `NVIDIA_PYPI_INDEX_URL` | `https://pypi.ngc.nvidia.com` | NVIDIA Python package index used for CUDA Python wheels pulled by PyTorch/vLLM/SGLang dependencies. |
| `CUDA_SHORT` | `130` | CUDA wheel index suffix. |
| `VLLM_VERSION` | `0.24.0` | Released vLLM wheel version installed into `/opt/venvs/vllm`. |
| `SGLANG_VERSION` | `0.5.14` | Released SGLang wheel version installed into `/opt/venvs/sglang`. |
| `DATASETS_VERSION` | `4.8.5` | Hugging Face `datasets` version installed for the LongBench-based E2E benchmark scripts. |
| `FSSPEC_VERSION` | `2026.2.0` | `fsspec` version pinned to satisfy `datasets` while preventing later dependency installs from upgrading it. |
| `LMCACHE_TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architectures compiled by LMCache, using PyTorch format such as `8.6` or `8.0;8.6;9.0`. |
| `TENSOR_CUCOMP_CUDA_ARCHS` | `86` | CUDA architectures for TensorCuComp. |
| `NVCOMP_VERSION` | `5.2.0.10` | nvCOMP CUDA 13 archive version. |
| `NVCOMP_SHA256_AMD64` | pinned digest | Verifies nvCOMP `linux-x86_64` archive. |
| `NVCOMP_SHA256_ARM64` | pinned digest | Verifies nvCOMP `linux-sbsa` archive. |
| `LMCACHE_VERSION_OVERRIDE` | `0.5.0+tensorcucomp.local` | Source-tree version for copied LMCache checkout. |

## Notes

- TensorCuComp is built once inside each uv-managed environment so the extension
  links against that environment's exact Torch installation.
- LMCache is likewise rebuilt for each environment, then `uv pip check` and
  import smoke checks validate both dependency stacks during the image build.
- uv, managed Python, and nvCOMP downloads support `linux/amd64` and
  `linux/arm64`. The full vLLM/SGLang dependency stack may still contain
  third-party wheels that are less available on arm64; if an arm64 build fails,
  check the failing Python wheel before changing TensorCuComp.
- LMCache is installed without the unpinned `torch` line from
  `requirements/common.txt`; the serving framework's Torch remains the source
  of truth.
- `model/`, `dataset/`, `benchmarks/`, `ref/`, and generated benchmark outputs
  are intentionally not copied into the image. Mount the runtime inputs you need
  explicitly.
