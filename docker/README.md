# Docker Deployment

This directory uses one project-owned deployment image:

- `docker/Dockerfile.bftc_e2e`

The image contains two isolated uv-managed Python environments in the same
container:

- `/opt/venvs/vllm`: vLLM + LMCache + BFTC
- `/opt/venvs/sglang`: SGLang + LMCache + BFTC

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
- local LMCache and BFTC source trees copied from this workspace;
- explicit source-tree version override for LMCache.

Local CUDA/C++ packages are built independently in each environment with the
uv wheel cache disabled for that source-install step. This prevents the SGLang
environment from reusing an extension wheel compiled against the vLLM
environment's Torch installation. Cached downloads and ordinary wheel installs
remain enabled.

The expected source layout is:

```text
src/
  LMCache-v0.5.5/
  bftc/
```

Only `src/LMCache-v0.5.5` and `src/bftc` are copied into the
image. The root `.dockerignore` excludes `model/`, `dataset/`, `benchmarks/`,
and generated outputs so the build context stays small and reproducible.

## Build

Run from the repository root, referred to as `<workspace>` in this documentation:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t bftc_e2e:local \
  -f docker/Dockerfile.bftc_e2e \
  --build-arg BFTC_CUDA_ARCHS="86" \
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
  -t bftc_e2e:arm64 \
  -f docker/Dockerfile.bftc_e2e \
  --build-arg BFTC_CUDA_ARCHS="90" \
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
  -t bftc_e2e:local \
  -f docker/Dockerfile.bftc_e2e \
  --build-arg BFTC_CUDA_ARCHS="80;86;89;90" \
  .
```

Do not use `native` for normal Docker builds. Docker build usually has no stable
view of the final deployment GPU.

vLLM and SGLang are installed from released wheels by default:

```text
vllm==0.29.0
sglang[all]==0.5.20
flash-attn-4>=4.0.0b18  # SGLang environment only
cuda-tile==1.6.0rc5     # SGLang environment only, NVIDIA index
flashinfer-cubin==0.6.18
datasets==4.8.5
fsspec==2026.2.0
aiohttp
```

This Dockerfile intentionally no longer supports compiling vLLM or SGLang from
the local source trees. LMCache and BFTC are still built from this
workspace.

SGLang 0.5.20 requires `flash-attn-4>=4.0.0b18` and `cuda-tile==1.6.0rc5`.
Both are direct requirements to opt into these prereleases without globally
allowing prereleases. The cuda-tile wheel is served by `https://pypi.nvidia.com`;
the PyPI sdist is only a downloader stub. FlashInfer cubins are installed from
`https://flashinfer.ai/whl` in both environments to avoid fetching them at first use.

Each serving framework is resolved together with LMCache's build and runtime
requirements. Both stacks use Torch 2.13.0, but their other pins differ, so keep
the two environments separate. LMCache and BFTC are compiled against the Torch
already installed in each environment. All dependency-install steps use the
BuildKit uv cache; a failed network download does not discard previously cached
wheels. GPU indexes are never exported globally to venv creation.

Keep `LMCACHE_TORCH_CUDA_ARCH_LIST` and `BFTC_CUDA_ARCHS` aligned with
the same deployment GPU target. `LMCACHE_TORCH_CUDA_ARCH_LIST` is also exported
as `TORCH_CUDA_ARCH_LIST` while building BFTC, because PyTorch's CMake
files otherwise try to autodetect GPU architectures during Docker build and may
add unsupported legacy targets such as `compute_50` on CUDA 13. For example, use
`LMCACHE_TORCH_CUDA_ARCH_LIST="8.6"` with `BFTC_CUDA_ARCHS="86"`, or
`LMCACHE_TORCH_CUDA_ARCH_LIST="9.0"` with `BFTC_CUDA_ARCHS="90"`.

If `apt-get update` times out on `archive.ubuntu.com`,
`security.ubuntu.com`, or `developer.download.nvidia.com`, the build machine
cannot reach the default Ubuntu/NVIDIA package endpoints from inside Docker.
Use reachable mirrors explicitly. For example:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t bftc_e2e:local \
  -f docker/Dockerfile.bftc_e2e \
  --build-arg BFTC_CUDA_ARCHS="86" \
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
  -t bftc_e2e:local \
  -f docker/Dockerfile.bftc_e2e \
  --build-arg BFTC_CUDA_ARCHS="86" \
  --build-arg NVIDIA_DOWNLOAD_BASE_URL="https://developer.download.nvidia.cn" \
  .
```

Virtual-environment seed packages (`pip`) and build tools use only
`PYPI_INDEX_URL`. PyTorch's CUDA index is added only to vLLM, SGLang, and
LMCache runtime dependency installation commands. The image does not export a
global `UV_INDEX` or `UV_INDEX_STRATEGY`.

If an ordinary Python package download fails, select a reachable PyPI mirror:

```bash
--build-arg PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
```

`NVIDIA_PYPI_INDEX_URL` defaults to `https://pypi.nvidia.com`, not the old NGC
endpoint. SGLang 0.5.20 needs this index for cuda-tile. A private replacement
must mirror that wheel too. The NVIDIA and FlashInfer indexes are scoped to GPU
dependency installation; they are never used to seed virtual environments.
With `unsafe-best-match`, uv may query every configured index, so each must be
reachable. Changing the ordinary PyPI mirror does not mirror these extra indexes.
uv uses a fixed 60 second read timeout, a 30 second connect timeout, and retries
transient HTTP failures twice. The nvCOMP C++ archive uses the separate
`NVIDIA_DOWNLOAD_BASE_URL` and is unaffected by this Python-index setting.

The image explicitly uses uv's `unsafe-best-match` multi-index strategy because
the existing CUDA stack resolves packages across the trusted PyPI, PyTorch, and
NVIDIA/FlashInfer indexes. See [Runtime Compatibility](runtime-compatibility.md)
for the pinned versions, migration boundaries, and validation status.

## Run

```bash
mkdir -p BM_results

docker run --rm -it --gpus all --ipc=host \
  -v "$PWD/model":/workspace/model \
  -v "$PWD/dataset":/workspace/dataset \
  -v "$PWD/benchmarks":/workspace/benchmarks \
  -v "$PWD/BM_results":/workspace/BM_results \
  bftc_e2e:local
```

The `BM_results` bind mount persists all benchmark result files and logs after
the disposable container exits.

Inside the container, run commands through the environment wrappers:

```bash
bftc-vllm python -c \
  "import vllm, lmcache, bftc; print('vllm env ok')"
```

```bash
bftc-sglang python -c \
  "import sglang, lmcache, bftc; print('sglang env ok')"
```

The wrappers set `VIRTUAL_ENV` and `PATH` only for the launched command. Direct
interpreter paths are also available as `/opt/venvs/vllm/bin/python` and
`/opt/venvs/sglang/bin/python`.

For an interactive shell whose unqualified `python`, `vllm`, and related
commands come from one environment:

```bash
bftc-vllm bash
```

or:

```bash
bftc-sglang bash
```

## Example Entrypoints

The import checks above only prove that the packages are installed. To route KV
cache traffic through LMCache and BFTC, run an LMCache MP server with
`--bftc-mode` and point the serving framework at that server.

Minimal LMCache config:

```bash
cat >/workspace/lmcache_bftc.yaml <<'YAML'
mp_host: 127.0.0.1
mp_port: 6555
chunk_size: 256
local_cpu: true
use_layerwise: true
max_local_cpu_size: 20
YAML
```

`chunk_size` is LMCache's token chunk size. BFTC codec options are
passed to the MP server with `--bftc-mode`.

Start the LMCache MP server:

```bash
export LMCACHE_CONFIG_FILE=/workspace/lmcache_bftc.yaml
bftc-vllm python -m lmcache.v1.multiprocess.http_server \
  --http-host 127.0.0.1 \
  --http-port 8080 \
  --host 127.0.0.1 \
  --port 6555 \
  --chunk-size 256 \
  --l1-size-gb 20 \
  --l1-init-size-gb 20 \
  --l2-adapter '{"type":"fs","base_path":"/tmp/lmcache_l2_fs"}' \
  --bftc-mode '{"type":"bftc","algorithm":"ans","execution_mode":"single_stream","batched_codec_backend":"low_level","codec_chunk_size":65536,"workspace_reuse":true,"generate_report":false,"retain_prefetched":false}' &
```

vLLM with LMCache + BFTC:

```bash
bftc-vllm vllm serve /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6555,"lmcache.mp.mq_timeout":300.0}}'
```

Keep `kv_connector_module_path` explicit: this selects the connector shipped
with our LMCache 0.5.5 runtime instead of vLLM's bundled connector. The runtime
retains upstream's default isolated-IPC/event backend; no legacy IPC shim is
installed. This is runtime `v0.5.5`, not the Kubernetes `operator-v0.5.5` release.

SGLang with LMCache + BFTC uses SGLang's LMCache MP connector. Reuse
the LMCache MP server above, then point SGLang at the same YAML file:

```bash
bftc-sglang python -m sglang.launch_server \
  --model-path /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --enable-lmcache \
  --lmcache-config-file /workspace/lmcache_bftc.yaml \
  --page-size 32
```

This Dockerfile installs released vLLM/SGLang wheels. The custom behavior comes
from the locally built LMCache and BFTC packages.

## Core Pytest Validation

Core pytest is self-contained: no model weights, datasets, benchmark snapshots,
Transformers model construction, serving processes, or external downloads are
needed. Inputs are small synthetic tensors/bit patterns; file-I/O cases generate
their own temporary BFTC containers. The larger source is 65,537 FP32 elements
(256 KiB + 4 bytes), and allocator-churn cases use a 1 MiB scratch tensor.
CUDA/nvCOMP workspace and context memory are additional; these input sizes are
not a claim about total GPU memory or runtime. No model-scale stress or performance
sweep is part of this suite.

All pytest RUN steps use `--network=none`, including the optional GPU validation
image. Only dependency installation/download stages use the network. Model and
dataset mounts are not needed to run core pytest.

The normal deployment image build now installs pytest and runs the BFTC **CPU
test subset in both uv environments** after dependency/import checks. Test
failures fail the build. CUDA is hidden for this step, GPU tests are explicitly
deselected with `-m "not cuda"`, and third-party pytest plugin autoload is disabled.
Build success therefore does **not** mean the CUDA regression suite passed.
JUnit reports are saved inside the image at:

```text
/opt/bftc/test-results/cpu-vllm.xml
/opt/bftc/test-results/cpu-sglang.xml
```

The standalone `src/bftc/Dockerfile` also runs its CPU subset, using the NGC
image's Python, and saves `cpu-core.xml` in the same results directory.

For a normal GPU-enabled container, run the installed core's matching frozen tests:

```bash
docker run --rm --gpus all --ipc=host \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  bftc_e2e:local bftc-vllm python -m pytest -q -x -ra --require-cuda \
  -c /opt/bftc/bftc/python/pyproject.toml /opt/bftc/bftc/python/tests
```

Use `bftc-sglang` to validate the other environment. `--require-cuda` fails when
CUDA is unavailable or no CUDA tests are selected, rather than accepting a
CPU-only result. A single-GPU run still skips the explicitly two-device test;
read the skip summary. These are core regression tests, not serving E2E tests.

An optional [GPU validation Dockerfile](Dockerfile.bftc_gpu_tests) runs the full
suite in both environments as a build step and fails if either run fails. It
uses Dockerfile frontend 1.27 and `RUN --device`; the ordinary Dockerfile remains
on 1.7 and does not require this feature. Prerequisites are a GPU/CDI-enabled
BuildKit builder (BuildKit >= 0.20) and device entitlement enabled both on the
builder and for the build request. See Docker's
[RUN --device reference](https://docs.docker.com/reference/dockerfile/#run---device)
and [CDI setup](https://docs.docker.com/build/building/cdi/).

```bash
# TEST_IMAGE must be visible to the selected builder. A separate docker-container
# builder may need a registry image, not just a tag in the local Docker daemon.
TEST_IMAGE=bftc_e2e:local
docker buildx build --builder gpu-builder --allow device --no-cache \
  --build-arg TEST_IMAGE="$TEST_IMAGE" \
  -f docker/Dockerfile.bftc_gpu_tests -t bftc_e2e:gpu-tested --load .
```

Replace `gpu-builder` with your configured builder. `--no-cache` is intentional:
cached RUN layers are not fresh validation on the current GPU. Build architectures
must include the validation GPU. Reports are `cuda-vllm.xml` and `cuda-sglang.xml`
under `/opt/bftc/test-results/` in the validated image. No Docker build or GPU test
was run during the local, static-only implementation of this change.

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
| `NVIDIA_PYPI_INDEX_URL` | `https://pypi.nvidia.com` | NVIDIA wheel index required for cuda-tile; scoped to GPU dependency installs, not venv creation. |
| `FLASHINFER_INDEX_URL` | `https://flashinfer.ai/whl` | Released FlashInfer cubin wheel index. |
| `FLASHINFER_VERSION` | `0.6.18` | Cubin version matching both serving frameworks' FlashInfer dependency. |
| `CUDA_SHORT` | `130` | CUDA wheel index suffix. |
| `VLLM_VERSION` | `0.29.0` | Released vLLM wheel version installed into `/opt/venvs/vllm`. |
| `SGLANG_VERSION` | `0.5.20` | Released SGLang wheel version installed into `/opt/venvs/sglang`. |
| `DATASETS_VERSION` | `4.8.5` | Hugging Face `datasets` version installed for the LongBench-based E2E benchmark scripts. |
| `FSSPEC_VERSION` | `2026.2.0` | `fsspec` version pinned to satisfy `datasets` while preventing later dependency installs from upgrading it. |
| `PYTEST_VERSION` | `8.4.2` | Pytest installed in both uv environments for build-time CPU checks and GPU regression runs. |
| `LMCACHE_TORCH_CUDA_ARCH_LIST` | `8.6` | CUDA architectures compiled by LMCache, using PyTorch format such as `8.6` or `8.0;8.6;9.0`. |
| `BFTC_CUDA_ARCHS` | `86` | CUDA architectures for BFTC. |
| `NVCOMP_VERSION` | `5.3.0.16` | Official archive version for nvCOMP release 5.3.0, CUDA 13. |
| `NVCOMP_SHA256_AMD64` | pinned digest | Verifies nvCOMP `linux-x86_64` archive. |
| `NVCOMP_SHA256_ARM64` | pinned digest | Verifies nvCOMP `linux-sbsa` archive. |
| `LMCACHE_VERSION_OVERRIDE` | `0.5.5+bftc.local` | Source-tree version for copied LMCache checkout. |

## Notes

- Both this deployment image and `src/bftc/Dockerfile` pin nvCOMP 5.3.0.
  NVIDIA's [release manifest](https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_5.3.0.json)
  maps it to archive version `5.3.0.16`. The CUDA 13 SHA-256 values are
  `2c36f5af63c37e4afe13d14f912e84130e6a05f07b066547b3e028c4ca54c866`
  for x86-64 and
  `d0b42d81db2eed6725058359e6eb287b5d4748dcccc95c93f337bce15fc8c3bf`
  for ARM64 SBSA. CMake pins this exact package version too; update its core
  and exported dependency declarations together with any future archive change.
- nvCOMP 5.3.0 adds an ANS FP8 E4M3 mode. Split-field modes use byte-oriented
  coding for packed EXP/SM streams. DIRECT selects native ANS FLOAT16 for
  FP16/BF16, native E4M3 for FP8 E4M3FN, and byte mode for FP32/FP8 E5M2.
  The new ANS subchunk override remains at the official automatic default.
- With the pinned 5.3 API, decompression backend values are mapped directly
  from the SDK enums: `cuda` explicitly uses CUDA SMs, while `default` permits
  nvCOMP's automatic choice. Scratch-size queries and launches use identical
  options. Enum constants are not detected with preprocessor `#ifdef` checks.
- This rename and native dependency upgrade requires rebuilding the image.
  The Python distribution is `bitfaith-tensor-compress`, imported as `bftc`;
  LMCache uses `--bftc-mode`. Regenerate persisted packages/cache blobs for
  the new `BFTCPK01` / `BFTCMTA1` magic and metadata version 6.

- BFTC is built once inside each uv-managed environment so the extension
  links against that environment's exact Torch installation.
- LMCache is likewise rebuilt for each environment, then `uv pip check` and
  import smoke checks validate both dependency stacks during the image build.
  Import checks run from `/workspace` with Python `-I`, so neither the source
  checkout nor `PYTHONPATH` can shadow the installed wheels. They explicitly
  import `lmcache_native`, `cuda_ops`, `device_ops`, and each serving connector,
  and print the installed LMCache path. Missing native extensions remain fatal;
  LMCache's CLI-only fallback is not accepted as a successful installation.
  BFTC's CPU pytest subset is then run in each environment; CUDA coverage is separate.
- uv, managed Python, and nvCOMP downloads support `linux/amd64` and
  `linux/arm64`. The full vLLM/SGLang dependency stack may still contain
  third-party wheels that are less available on arm64; if an arm64 build fails,
  check the failing Python wheel before changing BFTC.
- LMCache dependencies are co-resolved with each serving framework before the
  extensions are built. Source installation uses `--no-deps` so it does not
  replace the selected Torch afterward.
- `model/`, `dataset/`, `benchmarks/`, and generated benchmark outputs are
  intentionally not copied into the image. Mount the runtime inputs you need
  explicitly.

## Refactor regression suites

The ordinary image runs both core and focused LMCache CPU tests in each serving
environment. The optional GPU test image additionally runs both CUDA suites and
uses a 1 GiB shared-memory mount for real allocator tests. These test targets do
not start vLLM or SGLang model servers. Test results distinguish CPU, CUDA and
service-level E2E validation; passing one does not imply passing the others.
