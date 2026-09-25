# Docker Deployment

This directory uses one project-owned deployment image:

- `docker/Dockerfile.tlrc_e2e`

The image contains two isolated uv-managed Python environments in the same
container:

- `/opt/venvs/vllm`: vLLM + LMCache + TLRC
- `/opt/venvs/sglang`: SGLang + LMCache + TLRC

Both environments use CPython 3.12.14, installed with uv 0.12.18. uv bundles a
fixed Python download catalog: an overridden uv version must include the selected
Python release for each target platform. A download mirror changes the artifact
host, not the versions available in that catalog. We will migrate the Docker
environments to CPython 3.13.16 in a future update, once that release is available
through the selected uv installer and the serving dependencies and native
extensions have been validated against it. Python 3.13.16 is the planned target,
not the current build default or a verified configuration.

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
- local LMCache and TLRC source trees copied from this workspace;
- explicit source-tree version override for LMCache;
- required ATen-enabled native SDKs and required GoogleTest/CTest program builds,
  without executing tests.

Local CUDA/C++ packages are built independently in each environment with the
uv wheel cache disabled for that source-install step. This prevents the SGLang
environment from reusing an extension wheel compiled against the vLLM
environment's Torch installation. Cached downloads and ordinary wheel installs
remain enabled.

The expected source layout is:

```text
src/
  LMCache-v0.5.5/
  tlrc/
```

Only `src/LMCache-v0.5.5` and `src/tlrc` are copied into the
image. The root `.dockerignore` excludes `model/`, `dataset/`, `benchmarks/`,
and generated outputs so the build context stays small and reproducible.

## Build

Run from the repository root, referred to as `<workspace>` in this documentation:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tlrc_e2e:local \
  -f docker/Dockerfile.tlrc_e2e \
  .
```

BuildKit provides `TARGETARCH` automatically. Do not pass `--platform
linux/arm64` on an x86_64 server unless the Docker builder has working arm64
emulation configured. Otherwise the first `RUN` step can fail with
`exec /bin/bash: exec format error` because the builder cannot execute the
arm64 image.

For an ARM64/SBSA deployment host, use an ARM64 builder. GPU architecture coverage
still defaults to all nvcc targets; CPU platform selection is independent:

```bash
DOCKER_BUILDKIT=1 docker build \
  --platform linux/arm64 \
  -t tlrc_e2e:arm64 \
  -f docker/Dockerfile.tlrc_e2e \
  .
```

The Dockerfile currently maps nvCOMP archives as follows:

- `linux/amd64` -> nvCOMP `linux-x86_64`
- `linux/arm64` -> nvCOMP `linux-sbsa`

The official uv image and uv-managed Python installation automatically follow
the Docker target architecture.

TLRC and the project-owned LMCache build all CUDA 13 compiler-supported targets
by default. To reduce build time and binary size for a specific deployment, narrow
one or both components explicitly. For SM 86 and SM 90 only:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tlrc_e2e:local \
  -f docker/Dockerfile.tlrc_e2e \
  --build-arg TLRC_CUDA_ARCHS="86;90" \
  --build-arg LMCACHE_TORCH_CUDA_ARCH_LIST="8.6;9.0" \
  .
```

Both defaults use nvcc's `-arch=all` coverage without inspecting visible GPUs.
The list follows the installed CUDA 13 compiler, including minor SM variants;
it is not limited to one architecture per generation. Build-time coverage does
not override the capabilities of nvCOMP or the serving-engine wheels.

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

This Dockerfile installs vLLM and SGLang from Python package indexes and builds
LMCache and TLRC from this workspace.

TorchAudio 2.11.0 is rebuilt from its checksum-pinned official source by
[`build_torchaudio.py`](build_torchaudio.py) after dependency installation.
Each environment gets its own build against the installed Torch and matching
CUDA toolkit; the default result is `torchaudio==2.11.0+cu132`. RNNT, forced
alignment and CUDA CTC decoding remain enabled. The helper changes only the
upstream nvcc build flags to `-arch=all`, allowing GPU-less builds to cover the
compiler's targets without a fixed GPU list. It does not patch runtime imports
or disable CUDA compatibility checks. Source version and SHA-256 are owned by
the helper; its temporary build trees and wheels are not reused across venvs.

SGLang 0.5.20 requires `flash-attn-4>=4.0.0b18` and `cuda-tile==1.6.0rc5`.
Both are direct requirements to opt into these prereleases without globally
allowing prereleases. The cuda-tile wheel is served by `https://pypi.nvidia.com`;
the PyPI sdist is only a downloader stub. FlashInfer cubins are installed from
`https://flashinfer.ai/whl` in both environments to avoid fetching them at first use.

Each serving framework is resolved together with LMCache's build and runtime
requirements. The default vLLM 0.29.0 and SGLang 0.5.20 releases both declare
`torch==2.13.0`, transitively pinning the PyTorch version in both environments.
The CUDA index is cu132; record the installed wheel's build suffix and provenance
separately. Other dependency pins differ, so keep the environments separate.
LMCache and TLRC are compiled against the Torch
already installed in each environment. All dependency-install steps use the
BuildKit uv cache; a failed network download does not discard previously cached
wheels. GPU indexes are never exported globally to venv creation.

Architecture options are component-local. `TLRC_CUDA_ARCHS` accepts `all` or
semicolon-separated SM numbers such as `86;90`. `LMCACHE_TORCH_CUDA_ARCH_LIST`
accepts `all` or numeric capabilities such as `8.6;9.0+PTX`, and is passed only
to LMCache source installation. TLRC's CMake owner handles its own CUDA targets,
including the import of Torch build metadata. Prebuilt dependencies such as
vLLM and SGLang receive no architecture overrides. The TorchAudio source build
uses the compiler-wide target policy described above.
nvCOMP remains the explicit CUDA 13 prebuilt archive selected for the CPU platform.

If `apt-get update` times out on `archive.ubuntu.com`,
`security.ubuntu.com`, or `developer.download.nvidia.com`, the build machine
cannot reach the default Ubuntu/NVIDIA package endpoints from inside Docker.
Use reachable mirrors explicitly. For example:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tlrc_e2e:local \
  -f docker/Dockerfile.tlrc_e2e \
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
  -t tlrc_e2e:local \
  -f docker/Dockerfile.tlrc_e2e \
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
NVIDIA/FlashInfer indexes. The version declarations and per-environment build
rules above define the supported installation configuration.

## Run

```bash
mkdir -p BM_results

docker run --rm -it --gpus all --ipc=host \
  -v "$PWD/model":/workspace/model \
  -v "$PWD/dataset":/workspace/dataset \
  -v "$PWD/benchmarks":/workspace/benchmarks \
  -v "$PWD/BM_results":/workspace/BM_results \
  tlrc_e2e:local
```

The `BM_results` bind mount persists all benchmark result files and logs after
the disposable container exits.

Inside the container, run commands through the environment wrappers:

```bash
tlrc-vllm python -c \
  "import vllm, lmcache, tlrc; print('vllm env ok')"
```

```bash
tlrc-sglang python -c \
  "import sglang, lmcache, tlrc; print('sglang env ok')"
```

The wrappers set `VIRTUAL_ENV`, `PATH` and `TLRC_NATIVE_PREFIX` for the launched command. Direct
interpreter paths are also available as `/opt/venvs/vllm/bin/python` and
`/opt/venvs/sglang/bin/python`.

For an interactive shell whose unqualified `python`, `vllm`, and related
commands come from one environment:

```bash
tlrc-vllm bash
```

or:

```bash
tlrc-sglang bash
```

## Example Entrypoints

The import checks above only prove that the packages are installed. To route KV
cache traffic through LMCache and TLRC, run an LMCache MP server with
`--tlrc-mode` and point the serving framework at that server.

Minimal LMCache config:

```bash
cat >/workspace/lmcache_tlrc.yaml <<'YAML'
mp_host: 127.0.0.1
mp_port: 6555
chunk_size: 256
local_cpu: true
use_layerwise: true
max_local_cpu_size: 20
YAML
```

`chunk_size` is LMCache's token chunk size. TLRC codec options are
passed to the MP server with `--tlrc-mode`.

Start the LMCache MP server:

```bash
export LMCACHE_CONFIG_FILE=/workspace/lmcache_tlrc.yaml
tlrc-vllm python -m lmcache.v1.multiprocess.http_server \
  --http-host 127.0.0.1 \
  --http-port 8080 \
  --host 127.0.0.1 \
  --port 6555 \
  --chunk-size 256 \
  --l1-size-gb 20 \
  --l1-init-size-gb 20 \
  --l2-adapter '{"type":"fs","base_path":"/tmp/lmcache_l2_fs"}' \
  --tlrc-mode '{"type":"tlrc","algorithm":"ans","execution_mode":"multi_stream","batched_codec_backend":"low_level","codec_chunk_size":65536,"workspace_reuse":true,"generate_report":false,"retain_prefetched":false}' &
```

vLLM with LMCache + TLRC:

```bash
tlrc-vllm vllm serve /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6555,"lmcache.mp.mq_timeout":300.0}}'
```

Keep `kv_connector_module_path` explicit: this selects the connector shipped
with our LMCache 0.5.5 runtime instead of vLLM's bundled connector. The runtime
uses upstream's isolated-IPC/event backend. This is runtime `v0.5.5`, not the
Kubernetes `operator-v0.5.5` release.

SGLang with LMCache + TLRC uses SGLang's LMCache MP connector. Reuse
the LMCache MP server above, then point SGLang at the same YAML file:

```bash
tlrc-sglang python -m sglang.launch_server \
  --model-path /workspace/model/Qwen/Qwen3-4B-Instruct-2507 \
  --enable-lmcache \
  --lmcache-config-file /workspace/lmcache_tlrc.yaml \
  --page-size 32
```

This Dockerfile installs released vLLM/SGLang wheels. The custom behavior comes
from the locally built LMCache and TLRC packages.

## Installed C++ packages and optional tests

Every project Docker image installs both the Python package and the C++ SDK,
including `tlrc::core`, `tlrc::split_merge` and `tlrc::aten`. ATen is required in
these images. The Python wheel embeds its own native core; the separately installed
SDK supplies headers, static libraries and CMake package exports for C++ consumers.

| Image/environment | Native SDK prefix | Ready-to-run CTest build tree |
| --- | --- | --- |
| Serving / vLLM | `/opt/tlrc/native/vllm` | `/opt/tlrc/build/vllm` |
| Serving / SGLang | `/opt/tlrc/native/sglang` | `/opt/tlrc/build/sglang` |
| Standalone core | `/usr/local` | `/opt/tlrc/build/core` |

The serving SDKs and test programs are compiled separately against each
environment's resolved Torch. The wrappers expose the corresponding
`TLRC_NATIVE_PREFIX`. C++ consumers requesting the `aten` component must supply
that prefix and the same environment's `torch.utils.cmake_prefix_path` to CMake.
Do not mix native artifacts or Python extension wheels across environments.

Building and retaining the CTest programs is mandatory in both Docker paths;
`TLRC_BUILD_ATEN_ADAPTER=ON` and `TLRC_BUILD_TESTS=ON` are fixed build settings.
Only running the tests is optional. pytest 8.4.2, CMake/CTest and GoogleTest 1.18.0
are supplied for user-invoked validation.
The GoogleTest source archive and SHA-256 are owned by `src/tlrc/tests/CMakeLists.txt`;
CMake builds it from source with the native tests for the selected Torch ABI;
Docker does not reuse a base image's precompiled GoogleTest package. Its sources and build products stay in each
test build tree. No pytest, CTest, import-smoke check or serving process executes
during image construction. Build success establishes installation/compilation,
not a functional test result.

### Recommended optional Python validation

Package metadata checks do not detect every CUDA binary mismatch. To check
TorchAudio and the engine import paths separately from core functional tests:

```bash
docker run --rm --gpus all tlrc_e2e:local tlrc-vllm python -c \
  'import torch, torchaudio; print(torch.__version__, torch.version.cuda, torchaudio.__version__)'
docker run --rm --gpus all tlrc_e2e:local tlrc-sglang python -c \
  'import torch, torchaudio; print(torch.__version__, torch.version.cuda, torchaudio.__version__)'
docker run --rm --gpus all tlrc_e2e:local tlrc-vllm vllm serve --help
docker run --rm --gpus all tlrc_e2e:local tlrc-sglang python -m sglang.launch_server --help
```

Use pytest to check the installed Python package and the native core it invokes.
The suite uses synthetic tensors and generated temporary files: no models,
datasets or inference services are required.

```bash
docker run --rm --gpus all --ipc=host \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  tlrc_e2e:local tlrc-vllm python -m pytest -q -ra --require-cuda \
  -c /opt/tlrc/tlrc/python/pyproject.toml /opt/tlrc/tlrc/python/tests

docker run --rm --gpus all --ipc=host \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  tlrc_e2e:local tlrc-sglang python -m pytest -q -ra --require-cuda \
  -c /opt/tlrc/tlrc/python/pyproject.toml /opt/tlrc/tlrc/python/tests
```

Without a GPU, omit `--gpus all`, replace `--require-cuda` with `-m "not cuda"`,
and report the result as CPU-only. Required CUDA runs fail when CUDA is unavailable
or no CUDA cases are selected; the explicitly two-device test skips on one GPU.
pytest manages its cache and temporary files. A passing core suite is not a
serving-performance result.

For the standalone image:

```bash
docker run --rm --gpus all --ipc=host \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  tlrc:cu13 python -m pytest -q -ra --require-cuda \
  -c /opt/tlrc_src/python/pyproject.toml /opt/tlrc_src/python/tests
```

### Optional C++ validation

The C++ programs are already built, including the ATen group. They are available
when users need direct C++ API validation and are not part of the default pytest
workflow. Run them explicitly:

```bash
docker run --rm --gpus all --ipc=host tlrc_e2e:local \
  tlrc-vllm ctest --test-dir /opt/tlrc/build/vllm --output-on-failure --no-tests=error
docker run --rm --gpus all --ipc=host tlrc_e2e:local \
  tlrc-sglang ctest --test-dir /opt/tlrc/build/sglang --output-on-failure --no-tests=error
docker run --rm --gpus all --ipc=host tlrc:cu13 \
  ctest --test-dir /opt/tlrc/build/core --output-on-failure --no-tests=error
```

CTest manages its records under the selected build tree. Use labels `cpu`, `cuda`,
`aten` and `multi_gpu` to select cases, and inspect skipped cases. These commands
do not run automatically when building or starting the image.

## Build Arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `BASE_IMAGE` | `nvidia/cuda:13.2.1-devel-ubuntu24.04` | CUDA/toolchain base image. |
| `TARGETARCH` | auto from BuildKit | Selects amd64/x86_64 or arm64/SBSA downloads. |
| `UV_VERSION` | `0.12.18` | uv release copied from the official multi-architecture image; includes CPython 3.12.14 downloads. |
| `PYTHON_VERSION` | `3.12.14` | Exact uv-managed CPython version used by both isolated environments. |
| `UV_PYTHON_INSTALL_MIRROR` | empty | Optional mirror for uv's `python-build-standalone` downloads. |
| `UBUNTU_APT_MIRROR` | empty | Optional replacement for Ubuntu apt endpoints, useful when `archive.ubuntu.com` or `security.ubuntu.com` is unreachable. |
| `NVIDIA_DOWNLOAD_BASE_URL` | `https://developer.download.nvidia.com` | Base URL for NVIDIA downloads, including nvCOMP tarballs. Can be set to `https://developer.download.nvidia.cn` on networks where that endpoint is faster. |
| `NVIDIA_CUDA_APT_BASE_URL` | empty | Optional explicit replacement for the CUDA apt repo prefix. If unset, it follows `NVIDIA_DOWNLOAD_BASE_URL` when that base URL is changed. |
| `PYPI_INDEX_URL` | `https://pypi.org/simple` | Default Python package index used by uv. Override this for ordinary PyPI mirrors. |
| `PYTORCH_CUDA_INDEX_BASE_URL` | `https://download.pytorch.org/whl` | PyTorch CUDA wheel index root. |
| `NVIDIA_PYPI_INDEX_URL` | `https://pypi.nvidia.com` | NVIDIA wheel index required for cuda-tile; scoped to GPU dependency installs, not venv creation. |
| `FLASHINFER_INDEX_URL` | `https://flashinfer.ai/whl` | Released FlashInfer cubin wheel index. |
| `FLASHINFER_VERSION` | `0.6.18` | Cubin version matching both serving frameworks' FlashInfer dependency. |
| `CUDA_SHORT` | `132` | CUDA wheel index suffix. |
| `VLLM_VERSION` | `0.29.0` | Released vLLM wheel version installed into `/opt/venvs/vllm`. |
| `SGLANG_VERSION` | `0.5.20` | Released SGLang wheel version installed into `/opt/venvs/sglang`. |
| `DATASETS_VERSION` | `4.8.5` | Hugging Face `datasets` version installed for the LongBench-based E2E benchmark scripts. |
| `FSSPEC_VERSION` | `2026.2.0` | `fsspec` version pinned to satisfy `datasets` while preventing later dependency installs from upgrading it. |
| `PYTEST_VERSION` | `8.4.2` | Pytest installed in both uv environments for user-invoked validation. |
| `LMCACHE_TORCH_CUDA_ARCH_LIST` | `all` | All nvcc targets for our LMCache; optionally e.g. `8.6;9.0+PTX`. |
| `TLRC_CUDA_ARCHS` | `all` | All nvcc targets for TLRC; optionally e.g. `86;90`. |
| `TLRC_BUILD_JOBS` | `4` | Parallel native C++/ATen/test build jobs; compilation only. |
| `NVCOMP_VERSION` | `5.3.0.16` | Official archive version for nvCOMP release 5.3.0, CUDA 13. |
| `NVCOMP_SHA256_AMD64` | pinned digest | Verifies nvCOMP `linux-x86_64` archive. |
| `NVCOMP_SHA256_ARM64` | pinned digest | Verifies nvCOMP `linux-sbsa` archive. |
| `LMCACHE_VERSION_OVERRIDE` | `0.5.5+tlrc.local` | Source-tree version for copied LMCache checkout. |

## Notes

- Both this deployment image and `src/tlrc/Dockerfile` pin nvCOMP 5.3.0.
  NVIDIA's [release manifest](https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_5.3.0.json)
  maps it to archive version `5.3.0.16`. The CUDA 13 SHA-256 values are
  `2c36f5af63c37e4afe13d14f912e84130e6a05f07b066547b3e028c4ca54c866`
  for x86-64 and
  `d0b42d81db2eed6725058359e6eb287b5d4748dcccc95c93f337bce15fc8c3bf`
  for ARM64 SBSA. CMake pins this exact package version too; update its core
  and exported dependency declarations together with any future archive change.
- nvCOMP 5.3.0 supports the ANS FP8 E4M3 mode. Split-field modes use byte-oriented
  coding for packed EXP/SM streams. DIRECT selects native ANS FLOAT16 for
  FP16/BF16, native E4M3 for FP8 E4M3FN, and byte mode for FP32/FP8 E5M2.
  ANS internal subchunk selection uses the official automatic default.
- With the pinned 5.3 API, decompression backend values are mapped directly
  from the SDK enums: `cuda` explicitly uses CUDA SMs, while `default` permits
  nvCOMP's automatic choice. Scratch-size queries and launches use identical
  options. Enum constants are not detected with preprocessor `#ifdef` checks.
- The Python distribution is `tlrc`, imported as `tlrc`.
  LMCache enables compression through `--tlrc-mode`. Packages and cache blobs
  use `TLRPK001` containers with `TLRMTA01` metadata version 6.

- TLRC's Python extension, native C++/ATen SDK and required test executables
  are built independently for each serving environment. LMCache is likewise rebuilt
  from the project-owned source tree with `--no-build-isolation --no-deps`.
- Dependency/import checks and functional tests are optional runtime commands.
  Users can run `uv pip check --python "$VLLM_PYTHON"` or the matching SGLang
  interpreter when diagnosing an installation. No validation suite is a build gate.
- uv, managed Python, and nvCOMP downloads support `linux/amd64` and
  `linux/arm64`. The full vLLM/SGLang dependency stack may still contain
  third-party wheels that are less available on arm64; if an arm64 build fails,
  check the failing Python wheel before changing TLRC.
- LMCache dependencies are co-resolved with each serving framework before the
  extensions are built. Source installation uses `--no-deps` so it does not
  replace the selected Torch afterward.
- `model/`, `dataset/`, `benchmarks/`, and generated benchmark outputs are
  intentionally not copied into the image. Mount the runtime inputs you need
  explicitly.

## Benchmark entry point

See [the benchmark environment and launch guide](../benchmarks/README.md#environment-options)
for manual-install and Docker commands. Benchmark drivers manage their own serving
processes; do not start the example servers concurrently with a paper run.
The supported engine versions are vLLM 0.29.0 and SGLang 0.5.20, together with this
repository's LMCache 0.5.5 source. Other engine versions are not guaranteed to
produce consistent compatibility, behavior or measurements.
