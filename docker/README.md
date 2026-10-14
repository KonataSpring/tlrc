# Docker Deployment

[`Dockerfile.tlrc`](Dockerfile.tlrc) builds the `tlrc` image on
`nvidia/cuda:13.0.2-devel-ubuntu24.04`. Its serving versions reference
[`vllm/vllm-openai:v0.31.0`](https://hub.docker.com/r/vllm/vllm-openai) and
[`lmsysorg/sglang:v0.5.21-cu130`](https://hub.docker.com/r/lmsysorg/sglang).
It installs the selected engine wheels and build/runtime dependencies into two
isolated uv environments:

- `/opt/venvs/vllm`: vLLM 0.31.0
- `/opt/venvs/sglang`: SGLang 0.5.21 with the `all` extra

Image construction compiles and installs the native TLRC C++/ATen SDK and
GoogleTest/CTest programs separately for each environment. The TLRC Python
package and project-owned LMCache are built from the mounted checkout only when
the user explicitly runs `tlrc-build-projects` after starting the container.
Container startup does not build projects. Neither image construction nor
startup runs functional tests, model downloads or serving processes.

The dependency references are not a byte-for-byte reproduction of the upstream
images. The vLLM reference uses a CUDA 13.0.2 toolkit and the SGLang reference uses
CUDA 13.0.3; this image deliberately uses the requested CUDA 13.0.2 development
base. Engine integration still needs user-invoked runtime validation. The
[compatibility contract](runtime-compatibility.md) distinguishes declarations
from runtime evidence.

## Environment and dependency ownership

Both environments use CPython 3.12.14 installed by uv 0.12.18. uv's fixed Python
download catalog must contain the selected patch release for the target platform;
a download mirror changes the artifact host, not that catalog. We will migrate
the Docker environments to CPython 3.13.16 once that release is available through
the selected installer and the serving dependencies and native extensions have
been validated against it. It is a planned target, not the current default.

The environments resolve dependencies independently and use official cu130
PyTorch wheels:

| Dependency | vLLM environment | SGLang environment |
| --- | --- | --- |
| Engine | `vllm==0.31.0` | `sglang[all]==0.5.21` |
| Torch | `2.13.0+cu130` | `2.13.0+cu130` |
| TorchVision | `0.28.0+cu130` | `0.28.0+cu130` |
| TorchAudio | `2.11.0+cu130` | `2.11.0+cu130` |
| FlashInfer Python / cubins | `0.7.0.post1` | `0.6.18` |
| FlashInfer JIT cache | `0.7.0.post1+cu130` | `0.6.18+cu130` |
| FlashAttention 4 | Engine-managed | `>=4.0.0b18` |
| cuda-tile | Engine-managed | `1.6.0rc5` |
| datasets / fsspec | `4.8.5` / `2026.2.0` | `4.8.5` / `2026.2.0` |
| pytest | `8.4.2` | `8.4.2` |

TorchAudio uses its official CUDA wheel with CUDA operators retained. There is
no project TorchAudio source rebuild. Wheel runtime dependencies can use a
CUDA 13.0 patch different from the development toolkit; record the installed
artifacts and versions for a reproducible run. The two virtual environments
must not share locally compiled TLRC or LMCache extension wheels.

The image installs LMCache's build/common/CUDA-13 requirements together with
each engine's requirements before any project compilation. The later explicit
project build uses `--no-build-isolation --no-deps` to preserve those resolutions.
Changing engine version build arguments can change the required dependency
contract; do not infer compatibility merely because a different combination
installs successfully.

[`serving-overrides.txt`](serving-overrides.txt) selects `nvidia-nccl-cu13==2.30.7`
for both environments, following the reference images' explicit override of
Torch metadata's 2.29.7 requirement. `uv pip check` can report this known metadata
mismatch; it must not be described as an entirely clean dependency check.
FlashInfer cubins and CUDA-specific JIT cache wheels are prebuilt artifacts,
not a local compilation of serving-engine kernels. The image saves installed
package records at `/opt/tlrc/environment/vllm.txt` and `sglang.txt`; these are
build-time metadata snapshots, not import or runtime validation results.

nvCOMP remains the official CUDA 13 archive for release 5.3.0, archive version
5.3.0.16, verified by the architecture-specific SHA-256 in the Dockerfile.
CMake requires this exact version. The x86-64 and ARM64 SBSA archives are selected
from Docker `TARGETARCH`; they are not selected by visible GPU hardware.
GoogleTest 1.18.0 sources are prepared at `/opt/googletest-src` for image-time
compilation of test programs against each environment's Torch ABI.

## Build the image

Run from the repository root:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tlrc:local -f docker/Dockerfile.tlrc .
```

An explicit CPU platform can be selected with `--platform linux/amd64` or
`--platform linux/arm64`. uv, Python and nvCOMP provide both platform variants;
availability of every engine dependency wheel is a separate requirement.
No GPU is needed to compile the image's native SDK and test programs.

Do not substitute moving `main`, `dev` or `latest` references for declared
releases in reproducible deployments. Image tags are not digest pins; retain
the resolved image ID/digest and installed dependency records with benchmark
results.

### Download mirrors

Ordinary apt and PyPI mirrors can be selected independently:

```bash
DOCKER_BUILDKIT=1 docker build \
  -t tlrc:local -f docker/Dockerfile.tlrc \
  --build-arg UBUNTU_APT_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/ubuntu" \
  --build-arg PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple" \
  --build-arg NVIDIA_DOWNLOAD_BASE_URL="https://developer.download.nvidia.cn" \
  .
```

Other endpoints have separate controls:

- `UV_PYTHON_INSTALL_MIRROR`: a `python-build-standalone/releases/download`
  mirror with the original release layout.
- `NVIDIA_CUDA_APT_BASE_URL`: a CUDA apt repository prefix, such as
  `https://your.mirror.example/compute/cuda/repos`. When omitted, changing the
  NVIDIA download base also selects the corresponding CUDA apt prefix.
- `PYTORCH_CUDA_INDEX_BASE_URL`: PyTorch wheel index root; cu130 is appended.
- `NVIDIA_PYPI_INDEX_URL`: defaults to `https://pypi.nvidia.com`, which supplies
  SGLang's cuda-tile binary wheel.
- `FLASHINFER_INDEX_URL`: defaults to `https://flashinfer.ai/whl`, which supplies
  released cubin wheels; its `/cu130` child supplies the matching JIT caches.

Virtual-environment seeds and ordinary build tools use the ordinary PyPI index.
GPU indexes and `unsafe-best-match` are command-local to dependency installation.
Every configured index must be reachable; replacing a PyPI mirror does not mirror
NVIDIA, PyTorch or FlashInfer. uv retries transient downloads twice, with a
30-second connect timeout and a 60-second read timeout. nvCOMP archives use the
separate NVIDIA download base and verified digests.

## Run and compile the Python projects

Create a named container with the repository mounted at `/workspace`:

```bash
mkdir -p BM_results
docker run --name tlrc-dev -it --gpus all --ipc=host \
  -v "$PWD":/workspace \
  tlrc:local
```

Inside it, explicitly build both environments or only the one you need:

```bash
cd /workspace
tlrc-build-projects all
# Or: tlrc-build-projects vllm
# Or: tlrc-build-projects sglang
```

[`build_projects.sh`](build_projects.sh), installed as `tlrc-build-projects`,
compiles and installs the TLRC Python package and project-owned
`src/LMCache-v0.5.5`. Each selected environment uses its own Torch and newly
built extension wheels. The Python package embeds its native core; the helper
does not rebuild the image's SDK or CTest programs. It does not execute tests or
inference. The image contains the dependencies, SDK, native test programs and
build helper, while `/workspace` supplies the Python projects' source to compile.
Use `TLRC_SOURCE_ROOT` if the repository is mounted at a different path.

The container's installed packages and `/opt/tlrc` build/install trees persist
when it stops. Re-enter it with:

```bash
docker start -ai tlrc-dev
```

Do not use `--rm` if you intend to retain those installations. Repository files
and `BM_results` persist through the bind mount; removing the container discards
its manually installed project packages. A new container already contains the
image's SDK and CTest programs, but requires another explicit Python project
build. Rebuild affected Python packages after changing their source. When native
source or the Torch environment changes, rebuild the image and Python packages
to keep the SDK, CTest programs and Python extensions consistent. CTest uses
the retained `/opt/tlrc/native-src` image snapshot, not the mounted checkout.

The default CUDA architecture selection is `all`, following the selected CUDA
13 nvcc without inspecting visible GPUs. Select a subset at image build time
for the native SDK/test programs and the default Python project builds:

```bash
docker build -t tlrc:local -f docker/Dockerfile.tlrc \
  --build-arg TLRC_CUDA_ARCHS="86;90" \
  --build-arg LMCACHE_TORCH_CUDA_ARCH_LIST="8.6;9.0+PTX" \
  --build-arg TLRC_BUILD_JOBS=4 .
```

The explicit Python project build can override those saved defaults:

```bash
TLRC_CUDA_ARCHS="86;90" \
LMCACHE_TORCH_CUDA_ARCH_LIST="8.6;9.0+PTX" \
TLRC_BUILD_JOBS=4 \
  tlrc-build-projects all
```

TLRC uses CMake SM numbers; LMCache uses numeric compute capabilities. These
settings never rebuild or override the architectures of prebuilt engine/Torch
wheels or nvCOMP. Runtime overrides do not rebuild the image's SDK or CTest
programs; choose matching architecture coverage when both are required.

Use wrappers to select an installed project environment:

```bash
tlrc-vllm bash
# Or: tlrc-sglang bash
```

Wrappers set `VIRTUAL_ENV`, `PATH` and `TLRC_NATIVE_PREFIX` for the command.
Direct interpreter paths remain `/opt/venvs/vllm/bin/python` and
`/opt/venvs/sglang/bin/python`. They are usable for engine/dependency inspection
before project compilation, but `import tlrc` and this repository's LMCache
integration require the explicit project build first.

## Installed C++ packages and optional tests

The image contains `tlrc::core`, `tlrc::split_merge`, `tlrc::aten`, and the
native functional test programs for both environments immediately after startup:

| Environment | Native SDK prefix | CTest build tree |
| --- | --- | --- |
| Serving / vLLM | `/opt/tlrc/native/vllm` | `/opt/tlrc/build/vllm/native` |
| Serving / SGLang | `/opt/tlrc/native/sglang` | `/opt/tlrc/build/sglang/native` |

Image construction always enables ATen and CTest compilation.
The Python wheel embeds its own core; the SDK independently supplies headers,
static libraries and CMake exports. C++ consumers requesting the `aten`
component must use the matching SDK prefix and that environment's
`torch.utils.cmake_prefix_path`. Do not mix artifacts across environments.

The source snapshot stays at `/opt/tlrc/native-src` so CMake and CTest source
references remain valid. SDKs and test programs do not follow later edits to
the `/workspace` mount. Functional tests are never run automatically.

### Optional Python and dependency validation

In the running serving container, after building the selected projects:

```bash
tlrc-vllm python -c \
  'import torch, torchaudio, lmcache, tlrc; print(torch.__version__, torch.version.cuda, torchaudio.__version__)'
tlrc-sglang python -c \
  'import torch, torchaudio, lmcache, tlrc; print(torch.__version__, torch.version.cuda, torchaudio.__version__)'

uv pip check --python /opt/venvs/vllm/bin/python
uv pip check --python /opt/venvs/sglang/bin/python

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 tlrc-vllm python -m pytest -q -ra --require-cuda \
  -c /workspace/src/tlrc/python/pyproject.toml /workspace/src/tlrc/python/tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 tlrc-sglang python -m pytest -q -ra --require-cuda \
  -c /workspace/src/tlrc/python/pyproject.toml /workspace/src/tlrc/python/tests
```

Run only commands for environments whose projects were built. The package suite
uses synthetic tensors and temporary files; it does not download models or
start inference. Without a GPU, replace `--require-cuda` with `-m "not cuda"`
and report the result as CPU-only. A required CUDA run fails if CUDA is absent
or no CUDA cases are selected; two-device tests can skip on a one-GPU system.
pytest controls its own cache and temporary files. Passing core tests does not
establish serving performance or engine feature compatibility.

### Optional C++ validation

In the running container, run the desired environment's programs explicitly.
This does not require a prior `tlrc-build-projects` invocation:

```bash
tlrc-vllm ctest --test-dir /opt/tlrc/build/vllm/native --output-on-failure --no-tests=error
tlrc-sglang ctest --test-dir /opt/tlrc/build/sglang/native --output-on-failure --no-tests=error
```

CTest records results under the selected build tree. Labels `cpu`, `cuda`,
`aten` and `multi_gpu` select the required coverage. Successful image construction
or project compilation is not a functional test result.

## Build arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `BASE_IMAGE` | `nvidia/cuda:13.0.2-devel-ubuntu24.04` | Serving development/toolkit base. |
| `UV_VERSION` | `0.12.18` | Installer with the selected Python download catalog. |
| `PYTHON_VERSION` | `3.12.14` | Interpreter for both isolated environments. |
| `UV_PYTHON_INSTALL_MIRROR` | empty | Python artifact mirror. |
| `UBUNTU_APT_MIRROR` | empty | Ubuntu apt mirror. |
| `NVIDIA_DOWNLOAD_BASE_URL` | `https://developer.download.nvidia.com` | NVIDIA archive endpoint. |
| `NVIDIA_CUDA_APT_BASE_URL` | empty | Optional CUDA apt endpoint override. |
| `PYPI_INDEX_URL` | `https://pypi.org/simple` | Ordinary Python package index. |
| `PYTORCH_CUDA_INDEX_BASE_URL` | `https://download.pytorch.org/whl` | CUDA wheel index root. |
| `NVIDIA_PYPI_INDEX_URL` | `https://pypi.nvidia.com` | SGLang CUDA package index. |
| `FLASHINFER_INDEX_URL` | `https://flashinfer.ai/whl` | Cubin index; its CUDA child supplies JIT-cache wheels. |
| `CUDA_SHORT` | `130` | CUDA wheel index suffix. |
| `TORCH_VERSION` / `TORCHVISION_VERSION` / `TORCHAUDIO_VERSION` | `2.13.0` / `0.28.0` / `2.11.0` | Official CUDA wheels; the cu130 suffix is selected explicitly. |
| `VLLM_VERSION` | `0.31.0` | vLLM wheel version. |
| `SGLANG_VERSION` | `0.5.21` | SGLang wheel version, with `all` extra. |
| `VLLM_FLASHINFER_VERSION` | `0.7.0.post1` | vLLM Python/cubin/JIT-cache version. |
| `SGLANG_FLASHINFER_VERSION` | `0.6.18` | SGLang Python/cubin/JIT-cache version. |
| `DATASETS_VERSION` | `4.8.5` | Benchmark dataset support. |
| `FSSPEC_VERSION` | `2026.2.0` | Dataset filesystem dependency. |
| `PYTEST_VERSION` | `8.4.2` | Optional package validation. |
| `LMCACHE_TORCH_CUDA_ARCH_LIST` | `all` | Default for explicit LMCache compilation. |
| `TLRC_CUDA_ARCHS` | `all` | Native SDK/test architectures and default for explicit TLRC Python compilation. |
| `TLRC_BUILD_JOBS` | `4` | Image-time native build parallelism and default for explicit Python project builds. |
| `NVCOMP_VERSION` | `5.3.0.16` | CUDA 13 archive version. |
| `NVCOMP_SHA256_AMD64` / `NVCOMP_SHA256_ARM64` | pinned digests | Architecture-specific archive verification. |
| `GOOGLETEST_VERSION` / `GOOGLETEST_SHA256` | `1.18.0` / pinned digest | Sources for image-time native test compilation. |
| `LMCACHE_VERSION_OVERRIDE` | `0.5.5+tlrc.local` | Local LMCache build version. |

Changing nvCOMP requires updating the archive version, digests and exact CMake
requirements together. The release manifest is
[`redistrib_5.3.0.json`](https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_5.3.0.json).

## Benchmark entry point

Use the [benchmark environment and launch guide](../benchmarks/README.md#environment-options)
after compiling the selected projects. Benchmark runners own their serving
processes; do not launch another engine or LMCache service on the same ports.
They use this repository's LMCache v0.5.5 integration with the selected vLLM
0.31.0 / SGLang 0.5.21 releases. Other versions are not guaranteed to produce
consistent compatibility, behavior or measurements.
