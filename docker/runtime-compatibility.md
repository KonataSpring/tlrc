# Serving Dependency and Compatibility Contract

The serving image is declared by [`Dockerfile.tlrc`](Dockerfile.tlrc).
It prepares isolated engine stacks and compilation tools, then builds each
environment's native C++/ATen SDK and CTest programs. Users compile the TLRC
Python package and project-owned LMCache after starting the container, using
[`build_projects.sh`](build_projects.sh).
Declared versions and source inspection establish the intended configuration,
not a successful image build, CUDA execution, model integration or performance
result.

## Reference releases and selected dependencies

| Component | Selected reference or declaration |
| --- | --- |
| Development base | `nvidia/cuda:13.0.2-devel-ubuntu24.04` |
| vLLM reference | [`vllm/vllm-openai:v0.31.0`](https://hub.docker.com/r/vllm/vllm-openai), [release source](https://github.com/vllm-project/vllm/tree/v0.31.0) |
| SGLang reference | [`lmsysorg/sglang:v0.5.21-cu130`](https://hub.docker.com/r/lmsysorg/sglang), [release source](https://github.com/sgl-project/sglang/tree/v0.5.21) |
| Local LMCache | [`v0.5.5`](https://github.com/LMCache/LMCache/tree/v0.5.5), project-owned `src/LMCache-v0.5.5`, built as `0.5.5+tlrc.local` |
| uv / CPython | `0.12.18` / `3.12.14` |
| Torch / TorchVision / TorchAudio | Official `2.13.0+cu130` / `0.28.0+cu130` / `2.11.0+cu130` wheels in each environment |
| vLLM FlashInfer cubin / JIT cache | `0.7.0.post1` / `0.7.0.post1+cu130` |
| SGLang FlashInfer cubin / JIT cache | `0.6.18` / `0.6.18+cu130` |
| SGLang FlashAttention / cuda-tile | `flash-attn-4>=4.0.0b18` / `cuda-tile==1.6.0rc5` |
| NCCL | `nvidia-nccl-cu13==2.30.7`, explicit upstream-image override |
| nvCOMP | CUDA 13 archive `5.3.0.16`, matching the exact CMake requirement |

Both upstream image references use Python 3.12, but their toolkit patch releases
differ: the vLLM image uses CUDA 13.0.2 and the SGLang cu130 image uses CUDA
13.0.3. This project deliberately chooses the requested CUDA 13.0.2 development
base and a fixed uv-managed Python patch. It references the releases' dependency
choices without copying all upstream image layers or claiming identical binary
environments. Wheel runtime dependencies can use a different CUDA 13.0 patch
than nvcc; record both when reporting an actual build or run.

## Resolution and compilation boundaries

- Each engine is resolved with the local LMCache build/common/CUDA-13
  requirements, dataset requirements and selected GPU wheels in its own venv.
  Package ranges can resolve differently later; the declarations are not a
  complete transitive lockfile. The image records `uv pip freeze` output in
  `/opt/tlrc/environment/vllm.txt` and `sglang.txt`.
- TorchAudio uses the official cu130 wheel, retaining CUDA operators. There is
  no project TorchAudio source rebuild or import-time compatibility patch.
- FlashInfer cubins and JIT caches are installed from the official FlashInfer
  index and its cu130 child. SGLang's cuda-tile wheel comes from NVIDIA's Python
  index. These indexes are scoped to GPU dependency installation; ordinary
  venv seeds use the normal PyPI index. No global prerelease setting is enabled.
- [`serving-overrides.txt`](serving-overrides.txt) follows both reference images
  in selecting NCCL 2.30.7 rather than Torch metadata's 2.29.7 requirement.
  This is an explicit metadata exception. `uv pip check` can report it; neither
  the override nor a metadata check establishes CUDA runtime compatibility.
- The LMCache runtime manifest leaves Torch unpinned; its isolated-build
  `torch==2.13.0` declaration is a separate packaging contract. The explicit
  project build uses `--no-build-isolation --no-deps` and the chosen venv's
  actual Torch. TLRC and LMCache extension binaries must not be shared between
  environments even when their declared Torch versions match.
- The LMCache build generator/runtime requirements use gRPC 1.81.1, and its
  runtime manifest requires `grpcio>=1.81.1` and `protobuf>=6.33.5,<7`. These
  are dependency declarations, not evidence that every engine feature was
  exercised. Other constraints, such as NumPy and Transformers ranges, remain
  owned by their respective requirements files.
- Image construction always compiles the ATen SDK and CTest programs from the
  retained `/opt/tlrc/native-src` snapshot, using prepared GoogleTest sources
  and separate native prefixes/build trees for each venv. The manual helper
  builds Python packages from the mounted checkout and does not update the
  SDK or CTest programs. Rebuild the image when native source changes so those
  artifacts match the new Python package. Tests remain user-invoked.

## Integration interfaces to validate

The production integration remains the project-owned LMCache v0.5.5 runtime and
its TLRC adapter; selecting a newer engine release does not substitute upstream
LMCache wheels or install monkeypatches.

- **vLLM:** launch with `vllm serve` and external connector module
  `lmcache.integration.vllm.lmcache_mp_connector`. Connector loading, current
  callback signatures, Model Runner behavior and model-specific KV/recurrent
  layouts are runtime acceptance boundaries for the selected release.
- **SGLang:** use `--enable-lmcache --lmcache-config-file` with the MP radix-cache
  integration. The configuration points to the LMCache daemon, and chunk size
  comes from the daemon. Typed floating-point KV layouts are the integration
  boundary; opaque quantized byte pools and their scales require explicit
  support rather than an inference from package installation.
- **Ownership and transfer:** the LMCache host retains admission, storage,
  references, allocator lifetime and stream ownership. The TLRC adapter handles
  tensor/package translation and completion. Test both the disabled/raw path
  and the enabled path, including real restore after GPU eviction.
- **Benchmark lifecycle:** the runner owns serving startup, upstream completion
  interfaces and graceful shutdown. GPU prefix hits, external lookup hits and
  actual restore/decode counters describe different events and must be checked
  independently before attributing an E2E improvement to TLRC restoration.

## Validation boundary

An image build records installed dependencies and compiles native SDKs and test
programs; manual project compilation builds the Python extensions against the
selected environments. Neither operation runs pytest, CTest, imports for
functional validation, an inference server or a benchmark automatically.
Build tooling reads Torch metadata to select the correct CMake prefix and ABI;
that is not a GPU test. CTest executes the image's source snapshot, not code
subsequently edited under `/workspace`.

Use the [Docker guide's optional commands](README.md#installed-c-packages-and-optional-tests)
for dependency/import diagnostics and core functional tests. Server-side
acceptance additionally needs baseline/TLRC store and retrieve, actual L2 hits,
model-specific state handling and clean shutdown. No runtime or performance
claim for these selected engine releases follows from source/configuration
updates alone.

LMCache's [official compatibility guide](https://github.com/LMCache/LMCache/blob/v0.5.5/docs/source/getting_started/compatibility.rst)
distinguishes dependency/ABI compatibility, connector loading and model/feature
compatibility.
