# TLRC — Tensor Lossless Representation Codec

TLRC (Tensor Lossless Representation Codec) is a CUDA/nvCOMP based tensor codec for large
language model inference. It provides a lossless split-compress /
decompress-merge workflow for model weights and KV cache tensors, plus an
LMCache integration path for compressed-at-rest cache objects.

TLR (Tensor Lossless Representation) names the project's lossless tensor
representation and package contract. TLRC is its implementation library,
imported as `tlrc`; canonical package files use the `.tlr` extension.

The project focuses on three use cases:

- offline model-weight package generation and restore;
- KV cache package fetch from GPU memory, CPU memory, or SSD tiers;
- end-to-end vLLM/SGLang + LMCache serving experiments with TLRC
  compressed cache storage.

## Repository Layout

The Git repository contains the buildable source, benchmark drivers, and
deployment configuration:

```text
.
|-- src/
|   |-- tlrc/
|   |   |-- include/tlrc/         # public C++ API
|   |   |-- src/
|   |   |   |-- common/           # CUDA, memory, metrics, and workspace utilities
|   |   |   |-- split_merge/      # tensor split/merge CUDA primitives
|   |   |   |-- nvcomp_codec/     # nvCOMP low-level codecs and batch facade
|   |   |   `-- top/              # execution, planning, and package orchestration
|   |   |-- python/               # pybind bindings, Python package, and tests
|   |   |-- tests/                # public GoogleTest + CTest functional suite
|   |   `-- cmake/                # CMake package configuration
|   `-- LMCache-v0.5.5/           # LMCache v0.5.5 runtime with TLRC integration
|-- benchmarks/
|   |-- common/                   # shared experiment, matrix and summary utilities
|   |-- configs/                  # shared experiment configuration
|   |-- pythonAPI/                # direct weight and KV-cache package benchmarks
|   |-- LMCache_e2e/              # vLLM/SGLang + LMCache online benchmarks
|   `-- helper/                   # dataset preparation helpers
|-- docker/
|   |-- Dockerfile.tlrc
|   `-- README.md                 # image build and deployment guide
|-- LICENSE
`-- README.md
```

Models, datasets, benchmark outputs, and local Python environments are
intentionally excluded from version control. A populated runtime workspace can
have the following additional directories:

```text
<workspace>/
|-- futurework/                   # local research files (Git/Docker ignored)
|   `-- prv/                      # private working notes
|-- model/                        # locally supplied model repositories
|-- dataset/                      # locally prepared benchmark datasets
|-- BM_results/                   # paper-run results and associated artifacts
|-- .tmp/                         # local developer tests, diagnostics and results
`-- .venvs/                       # optional non-Docker uv environments
```

Benchmark scripts create `BM_results/` as needed. `model/` and `dataset/` must
be supplied before the corresponding workloads run.

Private design notes and experiment instructions live in `futurework/`.
The local `AGENTS.md` independently defines the current technology stack,
version declarations, coding conventions, and work boundaries. The entire
`futurework/` directory and `AGENTS.md` are excluded from version control and
Docker build contexts. `.tmp/` is also excluded from Git and Docker contexts.

User-runnable functional suites are maintained separately: Python uses pytest in
`src/tlrc/python/tests/`; C++ uses GoogleTest + CTest in `src/tlrc/tests/`.
See the [C++ test guide](src/tlrc/tests/README.md). Their caches and build outputs
follow framework defaults and user configuration. `benchmarks/` contains paper-run
performance workloads and required support tools; developer checks and performance
experiments keep scripts and results together in `.tmp/`.

## Core Library

The TLRC core lives in `src/tlrc`.

Main C++ entry points:

- `tlrc::encode`
- `tlrc::decode`
- `tlrc::save_tlr_package_to_file`
- `tlrc::load_tlr_package_from_file`

Main Python import:

```python
import tlrc
```

The Python distribution name is `tlrc`; its import name is
`tlrc`. The C++ package is `tlrc`, with targets `tlrc::core` and
`tlrc::split_merge`. Version 0.3.0 requires NVIDIA nvCOMP 5.3.0 (archive
`5.3.0.16`); the Docker image installs the verified CUDA 13 archive.

For detailed core build and API notes, see
`src/tlrc/README.md`.

## LMCache Integration

The TLRC adapter in `src/tlrc/python/src/tlrc/integrations/lmcache/` translates
tensor groups, options, package views and measurements through public TLRC APIs.
The host integration in `src/LMCache-v0.5.5/lmcache/v1/` provides compressed
CPU L1 and filesystem L2 storage, exact-size prefetch, and GPU staging for restore.
LMCache owns cache keys, admission, allocation, publication and rollback; TLRC
owns the lossless tensor representation and canonical container.

The [LMCache integration guide](src/LMCache-v0.5.5/README.md) maps the adapter
and host code locations to their configuration, transfer, storage and lifecycle
capabilities. TLRC mode is optional; disabled mode uses LMCache's raw-object path.
The separate `policy_optimizations` switch defaults to false: LMCache v0.5.5
shared execution and cache decisions are retained with the necessary codec/layout
adaptation. Enabling it selects optional shared and TLRC-specific optimizations.
Use the same value for raw and TLRC benchmark pairs. It does not change the
standalone core's optimization defaults.

## Docker Deployment

The project-owned deployment image is defined by:

```bash
docker/Dockerfile.tlrc
```

It prepares two isolated uv-managed Python environments on
`nvidia/cuda:13.0.2-devel-ubuntu24.04`:

- `/opt/venvs/vllm`: vLLM 0.31.0 and project build/runtime dependencies
- `/opt/venvs/sglang`: SGLang 0.5.21 and project build/runtime dependencies

The dependency choices reference `vllm/vllm-openai:v0.31.0` and
`lmsysorg/sglang:v0.5.21-cu130`. The image builds and installs a native C++ SDK
with ATen and GoogleTest/CTest programs separately against each environment's
Torch. Its native source snapshot is retained at `/opt/tlrc/native-src`.
Mount the repository at `/workspace`, start a `tlrc:local` container, and
explicitly run `tlrc-build-projects all` (or select `vllm` or `sglang`) to build
the TLRC Python package and project-owned LMCache from that checkout.
Starting a container never triggers compilation or tests. The Python package
embeds its own native core; changing native source requires rebuilding the image
to update the separately installed SDK and CTest programs as well.

Project compilation defaults to all targets supported by the CUDA 13 compiler.
pytest and CTest remain optional user-invoked validation. See
[`docker/README.md`](docker/README.md) for persistent-container setup, build
options, SDK prefixes and test commands.

## Benchmarks

Benchmark documentation starts at `benchmarks/README.md`.

The two main benchmark groups are:

- `benchmarks/pythonAPI`: direct TLRC model-weight and KV-cache package
  benchmarks;
- `benchmarks/LMCache_e2e`: online vLLM/SGLang + LMCache E2E benchmarks.

Benchmark results and logs are centralized under `BM_results/`; models and
datasets remain under `model/` and `dataset/`. These are local experiment
artifacts and should not be committed to the source repository.

## License

TLRC is released under the MIT License. See `LICENSE`.
