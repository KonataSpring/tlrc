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
|   |-- Dockerfile.tlrc_e2e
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

Private design notes and experiment instructions live in `futurework/prv/`.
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
`5.3.0.16`); both Dockerfiles install the verified CUDA 13 archives.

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

## Docker Deployment

The project-owned deployment image is defined by:

```bash
docker/Dockerfile.tlrc_e2e
```

It builds two isolated uv-managed Python environments in one container:

- `/opt/venvs/vllm`: vLLM + LMCache + TLRC
- `/opt/venvs/sglang`: SGLang + LMCache + TLRC

Each environment also has its own installed C++ SDK with ATen and prebuilt
GoogleTest/CTest programs. Builds install/compile only; pytest is the recommended
optional runtime validation and C++ tests remain user-invoked.
TLRC and the project-owned LMCache default to all targets supported by the CUDA 13
compiler. Component-local subset overrides are documented in the Docker guide;
the prebuilt engine/Torch wheels and nvCOMP CUDA 13 archive are unaffected.
See `docker/README.md` for build arguments, SDK prefixes and test commands.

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
