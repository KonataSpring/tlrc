# bitfaith-tensor-compress

bitfaith-tensor-compress (BFTC) is a CUDA/nvCOMP based tensor compression project for large
language model inference. It provides a lossless split-compress /
decompress-merge workflow for model weights and KV cache tensors, plus an
LMCache integration path for compressed-at-rest cache objects.

The project focuses on three use cases:

- offline model-weight package generation and restore;
- KV cache package fetch from GPU memory, CPU memory, or SSD tiers;
- end-to-end vLLM/SGLang + LMCache serving experiments with BFTC
  compressed cache storage.

## Repository Layout

The Git repository contains the buildable source, benchmark drivers, and
deployment configuration:

```text
.
|-- src/
|   |-- bftc/
|   |   |-- include/bftc/         # public C++ API
|   |   |-- src/
|   |   |   |-- common/           # CUDA, memory, metrics, and workspace utilities
|   |   |   |-- split_merge/      # tensor split/merge CUDA primitives
|   |   |   |-- nvcomp_codec/     # nvCOMP low-level codecs and batch facade
|   |   |   `-- top/              # execution, planning, and package orchestration
|   |   |-- python/               # pybind bindings, Python package, and tests
|   |   `-- cmake/                # CMake package configuration
|   `-- LMCache-v0.5.5/           # LMCache v0.5.5 runtime with BFTC integration
|-- benchmarks/
|   |-- common/                   # shared experiment, matrix and summary utilities
|   |-- configs/                  # shared experiment configuration
|   |-- pythonAPI/                # direct weight and KV-cache package benchmarks
|   |-- LMCache_e2e/              # vLLM/SGLang + LMCache online benchmarks
|   `-- helper/                   # dataset preparation helpers
|-- docker/
|   |-- Dockerfile.bftc_e2e
|   |-- Dockerfile.bftc_gpu_tests  # explicit GPU validation image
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
|-- BM_results/                   # generated benchmark results and logs
`-- .venvs/                       # optional non-Docker uv environments
```

Benchmark scripts create `BM_results/` as needed. `model/` and `dataset/` must
be supplied before the corresponding workloads run.

Private design notes and experiment instructions live in `futurework/prv/`.
The local `AGENTS.md` independently defines the current technology stack,
version declarations, coding conventions, and work boundaries. The entire
`futurework/` directory and `AGENTS.md` are excluded from version control and
Docker build contexts.

## Core Library

The BFTC core lives in `src/bftc`.

Main C++ entry points:

- `bftc::tensors_split_compress`
- `bftc::tensors_decompress_merge`
- `bftc::save_compression_package_to_file`
- `bftc::load_compression_package_from_file`

Main Python import:

```python
import bftc
```

The Python distribution name is `bitfaith-tensor-compress`; its import name is
`bftc`. The C++ package is `bftc`, with targets `bftc::core` and
`bftc::split_merge`. Version 0.2.0 requires NVIDIA nvCOMP 5.3.0 (archive
`5.3.0.16`); both Dockerfiles install the verified CUDA 13 archives.

For detailed core build and API notes, see
`src/bftc/README.md`.

## LMCache Integration

The BFTC adapter in `src/bftc/python/src/bftc/integrations/lmcache/` translates
tensor groups, options, package views and measurements through public BFTC APIs.
The host integration in `src/LMCache-v0.5.5/lmcache/v1/` provides compressed
CPU L1 and filesystem L2 storage, exact-size prefetch, and GPU staging for restore.
LMCache owns cache keys, admission, allocation, publication and rollback; BFTC
owns the lossless tensor representation and canonical container.

The [LMCache integration guide](src/LMCache-v0.5.5/README.md) maps the adapter
and host code locations to their configuration, transfer, storage and lifecycle
capabilities. BFTC mode is optional; disabled mode uses LMCache's raw-object path.

## Docker Deployment

The project-owned deployment image is defined by:

```bash
docker/Dockerfile.bftc_e2e
```

It builds two isolated uv-managed Python environments in one container:

- `/opt/venvs/vllm`: vLLM + LMCache + BFTC
- `/opt/venvs/sglang`: SGLang + LMCache + BFTC

See `docker/README.md` for build arguments, architecture notes, and runtime
commands.

## Benchmarks

Benchmark documentation starts at `benchmarks/README.md`.

The two main benchmark groups are:

- `benchmarks/pythonAPI`: direct BFTC model-weight and KV-cache package
  benchmarks;
- `benchmarks/LMCache_e2e`: online vLLM/SGLang + LMCache E2E benchmarks.

Benchmark results and logs are centralized under `BM_results/`; models and
datasets remain under `model/` and `dataset/`. These are local experiment
artifacts and should not be committed to the source repository.

## License

BFTC is released under the MIT License. See `LICENSE`.
