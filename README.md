# TensorCuComp

TensorCuComp is a CUDA/nvCOMP based tensor compression project for large
language model inference. It provides a lossless split-compress /
decompress-merge workflow for model weights and KV cache tensors, plus an
LMCache integration path for compressed-at-rest cache objects.

The project focuses on three use cases:

- offline model-weight package generation and restore;
- KV cache package fetch from GPU memory, CPU memory, or SSD tiers;
- end-to-end vLLM/SGLang + LMCache serving experiments with TensorCuComp
  compressed cache storage.

## Repository Layout

The Git repository contains the buildable source, benchmark drivers, and
deployment configuration:

```text
.
|-- src/
|   |-- tensor_cucomp/
|   |   |-- include/              # public C++ API
|   |   |-- src/
|   |   |   |-- common/           # CUDA, memory, metrics, and workspace utilities
|   |   |   |-- split_merge/      # tensor split/merge CUDA primitives
|   |   |   |-- nvcomp_codec/     # high-level and low-level nvCOMP backends
|   |   |   `-- top/              # execution, planning, and package orchestration
|   |   |-- python/               # pybind bindings, Python package, and tests
|   |   `-- cmake/                # CMake package configuration
|   `-- LMCache-v0.5.0/           # LMCache v0.5.0 runtime with TensorCuComp integration
|-- benchmarks/
|   |-- pythonAPI/                # direct weight and KV-cache package benchmarks
|   |-- LMCache_e2e/              # vLLM/SGLang + LMCache online benchmarks
|   `-- helper/                   # dataset preparation helpers
|-- docker/
|   |-- Dockerfile.tensor_cucomp_e2e
|   `-- README.md                 # image build and deployment guide
|-- LICENSE
`-- README.md
```

Models, datasets, benchmark outputs, and local Python environments are
intentionally excluded from version control. A populated runtime workspace can
have the following additional directories:

```text
<workspace>/
|-- model/                        # locally supplied model repositories
|-- dataset/                      # locally prepared benchmark datasets
|-- BM_results/                   # generated benchmark results and logs
`-- .venvs/                       # optional non-Docker uv environments
```

Benchmark scripts create `BM_results/` as needed. `model/` and `dataset/` must
be supplied before the corresponding workloads run.

## Core Library

The TensorCuComp core lives in `src/tensor_cucomp`.

Main C++ entry points:

- `tensor_cucomp::tensors_split_compress`
- `tensor_cucomp::tensors_decompress_merge`
- `tensor_cucomp::save_compression_package_to_file`
- `tensor_cucomp::load_compression_package_from_file`

Main Python import:

```python
import tensor_cucomp
```

The Python wheel package name is `tensor-cucomp`.

For detailed core build and API notes, see
`src/tensor_cucomp/README.md`.

## Docker Deployment

The project-owned deployment image is defined by:

```bash
docker/Dockerfile.tensor_cucomp_e2e
```

It builds two isolated uv-managed Python environments in one container:

- `/opt/venvs/vllm`: vLLM + LMCache + TensorCuComp
- `/opt/venvs/sglang`: SGLang + LMCache + TensorCuComp

See `docker/README.md` for build arguments, architecture notes, and runtime
commands.

## Benchmarks

Benchmark documentation starts at `benchmarks/README.md`.

The two main benchmark groups are:

- `benchmarks/pythonAPI`: direct TensorCuComp model-weight and KV-cache package
  benchmarks;
- `benchmarks/LMCache_e2e`: online vLLM/SGLang + LMCache E2E benchmarks.

Benchmark results and logs are centralized under `BM_results/`; models and
datasets remain under `model/` and `dataset/`. These are local experiment
artifacts and should not be committed to the source repository.

## License

TensorCuComp is released under the MIT License. See `LICENSE`.
