# TensorCuComp

TensorCuComp is a CUDA/nvCOMP based tensor compression project for large
language model inference. It provides a lossless split-compress /
decompress-merge workflow for model weights and KV cache tensors, plus an
LMCache integration path for compressed-at-rest cache objects.

The project focuses on three use cases:

- offline model-weight package generation and restore;
- KV cache package fetch from GPU, CPU memory, remote CPU memory, or SSD tiers;
- end-to-end vLLM/SGLang + LMCache serving experiments with TensorCuComp
  compressed cache storage.

## Repository Layout

```text
.
  src/
    tensor_cucomp/       # TensorCuComp C++ core and Python bindings
    LMCache-v0.5.0/      # LMCache runtime with TensorCuComp integration
  benchmarks/
    pythonAPI/           # direct TensorCuComp weight/KV benchmarks
    LMCache_e2e/         # vLLM/SGLang + LMCache E2E benchmarks
    helper/              # dataset preparation helpers
  docker/
    Dockerfile.tensor_cucomp_e2e
  papers/
    overleaf-*/          # paper draft working tree
```

Local model and dataset directories are intentionally not part of the source
tree. The benchmark scripts expect this workspace shape:

```text
<workspace>/
  src/
  benchmarks/
  model/
  dataset/
```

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

- `vllm`: vLLM + LMCache + TensorCuComp
- `sglang`: SGLang + LMCache + TensorCuComp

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
