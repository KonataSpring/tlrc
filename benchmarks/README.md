# TensorCuComp Benchmarks

This directory contains the benchmark suite around TensorCuComp.

- [`pythonAPI/`](./pythonAPI/README.md): paired raw/TensorCuComp weight and KV-cache storage-restore benchmarks plus the small TLR entropy characterization.
- [`helper/`](./helper/README.md): dataset preparation helpers.
- [`LMCache_e2e/`](./LMCache_e2e/README.md): online vLLM/SGLang + LMCache + TensorCuComp end-to-end serving benchmarks.
- `cppAPI/`: reserved for C++ benchmark entrypoints.

## Workspace Layout

Run commands from a workspace with this sibling layout:

```text
<workspace>/
  benchmarks/
  BM_results/
  src/
    tensor_cucomp/
    LMCache-v0.5.0/
  model/
  dataset/
```

By default:

- models are loaded from `<workspace>/model`
- datasets are loaded from `<workspace>/dataset`
- all benchmark results and logs are written under `<workspace>/BM_results/...`
- PythonAPI outputs use `<workspace>/BM_results/pythonAPI/{weight,kvcache,tlr_entropy}/...`
- E2E outputs use `<workspace>/BM_results/LMCache_e2e/...`

Matrix scripts create a separate timestamped run directory. Set
`BM_RESULTS_ROOT` to relocate the whole matrix output tree. Direct PythonAPI
entrypoints can override their destination with `--results-dir`; direct E2E
entrypoints use `--output-dir`.

Unless a path is absolute, command-line path arguments and shell environment path overrides are resolved from `<workspace>/`, not from the current working directory.

Pass `--model-name` explicitly for reproducible runs, even when a wrapper script has a convenience default.

## Environment Options

### Docker Path

If you use the project Docker image, you can skip the manual Python package deployment below. Build or pull the image following [`../docker/README.md`](../docker/README.md), then only prepare:

- `<workspace>/model`
- `<workspace>/dataset`
- `<workspace>/BM_results`

Mount them at runtime together with `benchmarks/`. The `BM_results` mount keeps
results and logs after a `--rm` container exits.

### Manual Path

For non-Docker runs, install the serving packages with the pinned versions used by this project:

- `vllm==0.24.0`
- `sglang[all]==0.5.14`
- local `LMCache-v0.5.0`
- local TensorCuComp

Using separate environments for vLLM and SGLang is strongly recommended because their dependency stacks are not identical.
Install the pinned uv release from the
[official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
before running the following commands.

Create both environments with a fixed Python release:

```bash
cd <workspace>
uv python install 3.12.13
uv venv --python 3.12.13 --seed .venvs/vllm
uv venv --python 3.12.13 --seed .venvs/sglang

export VLLM_PYTHON="<workspace>/.venvs/vllm/bin/python"
export SGLANG_PYTHON="<workspace>/.venvs/sglang/bin/python"
export UV_DEFAULT_INDEX=https://pypi.org/simple
export UV_INDEX="https://download.pytorch.org/whl/cu130 https://pypi.ngc.nvidia.com"
export UV_INDEX_STRATEGY=unsafe-best-match
```

Install the vLLM stack:

```bash
uv pip install --python "$VLLM_PYTHON" \
  "vllm==0.24.0" \
  "datasets==4.8.5" \
  "fsspec==2026.2.0" \
  "aiohttp"
```

Install the SGLang stack:

```bash
uv pip install --python "$SGLANG_PYTHON" \
  "sglang[all]==0.5.14" \
  "datasets==4.8.5" \
  "fsspec==2026.2.0" \
  "aiohttp"
```

Install TensorCuComp inside each environment that will run benchmarks. Set the architecture values for your GPU; `86` / `8.6` are appropriate for RTX 3090 and RTX A6000:

```bash
cd <workspace>/src/tensor_cucomp/python
for PYTHON in "$VLLM_PYTHON" "$SGLANG_PYTHON"; do
  uv pip install --python "$PYTHON" \
    "cmake>=3.24" ninja "pybind11>=2.12" "scikit-build-core>=0.10"
  TORCH_CUDA_ARCH_LIST="8.6" \
  uv pip install --python "$PYTHON" --no-cache -v --no-build-isolation --no-deps \
    --config-settings=cmake.define.TENSOR_CUCOMP_CUDA_ARCHITECTURES="86" \
    .
  rm -rf build
done
```

Install the local LMCache tree inside each serving environment:

```bash
cd <workspace>/src/LMCache-v0.5.0
grep -vE '^[[:space:]]*torch([[:space:]]*(#.*)?)?$' requirements/common.txt > /tmp/lmcache-common-no-torch.txt
printf 'fsspec==2026.2.0\n' > /tmp/tensorcucomp-constraints.txt
for PYTHON in "$VLLM_PYTHON" "$SGLANG_PYTHON"; do
  uv pip install --python "$PYTHON" -r requirements/build.txt
  uv pip install --python "$PYTHON" \
    -c /tmp/tensorcucomp-constraints.txt \
    -r requirements/cuda13_core.txt \
    -r /tmp/lmcache-common-no-torch.txt
  SETUPTOOLS_SCM_PRETEND_VERSION="0.5.0+tensorcucomp.local" \
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="0.5.0+tensorcucomp.local" \
  TORCH_CUDA_ARCH_LIST="8.6" \
  uv pip install --python "$PYTHON" --no-cache --no-build-isolation --no-deps .
  rm -rf build
done
rm /tmp/lmcache-common-no-torch.txt /tmp/tensorcucomp-constraints.txt

uv pip check --python "$VLLM_PYTHON"
uv pip check --python "$SGLANG_PYTHON"
"$VLLM_PYTHON" -c "import lmcache, tensor_cucomp, vllm"
"$SGLANG_PYTHON" -c "import lmcache, sglang, tensor_cucomp"
```

The explicit interpreter paths keep both installations isolated without shell
activation. Disabling the uv cache only for local native source installs forces
each environment to build against its own Torch. The E2E matrix scripts consume
the same `VLLM_PYTHON` and `SGLANG_PYTHON` variables.

## Models

Download models from the workspace root. The model directory must preserve the Hugging Face organization/name structure under `model/`.

```bash
cd <workspace>
huggingface-cli download Qwen/Qwen3-1.7B \
  --local-dir model/Qwen/Qwen3-1.7B
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 \
  --local-dir model/Qwen/Qwen3-4B-Instruct-2507
huggingface-cli download google/gemma-4-E4B-it \
  --local-dir model/google/gemma-4-E4B-it
```

If Hugging Face is unreachable, use a mirror:

```bash
cd <workspace>
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3-1.7B \
  --local-dir model/Qwen/Qwen3-1.7B
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 \
  --local-dir model/Qwen/Qwen3-4B-Instruct-2507
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download google/gemma-4-E4B-it \
  --local-dir model/google/gemma-4-E4B-it
```

Gemma may require accepting the model license on Hugging Face before `huggingface-cli download` can access the files.

## Datasets

Prepare E2E datasets with:

```bash
cd <workspace>/benchmarks/helper
bash prepare_e2e_datasets.sh
```

This downloads SCBench, LongBench-v2, and the vLLM/SGLang-compatible ShareGPT file under `<workspace>/dataset/<org>/<repo>/`.

The benchmark runners do not download models or datasets during timed runs. If a required model or dataset path is missing, the script should fail early with a path-oriented error.

## Common Entry Points

Run the integrated TensorCuComp weight benchmark:

```bash
cd <workspace>/benchmarks/pythonAPI
"$VLLM_PYTHON" benchmark_weight.py \
  --model-name Qwen/Qwen3-1.7B \
  --representations raw tensor_cucomp \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --execution-modes single_stream
```

This flow compares raw selected safetensors tensors with a scope-matched temporary TensorCuComp package. Both restore into an identical preallocated GPU layout; offline compression and package writing are separate from `online_restore_total_ms`. Results are written under `BM_results/pythonAPI/weight/results/<model_name>/`, and the temporary package is deleted after each flow.

Run the integrated TensorCuComp KV-cache benchmark:

```bash
cd <workspace>/benchmarks/pythonAPI
"$VLLM_PYTHON" benchmark_kvcache.py \
  --model-name Qwen/Qwen3-1.7B \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --execution-modes single_stream \
  --representations raw tensor_cucomp \
  --tiers l1_gpu l2_cpu l4_ssd
```

This flow generates KV cache from LongBench-v2 once, then compares raw tensor restore with TensorCuComp package restore at L0/L1 GPU, L2 local CPU DRAM, and L4 SSD. Both paths use preallocated, layout-equivalent GPU targets; `offline_encode_ms` is separate from `online_restore_total_ms`, and temporary files are removed automatically.

Run online E2E benchmarks:

```bash
cd <workspace>/benchmarks/LMCache_e2e
"$VLLM_PYTHON" benchmark_vllm_lmcache_tensor_cucomp.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507
```

Run the Gemma supplementary matrix:

```bash
cd <workspace>/benchmarks/LMCache_e2e
ENGINES="vllm" CUDA_VISIBLE_DEVICES=0 ./run_gemma4_e4b_it_matrix.sh
```

See the subdirectory README files for complete command matrices, workload descriptions, and output schemas.
