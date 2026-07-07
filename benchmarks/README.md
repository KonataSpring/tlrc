# tensor_nvcomp Benchmarks

This directory contains the benchmark suite around `tensor_nvcomp`.

- [`pythonAPI/`](./pythonAPI/README.md): integrated tensor_nvcomp weight and KV-cache package benchmarks.
- [`helper/`](./helper/README.md): dataset preparation helpers.
- [`LMCache_e2e/`](./LMCache_e2e/README.md): online vLLM/SGLang + LMCache + tensor_nvcomp end-to-end serving benchmarks.
- `cppAPI/`: reserved for C++ benchmark entrypoints.

## Workspace Layout

Run commands from a workspace with this sibling layout:

```text
<workspace>/
  benchmarks/
  src/
    tensor_nvcomp/
    LMCache-v0.5.0/
  model/
  dataset/
```

By default:

- models are loaded from `<workspace>/model`
- datasets are loaded from `<workspace>/dataset`
- PythonAPI results are written under `<workspace>/benchmarks/pythonAPI/results/...`
- E2E results are written under `<workspace>/benchmarks/LMCache_e2e/...`

Unless a path is absolute, command-line path arguments and shell environment path overrides are resolved from `<workspace>/`, not from the current working directory.

Pass `--model-name` explicitly for reproducible runs, even when a wrapper script has a convenience default.

## Environment Options

### Docker Path

If you use the project Docker image, you can skip the manual Python package deployment below. Build or pull the image following [`../docker/README.md`](../docker/README.md), then only prepare:

- `<workspace>/model`
- `<workspace>/dataset`

Mount them at runtime together with `benchmarks/`.

### Manual Path

For non-Docker runs, install the serving packages with the pinned versions used by this project:

- `vllm==0.24.0`
- `sglang[all]==0.5.14`
- local `LMCache-v0.5.0`
- local `tensor_nvcomp`

Using separate environments for vLLM and SGLang is strongly recommended because their dependency stacks are not identical.

Example vLLM environment:

```bash
cd <workspace>
conda create -y -n vllm python=3.12 pip
conda activate vllm

pip install \
  "vllm==0.24.0" \
  "datasets==4.8.5" \
  "fsspec==2026.2.0" \
  "aiohttp" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.ngc.nvidia.com
```

Example SGLang environment:

```bash
cd <workspace>
conda create -y -n sglang python=3.12 pip
conda activate sglang

pip install \
  "sglang[all]==0.5.14" \
  "datasets==4.8.5" \
  "fsspec==2026.2.0" \
  "aiohttp" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.ngc.nvidia.com
```

Install `tensor_nvcomp` inside each environment that will run benchmarks. Set the architecture values for your GPU; `86` / `8.6` are appropriate for RTX 3090 and RTX A6000:

```bash
cd <workspace>/src/tensor_nvcomp/python
TORCH_CUDA_ARCH_LIST="8.6" \
pip install -v --no-build-isolation --no-deps \
  --config-settings=cmake.define.TENSOR_NVCOMP_CUDA_ARCHITECTURES="86" \
  .
```

Install the local LMCache tree inside each serving environment:

```bash
cd <workspace>/src/LMCache-v0.5.0
pip install -r requirements/build.txt
grep -vE '^[[:space:]]*torch([[:space:]]*(#.*)?)?$' requirements/common.txt > /tmp/lmcache-common-no-torch.txt
pip install \
  --extra-index-url https://pypi.ngc.nvidia.com \
  -r requirements/cuda13_core.txt \
  -r /tmp/lmcache-common-no-torch.txt
SETUPTOOLS_SCM_PRETEND_VERSION="0.5.0+cdc.local" \
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="0.5.0+cdc.local" \
TORCH_CUDA_ARCH_LIST="8.6" \
pip install --no-build-isolation --no-deps .
rm /tmp/lmcache-common-no-torch.txt
```

Repeat the `tensor_nvcomp` and LMCache install steps in both `vllm` and `sglang` environments if you plan to run both engines.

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

Run the integrated tensor_nvcomp weight benchmark:

```bash
cd <workspace>/benchmarks/pythonAPI
python benchmark_weight.py \
  --model-name Qwen/Qwen3-1.7B \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --execution-modes single_stream
```

This flow compresses weights, writes a temporary package, restores the requested scope, records results under `benchmarks/pythonAPI/results/tensor_nvcomp_weight/<model_name>/`, and deletes the temporary package before moving to the next flow.

Run the integrated tensor_nvcomp KV-cache benchmark:

```bash
cd <workspace>/benchmarks/pythonAPI
python benchmark_kvcache.py \
  --model-name Qwen/Qwen3-1.7B \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --execution-modes single_stream \
  --tiers l1_gpu l2_cpu l3_remote_cpu l4_ssd
```

This flow generates KV cache from LongBench-v2, writes temporary raw KV safetensors, compresses it, restores it from each selected tier, records results under `benchmarks/pythonAPI/results/tensor_nvcomp_kvcache/<model_name>/`, and deletes temporary files automatically.

Run online E2E benchmarks:

```bash
cd <workspace>/benchmarks/LMCache_e2e
python benchmark_vllm_lmcache_tensornvcomp.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507
```

Run the Gemma supplementary matrix:

```bash
cd <workspace>/benchmarks/LMCache_e2e
ENGINES="vllm" CUDA_VISIBLE_DEVICES=0 ./run_gemma4_e4b_it_matrix.sh
```

See the subdirectory README files for complete command matrices, workload descriptions, and output schemas.
