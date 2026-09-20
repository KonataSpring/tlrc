# BFTC Benchmarks

This directory contains the benchmark suite around BFTC.

- [`pythonAPI/`](./pythonAPI/README.md): paired raw/BFTC weight and KV-cache storage-restore benchmarks plus the small TLR entropy characterization.
- [`helper/`](./helper/README.md): dataset preparation helpers.
- [`LMCache_e2e/`](./LMCache_e2e/README.md): online vLLM/SGLang + LMCache + BFTC end-to-end serving benchmarks.
- `cppAPI/`: reserved for C++ benchmark entrypoints.

## Workspace Layout

Run commands from a workspace with this sibling layout:

```text
<workspace>/
  benchmarks/
  BM_results/
  src/
    bftc/
    LMCache-v0.5.5/
  model/
  dataset/
```

By default:

- models are loaded from `<workspace>/model`
- datasets are loaded from `<workspace>/dataset`
- all benchmark results and logs are written under `<workspace>/BM_results/...`
- matrix outputs use `<workspace>/BM_results/<run_id>/cases/<case_id>/`
- standalone PythonAPI outputs use `<workspace>/BM_results/pythonAPI/{weight,kvcache,tlr_entropy}/...`
- standalone E2E outputs use `<workspace>/BM_results/LMCache_e2e/...`

Matrix scripts create a separate timestamped run directory, or use `--run-id`.
The matrix root stays inside the workspace's `BM_results`. Direct PythonAPI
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

- `vllm==0.29.0`
- `sglang[all]==0.5.20`
- local `LMCache-v0.5.5`
- local BFTC

Using separate environments for vLLM and SGLang is strongly recommended because their dependency stacks are not identical.
Install the pinned uv release from the
[official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
before running the following commands.

Create both environments with a fixed Python release:

```bash
cd <workspace>
unset UV_INDEX UV_EXTRA_INDEX_URL UV_INDEX_URL UV_INDEX_STRATEGY
export UV_DEFAULT_INDEX=https://pypi.org/simple
uv python install 3.12.13
uv venv --python 3.12.13 --seed .venvs/vllm
uv venv --python 3.12.13 --seed .venvs/sglang

export VLLM_PYTHON="<workspace>/.venvs/vllm/bin/python"
export SGLANG_PYTHON="<workspace>/.venvs/sglang/bin/python"
CUDA_PACKAGE_INDEXES="https://download.pytorch.org/whl/cu130 https://pypi.nvidia.com https://flashinfer.ai/whl"
LMCACHE_REQUIREMENTS="<workspace>/src/LMCache-v0.5.5/requirements"
```

Virtual-environment seeds and build tools use the default PyPI index. CUDA
indexes are passed only to dependency installs below. NVIDIA's index supplies
SGLang's cuda-tile wheel; FlashInfer's index supplies released cubins. Resolve
each serving framework together with LMCache requirements so later installation
does not silently replace framework dependencies.

Install the vLLM stack:

```bash
UV_INDEX="$CUDA_PACKAGE_INDEXES" UV_INDEX_STRATEGY=unsafe-best-match \
uv pip install --python "$VLLM_PYTHON" \
  -r "$LMCACHE_REQUIREMENTS/build.txt" \
  -r "$LMCACHE_REQUIREMENTS/common.txt" \
  -r "$LMCACHE_REQUIREMENTS/cuda13_core.txt" \
  "vllm==0.29.0" \
  "flashinfer-cubin==0.6.18" \
  "datasets==4.8.5" \
  "fsspec[http]==2026.2.0"
```

Install the SGLang stack:

```bash
UV_INDEX="$CUDA_PACKAGE_INDEXES" UV_INDEX_STRATEGY=unsafe-best-match \
uv pip install --python "$SGLANG_PYTHON" \
  -r "$LMCACHE_REQUIREMENTS/build.txt" \
  -r "$LMCACHE_REQUIREMENTS/common.txt" \
  -r "$LMCACHE_REQUIREMENTS/cuda13_core.txt" \
  "sglang[all]==0.5.20" \
  "flash-attn-4>=4.0.0b18" \
  "cuda-tile==1.6.0rc5" \
  "flashinfer-cubin==0.6.18" \
  "datasets==4.8.5" \
  "fsspec[http]==2026.2.0"
```

SGLang's FlashAttention and cuda-tile prerelease requirements are explicit;
there is no global prerelease opt-in. Keep these requirements aligned with
SGLang when upgrading it. Both environments use Torch 2.13.0 but retain their
own resolved dependencies.

Install BFTC inside each environment that will run benchmarks. Set the architecture values for your GPU; `86` / `8.6` are appropriate for RTX 3090 and RTX A6000:

```bash
cd <workspace>/src/bftc/python
for PYTHON in "$VLLM_PYTHON" "$SGLANG_PYTHON"; do
  uv pip install --python "$PYTHON" \
    "cmake>=3.24" ninja "pybind11>=2.12" "scikit-build-core>=0.10"
  TORCH_CUDA_ARCH_LIST="8.6" \
  uv pip install --python "$PYTHON" --no-cache -v --no-build-isolation --no-deps \
    --config-settings=cmake.define.BFTC_CUDA_ARCHITECTURES="86" \
    .
  rm -rf build
done
```

Install the local LMCache tree inside each serving environment:

```bash
cd <workspace>/src/LMCache-v0.5.5
for PYTHON in "$VLLM_PYTHON" "$SGLANG_PYTHON"; do
  SETUPTOOLS_SCM_PRETEND_VERSION="0.5.5+bftc.local" \
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="0.5.5+bftc.local" \
  TORCH_CUDA_ARCH_LIST="8.6" \
  uv pip install --python "$PYTHON" --no-cache --no-build-isolation --no-deps .
  rm -rf build
done

uv pip check --python "$VLLM_PYTHON"
uv pip check --python "$SGLANG_PYTHON"
"$VLLM_PYTHON" -I -c "import torch, lmcache.lmcache_native, lmcache.cuda_ops, bftc, vllm; from lmcache import device_ops; print(lmcache.__file__)"
"$SGLANG_PYTHON" -I -c "import torch, lmcache.lmcache_native, lmcache.cuda_ops, sglang, bftc; from lmcache import device_ops; print(lmcache.__file__)"
```

The explicit interpreter paths keep both installations isolated without shell
activation. The import checks use Python's `-I` isolated mode so the current
LMCache source directory cannot shadow the installed package and its native
extensions. The printed path should point into the selected environment's
`site-packages`, not the source checkout. Disabling the uv cache only for local native source installs forces
each environment to build against its own Torch. The E2E matrix scripts consume
the same `VLLM_PYTHON` and `SGLANG_PYTHON` variables.

## Models

Download from the workspace root and preserve the repository's organization/name
under `model/`. The commands below are for Bash (Linux or the project Docker
container). Run only the downloads you need; this catalog does not change the
existing benchmark matrix defaults or certify every model/engine combination.

### CLI Setup

Use the current [`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
Inside the project container, use the installed serving environment:

```bash
source /opt/venvs/vllm/bin/activate
hf --help
```

Outside Docker, if `hf` is not installed, install it as an isolated uv tool
without changing the serving environments' pinned dependencies:

```bash
uv tool install --upgrade huggingface_hub
export PATH="$(uv tool dir --bin):$PATH"
hf --help
```

Public, ungated repositories do not require login. If a repository requires
authorization, first obtain access on its official model page, then run
`hf auth login` against Hugging Face. Follow each model card's license terms.

### Gemma 4

| Group | Size label | Original release | FP8 checkpoint |
| --- | --- | --- | --- |
| Dense with per-layer embeddings | E4B: 4.5B effective / about 8B including embeddings | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Not included |
| Dense | 12B | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | Not included |
| MoE | 26B total / A4B active | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | [RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic) |
| Dense | 31B | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | Not included |

The size labels follow the model names. E4B uses effective-parameter naming
because of its per-layer embeddings; it is not a 4B-total-parameter checkpoint.
A MoE's active parameter count is not
its checkpoint size or the amount of weight memory required to load it. The
Gemma FP8 checkpoint listed here is published by RedHatAI, separately from the
Google original.

```bash
cd <workspace>

# Dense with per-layer embeddings, E4B
hf download google/gemma-4-E4B-it \
  --local-dir model/google/gemma-4-E4B-it

# Dense, 12B
hf download google/gemma-4-12B-it \
  --local-dir model/google/gemma-4-12B-it

# MoE, 26B-A4B: original and FP8 checkpoints
hf download google/gemma-4-26B-A4B-it \
  --local-dir model/google/gemma-4-26B-A4B-it
hf download RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --local-dir model/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic

# Dense, 31B
hf download google/gemma-4-31B-it \
  --local-dir model/google/gemma-4-31B-it
```

### Qwen3.5

| Group | Size label | Original release | FP8 checkpoint |
| --- | --- | --- | --- |
| Small dense | 2B | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Not included |
| Small dense | 4B | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Not included |
| Small dense | 9B | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Not included |
| Large dense | 27B | [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | [Qwen/Qwen3.5-27B-FP8](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) |
| MoE | 35B total / A3B active | [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | [Qwen/Qwen3.5-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) |

Here, dense versus MoE describes the parameter organization, not whether the
model uses only full attention. Check the engine's model and KV-layout support
separately before using a new checkpoint in E2E experiments.

```bash
cd <workspace>

# Small dense models, ascending size
hf download Qwen/Qwen3.5-2B --local-dir model/Qwen/Qwen3.5-2B
hf download Qwen/Qwen3.5-4B --local-dir model/Qwen/Qwen3.5-4B
hf download Qwen/Qwen3.5-9B --local-dir model/Qwen/Qwen3.5-9B

# Dense, 27B: original and FP8 checkpoints
hf download Qwen/Qwen3.5-27B --local-dir model/Qwen/Qwen3.5-27B
hf download Qwen/Qwen3.5-27B-FP8 --local-dir model/Qwen/Qwen3.5-27B-FP8

# MoE, 35B-A3B: original and FP8 checkpoints
hf download Qwen/Qwen3.5-35B-A3B --local-dir model/Qwen/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B-FP8 --local-dir model/Qwen/Qwen3.5-35B-A3B-FP8
```

### Downloading from Mainland China

If the official endpoint is inaccessible or slow, use
[HF-Mirror](https://hf-mirror.com/) through `HF_ENDPOINT`. The model IDs and
`--local-dir` paths stay exactly the same. For a single public-model download:

```bash
cd <workspace>
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  hf download Qwen/Qwen3.5-27B-FP8 \
    --local-dir model/Qwen/Qwen3.5-27B-FP8
```

To download several models, use a subshell and reuse any commands above. These
environment settings end when the subshell exits:

```bash
cd <workspace>
(
  export HF_ENDPOINT=https://hf-mirror.com
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

  hf download google/gemma-4-12B-it --local-dir model/google/gemma-4-12B-it
  hf download Qwen/Qwen3.5-4B --local-dir model/Qwen/Qwen3.5-4B
)
```

HF-Mirror is a third-party endpoint; the public-download examples disable
automatic forwarding of a saved Hugging Face token. A mirror does not bypass
repository access restrictions, and availability/synchronization can differ
from the official source. For gated/private models, use the official endpoint
or an explicitly trusted mirror with appropriate authorization.

Keep original and FP8 checkpoints in separate directories. Download the full
repository, including configuration, tokenizer/processor files and shard indexes;
do not mix files from different checkpoints. For reproducible experiments,
add `--revision <commit-sha>` and record the revision. Re-running a download can
reuse unchanged local files; the CLI manages download metadata under
`--local-dir`. `HF_ENDPOINT` changes the model endpoint, not uv/pip's package index.

FP8 in a checkpoint name does not imply an FP8 KV cache or guarantee that the
model fits on one GPU. Select model, weight dtype, KV dtype, attention backend
and cache budget independently when configuring an experiment.

## Datasets

Prepare E2E datasets with:

```bash
cd <workspace>/benchmarks/helper
bash prepare_e2e_datasets.sh
```

This downloads SCBench, LongBench-v2, and the vLLM/SGLang-compatible ShareGPT file under `<workspace>/dataset/<org>/<repo>/`.

The benchmark runners do not download models or datasets during timed runs. If a required model or dataset path is missing, the script should fail early with a path-oriented error.

## Common Entry Points

Run all five groups in dependency order: dtype verification, weights, KV (with
one bounded snapshot export), ablation on weights and KV, then E2E. The default
E2E stage includes SCBench, LongBench-v2 and ShareGPT on all four models.

```bash
cd <workspace>
export PYTHON_BIN=${PYTHON_BIN:-/opt/venvs/vllm/bin/python}
bash benchmarks/run_all.sh --dry-run
bash benchmarks/run_all.sh --run-id paper_run
bash benchmarks/run_all.sh --run-id paper_run --resume
```

Dry-run only expands the plan; it requires neither CUDA packages nor local model
files. Actual execution checks input directories/checkpoints before the first
experiment. Run only one process per run-id and one suite at a time on the selected
server/GPU (serving ports are shared by default). Any failed stage stops the suite;
use a new run-id after changing code, input data, software or hardware. Resume
checks source/config/input-file metadata, not binary identity of installed wheels.

The default ablation source is the first selected model (Qwen3.5-4B). Override
with `--ablation-model` to select another model already in the suite. The default
snapshot cap is 64 MiB of tensor payload (`--snapshot-max-mib`); file headers add
a small amount. No extra inference is run for ablation. Weight ablation reads
the existing checkpoint directly, and KV ablation consumes the exported sample.

```text
BM_results/paper_run/
  suite_manifest.json, config.json, status.json
  stages/                 stage receipts and commands
  logs/                   stdout/stderr, retained per attempt
  dtype/attempt_0001/
  weight/cases/...
  kv/cases/...
  kv/snapshots/kv.safetensors
  kv/snapshots/kv.json
  ablation/weights/attempt_0001/
  ablation/kv/attempt_0001/
  e2e/cases/...
```

Matrix stages resume per case. Completed dtype/ablation attempts are skipped;
failed attempts remain intact and retries use a new attempt directory. The KV
snapshot stays available for later ablation reruns, whereas full KV snapshots
and encoded flow packages retain their temporary-file cleanup policy. If that
small export is lost after its source cases completed, resume stops with an
explicit error instead of silently generating KV again.

Additional E2E groups can be included with `--e2e-groups e2e ...`; the main
`e2e` group is mandatory. Retention/capacity experiments also require calibrated
absolute `--l1-budgets-gib` values (or values already set in the config).

Inspect the expanded matrix without loading any models:

```bash
cd <workspace>
"$VLLM_PYTHON" benchmarks/run_matrix.py --groups weight kv e2e --dry-run
```

Run independent groups; models and defaults live in
[matrix_config.json](matrix_config.json):

```bash
bash benchmarks/pythonAPI/run_weight_matrix.sh --run-id weight_main
bash benchmarks/pythonAPI/run_kvcache_matrix.sh --run-id kv_main
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --run-id serving_main
```

Matrix logs/results are created automatically under BM_results/<run_id>/.
Each case has an explicit configuration and completion status; --resume requires
the same manifest. There is no need to prepare BM_results manually.

Dtype checks and codec ablation have separate Python and shell entrypoints:
`run_dtype_matrix.sh` and `run_ablation_matrix.sh` under `pythonAPI/`.
Neither runs inference or sweeps four models. They use bit patterns or supplied
small real-data snapshots respectively.
See [Python API experiments](pythonAPI/README.md) and
[E2E experiments](LMCache_e2e/README.md) for protocols, counts and commands.
