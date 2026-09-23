# BFTC Benchmarks

This directory contains the benchmark suite around BFTC.

- [`pythonAPI/`](./pythonAPI/README.md): paired raw/BFTC weight and KV-cache storage-restore benchmarks plus the small TLR entropy characterization.
- [`helper/`](./helper/README.md): dataset preparation helpers.
- [`LMCache_e2e/`](./LMCache_e2e/README.md): online vLLM/SGLang + LMCache + BFTC end-to-end serving benchmarks.
- `common/`: shared matrix scheduling, experiment records and result summaries.
- `configs/`: shared experiment matrix configuration.
- `cppAPI/`: reserved for C++ benchmark entrypoints.

```text
benchmarks/
  README.md
  common/
    __init__.py
    experiment_utils.py
    run_matrix.py
    summarize_results.py
  configs/
    matrix_config.json
  pythonAPI/       dtype, weight, KV and ablation entrypoints
  LMCache_e2e/     serving entrypoints
  helper/         dataset preparation
  cppAPI/         reserved
```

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

Real-data E2E runs additionally use fixed, tokenizer-aware source manifests.
After the datasets and model tokenizer/config files are available:

```bash
cd <workspace>
/opt/venvs/vllm/bin/python benchmarks/helper/prepare_e2e_samples.py
```

This CPU-only step needs no model weights or GPU. It freezes source IDs and
prepared inputs under BM_results/e2e_inputs_long/<org>/<model>/.
SCBench selects one shortest original body per task (12 tasks/records);
LongBench-v2 selects eight complete
bodies nearest 100K tokens; ShareGPT selects the eight longest eligible complete
records and measures their last three user turns with all earlier original history.
Total context is capped at 128K. Only over-budget SCBench records are prefix-cropped
to at most 100K (102,400) body tokens, preserving questions/options. Fitting records
are unchanged. LongBench/ShareGPT are not cropped, and real sources are not padded.
Manifests record original/retained lengths; cropped excerpts do not establish
official full-document answer accuracy.
See [sample preparation](helper/README.md#freeze-e2e-input-samples).

The benchmark runners do not download models or datasets during timed runs. If a required model or dataset path is missing, the script should fail early with a path-oriented error.

## Manual Experiment Order

Run the five categories separately in this order:

1. **Dtype support:** check the representation before spending time on real data.
2. **Weights:** measure full-checkpoint storage and readiness.
3. **KV cache:** measure real cache tensors and export one small ablation sample.
4. **Ablation:** reuse a weight slice and the KV export; no extra inference.
5. **E2E:** evaluate all serving workloads across five fixed CPU L1 capacities.

There is one shell entrypoint per category; there is no top-level launcher.
Individual matrices still automate their own cases, logging and resume.
Settings live in [configs/matrix_config.json](configs/matrix_config.json). The measured BFTC
system path remains EXP, ANS 64 KiB, LOW_LEVEL + MULTI_STREAM, workspace reuse,
byte verification and no core report collection.

### Inputs and Counts

A configuration is not an independent input sample, and an iteration is not
a new sample. Counts below use the committed defaults, exclude warmup, and
assume each selected input/case completes successfully.

| Category | Inputs | Configurations / runs | Measured work |
| --- | --- | ---: | --- |
| Dtype | Five synthetic bit-pattern corpora, no model/dataset | 25 dtype/mode pairs | One check per pair; 25 rows |
| Weight | Four complete model checkpoints, no prompt samples | 8 raw/BFTC cases | Five iterations each; 40 rows |
| KV | Three LongBench-v2 documents per model | 60 deduplicated cases across base/context/chunk groups | Three samples x five iterations each; 900 rows |
| Ablation | One weight slice + one KV slice from Qwen3.5-4B, each at most 64 MiB | 14 per corpus; 28 total | Five iterations each; 140 rows |
| E2E default (main + retention) | Twelve SCBench records, otherwise eight documents/sessions; 128K total context ceiling; five CPU L1 capacities | 1,140 deduplicated runs, already including three independent restarts | 3,420 pass-level rows; request counts depend on workload |
| E2E retention (included above) | Eight synthetic documents per run; same five capacities | 120 runs in isolation, only 60 additional runs in the default | Three measured passes per run; 60 retain-off runs overlap main |

Weight/KV/ablation use one discarded warmup per configuration and input.
The full KV matrix generates 24 prefills (model x context x sample), then reuses
them across raw/BFTC, GPU/CPU/SSD and logical block sizes. The three samples per
model are selected from the same eligible source rows across context lengths;
do not count the same document again as an independent sample.

Dtype corpora exhaust the 256 FP8 and 65,536 FP16/BF16 bit patterns, sample
65,536 FP32 patterns plus nine edge encodings, and add six short-tail tensors
per dtype. This checks datatype support, not model-level compression quality.

E2E sample_limit=8 means source documents/conversations, not HTTP requests.
SCBench overrides this with 12 records, one per task. Under default settings and sufficient input:

- Synthetic main long-doc QA: eight document-fill requests plus two reuse passes
  with two queries per document = 40 measured requests per run.
- Synthetic main multi-round chat: eight generated sessions x three rounds x
  three passes = 72 measured requests per run and schedule.
- SCBench: twelve record-fill requests, then two reuse passes with four queries
  per selected record: 108 measured requests per run.
- LongBench-v2: eight fill requests, then two reuse passes with two queries per
  document: 40 measured requests per run.
- ShareGPT: eight sessions x three rounds x three passes = 72 measured requests
  per run and schedule. The same sessions are reused across schedules/restarts.
- Synthetic retention: eight fill + two reuse passes of 16 requests = 40 per run.

The fixed selection must contain all requested sources; shortages fail
before serving rather than silently reducing the sample. The manifests'
source_count/prompt_count/fill_prompt_count and requests.jsonl are authoritative;
repeated requests are not independent
dataset samples. Eight-source runs do not support a strong P99 claim.
See [E2E protocols](LMCache_e2e/README.md#sample-and-request-counts).

### Prepare the Shell

Run these commands inside the project Docker environment, with benchmarks,
model and dataset directories mounted at the workspace. Change the Python path
for a non-Docker installation.

```bash
cd <workspace>
export PYTHON_BIN=/opt/venvs/vllm/bin/python
export VLLM_PYTHON="$PYTHON_BIN"
export PYTHONUNBUFFERED=1
set -o pipefail

# Keep this prefix when resuming; choose a new one for a different experiment.
RUN=paper_run
mkdir -p "BM_results/${RUN}_logs"
```

Run each step only after the previous command succeeds. Do not launch these
groups concurrently on the same GPU/server; serving ports are shared.
The matrix scheduler records GPU idle/temperature at case boundaries and stops
on fatal CUDA/native failures. No model or dataset is downloaded during a run.

### 1. Dtype Support

```bash
bash benchmarks/pythonAPI/run_dtype_matrix.sh \
  --results-dir "BM_results/${RUN}_dtype" \
  2>&1 | tee "BM_results/${RUN}_logs/dtype.log"
```

Five dtype corpora x five modes; no model loading, inference or warmup.

### 2. Full-Model Weights

```bash
bash benchmarks/pythonAPI/run_weight_matrix.sh \
  --run-id "${RUN}_weight"
```

Four models x raw/BFTC. Each checkpoint is tested as a whole; there is no
single-layer matrix. Offline encoding is separate from online restore timing.

### 3. KV Cache and Small Snapshot Export

```bash
bash benchmarks/pythonAPI/run_kvcache_matrix.sh \
  --run-id "${RUN}_kv" \
  --export-kv-snapshot --snapshot-model Qwen/Qwen3.5-4B \
  --snapshot-max-bytes 67108864
```

This entrypoint selects kv + kv-context + kv-chunk together, so their overlaps
are measured once (60 cases). All four models use 32K context; Qwen3.5-4B and
Gemma E4B also use 64K/100K contexts and 128-token blocks at the base context.

The first Qwen3.5-4B sample at 32K/256-token blocks supplies
`BM_results/${RUN}_kv/snapshots/kv.safetensors` and its `kv.json` receipt.
Only the bounded attention-KV sample persists; full temporary KV snapshots
are cleaned after their dependent measurements. Export does not run another
prefill. Keep the exported pair until ablation is finished.

### 4. Weight and KV Ablation

```bash
# Read a bounded slice from existing checkpoint shards; no model construction.
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots model/Qwen/Qwen3.5-4B/*.safetensors \
  --max-bytes 67108864 --results-dir "BM_results/${RUN}_ablation_weight" \
  2>&1 | tee "BM_results/${RUN}_logs/ablation_weight.log"
```

```bash
# Reuse the small KV artifact exported in step 3.
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots "BM_results/${RUN}_kv/snapshots/kv.safetensors" \
  --max-bytes 67108864 --results-dir "BM_results/${RUN}_ablation_kv" \
  2>&1 | tee "BM_results/${RUN}_logs/ablation_kv.log"
```

Each corpus has 14 unique configurations: five representations, eight EXP
codecs and three EXP/ANS chunk sizes, deduplicating their shared ANS/64-KiB
configuration. The sampled native data is reused, not regenerated per case.

### 5. E2E Serving

Synthetic long-doc QA, synthetic multi-round
chat, SCBench, LongBench-v2 and ShareGPT are all default peer workloads on the
four models. The two chat workloads each use all three schedules. Synthetic QA
fills the complete document before its reuse requests; there is no configured
pre-store fraction, and eligible prefix reuse is not a guaranteed hit rate.
E2E has a 128K total context ceiling (131,072 tokens), up to
256 output tokens and fixed concurrency 4; there is no E2E context/concurrency sweep.
CPU L1 capacities are **16/32/48/64/80 GiB**, shared by all E2E groups. The
retention comparison uses two representative models and is included in the
default command below.

```bash
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh \
  --run-id "${RUN}_e2e"
```

This selects e2e + e2e-retention: 1,140 unique runs after deduplication, already
including three independent restarts. An explicit --groups replaces the default
selection; --groups e2e requests the 1,080-run main group alone. Override
the capacity list with --l1-budgets-gib (one value is allowed for a diagnostic).
These are LMCache CPU cache budgets, not whole-container RAM limits. Leave room
for the serving processes and system overhead, especially at 80 GiB. The vLLM
GPU KV capacity uses native automatic profiling, preserving vLLM 0.29's default
gpu_memory_utilization=0.92. No fixed KV bytes or utilization override are passed.
Available startup cache-config metrics are saved in engine_kv_capacity.json;
unavailable exact allocation bytes are not inferred from hybrid-model token counts.

Main produces 3,240 pass-level rows: synthetic QA 120 runs, synthetic chat 360,
SCBench 120, LongBench-v2 120 and ShareGPT 360, each with three measured passes.
The default adds 60 retain-on synthetic QA runs for Qwen3.5-4B and Gemma E4B,
giving 3,420 pass-level rows in total. Raw and BFTC are both included; the
matching 60 retain-off conditions are shared with main, not repeated.
For only the two synthetic main workloads, use run_synthetic.sh (480 runs).
Synthetic QA/chat target 100K full input tokens with a 98K minimum. SCBench uses
one shortest original body per task (prefix-cropped to 100K only on overflow),
and LongBench-v2 chooses original bodies nearest
100K tokens. Synthetic chat fits the initial history once, reserving all later turns.
ShareGPT uses the longest eight eligible complete records and replays their final
three user turns with all prior original pairs; generated outputs do not alter history.
Before serving, each corpus's window is derived from its maximum actual prepared
input + 256 output + 16 safety tokens, capped at 131,072, and shared across variants.
Report actual input tokens, not the cap, as workload size. PythonAPI's KV
context-length experiments use a 32K base and 64K/100K sensitivity lengths.

Capacity sweeps are already part of the main experiment, not a separate optional
step. Retention is also included by default.
They use the same five budgets by default; selecting only one budget narrows a
diagnostic. Larger budgets do not guarantee L1 hits, and smaller ones do not
guarantee FS hits: use the recorded counters as evidence.
No special experiment forces a cache tier, and measured fill/reuse passes do not
clear L1 between passes. Normal fresh-service initialization and post-warmup
cleanup remain in place.

```bash
# Retention-only diagnostic, already included in the default; no extra run needed.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh \
  --groups e2e-retention \
  --run-id "${RUN}_retention"
```

The retention-only diagnostic schedules
120 and overlaps the default completely, so do not run it again as a required step.
The default already includes all E2E groups in one invocation: 1,140 unique runs
(3,420 pass-level rows). Raw/BFTC both use temporary
and retain policies in retention; the main group remains retain-off.
Do not count repeats as independent samples.

### Preview, Resume and Output

Append --dry-run to weight, KV or E2E matrix commands to inspect cases without
CUDA/model imports or output creation. Dtype/ablation have no dry-run flag.

To resume a matrix, repeat the exact command, including the same run-id and
snapshot-export options, and add --resume. Config, benchmark source and input
file metadata must match. Use a new run-id after changing code, settings, inputs,
software or hardware; installed wheel identity is not hashed by the manifest.
Dtype/ablation do not support resume: choose a new results-dir and log name for
a rerun, retaining the earlier evidence. There is no cross-category resume state.

```text
BM_results/
  paper_run_logs/             dtype/ablation console logs
  paper_run_dtype/            manifest, runs.csv/jsonl, status, boundaries
  paper_run_weight/           manifest.json, cases/, logs/
  paper_run_kv/               manifest.json, cases/, logs/, snapshots/
  paper_run_ablation_weight/  manifest, runs.csv/jsonl, status, boundaries
  paper_run_ablation_kv/       manifest, runs.csv/jsonl, status, boundaries
  paper_run_e2e/              manifest.json, cases/, logs/
  paper_run_retention/        manifest.json, cases/, logs/
  e2e_inputs_long/           fixed real-data sources, separate from measured runs
```

Directories are created automatically. Matrix workers keep their stdout/stderr
and device-memory traces under each run's logs/. Individual failures are not
successful measurements. If a KV export is lost after its source cases completed,
resume fails explicitly instead of silently generating another prefill.

The shell entrypoints call [common/run_matrix.py](common/run_matrix.py). To
regenerate a completed run's summary without rerunning measurements:

```bash
"$PYTHON_BIN" benchmarks/common/summarize_results.py "BM_results/${RUN}_weight"
```

Resume requires the same configuration, case list, interpreter, input-file
inventory and snapshot settings recorded in the run manifest.

Entropy characterization is a separate diagnostic, not a sixth main category.
See [Python API experiments](pythonAPI/README.md) and
[E2E experiments](LMCache_e2e/README.md) for detailed measurement boundaries.

## Manifest contracts

Matrix manifests use `schema_version=1`. Resume and summarization validate the
schema; `benchmark_source_digest` is not an accepted field. Resume compares
configuration, cases, interpreter, input-file size/mtime inventory and snapshot
settings. Source code is not content-hashed. Configuration changes require a
separate run directory. Case IDs and request/body SHA records identify measured
cases and inputs.

Source-selection manifests use schema v3. Each model has an independently
prepared selection with tokenizer class/version, source IDs and token lengths;
tokenizer and chat-template contents are not hashed.

## Logical bytes and scalar checkpoints

All arbitrary-tensor byte export and bitwise comparison uses
`common/tensor_bytes.py`. Flatten before changing element width and ensure a
unit element stride, including for scalar, empty, broadcast and singleton views.
Compare dtype, shape, stride and storage offset before comparing logical bytes;
never cast floating values to implement lossless verification. BF16/FP8 bytes
must pass through uint8 before NumPy export. Raw container metadata preserves
scalar `shape=[]`; checkpoint scalars are not filtered out. Bounded snapshot
sampling includes complete scalars when their dtype width fits the remaining
byte budget, while retaining leading-row sampling for non-scalar tensors.

`pythonAPI/tests/test_scalar_weight_flow.py` creates only synthetic safetensors
checkpoints, exercises raw and BFTC weight flows, and checks raw-container byte
I/O. It requires no model downloads or model services. Weight-flow failure logs
retain the original traceback; byte-comparison errors identify tensor layout.
