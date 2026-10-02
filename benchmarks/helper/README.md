# Benchmark Helper Scripts

This folder contains preparation and diagnostic helpers used by the PythonAPI and E2E benchmark suites. Run commands from this directory:

```bash
cd <workspace>/benchmarks/helper
```

Relative path arguments are resolved from `<workspace>/`.

## Files

- `prepare_e2e_datasets.sh`: download local datasets used by the LMCache E2E benchmarks.
- `prepare_e2e_samples.py`: CPU-only, tokenizer-aware selection of fixed E2E documents/conversations.
- `diagnose_e2e.py`: run the two L1 capacity endpoints before the full E2E sweep.

## Diagnose E2E Before the Full Sweep

This helper selects existing cases from the E2E main matrix and delegates their
execution to `common/run_matrix.py`. It uses the same workloads, service launch,
warmup, cache handling, metrics, error checks, GPU monitoring and result format.
It does not implement another inference or cache path.

The diagnostic shares formal E2E server-tokenizer preflight, paired input
prepared traces, fail-fast request handling and service/L2 cleanup. Request
bodies and fingerprints are prepared before measurement. Each new serving
instance checks final inputs; only overflowing groups are refitted locally. Its
`input_tokenization.json` records local/server differences before measurement.
The runner isolates per-scenario compiler caches and records actual GPU KV
capacity; unequal capacity does not stop either variant. The paired summary
retains timings and reports capacity/output-work differences. `validity.json`
separates measurement errors from startup negotiation and shutdown diagnostics.
Use a new run ID for existing results without supported server-tokenized references;
`--resume` requires schema-3 prepared-trace references for completed cases. CPU-only sample
preparation remains an initial selection step; serving preflight checks the
actual renderer and context window without replacing selected real-data IDs.

The diagnostic always compares **native decisions and project-policy
optimizations**, regardless of the matrix's single-policy default. Baseline and
TLRC receive the same setting within each pair. Policy values participate in
case IDs, result records and paired summaries, so the two policies cannot be
mixed during aggregation or resume. The helper delegates this expansion through
the shared runner's `--policy-ablation` option.

The selection is **2 models x 5 workloads x 2 pressure levels x 2 policies = 40
conditions**. Each condition runs both raw baseline and TLRC, so there are
**80 E2E cases**, each retaining the configured three passes. Only independent
repeat 1 is selected. The five workloads are synthetic long-document QA,
synthetic multi-round chat, SCBench QA, LongBench QA and ShareGPT chat.
The models are `Qwen/Qwen3.5-9B`, then `google/gemma-4-E4B-it`, using their
profiles from `benchmarks/configs/matrix_config.json`. Within each model, cases
follow capacity, workload and policy order (native, optimized); each policy
runs baseline followed by TLRC. Each model has 40 cases. Single-policy checks
or other model selections use the formal matrix runner.

Pressure means **CPU L1 capacity pressure**: the smallest configured capacity
(16 GiB by default) is the high-pressure endpoint, and the largest (80 GiB) is
the low-pressure endpoint. This is not a guarantee of measured cache misses or
maximum GPU pressure. Both chat workloads use `round_robin` at both capacities.
Concurrency follows the main matrix's `e2e.concurrency` mapping:

| Workload | Default request concurrency |
| --- | ---: |
| Synthetic long-document QA | 1 |
| SCBench QA | 1 |
| LongBench QA | 1 |
| Synthetic multi-round chat | Up to 4 distinct sessions |
| ShareGPT multi-round chat | Up to 4 distinct sessions |

QA fill and reuse are both serial. Turns within one chat session stay ordered.
Raw and TLRC use the same concurrency at both capacity endpoints. The helper's
preview reports the selected limits; it does not maintain separate defaults.
Input/output lengths, selected documents, codec options, native cache cooperation
and the `default` L2 prefetch policy also follow the main E2E matrix. Retention
sensitivity and the other chat schedules are outside this diagnostic subset.
Changing concurrency changes case identities; use a new run ID rather than
resuming a run with different settings. The selection remains 40 conditions /
80 paired cases.

Prepare these two local models, datasets and fixed sample manifests as described
below. Select the installed serving environment; the default engine is vLLM.
From the workspace root:

```bash
cd <workspace>
export PYTHON_BIN=/opt/venvs/vllm/bin/python

# Preview the 40 conditions / 80 cases; no GPU or service is started.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --dry-run

# Run the diagnostic. This starts the same services as the normal E2E runner.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --run-id e2e_diagnostic

# After resolving a failure, resume with the same settings and input files.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --run-id e2e_diagnostic --resume

```

For native installation, replace `PYTHON_BIN` with the Python executable from
the prepared vLLM environment. Docker uses the path shown above inside the
container with the same GPU access, mounts and IPC settings as the full E2E
run. SGLang is optional: select its environment and pass `--engine sglang`;
one invocation runs one engine. `VLLM_PYTHON` / `SGLANG_PYTHON`, when set, select
the worker interpreter as in the main runner.

Use `--config` for per-model engine settings, including native TP and GPU memory
options, and `--gpu` to select the first logical GPU. The helper requires both
named models and two distinct capacity endpoints. It does not reduce prompt
length or concurrency after a failure. `--continue-on-error` continues ordinary
case failures; fatal GPU errors still stop through the main runner's checks.
Incomplete service or cache cleanup also stops the sweep, even with
`--continue-on-error`.

LMCache counter collection allows 60 seconds to obtain two stable, complete
snapshots with an empty event queue and no lost events. Override this separately
from request and shutdown timeouts with `--lookup-metrics-timeout-s 120` (or
`e2e.lookup_metrics_timeout_s` in the matrix configuration). The direct and formal
E2E runners accept the same option. Collection is outside the measured window.
Per-scenario `lookup_metrics.jsonl` records each attempt and its failure reason;
`lookup_metrics-<capture_id>.prom` retains the last available response. Missing
counts remain unavailable and fail acceptance; completed requests and cleanup
records are still preserved. Resume requires matching settings, source/runtime
identity, supported input references and intact completion receipts.

Resume requires the same selection; use a new run ID after changing code or the
container image so completed results from another version are not silently reused.

The selected configuration is saved as
`BM_results/<run_id>.diagnostic.json`; cases, service logs, request records,
telemetry and summaries are under `BM_results/<run_id>/`. The default stops at
the first failed case and returns the main runner's exit status. All selected
80 cases must complete before treating the diagnostic as passed; completed requests alone
do not establish that compressed restores occurred. Inspect the TLRC decode
counters and GPU/LMCache hit counters to identify the exercised paths. Passing
this subset does not establish acceptance of the remaining full-sweep cases.

The diagnostic uses the same service lifecycle as the formal E2E runner.
Each service has 120 seconds to exit gracefully, followed by up to 20 seconds
after forced termination. These are runner deadlines, not cache-lock TTLs.
On success, failure or Ctrl-C, it stops the owned services before removing
each scenario's temporary `lmcache_l2_fs` directory. Logs, requests and telemetry
remain available. `cleanup.json` in the scenario directory records process
termination and L2 removal separately. If a process cannot be confirmed stopped,
its cache is retained and the sweep stops; the report identifies the unresolved
process instead of claiming cleanup succeeded. Completed measurements are still
saved when only teardown fails, but the case is not marked complete.

Run the full sweep with a separate run ID after inspecting the diagnostic:

```bash
"$PYTHON_BIN" benchmarks/common/run_matrix.py --groups e2e e2e-retention \
  --run-id paper_run_e2e
```

## Prepare E2E Datasets

```bash
bash prepare_e2e_datasets.sh
```

By default this writes to `<workspace>/dataset`:

```text
<workspace>/dataset/microsoft/SCBench/
<workspace>/dataset/THUDM/LongBench-v2/
<workspace>/dataset/anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json
```

The ShareGPT file is downloaded from `anon8231489123/ShareGPT_Vicuna_unfiltered` under the same `<org>/<repo>/` directory layout as the other datasets. Override the root with:

```bash
DATASET_ROOT=dataset_alt bash prepare_e2e_datasets.sh
```

`DATASET_ROOT` is workspace-relative unless absolute.

If a dataset directory already exists and is non-empty, or the ShareGPT JSON file already exists, the script prints a `Skipping ...` message and does not call `hf download` for that item.

## Freeze E2E Input Samples

After preparing datasets and each model's tokenizer/config, run from the workspace:

```bash
cd <workspace>
"${PYTHON_BIN:?Select the benchmark Python environment first}" benchmarks/helper/prepare_e2e_samples.py
```

This performs tokenization and dataset processing only. It does not load model
weights, initialize CUDA, prefill, decode or run performance measurements.
A CPU-only environment needs transformers, tokenizers, datasets, jinja2,
sentencepiece and protobuf. Prefer matching the serving tokenizer versions.
Use --models and --sources to prepare a subset; --config selects another matrix.

Fixed files are written under:

```text
BM_results/e2e_inputs_long/<org>/<model>/scbench.json
BM_results/e2e_inputs_long/<org>/<model>/longbench.json
BM_results/e2e_inputs_long/<org>/<model>/sharegpt.json
```

They contain source IDs/row indices, the actual prepared text or original
conversation, selection settings, tokenizer versions, and per-request lengths.
Valid existing files are reused. Incompatible settings fail instead of silently
overwriting a list; use a different source_manifest_root in the config for a new
selection. Copy this folder to the server along with the datasets. The default
matrix requires these files before launching real-data experiments; direct
runners may omit --source-manifest for an isolated diagnostic.

Preparation writes schema v3. Loading checks tokenizer class, selection settings,
source IDs and lengths, without hashing tokenizer files or chat templates.
The accepted input contract is schema v3 with model-local selection records.
Each model prepares its own selection independently.

SCBench selects one shortest original body from each of its 12 task
types, for 12 records. Model-specific token lengths determine the ranking;
quotas cannot be borrowed from another task. LongBench-v2 selects eight original bodies nearest 100K (102,400)
tokens. Fill and every question must fit the total 128K (131,072) window after
reserving 256 output and 16 safety tokens. Only an over-budget selected SCBench
record is prefix-cropped, to at most 100K (102,400) body tokens; the questions,
options and chat template remain intact. Ranking uses the original body length,
not its cropped length. Fitting records are unchanged, and fill/reuse share the
same prepared body. LongBench remains original-only. The config key
scbench_overflow_body_tokens controls the crop target; 0 rejects overflow.
Cropping may remove answer evidence, so these excerpts are for storage-system
measurements, not official full-document answer-accuracy evaluation.

ShareGPT ranks eligible complete records by final measured request length and
keeps the longest eight. Measure their last three user turns, using every
preceding original user/assistant pair as history. Replay reference answers,
not generated outputs, between turns. No record is padded, cycled or truncated;
the downloaded split records are not reconstructed into unsplit conversations.
Selection is fixed per tokenizer and reused across capacities, variants and
restarts. Missing IDs or insufficient eligible records cause an error.

Manifests report all actual templated request lengths and the derived engine
window: maximum prepared input + 256 + 16, bounded by 131,072. Identical tokenizer
assets and settings reuse the scan, but different templates are checked separately.

Synthetic workloads do not need fixed source files: their trace is generated
deterministically from the token budget and seed before serving starts, targeting
100K full input tokens with a 98K minimum while reserving every measured turn.

PythonAPI KV generation remains separate: full KV safetensors are temporary;
the explicitly requested small ablation export is retained.
