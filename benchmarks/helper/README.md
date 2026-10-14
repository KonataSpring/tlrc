# Benchmark Helper Scripts

This folder contains preparation and diagnostic helpers used by the PythonAPI and E2E benchmark suites. Run commands from this directory:

```bash
cd <workspace>/benchmarks/helper
```

Relative path arguments are resolved from `<workspace>/`.

## Files

- `prepare_e2e_datasets.sh`: download local datasets used by the LMCache E2E benchmarks.
- `prepare_e2e_samples.py`: CPU-only, tokenizer-aware selection of fixed E2E documents/conversations.
- `diagnose_e2e.py`: inspect native-cache recovery coverage on all models before the full E2E sweep.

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

The diagnostic defaults to **native decisions** (`policy_optimizations=false`)
for both baseline and TLRC. The helper selects
all configured models and the largest configured CPU L1 capacity (**80 GiB** by
default), independent repeat 1 and `round_robin` chat. Each case retains the
configured three measured passes and the full workset used by the formal sweep.

The default selection is **4 models x 5 workloads x baseline/TLRC = 40 cases**.
Model order follows the config: Qwen3.5-4B, Qwen3.5-9B, Gemma E4B, Gemma 12B.
The five workloads are synthetic long-document QA, synthetic multi-round chat,
SCBench QA, LongBench QA and ShareGPT chat; each runs baseline then TLRC.

Cache pressure comes from a larger distinct workset and longer reuse distance.
The helper does not cap GPU memory, disable native prefix caching or clear
measured GPU cache entries. Large CPU L1 capacity reduces one admission constraint,
but neither it nor the selected token target guarantees an external restore.
Concurrency follows the main matrix's `e2e.concurrency` mapping:

| Workload | Default request concurrency |
| --- | ---: |
| Synthetic long-document QA | 1 |
| SCBench QA | 1 |
| LongBench QA | 1 |
| Synthetic multi-round chat | Up to 4 distinct sessions |
| ShareGPT multi-round chat | Up to 4 distinct sessions |

QA fill and reuse are both serial. Turns within one chat session stay ordered.
Raw and TLRC use the same concurrency. The helper's
preview reports the selected limits; it does not maintain separate defaults.
Input/output lengths, selected documents, codec options, native cache cooperation
and the `default` L2 prefetch policy also follow the main E2E matrix. The other
chat schedules are outside this diagnostic subset.
The default output ceiling is 1,024 tokens, with natural EOS enabled. Each
request still reserves 16 safety tokens within the 128K total context limit;
the maximum full templated input is 130,032 tokens.
Changing concurrency changes case identities; use a new run ID rather than
resuming a run with different settings. The default selection contains 20
conditions, each with a baseline/TLRC pair.

Prepare the four local models, datasets and fixed sample manifests as described
below. Select the installed serving environment; the default engine is vLLM.
From the workspace root:

```bash
cd <workspace>
export PYTHON_BIN=/opt/venvs/vllm/bin/python

# Freeze expanded real-data worksets using local tokenizers, without GPU inference.
"$PYTHON_BIN" benchmarks/helper/prepare_e2e_samples.py

# Preview 20 conditions / 40 cases; no GPU or service is started.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --dry-run

# Run the diagnostic. This starts the same services as the normal E2E runner.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --run-id e2e_workset_diagnostic

# After resolving a failure, resume with the same settings and input files.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --run-id e2e_workset_diagnostic --resume

```

For native installation, replace `PYTHON_BIN` with the Python executable from
the prepared vLLM environment. Docker uses the path shown above inside the
container with the same GPU access, mounts and IPC settings as the full E2E
run. SGLang is optional: select its environment and pass `--engine sglang`;
one invocation runs one engine. `VLLM_PYTHON` / `SGLANG_PYTHON`, when set, select
the worker interpreter as in the main runner.

Use `--config` for model worksets and engine settings, and `--gpu` to select the
first logical GPU. The default keeps the engine's GPU memory settings unchanged.
`--policy-optimizations` enables the optional shared host and TLRC integration
optimizations for the whole invocation; `--no-policy-optimizations` disables
them. Both variants always receive the same boolean, inherited from
`e2e.policy_optimizations` unless overridden. The setting does not add cases or
sweep another dimension: the default selection remains 40 cases. It is recorded
in case identities and summaries, and the server-reported value is checked
before measurement. Use a new run ID when changing it. Required correctness,
completion, input, runtime-error and cleanup checks remain enabled in both modes.
Each configured model needs a workset profile. The helper does not reduce prompt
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
40 cases must complete before treating the execution check as passed. Recovery
coverage is a separate result: `workset.json` records the actual selected sources,
token budget and access roles; `recovery_coverage.json` records GPU cooperation,
completed restore objects and TLRC decode evidence. The paired summary retains
these reports alongside validity. A valid case can have `not_observed` restore
coverage, while missing evidence is `unverified`; neither is a functional error.
Lookup or connector hits alone do not establish completed GPU recovery.

Completed MP restore-object counters establish that the path ran, but hybrid
groups/workers can count multiple objects for the same logical tokens. They
cannot certify the suggested 10% restored-input-token / 20% requests-with-restore
targets, which remain explicitly unverified. Inspect coverage before the full
sweep. An insufficient workset must be revised offline for both variants using
new manifests/run IDs; the running helper never adjusts it from observed results.
This subset does not establish acceptance of the remaining full-sweep cases.

The diagnostic uses the same service lifecycle as the formal E2E runner.
For vLLM's non-lazy MP path, the benchmark starts a loopback receiver before the
engine and uses upstream `request_store_finished` notifications to confirm each
actual request ID and expected KV-writer rank. At existing QA pass boundaries
and the final chat window, it waits for those receipts before storage-controller
settling. This wait contributes to committed time; no new per-request or
intermediate-chat barrier is added. Missing receipts fail completion confirmation
even when `/status` reports empty queues. Notifications do not establish that
every block was cached successfully or that L2 writes have completed.
SGLang has no equivalent upstream receipt interface: its request-store completion
remains explicitly unverified, even after storage-controller status settles.
The common output budget and leader-first shutdown still apply to SGLang.

vLLM gets native `--shutdown-timeout 300` by default; the runner gives service-led
shutdown 360 seconds, signalling only the leader first. A vLLM engine profile
can set a positive `shutdown_timeout`; the outer wait is then that value plus
60 seconds, with a minimum of 120 seconds. The engine exits while LMCache
and the receipt receiver remain available; LMCache is checked again and stopped
afterward. Escalation allows 20 seconds after process-group SIGTERM and a further
20 seconds after SIGKILL. These are lifecycle deadlines, not cache-lock TTLs.
On success, failure or Ctrl-C, cleanup coordinates the owned services before removing
each scenario's temporary `lmcache_l2_fs` directory. Logs, requests and telemetry
remain available. `cleanup.json` in the scenario directory records process
termination and L2 removal separately. If a process cannot be confirmed stopped,
its cache is retained and the sweep stops; the report identifies the unresolved
process instead of claiming cleanup succeeded. Unconfirmed post-engine storage
settling also retains LMCache and its L2 directory and stops the sweep.
Completed measurements are still
saved when only teardown fails, but the case is not marked complete.

Run the full sweep with a separate run ID after inspecting the diagnostic:

```bash
"$PYTHON_BIN" benchmarks/common/run_matrix.py --groups e2e \
  --run-id paper_run_e2e_workset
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
BM_results/e2e_inputs_workset/<org>/<model>/scbench.json
BM_results/e2e_inputs_workset/<org>/<model>/longbench.json
BM_results/e2e_inputs_workset/<org>/<model>/sharegpt.json
```

They contain source IDs/row indices, the actual prepared text or original
conversation, selection settings, tokenizer versions, and per-request lengths.
Valid existing files are reused. Incompatible settings fail instead of silently
overwriting a list; use a different source_manifest_root in the config for a new
selection. Copy this folder to the server along with the datasets. The default
matrix requires these files before launching real-data experiments; direct
runners may omit --source-manifest for an isolated diagnostic.

Preparation writes schema v4. Loading checks tokenizer class, selection settings,
unique source IDs/content, lengths and the workset evidence, without hashing
tokenizer files or chat templates. The accepted source-selection contract is
schema v4 with model-local selection records; serving input references remain schema 3.
Each model prepares its own selection independently.
The selection settings include the output budget. Manifests prepared for a
different budget, including 256 output tokens, require a fresh
`e2e.source_manifest_root` in a config copy. Regenerate with
`prepare_e2e_samples.py --config <config>` and pass the same config to the
formal runner and diagnostic. Use new run IDs so serving input references and
completed results retain their original request budgets.

| Model | Minimum documents/sessions | Minimum reusable tokens | Hot QA documents |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 18 | 1,760,000 | 2 |
| Qwen3.5-9B | 14 | 1,310,000 | 1 |
| Gemma E4B | 22 | 2,170,000 | 2 |
| Gemma 12B | 10 | 960,000 | 1 |

These fixed inputs are configured in `e2e.workset_profiles`, separately from
engine settings. QA token budgets sum distinct retained document bodies; chat
budgets sum the first input of each distinct session once. Selection grows
offline until both floors are met, bounded by `workset_max_sources=4096`; missing
eligible inputs fail explicitly. These targets do not reserve or cap GPU memory.

SCBench starts with two shortest original bodies from each of its 12 task
types, for at least 24 records, and increases every task's quota together to
reach the token target. Model-specific token lengths determine the ranking;
quotas cannot be borrowed from another task. LongBench-v2 ranks original bodies
nearest 100K (102,400) tokens and keeps the smallest prefix meeting the model's
source/token floors. Fill and every question must fit the total 128K (131,072) window after
reserving 1,024 output and 16 safety tokens. Only an over-budget selected SCBench
record is prefix-cropped, to at most 100K (102,400) body tokens; the questions,
options and chat template remain intact. Ranking uses the original body length,
not its cropped length. Fitting records are unchanged, and fill/reuse share the
same prepared body. LongBench remains original-only. The config key
scbench_overflow_body_tokens controls the crop target; 0 rejects overflow.
Cropping may remove answer evidence, so these excerpts are for storage-system
measurements, not official full-document answer-accuracy evaluation.

ShareGPT ranks eligible complete records by final measured request length and
keeps enough sources to meet both workset floors. Measure their last three user turns, using every
preceding original user/assistant pair as history. Replay reference answers,
not generated outputs, between turns. No record is padded, cycled or truncated;
the downloaded split records are not reconstructed into unsplit conversations.
Selection is fixed per tokenizer and reused across capacities, variants,
policies and restarts. Duplicated reusable contexts are not counted as new
sources. Missing IDs or insufficient eligible records cause an error.

Manifests report all actual templated request lengths and the derived engine
window: maximum prepared input + 1,024 + 16, bounded by 131,072. Identical tokenizer
assets and settings reuse the scan, but different templates are checked separately.

Synthetic workloads do not need fixed source files: their trace is generated
deterministically from the token budget and seed before serving starts, targeting
100K full input tokens with a 98K minimum while reserving every measured turn.

QA fills cold sources then hot sources. Reuse preserves every cold question in
round-robin order and inserts a hot visit before every three cold requests,
rotating the fixed hot sources/questions. Repeated hot visits get distinct IDs
and are included in measured work. Chat expands its distinct session pool and
retains the selected scheduler; the diagnostic selects round_robin. The same
certified trace and its server-tokenizer fingerprints are shared across the
baseline/TLRC, capacity and repeat dimensions within a run.
