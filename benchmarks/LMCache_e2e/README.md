# TLRC Serving Experiments

Prepare the selected manual or Docker environment using the
[environment and launch guide](../README.md#environment-options). Install this
repository's LMCache source and use vLLM 0.29.0 or SGLang 0.5.20; behavior and
benchmark results are not guaranteed to match with other engine versions.
Set `PYTHON_BIN` to the selected interpreter before running the commands below.

The matrix uses LMCache 0.5.5, vLLM 0.29.0 (primary), and SGLang 0.5.20
(optional). Models, datasets, and results are resolved relative to the workspace.
The configuration is [../configs/matrix_config.json](../configs/matrix_config.json); the shared
standard-library scheduler is [../common/run_matrix.py](../common/run_matrix.py).

## Run and Inspect

### Serving matrix

```bash
cd <workspace>
: "${PYTHON_BIN:?Select the manual or Docker interpreter first}"

# CPU-only preparation before real-data runs; existing valid lists are reused.
"$PYTHON_BIN" benchmarks/helper/prepare_e2e_samples.py

# Preview only: no CUDA, model imports, servers, or result directories.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --engine "${ENGINE:-vllm}" --dry-run

# First paired SCBench run: one model/capacity, one clean restart per variant.
"$PYTHON_BIN" benchmarks/common/run_matrix.py --engine "${ENGINE:-vllm}" --groups e2e --sources scbench \
  --models Qwen/Qwen3.5-4B --l1-budgets-gib 16 --run-repeats 1 --run-id scbench_initial

# Both synthetic main workloads across five capacities (480 runs).
bash benchmarks/LMCache_e2e/run_synthetic.sh --engine "${ENGINE:-vllm}" --run-id synthetic_main

# Default: main + retention, deduplicated (1,140 runs across five capacities).
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --engine "${ENGINE:-vllm}" --run-id serving_main

# Resume repeats the same run-id and configuration.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --engine "${ENGINE:-vllm}" --run-id serving_main --resume

# Retention-only diagnostic; already included above, do not rerun by default.
"$PYTHON_BIN" benchmarks/common/run_matrix.py --engine "${ENGINE:-vllm}" --groups e2e-retention \
  --run-id serving_retention
```

The SCBench and synthetic-only commands are subsets, not prerequisites that must
be repeated before a full run. The E2E shell script defaults to e2e + e2e-retention
when --groups is omitted: 1,140 unique runs. An explicit --groups replaces this
selection (for example, --groups e2e runs only the 1,080 main cases).
Use it after dtype, weights, KV and ablation in the
[manual experiment order](../README.md#manual-experiment-order).

CPU L1 budgets are fixed absolute values: **16/32/48/64/80 GiB** for every E2E
group. Override the list with --l1-budgets-gib; a single value narrows a diagnostic
to one capacity. There is no separate scalar matrix budget option. This is the
LMCache CPU L1 budget, not the container's total RAM limit; leave additional RAM
for serving processes, model loading and system overhead.
The same source count, token limit, seed and trace are reused across capacities.
Budget size alone does not establish cache tier or hit rate: inspect committed
bytes, lookup counters, eviction and FS I/O. No tokens-per-GiB estimate or
working-set-ratio argument is used.

## Matrix

All four configured models participate in the main group:
Qwen3.5-4B/9B, Gemma-4-E4B-it/12B-it. Sensitivity groups use Qwen3.5-4B and
Gemma-4-E4B-it. The default engine is vLLM. TLRC uses EXP, ANS, 64 KiB,
LOW_LEVEL + MULTI_STREAM, workspace reuse, and no core report collection.
The E2E total context ceiling is 128K (131,072 tokens), with up to 256 output tokens
and request concurrency 4. There are no context-length or concurrency sweep
groups. Multi-round schedules characterize request ordering and history reuse,
not scaling across concurrency levels. PythonAPI provides separate KV context
and logical-chunk experiments.

| Group | Default design | Cases including 3 independent repeats |
| --- | --- | ---: |
| e2e | Four models; five peer workloads; five capacities; raw/TLR | 1,080 |
| e2e-retention | Synthetic QA; five capacities; raw/TLR x temporary/retain | 120 |

The default main group includes all five workloads at the same level:

| Main workload | Runs across four models, five capacities, raw/TLR and three restarts |
| --- | ---: |
| Synthetic long-doc QA | 120 |
| Synthetic multi-round chat | 360 |
| SCBench long-doc QA | 120 |
| LongBench-v2 long-doc QA | 120 |
| ShareGPT multi-round chat | 360 |

Both synthetic chat and ShareGPT use round_robin, session_burst and zipf.
Synthetic inputs are generated locally; they require a model/tokenizer but no
downloaded dataset. Synthetic main runs use the ordinary natural-cache protocol,
with no configured pre-store fraction. The synthetic shell entrypoint selects
both main workloads. QA fills the complete prepared document before querying it;
the reusable document prefix is nearly the whole query input, but actual cache
hits depend on admission, capacity and eviction. MRC reuses growing session
history and a 2,000-token shared system context, not a fixed hit-rate percentage.
Synthetic chat keeps a 2,000-token shared prompt and 50-token follow-ups; its
initial history is automatically fitted against **all** measured turns. The
matrix targets 100K (102,400) full templated input tokens, with a 98K minimum,
for synthetic chat and long-doc QA.
No old turn is dropped during measured replay. Each pass replays the same
three-round trace; three passes do not mean nine cumulatively growing rounds.
ShareGPT remains unpadded real interaction data, with actual lengths recorded.

## Fixed Sources and Lengths

Use [prepare_e2e_samples.py](../helper/prepare_e2e_samples.py) with local model
tokenizers before real-data runs. The matrix reads the resulting source manifests
from source_manifest_root (default BM_results/e2e_inputs_long); it does not resample
inside each baseline/TLRC/capacity run. Lists are fixed per model/tokenizer, not
assumed identical across different tokenizers. Changed selection settings require
a new manifest directory. Missing manifests fail before server startup.
Source manifests require schema v3. Loading checks tokenizer class, selection
settings, source IDs and token lengths; it does not hash tokenizer/template
assets. Each model has its own prepared inputs and source manifest.
A manifest directory represents one selection configuration.

SCBench covers all 12 task types, selecting the shortest original body
from each task, for 12 records in total. Tasks have equal quotas; an absent
task cannot be replaced by another task's extra record. Lengths are
measured with each model's tokenizer, so selected IDs may differ across models.
Only when a selected record's full request exceeds the input budget is its body
prefix shortened to at most 100K (102,400) tokens. Questions/options are preserved,
and the final full requests are checked again. Fitting records stay unchanged,
even if their bodies exceed 100K; short records are not padded. Set
--scbench-overflow-body-tokens to change this target, or 0 to reject overflow.
LongBench-v2 selects eight complete document bodies nearest 100K (102,400)
tokens, subject to every full request fitting the context ceiling. LongBench
documents are neither cropped nor padded to fill quotas.
SCBench is a task collection containing real and synthetic tasks, not uniformly
real-world prose. Questions/options come from task fields, never task labels or
reference answers. SCBench cropping can remove answer evidence; these runs measure
storage-system behavior, not official full-document task accuracy.

Fill and every question use the identical prepared document body. Questions,
choices, chat template, output budget and safety margin count toward the window.
ShareGPT selects the eight longest eligible conversations by final measured input
length. The last three user turns are measured; all preceding original pairs form
the initial history. Earlier reference answers, not generated answers, are replayed
so variants see identical requests. Over-budget conversations are excluded, not
truncated/repeated. The downloaded split records are complete as provided, not
reconstructed unsplit conversations. Insufficient eligible counts fail explicitly.

Request rows and manifests record input_preparation, source_text_tokens,
retained_text_tokens and actual full input_tokens. For documents, text tokens
refer to the original/retained body; for synthetic chat they refer to its initial
history. previous_request_shared_tokens and chunk_aligned_shared_tokens measure
within-session prefix overlap, not cache hits. Server prompt_tokens must match
the locally tokenized request; missing/mismatched values fail the request.
Template tokenization explicitly returns token IDs, not a BatchEncoding field
count. Before startup, max_model_len is derived from the largest actual prepared
request + 256 output tokens + 16 safety tokens, bounded by 131,072. All paired
variants/capacities use the same prepared requests and window; 128K is a ceiling,
not a forced allocation for a short corpus. Chat rows also record history_turns
and source_round_index.

The default shell entrypoint selects e2e + e2e-retention: 1,140 unique runs and
3,420 pass-level rows if all runs complete. Main contributes 1,080 retain-off
runs; retention adds 60 retain-on runs for synthetic QA on Qwen3.5-4B and Gemma
E4B. Its 60 retain-off cases reuse the main cases through scheduler deduplication.
Both raw and TLRC receive the same on/off comparison. Real-data workloads remain
retain-off; this default change does not double the whole matrix.
Retention alone gives 120 runs; 60 repeat main synthetic QA/retain-off conditions.
Main + retention in one invocation therefore give 1,140 unique runs, whereas
separate invocations schedule 1,200 runs because they do not share deduplication state.
Repeated conditions are not additional independent input samples.
Use --sources and --models to narrow a group. --run-repeats changes independent
server restarts; --iters belongs to the direct runner and means measured passes,
not independent repetitions.

The vLLM GPU KV budget uses native automatic profiling after model loading.
The default command passes neither --kv-cache-memory-bytes nor
--gpu-memory-utilization, preserving vLLM 0.29's default utilization of 0.92.
Explicit utilization overrides are available on the direct and matrix runners;
`--kv-cache-memory-bytes` selects an explicit GPU KV budget. Startup
engine_kv_capacity.json records available cache-config metrics (blocks, token
capacity and concurrency); unavailable exact allocation bytes remain null.
When a fixed KV budget is selected, vLLM uses its explicit-budget behavior rather
than automatic KV sizing from the utilization fraction.
No automatic shortening, precision change, or concurrency reduction occurs on OOM.
Text-only serving uses --language-model-only. Full-checkpoint weight benchmarks
are a different scope and include all supported checkpoint tensors.

## Model and Server Configuration

vLLM prefix caching remains enabled so GPU-local cache and LMCache cooperate.
After engine warmup, GPU-local entries are cleared once through the native reset
endpoint with `reset_external=false`; no GPU or LMCache cache is forcibly cleared
during measured fill/reuse/chat. The runner enables vLLM's developer endpoints
for that initial cleanup. Keep the benchmark server on its default localhost
binding unless remote access is deliberately needed.

Model profiles come from each local `config.json`, including its text config,
layer types, sliding window and shared-KV fields. Models with declared recurrent
layers (such as Qwen3.5's `linear_attention`) use Mamba `align` snapshots by
default. Gemma's sliding/global attention and shared-KV layouts remain owned by
the engine and connector. Model names and a different model's observed block
size are not used to guess tensor geometry.

`--lmcache-chunk-size auto` starts with 256 tokens. If the installed vLLM/LMCache
connector reports that this must be a multiple of its resolved block size, the
runner stops both services and restarts once with the smallest valid multiple
at least 256, before warmup or measurement. All attempts, declared model profile,
resolved geometry and effective chunk size are recorded in `startup.json`.
Explicit integer values are never adjusted. OOM, IPC, import and other startup
errors do not trigger configuration changes. For a fixed deployment, use the
recorded valid value explicitly to avoid the extra startup; revalidate after
changing model, TP, dtype, attention backend or engine version. This token chunk
is independent of TLRC's 65,536-byte codec chunk.

Per-model server settings can be added to the corresponding entry in
`benchmarks/configs/matrix_config.json`. For example, the following fields on a
model entry request TP=2 while retaining automatic token-chunk negotiation:

```json
{
  "id": "Qwen/Qwen3.5-4B",
  "sensitivity": true,
  "e2e": {
    "vllm": {
      "tensor_parallel_size": 2,
      "lmcache_chunk_size": "auto"
    }
  }
}
```

The global `e2e.engine_options` profile supplies defaults; a model's `e2e` profile
overrides them, and matrix CLI overrides take precedence. Supported fields are
`tensor_parallel_size`, `lmcache_chunk_size`, `server_extra_args` (a list of native
engine arguments), vLLM's `gpu_memory_utilization` / `kv_cache_memory_bytes`, and
SGLang's `mem_fraction_static` / `sglang_page_size`. Final options and native-cache
policy participate in case identities and resume matching. Use a new run ID for
changed settings. CPU L1 capacities must be integer GiB so the entire requested
cache is initialized before measurement.

For E2E, matrix `--gpu` is the first logical device in the caller's
`CUDA_VISIBLE_DEVICES` order; TP selects that many consecutive entries. Without
an existing mask, it selects consecutive device ordinals. All selected devices
are checked for idleness and monitored, and `engine_launch.json` records the
selection. A changed visibility mask invalidates E2E resume. Put TP, GPU budget
and chunk overrides in the typed benchmark options, not `server_extra_args`.

```bash
# Preview only; choose TP and GPU budgets for the actual Linux server.
"$PYTHON_BIN" benchmarks/common/run_matrix.py --engine vllm --groups e2e \
  --models Qwen/Qwen3.5-4B --sources synthetic --l1-budgets-gib 16 \
  --run-repeats 1 --tensor-parallel-size 2 --lmcache-chunk-size auto --dry-run
```

Remove `--dry-run` and add a fresh `--run-id` to execute. These settings do not
add WSL options, force eager mode, reduce model precision, shorten the workload,
or reduce concurrency after failures. SGLang retains its independent native
configuration and still requires its own model/connector validation.

## Sample and Request Counts

The default target is 12 SCBench records (one per task), otherwise eight source
documents/conversations per run. Three
independent restarts repeat the same source selection and seed; they do not
triple the number of independent documents. The table assumes all requested
sources are usable, no prompt filtering and successful requests, and excludes warmup.

| Workload | Measured protocol per restart and variant | Requests per run |
| --- | --- | ---: |
| Synthetic long-doc QA | Eight document fills + two reuse passes, two queries/document/pass | 40 |
| Synthetic multi-round chat | Eight sessions x three rounds x three passes, for each schedule | 72 |
| SCBench | Twelve record fills + two reuse passes, four queries/record/pass | 108 |
| LongBench-v2 | Eight document fills + two reuse passes, two queries/document/pass | 40 |
| ShareGPT | Eight sessions x three rounds x three passes, for each schedule | 72 |
| Synthetic retention | Eight document fills + two reuse passes, two queries/document/pass | 40 |

SCBench's query count follows available source questions, with a floor of two
and cap of four; the selected default records all supply four measured questions.
LongBench's follow-up re-evaluates the source question; it is
not a newly sampled independent question. ShareGPT schedules reorder the same
session workload. Policy variants and restarts reuse the source selection.
Actual source/request counts live in the runner manifest and requests.jsonl;
fixed manifests require the requested source count. Repeated passes, variants
and schedules must not be presented as independent dataset samples.

Eight sources are a lightweight design for paired mechanism/system comparisons,
not broad model-quality coverage or strong P99 evidence. With defaults, weight
and KV microbenchmarks use five measurements per input, whereas E2E uses three
independent restarts and workload-specific passes; these are different units.

## Protocol and Metrics

- Long-document QA is quiescent: a document-fill pass followed by reuse passes,
  draining store work after each pass. Multi-round chat is continuous: only the
  complete window gets a final drain. Foreground and committed throughput differ.
- Chat history is replayed from reference turns (or a fixed synthetic response),
  not generated answers, so variants see identical inputs. Thinking is disabled.
  Successful request records include an input-message digest for pair auditing.
- Streaming reads server usage. Missing completion counts stay null, never
  retokenized estimates. TTFT is first content/reasoning output; visible TTFT is
  separate. TPOT is a client request-level first-to-last-output mean divided by
  completion_tokens - 1. It is not token-level ITL; SSE chunks can contain many tokens.
- Request records permit P50/P95 recomputation. Per-pass P99 is emitted only with
  at least 1,000 valid samples. This threshold alone does not establish a reliable
  tail estimate; final inference must account for session/run dependence.
- Native LMCache metrics are enabled symmetrically for both variants, with logging
  subscribers disabled. Core generate_report remains off. Lookup token counters
  distinguish L1 from L2; missing counters or dropped events invalidate token
  deltas. Existing object-hit, eviction, admission, FS I/O, and backlog metrics remain.
- vLLM `gpu_prefix_*` counters describe GPU-local queried/hit tokens;
  `connector_prefix_*` counters describe the engine's external-cache queries/hits.
  Existing `lookup_*` counters separately describe LMCache L1/L2 lookup events.
  These denominators are different: do not add hit percentages or attribute a
  GPU-local hit to TLRC. The runner waits for the engine's completed-request
  counter before accepting a snapshot; missing/stale counters remain unavailable.
  Continuous chat polls only at its final committed boundary, preserving the
  no-barrier protocol between passes. Its intermediate rows contain no cache
  delta; summaries count the final whole-window delta once. SGLang's GPU-local
  counters are not claimed by this vLLM-specific collector.
- Cache placement is natural throughout measured passes: no forced L1 clearing
  between fill and reuse, and no requested-tier pass/fail rule. L1/L2 lookup,
  eviction and FS I/O counters still report where data was actually retrieved.
  Each variant uses the documented fresh-service setup and post-warmup cleanup.
- Raw and TLRC use the same native --prefetch-policy default/retain option.
  TLRC's retain_prefetched is derived from that option. No eviction-policy rewrite.

## Results and Safety

Matrix output is BM_results/<run_id>/manifest.json, cases/<case_id>/, and logs/.
Cases contain the exact config, runs.csv, requests.jsonl, telemetry.jsonl,
engine_cache_counters.jsonl, per-scenario startup.json,
native runner manifests, server logs, and status.json. Failed cases are not
successful zero-latency rows; failures.jsonl records worker failures.
Each measured pass writes its completed request records before storage settling
and metrics validation. If either step fails, those foreground observations remain
in requests.jsonl; they do not establish a valid committed storage window.
Per-scenario failure.json records the stage, pass, original error/cause and
whether that pass's requests were persisted.

Storage settling retries connection/read failures and transient HTTP responses
(408, 429 and 5xx) within --request-timeout-s, checking LMCache process liveness
between attempts. Each HTTP attempt sets a connection/read timeout of 10 seconds,
clipped to the remaining budget. Invalid JSON, missing/invalid controller counters and permanent
HTTP errors fail with distinct diagnostics. Per-scenario storage_status.jsonl
records request errors, response excerpts for malformed JSON, invalid state,
deadline failures and successful idle observations. Unavailable status is never
treated as idle storage.
Worker logs also include 200-ms device-memory samples and their sampled peak,
including native allocations. This is not an exact peak or process attribution;
request and telemetry timestamps distinguish serving from startup/cleanup.
Standalone runners retain their existing BM_results/LMCache_e2e defaults.

The scheduler waits for GPU idle at experiment boundaries, records temperature
and utilization, and stops on fatal CUDA/native crashes. Ctrl-C allows worker
finally blocks to terminate servers before temporary FS cleanup.
Resume skips only complete cases whose manifest configuration, cases, interpreter,
snapshot settings and input-file metadata match. It does not hash benchmark source
or large input payloads.

Model/connector support still requires server-side verification. The benchmark
does not claim that mixed recurrent/attention state is fully supported merely
because the model starts; missing required status/counter data is an error.
Measured TLRC windows with failed store attempts and no successful compressed
stores fail acceptance even when inference requests succeeded.
SGLang remains available via --engine sglang and SGLANG_PYTHON; its serving
workflow still needs separate validation. No Llama/Mistral or datacenter-GPU
evidence is implied.

Small workload shell scripts forward to the shared scheduler. Use its CLI
arguments and matrix configuration to select stages, engines and retention policy.

Performance records should identify the installed source revision, resolved
runtime, workload, request counts, warmups, measured repetitions and
report setting. Keep uninstrumented latency samples separate from allocation
or transfer probes. GPU event intervals may overlap; do not add them to host
latency.
