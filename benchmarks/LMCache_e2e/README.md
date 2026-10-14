# TLRC Serving Experiments

Prepare the selected manual or Docker environment using the
[environment and launch guide](../README.md#environment-options). Install this
repository's LMCache source and use vLLM 0.31.0 or SGLang 0.5.21; behavior and
benchmark results are not guaranteed to match with other engine versions.
Set `PYTHON_BIN` to the selected interpreter before running the commands below.

The matrix uses LMCache 0.5.5, vLLM 0.31.0 (primary), and SGLang 0.5.21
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

# Coverage diagnostic: all four models, five workloads, native decisions, 40 cases.
"$PYTHON_BIN" benchmarks/helper/diagnose_e2e.py --engine "${ENGINE:-vllm}" \
  --run-id serving_workset_diagnostic

# First paired SCBench run: one model/capacity, one clean restart per variant.
"$PYTHON_BIN" benchmarks/common/run_matrix.py --engine "${ENGINE:-vllm}" --groups e2e --sources scbench \
  --models Qwen/Qwen3.5-4B --l1-budgets-gib 16 --run-repeats 1 --run-id scbench_initial

# Both synthetic main workloads across five capacities (480 runs).
bash benchmarks/LMCache_e2e/run_synthetic.sh --engine "${ENGINE:-vllm}" --run-id synthetic_main

# Main matrix: 1,080 runs across five capacities.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --engine "${ENGINE:-vllm}" \
  --run-id serving_workset_main

# Resume repeats the same run-id and configuration.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --engine "${ENGINE:-vllm}" \
  --run-id serving_workset_main --resume
```

The SCBench and synthetic-only commands are subsets, not prerequisites that must
be repeated before a full run. The E2E shell script selects the e2e main group:
1,080 runs including three independent restarts per condition and variant.
Use it after weights and ablation in the
[manual experiment order](../README.md#manual-experiment-order).

CPU L1 budgets are fixed absolute values: **16/32/48/64/80 GiB** for every E2E
group. Override the list with --l1-budgets-gib; a single value narrows a diagnostic
to one capacity. There is no separate scalar matrix budget option. This is the
LMCache CPU L1 budget, not the container's total RAM limit; leave additional RAM
for serving processes, model loading and system overhead.
Both raw and TLRC runs set LMCache's L1 read-lock and write-lock TTL to
**1,200 seconds (20 minutes)** through its native startup options. Direct runners
expose --l1-read-ttl-seconds and --l1-write-ttl-seconds; matrix
engine profiles use l1_read_ttl_seconds and l1_write_ttl_seconds.
Both values participate in case identities and are recorded in startup commands.
Use a new run ID when changing them; upstream lock semantics remain unchanged.
The same source count, token limit, seed and trace are reused across capacities.
Budget size alone does not establish cache tier or hit rate: inspect committed
bytes, lookup counters, eviction and FS I/O. No tokens-per-GiB estimate or
working-set-ratio argument is used.

## Matrix

All four configured models participate in the main group:
Qwen3.5-4B/9B, Gemma-4-E4B-it/12B-it. The default engine is vLLM.
TLRC uses EXP, ANS, 64 KiB,
the core's device-operation defaults, and upstream LMCache batching/transport.
Codec JSON only selects representation, algorithm and codec chunk bytes.
The E2E total context ceiling is 128K (131,072 tokens), with up to 1,024 output tokens.
With the 16-token safety margin, a full templated input may contain at most
130,032 tokens. The output budget is a ceiling, not a forced response length;
natural EOS remains enabled. Both variants and the diagnostic use the same budget.
Synthetic long-doc QA, SCBench QA and LongBench QA use request concurrency **1**
for both fill and reuse. Synthetic and ShareGPT multi-round chat use concurrency
up to **4** across distinct sessions; turns within a session remain ordered.
The matrix config stores these limits in
`e2e.concurrency: {"long-doc-qa": 1, "multi-round-chat": 4}`. Both raw and TLRC
receive the same workload-specific limit, including the
helper diagnostic. Direct engine runners use the same defaults when
`--request-concurrency` is omitted; an explicit value overrides that default.
Concurrency is recorded in each matrix case and participates in its identity;
use a new run ID when changing it. There are no context-length or concurrency
sweep groups. Multi-round schedules characterize request ordering and history
reuse, not scaling across concurrency levels.

| Group | Default design | Cases including 3 independent repeats |
| --- | --- | ---: |
| e2e | Four models; five peer workloads; five capacities; raw/TLR | 1,080 |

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
from source_manifest_root (default BM_results/e2e_inputs_workset); it does not resample
inside each baseline/TLRC/capacity run. Lists are fixed per model/tokenizer, not
assumed identical across different tokenizers. Changed selection settings require
a new manifest directory. Missing manifests fail before server startup.
Source manifests require schema v4. Loading checks tokenizer class, selection
settings, unique source IDs/content, token lengths and the fixed workset budget;
it does not hash tokenizer/template
assets. Each model has its own prepared inputs and source manifest.
A manifest directory represents one selection configuration.
Output-token budgets are part of that configuration. For a different budget,
including manifests prepared with 256 output tokens, choose a fresh
`e2e.source_manifest_root` in a config copy and run
`prepare_e2e_samples.py --config <config>` again. Use that same config and a new run ID for both the
formal runner and diagnostic; source lists and serving input references are
never silently reused across incompatible budgets.

The fixed model-specific worksets are:

| Model | Minimum documents/sessions | Minimum reusable tokens | Hot QA documents |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 18 | 1,760,000 | 2 |
| Qwen3.5-9B | 14 | 1,310,000 | 1 |
| Gemma E4B | 22 | 2,170,000 | 2 |
| Gemma 12B | 10 | 960,000 | 1 |

These targets describe input scale, not GPU memory reservations or guaranteed
cache misses. QA counts distinct document-body tokens; chat counts the first
request of each distinct session once. Offline preparation increases the selected
source count, bounded by `workset_max_sources=4096`, until both its count floor
and token floor are satisfied. Insufficient eligible data causes an explicit
error. No duplicate source, padding or measured cache-feedback loop fills a deficit.
Workset profiles live in `e2e.workset_profiles`, independently of engine settings.
Direct runners expose `--workset-min-tokens`, `--workset-max-sources`,
`--hot-source-count` and `--cold-requests-per-hot`; `--sample-limit` is a source
minimum with a nonzero token target and an exact count when the target is zero.
Hot/cold interleaving requires QA with tile ordering; chat uses zero hot sources
and its named session scheduler. Changed selection or access settings require
new manifests and a new run ID.

SCBench covers all 12 task types, starting with two shortest original bodies
from each task, for at least 24 records. It increases all task quotas together
until the model's token target is met. Tasks have equal quotas; an absent
task cannot be replaced by another task's extra record. Lengths are
measured with each model's tokenizer, so selected IDs may differ across models.
Only when a selected record's full request exceeds the input budget is its body
prefix shortened to at most 100K (102,400) tokens. Questions/options are preserved,
and the final full requests are checked again. Fitting records stay unchanged,
even if their bodies exceed 100K; short records are not padded. Set
--scbench-overflow-body-tokens to change this target, or 0 to reject overflow.
LongBench-v2 ranks complete document bodies nearest 100K (102,400)
tokens and takes the smallest ranked prefix meeting both workset floors,
subject to every full request fitting the context ceiling. LongBench
documents are neither cropped nor padded to fill quotas.
SCBench is a task collection containing real and synthetic tasks, not uniformly
real-world prose. Questions/options come from task fields, never task labels or
reference answers. SCBench cropping can remove answer evidence; these runs measure
storage-system behavior, not official full-document task accuracy.

Fill and every question use the identical prepared document body. Questions,
choices, chat template, output budget and safety margin count toward the window.
ShareGPT ranks eligible conversations by final measured input length and expands
the selection until the sum of first-request lengths meets the workset token
target and the source minimum is met. The last three user turns are measured;
all preceding original pairs form
the initial history. Earlier reference answers, not generated answers, are replayed
so variants see identical requests. Over-budget conversations are excluded, not
truncated/repeated. The downloaded split records are complete as provided, not
reconstructed unsplit conversations. Insufficient eligible counts fail explicitly.

QA fills cold documents first and hot documents last. Reuse keeps the cold
documents in question-major round-robin order and inserts one hot request before
every three cold requests. Hot sources and their question rotation are fixed;
repeated visits receive distinct prompt IDs and remain measured work. This
preserves a frequently accessed GPU-local set while increasing the cold set's
reuse distance. GPU prefix caching stays enabled and no GPU cache is cleared
during measurement. Chat expands the distinct session pool with the existing
round_robin, session_burst and zipf schedules and unchanged concurrency.

Request rows and manifests record input_preparation, source_text_tokens,
retained_text_tokens and actual full input_tokens. For documents, text tokens
refer to the original/retained body; for synthetic chat they refer to its initial
history. previous_request_shared_tokens and chunk_aligned_shared_tokens measure
within-session prefix overlap, not cache hits. After startup, `request_tokens.py`
uses the engine's chat tokenize endpoint (vLLM `/tokenize`, SGLang `/v1/tokenize`)
with the same model, messages and rendering options as completion. This preflight
is outside measured requests. Local preparation fits complete traces once. Each
server checks every final question/turn; only an overflowing document/session is
refitted locally and checked again, with at most three candidate rounds. The
server is not called inside the local binary-search fitting loop. Synthetic
histories preserve questions and replayed history across rounds; real data obeys
the existing crop rules and selected IDs are never silently replaced.

`input_tokenization.json` records local/server counts, token hashes and the first
token difference, together with calibration attempts. Final IDs establish length,
prefix overlap and fingerprints in one pass; they are not retained in a global
token cache. Certified requests contain immutable, pre-serialized HTTP bodies.
The measured loop performs no message hashing, tokenization or input fitting;
it checks serving parameters and sends only those certified bytes. Runtime `prompt_tokens` must match preflight; missing or mismatched counts fail
the request. A mismatch stops further submissions, drains in-flight requests and
persists their rows before cleanup. No fixed token-count correction is applied.

The declared input budget and result path stay fixed; manifests separately record
`actual_input_peak_tokens`. The initial engine window uses the locally prepared
peak + output budget + safety margin, bounded by 131,072. Server preflight checks
each final request against that window. Baseline/TLRC workers share a schema-3
prepared trace with message/token fingerprints and a complete HTTP-body fingerprint under the run's
`input_tokenization/` directory. Separate workers reuse the trace and initial
engine window rather than rebuilding inputs. Each new serving instance still
certifies all final requests before measurement. References include the full
local input trace and its checksum, but not HTTP bodies or full token-ID arrays.
Selection offsets and generation parameters (temperature, streaming, seed and
output budget) participate in input identity. References use UTF-8 indented JSON
with a trailing newline. Atomic publication uses ordinary file creation mode
restricted by the process umask (typically 0644 with umask 022); existing references
are compared, never overwritten. Previously created files keep their existing
ownership and permissions.
Use a new run ID when changing inputs/settings or when results lack a supported
reference; resume validates references before skipping completed cases. All
paired variants use identical final requests. The certified trace is also shared
across L1 capacities and repeats within a run;
these settings do not create a separate input identity. Chat rows also record
history_turns and source_round_index. QA rows record input_group_id, workset_role
and source_query_index so repeated hot visits can be distinguished from cold work.

The default shell entrypoint selects e2e: 1,080 runs and 3,240 pass-level rows if
all runs complete. Baseline and TLRC share the selected `policy_optimizations`
setting and the `default` L2 prefetch policy throughout the matrix. The default
setting is `false`.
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
Actual baseline/TLRC GPU capacity differences are recorded for interpretation;
they do not fail a case, stop a comparison or trigger automatic budget changes.
The paired summary retains observed timings and marks this confounding factor.
When a fixed KV budget is selected, vLLM uses its explicit-budget behavior rather
than automatic KV sizing from the utilization fraction.
No automatic shortening, precision change, or concurrency reduction occurs on OOM.
Text-only serving uses --language-model-only. Full-checkpoint weight benchmarks
are a different scope and include all supported checkpoint tensors.

## Model and Server Configuration

The matrix, direct runners and diagnostic default to `policy_optimizations=false`.
This selects upstream LMCache 0.5.5 shared decisions, with the required TLRC data
layout, codec, byte accounting, ownership and correctness adaptation. Setting
`policy_optimizations=true` enables optional shared host optimizations and, for
the compressed variant, TLRC-specific integration optimizations. Locks, lifetime
safety, codec validation, request completion and measurement checks are required
in both modes. L2 prefetch uses the upstream `default` policy in either mode.

Select one boolean for an entire invocation using `e2e.policy_optimizations` in
the matrix JSON, or `--policy-optimizations` / `--no-policy-optimizations` on the
matrix, direct runner or diagnostic CLI. JSON values must be booleans, not
strings or integers. CLI flags do not take a value. This is a single setting,
not a policy sweep or an additional ablation group. For example:

```bash
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --policy-optimizations \
  --run-id paper_e2e_optimized
```

Both baseline and TLRC receive the same value. The LMCache service and vLLM
connector receive it explicitly; the current SGLang connector uses the selected
server-side behavior without an independent connector policy flag. This does
not establish SGLang 0.5.21 serving compatibility. The runner verifies the exact
server-reported boolean before measurement and records requested and observed
values. The setting participates in case identities, resume validation and
paired-result grouping; results with different settings are never paired.
Changing it requires a new run ID. Frozen input selection remains independent
of this setting, so workload differences cannot create the apparent benefit.

The helper diagnostic selects all four models at the largest configured CPU L1
capacity, one repeat and round_robin chat (40 cases total). Deploy the matching
project LMCache source with these benchmark scripts.

Each scenario starts with separate empty compilation-cache directories for Torch
Inductor and Triton; vLLM also receives a private `VLLM_CACHE_ROOT` for compiled
AOT artifacts and startup plans. Existing model/assets caches stay at their
original locations. Both engine and cache service receive the recorded cache
environment, so a later variant does not inherit the first variant's AOT state.
This preparation is outside measured requests. Only the documented chunk-alignment
retry reuses that scenario's compilation cache. Each scenario negotiates its own
auto chunk, including standalone runs containing both variants. The temporary
compiler cache is removed after the owned processes stop. This protocol does not
guarantee identical profiling outcomes; actual GPU KV geometry is still recorded.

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

`--chunk-size auto` starts with 256 tokens. If the installed vLLM/LMCache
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
  "e2e": {
    "vllm": {
      "tensor_parallel_size": 2,
      "chunk_size": "auto"
    }
  }
}
```

The global `e2e.engine_options` profile supplies defaults; a model's `e2e` profile
overrides them, and matrix CLI overrides take precedence. Supported fields are
`chunk_size`, `server_extra_args` (a list of native engine arguments),
`l1_read_ttl_seconds`, `l1_write_ttl_seconds`,
vLLM's `tensor_parallel_size` / `gpu_memory_utilization` / `kv_cache_memory_bytes`, and
SGLang's `tp_size` / `mem_fraction_static` / `page_size`. Final options and native-cache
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
  --run-repeats 1 --tensor-parallel-size 2 --chunk-size auto --dry-run
```

Service options use their native CLI names. LMCache options include
`--l1-size-gb`, `--chunk-size`, `--l1-read-ttl-seconds`,
`--l1-write-ttl-seconds`, `--eviction-policy`,
`--eviction-trigger-watermark`, `--eviction-ratio`, `--max-workers`,
`--max-gpu-workers`, `--max-cpu-workers`, `--http-host`, `--http-port`
and `--disable-observability`. vLLM uses `--tensor-parallel-size` and
`--max-model-len`; SGLang uses `--tp-size`, `--context-length` and `--page-size`.
Each engine runner accepts its own engine's options. Matrix profile keys use
the corresponding underscore spelling; CLI overrides use the native flags.

Both services define `--host` and `--port`. Top-level flags select the engine
endpoint; LMCache RPC flags use a separate JSON argv list, for example
`--lmcache-endpoint-args '["--host","127.0.0.1","--port","6555"]'`.
`--http-host` and `--http-port` select LMCache's HTTP endpoint.
Benchmark controls such as model/dataset selection, repeats, capacity sweeps,
startup deadlines and connector settings remain benchmark controls.
`--chunk-size auto` is benchmark negotiation; the LMCache service receives only
the resolved integer. `--l1-budgets-gib` enumerates capacity cases, each launched
with native `--l1-size-gb` and a matching `--l1-init-size-gb`.

Remove `--dry-run` and add a fresh `--run-id` to execute. These settings do not
add WSL options, force eager mode, reduce model precision, shorten the workload,
or reduce concurrency after failures. SGLang retains its independent native
configuration and still requires its own model/connector validation.

## Sample and Request Counts

Source counts follow the model's fixed workset profile and prepared manifest;
SCBench additionally requires balanced task quotas. Three independent restarts
repeat the same source selection and seed; they do not triple the number of
independent documents. Let `N` be the selected source count, `H` the hot QA
source count and `C` the total cold-question requests in one reuse pass. With
the default one hot request per three cold requests, each reuse pass contains
`C + ceil(C / 3)` requests. Counts exclude warmup and assume successful requests.

| Workload | Measured protocol per restart and variant | Requests per run |
| --- | --- | ---: |
| Synthetic long-doc QA | `N` fills + two reuse passes; `C = 2 * (N-H)` | `N + 2 * (C + ceil(C/3))` |
| Synthetic multi-round chat | `N` sessions x three rounds x three passes, for each schedule | `9 * N` |
| SCBench | `N` fills + two reuse passes; cold query count follows source questions | `N + 2 * (C + ceil(C/3))` |
| LongBench-v2 | `N` fills + two reuse passes; `C = 2 * (N-H)` | `N + 2 * (C + ceil(C/3))` |
| ShareGPT | `N` sessions x three rounds x three passes, for each schedule | `9 * N` |

SCBench's query count follows available source questions, with a floor of two
and cap of four; the actual prepared trace records each selected source's count.
LongBench's follow-up re-evaluates the source question; it is
not a newly sampled independent question. ShareGPT schedules reorder the same
session workload. Baseline/TLRC variants and restarts reuse the source selection.
Actual source/request counts live in the runner manifest and requests.jsonl;
fixed manifests require both source-count and token floors. Repeated passes, variants
and schedules must not be presented as independent dataset samples.

Expanded source pools measure cache working sets, not broad model-quality
coverage or guaranteed P99 precision. Repeated hot visits do not add independent
samples. With defaults, weight
benchmarks use five measurements per checkpoint, whereas E2E uses three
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
  deltas. Native status supplies L1 occupancy and pending-work counts; no private
  eviction or backlog high-watermark extension is required.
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
  and recorded byte sizes describe cache behavior without inferred tier labels.
  Each variant uses the documented fresh-service setup and post-warmup cleanup.
- Raw and TLRC both use the native `default` L2 prefetch policy. Cache policy is
  owned by LMCache, outside the codec.

## Results and Safety

Matrix output is BM_results/<run_id>/manifest.json, cases/<case_id>/, and logs/.
Cases contain the exact config, runs.csv, requests.jsonl, telemetry.jsonl,
engine_cache_counters.jsonl, per-scenario startup.json,
native runner manifests, server logs, and status.json. Failed cases are not
successful zero-latency rows; failures.jsonl records worker failures.
Each scenario writes `workset.json` with its actual selected-source budget and
access roles, and `recovery_coverage.json` with reuse-path evidence. QA coverage
excludes fill; continuous chat uses its full committed window once. GPU/connector
token counters remain distinct from completed MP restore-object counters and
TLRC decode counts. Stream-completed objects establish path use; submission or
lookup hits do not prove a completed GPU restore. Zero observed restores and
missing/unverified evidence are coverage outcomes, separately from request,
codec or cleanup failures. Coverage never gates a case or changes its workset.

The suggested 10% restored-input-token and 20% requests-with-restore targets
remain explicitly unverified: object counts may span multiple hybrid groups
and workers, so they cannot identify unique restored tokens or requests.
Inspect the diagnostic's coverage before the full matrix. If coverage is
insufficient, revise the shared input profile offline and use new manifests/run
IDs for both variants; do not resize either side during a measured sweep.
Each measured pass writes its completed request records before storage settling
and metrics validation. If either step fails, those foreground observations remain
in requests.jsonl; they do not establish a valid committed storage window.
Per-scenario failure.json records the stage, pass, original error/cause and
whether that pass's requests were persisted.

`validity.json` records captured runtime errors and completion/cleanup evidence.
Only active ready-attempt logs are scanned: startup negotiation failures from
previous attempts are not measurement errors. Pre-measurement errors prevent
measurement; ERROR/CRITICAL/FATAL records or unhandled tracebacks during a
measurement invalidate the case even if HTTP requests succeeded. Existing QA
commit boundaries and the final continuous-chat boundary are used; no per-request
or intermediate-chat polling barrier is added. Shutdown log errors are recorded
separately from measurement errors, while unsuccessful process cleanup still
fails the case. Existing runtime health flags are checked before treating empty
queues as idle. A service log identifies where an error surfaced, not whether
its cause belongs to upstream code, a project hook or workload preparation.
This audit cannot certify the absence of errors that services never log.

Storage settling retries connection/read failures and transient HTTP responses
(408, 429 and 5xx) within --request-timeout-s, checking LMCache process liveness
between attempts. Each HTTP attempt sets a connection/read timeout of 10 seconds,
clipped to the remaining budget. Invalid JSON, missing/invalid controller counters and permanent
HTTP errors fail with distinct diagnostics. Per-scenario storage_status.jsonl
records request errors, response excerpts for malformed JSON, invalid state,
deadline failures and successful idle observations. Unavailable status is never
treated as idle storage.

For the vLLM non-lazy MP connector, a benchmark-owned loopback HTTP receiver
starts before each serving attempt. The engine uses upstream
`LMCACHE_REQUEST_TELEMETRY_TYPE=fastapi` and
`LMCACHE_REQUEST_TELEMETRY_ENDPOINT` to report `request_store_finished` events.
The receiver matches actual engine request IDs and the expected KV-writer ranks;
duplicates do not count as extra completed requests. HTTP completion alone or a
temporarily empty storage-controller queue cannot establish request-store
completion. The notification also covers requests ending without a store, and
does not promise successful caching of every block or completed L2 writes.

At each existing QA commit boundary, and only the final continuous-chat boundary,
the runner first waits for these request receipts, then waits for LMCache storage
controllers to settle. Warmup uses the same completion check before cache cleanup.
Receipt waiting is included in committed time, alongside storage settling, but
not in foreground request latency. There is no new per-request wait or barrier
between chat passes. Upstream notification delivery has no retry guarantee;
missing receipts time out with diagnostics and fail the case rather than being
interpreted as idle storage. Baseline and TLRC use the same completion protocol.

SGLang's MP path has no equivalent upstream request-store notification interface.
Its runner retains storage-controller status checks and records request-store
completion as unverified; empty controller queues alone do not certify that all
accepted RPC work has completed. The output budget and leader-first shutdown
apply to both engines, but the receipt-based completion guarantee is vLLM-specific.

vLLM cache-counter collection uses the same --request-timeout-s total budget,
with connection/read timeouts clipped to the remaining budget (at most 5 seconds).
It checks engine liveness and retries transient HTTP/transport failures and
incomplete, malformed or stale metric responses. Acceptance requires two
consecutive complete, identical snapshots and the absolute completed-request
target; a missing pass snapshot never lowers that target. Counter resets and
permanent HTTP errors remain failures. Continuous chat collects only its warmup
baseline and final whole-window counters, without polling barriers between passes.
Per-scenario engine_metrics.jsonl records each collection's phase, iteration,
expected count, observed counters, response/counter timestamps and error category.
Each terminal collection also saves its last received response in an accompanying
engine_metrics-<capture_id>.prom file. LMCache lookup counters have an independent
`--lookup-metrics-timeout-s` budget (default 60 seconds), supported by direct
engine runners, `run_e2e_matrix.sh`, `common/run_matrix.py` and the diagnostic
helper. Matrix configuration may set `e2e.lookup_metrics_timeout_s`; an explicit
CLI value overrides it. Each HTTP attempt uses at most 10 seconds or the
remaining budget, whichever is smaller. Transient transport/parse failures
retry within the budget; acceptance requires two consecutive complete, stable
snapshots with an empty event queue and no lost events or counter resets.

Per-scenario `lookup_metrics.jsonl` records model/scenario/pass context, attempts,
durations, queue depth, counters and the failure reason. Terminal captures retain
the last available response in `lookup_metrics-<capture_id>.prom`. Telemetry and
failed-window messages identify missing current or previous snapshots. Metrics
polling stays outside request and committed-throughput timing; continuous chat
has no added polling barrier between passes. Missing counters stay unavailable, never
zero, and a case with incomplete cache accounting still fails acceptance.
Worker logs also include 200-ms device-memory samples and their sampled peak,
including native allocations. This is not an exact peak or process attribution;
request and telemetry timestamps distinguish serving from startup/cleanup.
Standalone runners retain their existing BM_results/LMCache_e2e defaults.

The scheduler waits for GPU idle at experiment boundaries, records temperature
and utilization, and stops on fatal CUDA/native crashes. Ctrl-C allows worker
finally blocks to terminate servers before temporary FS cleanup.
The request-receipt mapping supports the configured non-MLA models with tensor
parallel workers and one pipeline stage; pipeline parallelism is rejected before
launch rather than treating missing rank receipts as successful completion.

vLLM receives its native `--shutdown-timeout 300` by default, while the runner allows
360 seconds for service-led exit. A positive `--shutdown-timeout` override is
supported by the direct/matrix runners and the vLLM engine profile's
`shutdown_timeout` field. Its outer wait is the configured timeout plus 60 seconds,
with a 120-second minimum. LMCache and SGLang use 360 seconds. The runner initially
sends SIGTERM only to the owned service leader so the engine can coordinate
connector and child-process teardown.
LMCache and the request receiver remain available while the engine exits. Once
the engine process tree has stopped, the runner checks LMCache storage again
before stopping LMCache. Timeout escalation sends SIGTERM to the owned process
group, waits 20 seconds, then uses SIGKILL with a further 20-second deadline.
On Linux, live children remain part of this check even after the leader exits;
zombies awaiting their reaper are not active writers. If the engine cannot be
confirmed stopped or post-engine storage settling cannot be confirmed, LMCache
and its L2 directory remain available and cleanup fails. This stops the sweep
rather than closing storage under potentially active work.

Each scenario records the shutdown and temporary `lmcache_l2_fs` removal in
`cleanup.json`. Logs, requests and telemetry are retained. L2 deletion is confined
to that scenario's cache directory and runs only after its owned processes stop;
`--keep-lmcache-l2-fs` explicitly retains it. Cleanup errors do not replace an
earlier experiment exception. If measurements completed before a teardown error,
their CSVs and manifest are saved and the worker returns a failure status.
An incomplete cleanup stops the matrix even with `--continue-on-error`, and failed
cases are excluded from completed-case summaries. The diagnostic helper inherits
this same lifecycle.

Matrix manifest schema 4 binds configuration, input-file metadata, production
source content/revision and the selected worker interpreter/runtime identity.
Dependency records and live TLRC/LMCache source/extensions are fingerprinted
without importing serving packages. Unavailable Git revision and container image
digest remain explicit; the identity does not certify every operating-system
library. A changed code/runtime identity requires a new run ID.

`worker_identity.json` describes the actual selected worker environment;
`launcher_runtime.json` remains launcher information. `completion.json` seals
completed output content, including requests, validity and GPU-capacity evidence.
Resume checks this receipt and the prepared-input reference before skipping a
case; truncated or changed output is not silently reused.

`summary/e2e_pairs.json` and `.csv` compare complete case configurations, request
identities, input/body fingerprints, output-token counts, finish reasons and
actual GPU KV geometry. Natural EOS and unequal output work are recorded as
confounding factors, not inference failures or evidence of codec corruption.
GPU-capacity differences also retain the observed performance comparison.
Observed committed times include the declared storage-drain scope; their ratio
is not an isolated codec speedup. Invalid runtime evidence, mismatched inputs and
missing evidence remain distinct from descriptive performance differences.

Model/connector support still requires server-side verification. The benchmark
does not claim that mixed recurrent/attention state is fully supported merely
because the model starts; missing required status/counter data is an error.
Measured TLRC windows with codec or copy errors fail acceptance even when
inference requests succeeded. Ordinary reservation rejection remains a capacity
or key-state outcome, not a codec error.
SGLang remains available via --engine sglang and SGLANG_PYTHON; its serving
workflow still needs separate validation. No Llama/Mistral or datacenter-GPU
evidence is implied.

Small workload shell scripts forward to the shared scheduler. Use its CLI
arguments and matrix configuration to select stages, engines and workloads.

Performance records should identify the installed source revision, resolved
runtime, workload, request counts, warmups, measured repetitions and
report setting. Keep uninstrumented latency samples separate from allocation
or transfer probes. GPU event intervals may overlap; do not add them to host
latency.
