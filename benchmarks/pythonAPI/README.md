# BFTC Python API Experiments

The public BFTC API is measured directly. All relative input/output paths start
at the workspace, not the current shell directory. Use the Docker vLLM Python
environment or another environment with BFTC, PyTorch, Transformers, datasets,
safetensors and a supported GPU.

## Experiment Groups

### Restore from a temporary local archive

```bash
python benchmarks/pythonAPI/benchmark_restore.py --model /models/qwen2b \
  --modes exp --window-mib 128 --outputs cuda cpu --warmup 1 --repetitions 5 \
  --summary-csv BM_results/restore_pipeline/summary.csv
```

The runner reads local weights, creates a private temporary `weights.bftc`, loads
it using HOST_MMAP, and compares restore with input prefetch disabled/enabled.
It checks bit-exact values and tensor metadata for each configuration. It deletes
its generated archive in a `finally` block, including on failure; source weights
are never deleted or changed. JSONL stdout records creation and deletion.
`--modes sm both direct --tensor-limit 32` provides an explicitly labeled local
checkpoint-prefix control. Unsupported dtypes are rejected, not silently omitted.
For a DIRECT progress-path check, `--order float32_first` places the same selected
FP32 tensors before the large BF16 group without changing tensor values. This is
a labeled diagnostic ordering, not the default checkpoint-order workload.

Decode-into API timing includes H2D, decode, merge, optional output D2H and terminal
completion. Archive preparation/loading, mmap page prefault, reused output-buffer
allocation, verification and pool cleanup are outside timing and identified in
the data. This is not a cold-disk or end-to-end model loading benchmark. No download
or serving framework is started.

### Fixed input-window ablation

`benchmark_planner.py` reads only an existing local checkpoint, never downloads
weights or starts a serving engine. The input CPU pinned window has four supported
sizes (64/128/256/512 MiB), default 128; the standard sweep measures 64/128/256.
For example:

```bash
python benchmarks/pythonAPI/benchmark_planner.py --model /models/qwen2b \
  --windows-mib 64 128 256 --modes exp --fractions 0.9 \
  --outputs cuda cpu --warmup 1 --repetitions 5 --verify \
  --summary-csv BM_results/window_ablation/summary.csv
```

JSONL on stdout contains raw samples, failures, verification and summaries. Both
prefetch settings use the same packing rules. Configuration order rotates;
allocation, CPU fill and synchronous completion are inside API timing. Loading,
verification and explicit pool cleanup are outside it. Each call starts after
pool cleanup, not with retained workspaces from the previous call. GPU/RSS sampled
peaks are approximate. Keep requested/effective windows and actual batch/slot
counts with results; resource-clipped runs are not measurements of the requested
window. `--modes direct --tensor-limit 32` is an explicit checkpoint-prefix
control, not a full-model measurement. No experiment changes the library default.

| Group | Scope | Default measured cases |
| --- | --- | ---: |
| dtype | Five floating-point types x five representations; no model/inference | 25 |
| ablation | One existing real-data snapshot, capped at 64 MiB; no inference | 14 |
| weight | Four complete checkpoints x raw/BFTC | 8 |
| kv | Four models x GPU/CPU/SSD x raw/BFTC, 32K context, 256-token blocks | 24 |
| kv-context | Two representative models x 32K/64K/100K x tiers x raw/BFTC | 36 |
| kv-chunk | Two representative models x 128/256-token blocks x tiers x raw/BFTC | 24 |

Selecting weight + all three KV groups deduplicates to **68 cases** (8 weight,
60 KV). Cases are not iterations: each performance case has one discarded warmup
and five measured iterations; each KV case also has three distinct LongBench-v2
samples. Mainline settings are EXP, ANS 64 KiB, LOW_LEVEL + MULTI_STREAM,
workspace_reuse=1, verify=1, generate_report=0. System experiments hold codec
algorithm and execution mode fixed; the ablation group varies codec parameters.

Recommended manual order: dtype -> weight -> KV with a small snapshot export ->
ablation on one weight slice and one KV snapshot -> E2E. The complete step-by-step
commands are in the [benchmark guide](../README.md#manual-experiment-order).

| Experiment category | Independent inputs | Measurements, excluding warmup |
| --- | --- | --- |
| Dtype support | Five bit-pattern corpora, one per dtype; no dataset rows | 25 checks, one per dtype/mode |
| Weight | Four full checkpoints; no prompt samples or inference | 8 cases x 5 iterations = 40 rows |
| KV (all three groups together) | Three eligible LongBench-v2 rows per model, reused across tiers/representations | 60 cases x 3 samples x 5 iterations = 900 rows |
| Ablation (weight + KV) | Two fixed real-data slices, each at most 64 MiB; one model is sufficient | 2 corpora x 14 configurations x 5 iterations = 140 rows |

Performance warmup is one flow per case/input: eight weight flows, 180 KV flows,
and 28 ablation flows. Dtype checks have no warmup. These repeats are not new
independent samples. The full KV matrix materializes 24 prefills: three documents
at three contexts for each of two sensitivity models, plus three documents at
one context for each of the other two models. No extra prefill is needed for
changing tiers, representation or logical block size, or exporting the snapshot.

Models: Qwen/Qwen3.5-4B, Qwen/Qwen3.5-9B, google/gemma-4-E4B-it,
google/gemma-4-12B-it. Sensitivity uses Qwen3.5-4B and Gemma E4B.

## Run the System Experiments

```bash
cd <workspace>
export PYTHON_BIN=${PYTHON_BIN:-/opt/venvs/vllm/bin/python}

"$PYTHON_BIN" benchmarks/common/run_matrix.py \
  --groups weight kv kv-context kv-chunk --dry-run

bash benchmarks/pythonAPI/run_weight_matrix.sh --run-id weight_main
bash benchmarks/pythonAPI/run_kvcache_matrix.sh --run-id kv_main \
  --export-kv-snapshot --snapshot-model Qwen/Qwen3.5-4B

# Narrow a matrix without changing source, then resume exactly that manifest.
bash benchmarks/pythonAPI/run_weight_matrix.sh \
  --models Qwen/Qwen3.5-4B --iters 5 --run-id weight_qwen4b
bash benchmarks/pythonAPI/run_weight_matrix.sh \
  --models Qwen/Qwen3.5-4B --iters 5 --run-id weight_qwen4b --resume
```

The matrix config is [../configs/matrix_config.json](../configs/matrix_config.json).
[../common/run_matrix.py](../common/run_matrix.py) is standard-library-only: dry-run does not import GPU packages,
load models, or create result folders. Shell scripts delegate to this scheduler;
CLI arguments select groups, models and the shared matrix configuration.

## Dtype Support

This independent entrypoint constructs no model and runs no prefill/decode.
It needs a GPU to execute the real BFTC codecs and split/merge kernels.

```bash
bash benchmarks/pythonAPI/run_dtype_matrix.sh \
  --results-dir BM_results/dtype_support
```

Dtype support covers BF16, FP16, FP32, E4M3FN and E5M2. It exhausts 8/16-bit
encodings and samples FP32 bit patterns, including special values and short
cluster tails. Comparison is byte-exact, so NaN payloads and signed zero matter.
Default: one verification iteration, no warmup. These artificial distributions
are not compression-ratio or model-quality evidence.

## Codec Ablation

This separate entrypoint only reads existing real-data slices. It never generates
KV or runs inference. After the KV export above, run once on checkpoint shards
and once on the exported KV snapshot:

```bash
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots model/Qwen/Qwen3.5-4B/*.safetensors \
  --max-bytes 67108864 --results-dir BM_results/ablation_weights
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots BM_results/kv_main/snapshots/kv.safetensors \
  --max-bytes 67108864 --results-dir BM_results/ablation_kv
```

The two CLIs have no study selector. Dtype-only options belong to
benchmark_dtype.py; snapshot, algorithm and chunk-size options belong to
benchmark_ablation.py. Both require an explicit output directory.

Ablation keeps native snapshot dtype and reads deterministic leading rows before
GPU timing. It runs NONE/DIRECT/EXP/SM/BOTH at ANS 64 KiB, eight codecs for EXP
at 64 KiB, and EXP/ANS at 16/32/64 KiB. Configurations are deduplicated:
14 unique configurations, one warmup and five measurements. Inputs are reused;
no persistent compressed packages are written.

NONE leaves the original tensor representation unchanged; it is not a split-but-
uncompressed control. DIRECT uses the core's datatype-aware automatic codec
selection. Native ANS FLOAT16 versus EXP's byte mode is a confound, so the whole
difference cannot be attributed solely to splitting. Metadata records selected
codec datatypes and byte fallback counts. No independent shuffle experiment or
forced-byte DIRECT implementation is introduced in this benchmark change.

The output directory must be new/empty. Results include canonical container
bytes (header, metadata, padding, EXP/SM), encode/decode wall times, decimal GB/s,
byte equality, and a PyTorch allocator peak increment. Partial measured rows are
checkpointed; failure.log/status.json preserve failures.
Canonical size is computed from the serialized prefix length and the metadata's
actual EXP/SM payload sizes. The full-container inspection API is not called on
prefix-only buffers, and no dummy payload allocation or GPU-to-CPU payload copy
is needed just to collect the size.

## Weight Workflow

Original safetensors -> CPU tensors -> raw online load or offline BFTC encoding
and temporary package write -> online load/restore -> byte comparison -> cleanup.

The comparison is full-checkpoint weight readiness, not service startup:
model construction, server initialization and graph capture are not measured.
There is no resident duplicate model in the GPU weight benchmark.
Unsupported checkpoint tensor types fail explicitly instead of silently omitting
parameters. Original mixed floating-point dtypes are retained.

Both variants restore into the same preallocated target layout. Offline
compression/write time is separate from online_restore_total_ms. The BFTC package
is removed at the end of each flow, including exceptions. Filesystem page-cache
state is **uncontrolled**, not claimed to be a cold SSD read; mmap setup is not
itself a full payload read. Global drop_caches is never invoked.

Direct diagnostic entrypoint (single config, no matrix warmup):
```bash
"$PYTHON_BIN" benchmarks/pythonAPI/benchmark_weight.py \
  --model-name Qwen/Qwen3.5-4B --scope full_model --representations raw bftc \
  --algorithms ans --chunk-size 65536 --execution-modes multi_stream \
  --batched-codec-backends low_level --compression-mode exp --verify 1
```

## KV Workflow

KV runs do not persist full KV snapshots. To prepare the input for the next
ablation step, explicitly enable one small export during the KV matrix:

```bash
bash benchmarks/pythonAPI/run_kvcache_matrix.sh --run-id kv_with_sample \
  --export-kv-snapshot --snapshot-model Qwen/Qwen3.5-4B \
  --snapshot-max-bytes 67108864
```

This writes `BM_results/kv_with_sample/snapshots/kv.safetensors` and `kv.json`,
using the first generated sample at the configured base context and logical
block size (32K and 256 by default). It samples **attention K/V only**, retaining
native dtype; recurrent/conv states remain in the main KV experiments but are
excluded from this small ablation corpus. Selection is deterministic leading
rows in tensor-name order, not a claim of statistical coverage of the model.
The JSON records the source model, LongBench-v2 row, seed, token length, logical
block size, tensor names/shapes/dtypes, selected payload size and completion
receipt. A temporary file is published first, then its receipt; an interrupted
pair is not considered a completed export. Export runs outside measurement and
does not trigger another prefill. The small artifact is retained intentionally.

For a separate ablation rerun:

```bash
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots BM_results/kv_with_sample/snapshots/kv.safetensors \
  --results-dir BM_results/ablation_from_export
```

The matrix loads one model per worker and keeps it resident. For each context
and dataset sample it runs text prefill once, temporarily saves the actual
cache state, then derives 128/256-token attention blocks on CPU for all dependent
cases. Changing representation, medium, or logical block size does not rerun
that prefill. Different context lengths are separate prefills. The matrix selects
three distinct document bodies long enough for the largest configured context
(100K = 102,400 tokens by default), so length comparisons use the same eligible
source rows and exact token lengths. Duplicate bodies with different questions
are not counted as independent samples. Both matrix and standalone entries reject
short inputs; there is no fill-ratio fallback, text repetition or character-count
approximation. Source hashes and the selection length are recorded in cache metadata.

Prefill uses 2,048-token forward calls by default, carrying the model's native
past_key_values, absolute positions and full past-plus-current attention mask
between calls. The cache is reset for each document. Model-owned sliding-window,
shared-KV and recurrent/conv state semantics are preserved, not replaced with
concatenated fake full-length tensors. Logits/temporary outputs are released per
call; no explicit per-chunk CUDA synchronization is added. This follows the
[Transformers cache contract](https://huggingface.co/docs/transformers/main/en/cache_explanation).
Chunked prefill requires Transformers >= 5.12.1, the inspected baseline supporting
Qwen3.5 multi-token cached continuation; runtime GPU acceptance remains necessary.

Use --prefill-chunk-tokens on the standalone runner (micro.prefill_chunk_tokens
in the matrix config); 0 requests one-shot prefill for a diagnostic. This is
independent of the 128/256-token KV logical blocks and the 64-KiB codec chunks.
Prefill is outside store/fetch timing. The chunk size, call count and selected
attention implementation are recorded. Chunking reduces transient activations,
not the final cache footprint; OOM is reported rather than silently reducing
context length. Floating-point rounding can differ from one-shot prefill, so
codec verification compares restored bytes against the actual shared snapshot,
not bitwise equivalence between different inference schedules.

The model adapter selects a Transformers loader by config registration.
Attention K/V may have different retained lengths and head dimensions across
layers. Recurrent/conv state is stored whole, not sliced along a fictional token
axis. Exact tensor aliases are stored once, with an alias map. Result snapshots
record actual shapes, dtypes, attention/state bytes and empty layer indices.
This characterizes materialized cache tensors, not a proof of serving-connector
coverage or an independently restartable inference session.

Raw and BFTC store timing starts with original tensors already on GPU:
GPU -> representation preparation -> chosen medium. CPU/SSD raw store includes
D2H into pinned host buffers. Fetch starts after the source is resident in its
tier and after fresh GPU targets are allocated. Verification is outside timing.
Raw GPU residence is a no-op store; fetching a fresh GPU target still measures
the copy. Do not interpret its near-zero store time as a codec throughput.
BFTC store time sums the compression API and optional file-publication wall time,
excluding harness GC and result bookkeeping. File write wall time is always
measured externally; disabled internal I/O timers remain null, not zero-cost I/O.
Standalone result schemas are weight v3 and KV v6, independently versioned from
the core package format. Raw CPU/SSD store timing includes D2H; canonical package
byte counts include metadata and padding. Compare results only when their timing
boundaries and byte definitions match.

Physical tiers are gpu/cpu/ssd; compatibility fields map raw GPU to L0,
compressed GPU to L1, local CPU to L2 and SSD to L4. No remote L3 is simulated.
Snapshots are removed after their dependent context cases; each intermediate
raw/compressed package is removed after its individual flow.

Direct entrypoint:
```bash
"$PYTHON_BIN" benchmarks/pythonAPI/benchmark_kvcache.py \
  --model-name Qwen/Qwen3.5-4B --context-tokens 32768 --sample-limit 3 \
  --prefill-chunk-tokens 2048 \
  --chunk-tokens 256 --representations raw bftc --tiers l1_gpu l2_cpu l4_ssd \
  --algorithms ans --chunk-size 65536 --execution-modes multi_stream \
  --batched-codec-backends low_level --compression-mode exp --verify 1
```

## Results, Safety and Files

Matrix results go to BM_results/<run_id>/cases/<case_id>/ with config.json,
runtime.json, snapshot.json, runs.jsonl/runs.csv, boundaries.jsonl and status.json.
Worker stdout/stderr is under the run's logs/; each case contains its log pointer.
The same worker has a 200-ms nvidia-smi device-memory trace and sampled peak.
It includes native allocations but is device-wide, may miss short peaks, and is
not a per-flow ownership measurement. Iteration timestamps locate each case's
window within that shared trace; startup is recorded separately in the timeline.
Identical manifests may resume completed cases; changed settings need a new run.
Resume checks configuration, cases, interpreter, snapshot settings and input
file names/sizes/mtimes. It does not hash benchmark source or large input payloads.
Generated Arrow shuffle caches are excluded.
A process/native/GPU crash stops execution rather than silently continuing.

Measured case order is shuffled reproducibly per iteration. GPU idle/temperature
is recorded between cases. PyTorch peak allocated/reserved memory includes the
resident model and outputs, but **excludes some native nvCOMP allocations**;
it is not total device peak memory. Core report collection remains opt-in and
I/O collection follows generate_report in higher-level measurement wrappers.

Standalone weight/KV entrypoints retain their BM_results/pythonAPI defaults;
pass --results-dir/--run-id for an isolated diagnostic. Matrix case identities
and configs record compression modes explicitly; row labels identify the
raw/BFTC representation family.

- benchmark_suite.py: shares model/snapshots and calls existing weight/KV flows.
- benchmark_weight.py / benchmark_kvcache.py: individual measured workflows.
- model_adapter.py: model loading and heterogeneous cache extraction.
- benchmark_dtype.py / run_dtype_matrix.sh: independent dtype correctness checks.
- benchmark_ablation.py / run_ablation_matrix.sh: independent snapshot-based codec ablation.
- benchmark_snapshots.py: bounded sampling and atomic, opt-in KV snapshot export; no inference.
- benchmark_codec_common.py: shared internal measurement, verification and result-writing functions; no CLI.
- benchmark_common.py / benchmark_paths.py: public API, metadata and path helpers.
- benchmark_tlr_entropy.py: separate entropy characterization; it can generate
  real attention KV and is not part of either lightweight group. It reuses the
  model/cache adapter but excludes recurrent/conv state from attention entropy.

Model/connector support requires server-side validation before publishing
measurements. Matrix configuration and syntax checks alone do not establish
CUDA correctness, throughput or model accuracy.

## Local checkpoint planner ablation

`benchmark_planner.py` reads existing local safetensors only and compares
MULTI_STREAM with `enable_input_prefetch=0/1`. It never downloads weights or
starts an inference engine. It keeps ANS/EXP, 65,536-byte chunks, workspace reuse,
and dynamic pinned staging identical. Each configuration has one warmup and three
measured repetitions by default, with alternating strategy order. Checkpoint
loading, pool cleanup and optional selected-tensor bitwise verification are outside
the synchronous compression timing; CPU output includes final D2H.

```bash
python benchmarks/pythonAPI/benchmark_planner.py --model /path/to/local/model \\
  --fractions 0.9 0.5 --outputs cuda cpu --warmup 1 --repetitions 3 --verify
```

JSON lines on stdout contain resource snapshots, planned/executed batch sizes,
copy counts, planner CPU times, 20-ms sampled memory peaks and latency summaries.
Sampling can miss short allocation peaks. Use a quiet device; these observations
are not a guarantee of globally optimal batching or transfer-window size.
