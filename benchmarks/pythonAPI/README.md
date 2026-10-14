# TLRC Python API Experiments

Prepare the selected manual or Docker environment using the
[environment and launch guide](../README.md#environment-options). The complete
serving environment also includes this repository's LMCache source and vLLM
0.31.0 or SGLang 0.5.21 for the E2E category; these direct API workloads do not
launch those services.
Set `PYTHON_BIN` to the selected interpreter before running the commands below.

The public TLRC API is measured directly. All relative input/output paths start
at the workspace, not the current shell directory. Use the Docker vLLM Python
environment or another environment with TLRC, PyTorch, safetensors and a supported
GPU. Weight and ablation runs do not construct a model or start an inference service.

## Run the System Experiments

```bash
cd <workspace>
: "${PYTHON_BIN:?Select the manual or Docker interpreter first}"

"$PYTHON_BIN" benchmarks/common/run_matrix.py \
  --groups weight --dry-run

bash benchmarks/pythonAPI/run_weight_matrix.sh --run-id weight_main

# Narrow a matrix without changing source, then resume exactly that manifest.
bash benchmarks/pythonAPI/run_weight_matrix.sh \
  --models Qwen/Qwen3.5-4B --iters 5 --run-id weight_qwen4b
bash benchmarks/pythonAPI/run_weight_matrix.sh \
  --models Qwen/Qwen3.5-4B --iters 5 --run-id weight_qwen4b --resume
```

The matrix config is [../configs/matrix_config.json](../configs/matrix_config.json).
[../common/run_matrix.py](../common/run_matrix.py) is standard-library-only: dry-run does not import GPU packages,
load models, or create result folders. The weight shell script delegates to this scheduler;
CLI arguments select groups, models and the shared matrix configuration.

## Codec and Execution-Mode Ablation

This separate entrypoint reads existing safetensors files. The default paper
workflow uses a bounded weight slice from the local checkpoint:

```bash
bash benchmarks/pythonAPI/run_ablation_matrix.sh \
  --snapshots model/Qwen/Qwen3.5-4B/*.safetensors \
  --max-bytes 67108864 --results-dir BM_results/ablation_weights
```

Other existing safetensors dumps can be supplied through `--snapshots` with a
separate output directory. The runner does not generate input tensors through
inference. `benchmark_ablation.py` requires an explicit output directory;
datatype correctness belongs to the package's pytest suite.

Ablation keeps native snapshot dtype and selects up to eight native tensors
(`--max-tensors 8`), with deterministic leading rows or complete scalars and a
bounded per-tensor byte quota within `--max-bytes` (64 MiB by default). This keeps
one large tensor from consuming the entire sample and lets the execution-mode
comparison use multiple native groups without artificially splitting a tensor.
Sampling and GPU upload finish before timing; the manifest records the actual
selected group count. A source with only one eligible tensor remains a one-group
measurement. It runs four independent comparisons, not their Cartesian product:

| Comparison | Values | Fixed settings |
| --- | --- | --- |
| Representation | NONE / DIRECT / EXP / SM / BOTH | ANS, 64 KiB, MULTI_STREAM |
| Codec | ANS, Bitcomp, Cascaded, GDeflate, Deflate, LZ4, Snappy, Zstd | EXP, 64 KiB, MULTI_STREAM |
| Codec chunk size | 16 / 32 / 64 KiB | EXP, ANS, MULTI_STREAM |
| Execution mode | SEQUENTIAL / MULTI_STREAM | EXP, ANS, 64 KiB |

The shared default configuration is measured once: 14 codec configurations plus
one SEQUENTIAL configuration, totaling 15 configurations per corpus. One warmup
and five measurements give 75 measured rows for the default weight corpus.
Inputs are reused; no persistent compressed packages are written.

Execution-mode comparison changes only the native execution mode. Both modes
retain planning, workspace reuse, codec checks and byte verification. SEQUENTIAL
uses one tensor group per batch; it does not disable the planner. The same bounded
slice (at most 64 MiB by default) is resident on the GPU before timing, so this
comparison does not measure CPU-input transfer overlap or full-checkpoint scaling.

NONE leaves the original tensor representation unchanged; it is not a split-but-
uncompressed control. DIRECT uses the core's datatype-aware automatic codec
selection. Native ANS FLOAT16 versus EXP's byte mode is a confound, so the whole
difference cannot be attributed solely to splitting. Metadata records selected
codec datatypes and byte fallback counts. The comparison uses the public DIRECT
contract without a forced-byte override or a separate shuffle implementation.

The output directory must be new/empty. Results include canonical container
bytes (header, metadata, padding, EXP/SM), encode/decode wall times, decimal GB/s,
byte equality, and a PyTorch allocator peak increment. Partial measured rows are
checkpointed; failure.log/status.json preserve failures.
Canonical size is computed from the serialized prefix length and the metadata's
actual EXP/SM payload sizes. The full-container inspection API is not called on
prefix-only buffers, and no dummy payload allocation or GPU-to-CPU payload copy
is needed just to collect the size.

## Weight Workflow

Original safetensors -> CPU tensors -> raw online load or offline TLRC encoding
and temporary package write -> online load/restore -> byte comparison -> cleanup.

The default weight matrix has eight cases: four models x raw/TLR, with one
discarded warmup and five measurements per case. Weight settings are in the
matrix configuration's `weight` section.

The comparison is full-checkpoint weight readiness, not service startup:
model construction, server initialization and graph capture are not measured.
There is no resident duplicate model in the GPU weight benchmark.
Unsupported checkpoint tensor types fail explicitly instead of silently omitting
parameters. Original mixed floating-point dtypes are retained.

Both variants restore into the same preallocated target layout. Offline
compression/write time is separate from online_restore_total_ms. The TLR package
is removed at the end of each flow, including exceptions. Filesystem page-cache
state is **uncontrolled**, not claimed to be a cold SSD read; mmap setup is not
itself a full payload read. Global drop_caches is never invoked.

Direct diagnostic entrypoint (single config, no matrix warmup):
```bash
"$PYTHON_BIN" benchmarks/pythonAPI/benchmark_weight.py \
  --model-name Qwen/Qwen3.5-4B --scope full_model --representations raw tlr \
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
Resume checks configuration, cases, interpreter, input-file
metadata and production-source/worker-runtime fingerprints. Large input payloads
are represented by file names/sizes/mtimes, not content hashes.
A process/native/GPU crash stops execution rather than silently continuing.

Measured case order is shuffled reproducibly per iteration. GPU idle/temperature
is recorded between cases. PyTorch peak allocated/reserved memory includes
framework-owned weight targets and outputs, but **excludes some native nvCOMP allocations**;
it is not total device peak memory. Core report collection remains opt-in and
I/O collection follows generate_report in higher-level measurement wrappers.

The standalone weight entrypoint uses BM_results/pythonAPI/weight by default;
pass --results-dir/--run-id to identify each paper run. Matrix case identities
and configs record compression modes explicitly; row labels identify the
raw/TLR representation family.

- benchmark_weight_worker.py: shares loaded checkpoint tensors across paired matrix cases.
- benchmark_weight.py: standalone full-checkpoint encode/restore workflow.
- benchmark_ablation.py / run_ablation_matrix.sh: snapshot-based codec and execution-mode ablation.
- benchmark_snapshots.py: bounded sampling of existing safetensors files; no inference.
- benchmark_codec_common.py: shared internal measurement, verification and result-writing functions; no CLI.
- benchmark_common.py / benchmark_paths.py: public API, metadata and path helpers.
