# LMCache + TensorCuComp E2E Benchmarks

This folder compares:

- `baseline`: vLLM/SGLang + LMCache storing raw KV objects.
- `tensor_cucomp`: vLLM/SGLang + LMCache storing losslessly compressed KV objects with TensorCuComp.

Run commands from this directory:

```bash
cd <workspace>/benchmarks/LMCache_e2e
```

Relative paths are resolved from `<workspace>/`.

Matrix scripts launch each engine through its dedicated Python interpreter:

```bash
/opt/venvs/vllm/bin/python ...
/opt/venvs/sglang/bin/python ...
```

The Docker image provides these uv-managed environments. Override the interpreter
paths for a non-Docker installation:

```bash
VLLM_PYTHON=/path/to/vllm/bin/python \
SGLANG_PYTHON=/path/to/sglang/bin/python \
ENGINES="vllm" \
./run_qwen3_4b_2507_matrix.sh
```

Verify the resolved launchers before a long run:

```bash
DRY_RUN=1 ENGINES="vllm" ./run_qwen3_4b_2507_matrix.sh
```

## Files

- `benchmark_vllm_lmcache_tensor_cucomp.py`: vLLM entrypoint.
- `benchmark_sglang_lmcache_tensor_cucomp.py`: SGLang entrypoint.
- `benchmark_lmcache_tensor_cucomp_common.py`: shared runner, workload generation, metrics.
- `engine_python.sh`: shared vLLM/SGLang interpreter resolution for shell entrypoints.
- `run_qwen3_4b_2507_matrix.sh`: primary Qwen3-4B matrix.
- `run_gemma4_e4b_it_matrix.sh`: supplementary Gemma matrix.
- `run_synthetic.sh`, `run_scbench.sh`, `run_longbench_v2.sh`, `run_sharegpt.sh`: smaller stage-specific sweeps.

## Data Layout

Expected local layout:

```text
<workspace>/model/Qwen/Qwen3-4B-Instruct-2507/
<workspace>/dataset/microsoft/SCBench/
<workspace>/dataset/THUDM/LongBench-v2/
<workspace>/dataset/anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json
```

Prepare datasets with:

```bash
cd <workspace>/benchmarks/helper
bash prepare_e2e_datasets.sh
```

The runner never downloads models or datasets during timed runs.

## Workloads

- `long-doc-qa_synthetic`: controlled LMCache-style long-document Q&A. Best for L1 capacity sweeps.
- `multi-round-chat_synthetic`: controlled stateful chat. Best for session reuse-distance sweeps.
- `long-doc-qa_scbench`: real shared-context workload from SCBench. The loader
  reads each HF config (for example `scbench_qa_eng`) separately with split
  `test`; it does not merge all parquet files into one table. Matrix uses a
  single LDQA stage (no duplicate multi-request/multi-turn labels). Sampling is
  balanced with `--scbench-samples-per-config` (default 1 per config, capped by
  `--sample-limit` default 8). Real LDQA stages use a fixed ~36 GiB raw KV
  working set; the matrix sweeps L1 at **16 / 32 / 48 GiB** (under-provisioned /
  compression-crossover / well-provisioned).
- `long-doc-qa_longbenchv2`: supplementary real long-context Q&A from LongBench-v2.
  Uses the same **16 / 32 / 48 GiB** L1 sweep as SCBench.
- `multi-round-chat_sharegpt`: real multi-session chat from ShareGPT.

Measured-pass semantics follow the workload structure used by LMCache's official
long-document and multi-round benchmarks:

- Before measurement, the runner sends five unrelated, shorter-than-one-LMCache-
  chunk requests with `max_tokens=1`. This warms the serving engine without
  priming any measured document or chat session. The runner then waits for storage
  activity to finish, clears L1, verifies that L1 is empty, and takes the counter
  baseline. The run is rejected if store/prefetch high-watermarks or eviction /
  admission counters show that warmup exercised the measured storage pipeline.
- `--iters N` means exactly **N measured passes**. Engine warmup is fixed and is
  never included in this count or written to the CSV.
- `long-doc-qa` uses **quiescent** storage semantics. Pass 1 (`fill`) sends each
  document once and measures the cold document-prime round. Passes 2 through N
  (`reuse`) send the document-query workload. Every pass waits for compressed L1
  publication, prefetch, and L2 store work to finish before its terminal status
  snapshot, so each row is independently committed.
- `multi-round-chat` uses **continuous** storage semantics. All N passes run
  without an intermediate `/status` request, L2 directory scan, or storage drain;
  asynchronous store work may overlap subsequent chat traffic. Only the final
  pass drains storage and records the terminal LMCache snapshot. Intermediate
  rows therefore contain request latency/TTFT metrics but intentionally leave
  storage snapshots empty.

The runs CSV records `storage_mode`, `storage_metric_scope`, `storage_settle_ms`,
and committed-window throughput separately from request-only `wall_ms`. It also
records cumulative and delta counters for actual L1 eviction-controller outcomes
and capacity-driven L1 store admission rejections. Store and prefetch pending /
in-flight high-watermarks preserve the peak asynchronous backlog even though the
final drain returns the current queue depths to zero. For continuous MRC, the
final row's committed fields and LMCache deltas cover the complete N-pass window.

## Primary Qwen Run

```bash
ENGINES="vllm" \
CUDA_VISIBLE_DEVICES=0 \
./run_qwen3_4b_2507_matrix.sh
```

Useful overrides:

```bash
DRY_RUN=1 ENGINES="vllm" ./run_qwen3_4b_2507_matrix.sh
STAGES="scbench longbenchv2" ENGINES=vllm ./run_qwen3_4b_2507_matrix.sh
SCB_L1_SIZE_GB_LIST="16 32 48" LB_L1_SIZE_GB_LIST="16 32 48" ./run_qwen3_4b_2507_matrix.sh
SCENARIOS="baseline tensor_cucomp" ./run_qwen3_4b_2507_matrix.sh
SYN_L1_SIZE_GB_LIST="8 16 32" ./run_qwen3_4b_2507_matrix.sh
RETAIN_PREFETCHED_SWEEP="0 1" ./run_qwen3_4b_2507_matrix.sh
TOKENS_PER_GB_KVCACHE=<empirical_tokens_per_GiB> ./run_qwen3_4b_2507_matrix.sh
TENSOR_PARALLEL_SIZE=2 CUDA_VISIBLE_DEVICES=0,1 ./run_qwen3_4b_2507_matrix.sh
TENSOR_CUCOMP_BATCHED_CODEC_BACKEND=low_level STAGES=scbench SCB_L1_SIZE_GB_LIST=48 SCENARIOS=tensor_cucomp ./run_qwen3_4b_2507_matrix.sh
```

The matrix scripts keep TensorCuComp report collection disabled. For a one-off
diagnostic run, call `benchmark_vllm_lmcache_tensor_cucomp.py` or
`benchmark_sglang_lmcache_tensor_cucomp.py` directly with
`--tensor-cucomp-generate-report`; do not use that mode for final latency
numbers.

`TENSOR_CUCOMP_BATCHED_CODEC_BACKEND=low_level` selects the default symmetric
compress/decompress path that sub-chunks each tensor by `codec_opts.chunk_size`.
Set `TENSOR_CUCOMP_BATCHED_CODEC_BACKEND=high_level` only when explicitly
comparing against nvCOMP high-level batched managers.
`chunk_size` must not exceed the selected nvCOMP low-level algorithm's
per-chunk limit.

`STAGES` selects which matrix dataset stages run. Leave it unset to run all five
stages. Stage names match the script headers; short aliases are accepted:

| Stage | Aliases |
|-------|---------|
| `long-doc-qa_synthetic` | `ldqa_synthetic`, `syn_ldqa` |
| `multi-round-chat_synthetic` | `mrc_synthetic`, `syn_mrc` |
| `long-doc-qa_scbench` | `scbench` |
| `long-doc-qa_longbenchv2` | `longbench`, `longbenchv2` |
| `multi-round-chat_sharegpt` | `sharegpt` |

`PYTHON_BIN` is only used by matrix scripts for lightweight helper calculations
such as synthetic KV-cache sizing. Engine benchmarks use `VLLM_PYTHON` or
`SGLANG_PYTHON`; their Docker defaults are `/opt/venvs/vllm/bin/python` and
`/opt/venvs/sglang/bin/python`.

The Qwen script estimates synthetic working-set size with:

```text
tokens_per_GiB ~= 2^30 / (2 * 36 layers * 8 kv_heads * 128 head_dim * 2 bytes / TP)
               ~= 7281 * TP tokens/GiB
```

This estimate only controls synthetic source count. Override `TOKENS_PER_GB_KVCACHE` if your measured LMCache bytes/token differs.

## Supplementary Gemma Run

```bash
ENGINES="vllm" \
CUDA_VISIBLE_DEVICES=0 \
GPU_MEMORY_UTILIZATION=0.85 \
./run_gemma4_e4b_it_matrix.sh
```

Gemma uses the same matrix grid as Qwen (`session=4 8 16`, `round_robin zipf`, L1 `8 16 20 24 32` on synthetic stages) but keeps Gemma-specific serving defaults: vLLM-only, BF16 weights/KV, `TRUST_REMOTE_CODE=1`, lower request concurrency, and a hybrid-attention `tokens_per_GB_KVCACHE` estimate from `google/gemma-4-E4B-it` (`42` layers with `18` KV-shared layers, `2` sliding KV heads, global `K=V` at `head_dim=512`). Treat it as robustness evidence rather than the primary dense-decoder result.

## Smaller Sweeps

These stage-specific wrappers are convenience entrypoints. The primary Qwen
matrix defaults to vLLM only; pass `ENGINES="vllm sglang"` explicitly here only
when you want to include SGLang.

```bash
ENGINES="vllm sglang" L1_SIZE_GB_LIST="8 16 32" ./run_synthetic.sh
ENGINES="vllm sglang" ./run_scbench.sh
SAMPLE_LIMIT=8 ./run_longbench_v2.sh
MRC_SESSION_COUNTS="4 8 16" MRC_SCHEDULE_POLICY=round_robin ./run_sharegpt.sh
```

## Direct Entrypoint Example

```bash
/opt/venvs/vllm/bin/python benchmark_vllm_lmcache_tensor_cucomp.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --workload long-doc-qa \
  --data-source synthetic \
  --sample-limit 8 \
  --iters 3 \
  --token-pairs "(32768,256)" \
  --lmcache-l1-size-gb 8 \
  --scenarios baseline tensor_cucomp
```

Use `/opt/venvs/sglang/bin/python benchmark_sglang_lmcache_tensor_cucomp.py`
for SGLang with the same common arguments. The runner starts the LMCache MP
server for SGLang as well and passes `--lmcache-config-file` to the SGLang
server.

## Results

Direct Python entrypoints write to:

```text
<workspace>/BM_results/LMCache_e2e/direct/<org>/<model>/<engine>/<run_id>/
```

Matrix scripts create one root per invocation:

```text
<workspace>/BM_results/LMCache_e2e/matrices/<matrix_name>/<run_id>/
  <stage_label>/
  logs/
    <stage_label>.log
    failures.txt
```

Within each stage directory, aggregate CSV/JSON files stay at the stage root;
token-pair/scenario process logs are nested below that stage:

```text
<stage_label>/<token_pair>/<scenario>/logs/{lmcache,<engine>}.log
```

The matrix `failures.txt` is created at startup and remains empty when all cells
succeed. Set `BM_RESULTS_ROOT` to move the complete matrix tree, or set
`OUTPUT_ROOT` and optional `LOG_ROOT` for one matrix invocation. Direct Python
entrypoints can use `--output-dir`.

## Key Metrics

Most useful CSV columns:

- Latency and throughput: `mean_ttft_ms`, `p50_latency_ms`, `p95_latency_ms`, `request_throughput_rps`, `input_throughput_tokens_s`, `output_throughput_tokens_s`.
- Measurement scope and commit cost: `phase`, `storage_mode`,
  `storage_metric_scope`, `storage_settle_ms`, `storage_settle_poll_count`,
  `committed_request_count`, `committed_wall_ms`, and
  `committed_request_throughput_rps`.
- Capacity and cache state: `lmcache_l1_used_bytes`, `lmcache_l1_total_bytes`, `lmcache_l1_object_count`, `lmcache_l1_temporary_count`.
- Asynchronous pressure high-watermarks:
  `lmcache_store_pending_keys_high_watermark`,
  `lmcache_store_inflight_tasks_high_watermark`,
  `lmcache_prefetch_pending_queue_high_watermark`, and
  `lmcache_prefetch_inflight_requests_high_watermark`.
- L1 capacity decisions per committed window:
  `lmcache_l1_eviction_trigger_count_delta`,
  `lmcache_l1_eviction_evicted_keys_delta`,
  `lmcache_l1_eviction_failed_keys_delta`,
  `lmcache_l1_store_oom_rejection_event_count_delta`, and
  `lmcache_l1_store_oom_rejected_keys_delta`.
- Prefix hit metrics, when exposed by LMCache `/status`: `lmcache_prefetch_l1_hit_keys_delta`, `lmcache_prefetch_l1_hit_rate_delta`, `lmcache_prefetch_overall_hit_rate_delta`.
- TensorCuComp metrics: `lmcache_tensor_cucomp_store_compression_ratio`, `lmcache_tensor_cucomp_retrieve_compressed_compression_ratio`, `lmcache_tensor_cucomp_store_total_ms_delta`, `lmcache_tensor_cucomp_retrieve_compressed_total_ms_delta`.

Prefix-hit counts use LMCache semantics: matching stops at the first missing chunk.

## Important Knobs

- `ENGINES`: `vllm`, `sglang`, or both.
- `SCENARIOS`: `baseline`, `tensor_cucomp`, or both.
- `L1_SIZE_GB_LIST` / stage-specific `*_L1_SIZE_GB_LIST`: LMCache L1 capacity sweep.
- `DEFAULT_TOKEN_PAIRS`: prompt/output budget, default `(32768,256)`.
- `RETAIN_PREFETCHED_SWEEP`: TensorCuComp prefetch retention off/on.
- `CONTINUE_ON_ERROR`: keep running matrix after a failed sub-run, default `1`.
- `DRY_RUN`: print commands without running them.
- `BM_RESULTS_ROOT`: matrix result/log root, default `<workspace>/BM_results`.
- `OUTPUT_ROOT`: explicit result root for one matrix invocation; `LOG_ROOT` optionally relocates its shell logs.

## Troubleshooting

### SGLang fails before serving starts

This is usually an environment or LMCache MP connectivity issue, not a timed
benchmark failure. First check that the released SGLang wheel imports and that
`sglang.launch_server` exposes `--enable-lmcache` and `--lmcache-config-file`:

```bash
tensorcucomp-sglang python -c "import sglang; print('sglang ok')"
tensorcucomp-sglang python -m sglang.launch_server --help |
  grep -E 'enable-lmcache|lmcache-config-file'
```

If you need to continue the matrix while fixing SGLang:

```bash
ENGINES=vllm STAGES="scbench longbenchv2" ./run_qwen3_4b_2507_matrix.sh
```

## Correctness Rules

- Shared content must precede per-query content so prefix reuse is meaningful.
- Baseline and tensor_cucomp use the same prompt order, seed, token pair, L1 size, and concurrency.
- No hidden downloads happen during timed runs.
- vLLM and SGLang both use LMCache MP `/status` metrics in this rebase.
