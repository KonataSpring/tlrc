# LMCache + TensorCuComp E2E Benchmarks

This folder compares:

- `baseline`: vLLM/SGLang + LMCache storing raw KV objects.
- `tensor_cucomp`: vLLM/SGLang + LMCache storing losslessly compressed KV objects with TensorCuComp.

Run commands from this directory:

```bash
cd <workspace>/benchmarks/LMCache_e2e
```

Relative paths are resolved from `<workspace>/`.

Matrix scripts launch each engine through its conda environment:

```bash
conda run --no-capture-output -n vllm python ...
conda run --no-capture-output -n sglang python ...
```

`conda run` applies the same activation hooks as `conda activate` for the
benchmark subprocess. Default env names are `vllm` and `sglang`; override when
needed:

```bash
VLLM_CONDA_ENV=vllm SGLANG_CONDA_ENV=sglang ENGINES="vllm" \
./run_qwen3_4b_2507_matrix.sh
```

Verify the resolved launchers before a long run:

```bash
DRY_RUN=1 ENGINES="vllm" ./run_qwen3_4b_2507_matrix.sh
```

## E2E report

After a matrix run, regenerate the analysis report (outlier-trimmed aggregates, charts, and
`docs/e2ereport/README.md`):

```bash
python benchmarks/LMCache_e2e/tools/generate_e2e_report.py
```

Full write-up: [`docs/e2ereport/README.md`](../../docs/e2ereport/README.md).

## Files

- `tools/generate_e2e_report.py`: aggregate results -> `docs/e2ereport/`.
- `benchmark_vllm_lmcache_tensor_cucomp.py`: vLLM entrypoint.
- `benchmark_sglang_lmcache_tensor_cucomp.py`: SGLang entrypoint.
- `benchmark_lmcache_tensor_cucomp_common.py`: shared runner, workload generation, metrics.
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

Measured-pass semantics (aligned with `lmcache bench engine`):

- `warmup`: primes the engine/KV cache; stats are not written to the CSV. For
  `long-doc-qa`, each source document is sent once with `max_tokens=1`. For
  `multi-round-chat`, each session gets one short `Hello` request with
  `max_tokens=1`, matching the official workloads.
- `fill`: the first measured benchmark pass after warmup; populates the LMCache
  working set without clearing L1/L2 mid-run.
- `warm`: repeats the same workload to exercise prefix hits / retrieve pressure.
  Iteration 1 records one `fill` plus one `warm`; later iterations record `warm`
  only.

For both vLLM and SGLang, the harness starts an LMCache MP server and polls its
`/status` endpoint after warmup and each measured pass until `store_controller`
has no pending or in-flight L2 stores. There is no timeout; the next pass starts
only after the drain completes (or immediately if `store_controller` status is
unavailable).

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
such as synthetic KV-cache sizing. Engine benchmarks always run through
`conda run -n <env> python`; override `VLLM_CONDA_ENV` / `SGLANG_CONDA_ENV` when
your environment names differ.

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
conda run --no-capture-output -n vllm python benchmark_vllm_lmcache_tensor_cucomp.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --workload long-doc-qa \
  --data-source synthetic \
  --sample-limit 8 \
  --iters 3 \
  --token-pairs "(32768,256)" \
  --lmcache-l1-size-gb 8 \
  --scenarios baseline tensor_cucomp
```

Use `conda run --no-capture-output -n sglang python benchmark_sglang_lmcache_tensor_cucomp.py`
for SGLang with the same common arguments. The runner starts the LMCache MP
server for SGLang as well and passes `--lmcache-config-file` to the SGLang
server.

## Results

Direct Python entrypoints write to:

```text
<workspace>/benchmarks/LMCache_e2e/<org>/<model>/results/lmcache_tensor_cucomp_online/<engine>/<run_id>/
```

Matrix scripts write to:

```text
<workspace>/benchmarks/LMCache_e2e/results/<matrix_name>/<stage_label>/
```

Each matrix run also creates:

```text
logs/<run_id>_failures.txt
logs/<run_id>_<stage>_<engine>_<scenario>.log
```

The failures file is created at startup and may be empty.

## Key Metrics

Most useful CSV columns:

- Latency and throughput: `mean_ttft_ms`, `p50_latency_ms`, `p95_latency_ms`, `request_throughput_rps`, `input_throughput_tokens_s`, `output_throughput_tokens_s`.
- Capacity and cache state: `lmcache_l1_used_bytes`, `lmcache_l1_total_bytes`, `lmcache_l1_object_count`, `lmcache_l1_temporary_count`.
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

## Troubleshooting

### SGLang fails before serving starts

This is usually an environment or LMCache MP connectivity issue, not a timed
benchmark failure. First check that the released SGLang wheel imports and that
`sglang.launch_server` exposes `--enable-lmcache` and `--lmcache-config-file`:

```bash
conda activate sglang
python -c "import sglang; print('sglang ok')"
python -m sglang.launch_server --help | grep -E 'enable-lmcache|lmcache-config-file'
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
