# BFTC PythonAPI Benchmarks

This folder contains benchmarks that call the public `bftc` Python API directly. Run commands from this directory:

```bash
cd <workspace>/benchmarks/pythonAPI
```

Relative paths passed on the command line are resolved from `<workspace>/`. Models are expected under `<workspace>/model`.

Commands below use `PYTHON_BIN` for the selected environment. In the project
Docker image the default is the vLLM environment:

```bash
PYTHON_BIN=${PYTHON_BIN:-/opt/venvs/vllm/bin/python}
```

For a non-Docker environment, set `PYTHON_BIN` to that environment's Python
interpreter before running a command.

## Files

- `benchmark_weight.py`: paired raw/BFTC weight restore benchmark. It compares selected raw `safetensors` tensors with a scope-matched temporary BFTC package, restores both into the same fresh GPU layout, records offline and online timings separately, then deletes the package for that flow.
- `benchmark_kvcache.py`: paired raw/BFTC KV-cache restore benchmark. It generates real KV cache from a local model and LongBench-v2, measures L0/L1/L2/L4 restore paths, restores a fresh GPU target layout, records offline and online timing separately, then removes temporary artifacts.
- `benchmark_tlr_entropy.py`: small deterministic characterization of byte-wise Shannon entropy in the raw, EXP, and SM streams for native model weights and real LongBench-v2 KV cache.
- `benchmark_common.py`: shared codec, scheduler, report, and model-tensor helpers used by the benchmark entry points.
- `benchmark_paths.py`: shared path and token-sanitizing helpers used by both weight and KV-cache benchmarks.
- `run_weight_matrix.sh`: convenience sweep for the weight benchmark with per-run logs.
- `run_kvcache_matrix.sh`: convenience sweep for the KV-cache benchmark with per-run logs.

## Weight Package Benchmark

The weight benchmark is a paired storage-representation experiment. For every
selected restore scope, it constructs two independent sources and restores both
to a preallocated GPU tensor layout with the same names, dtypes, shapes, strides,
and storage offsets:

```text
raw: selected safetensors tensors
  -> materialize selected source tensors
  -> direct copy into fresh GPU targets

BFTC: selected tensors
  -> offline tensors_split_compress + temporary .bftc write
  -> package loader + tensors_decompress_merge into fresh GPU targets
  -> delete the temporary .bftc after this scope-and-codec flow
```

`online_restore_total_ms` is the primary paired latency metric. It excludes
BFTC's offline `split_compress_api_ms` and `package_write_ms`, which
models an at-rest package prepared before model loading. Raw is emitted once per
`(scope, iteration)` because it does not depend on codec parameters; the
BFTC path is emitted for every requested codec configuration.
`end_to_end_flow_ms` is retained as a diagnostic preparation-plus-restore field;
it is not the cross-representation latency metric used for reporting.

The run CSV distinguishes representation payload from backing files:
`stored_payload_bytes` is the byte count of the selected raw tensor scope or
the corresponding BFTC package, whereas `source_backing_file_bytes`
records physical files touched by the loader. For a partial raw scope, the latter
can include a whole safetensors shard containing unrelated tensors and should
not be used as the compression-ratio denominator.

When both representations are enabled, the JSON summary also reports
`mean_paired_raw_over_bftc_online_speedup` for each BFTC
configuration. It pairs the same `iteration` and restore scope, rather than
dividing unrelated aggregate means.

Without `--run-id`, direct runs write to a stable per-configuration directory
and a repeated run overwrites those files:

```text
<workspace>/BM_results/pythonAPI/weight/results/<model_name>/<scope>/
  bftc_weight_runs.csv
  bftc_weight_summary.json
  bftc_weight_meta.json
```

`run_weight_matrix.sh` always passes its timestamped run ID, so matrix results
are isolated under `.../<model_name>/<scope>/runs/<run_id>/`. Passing
`--run-id NAME` to `benchmark_weight.py` directly uses the same rule.

Basic example:

```bash
"$PYTHON_BIN" benchmark_weight.py \
  --model-name Qwen/Qwen3-1.7B \
  --representations raw bftc \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --batched-codec-backends low_level \
  --execution-modes single_stream \
  --scope full_model
```

Useful sweeps:

```bash
"$PYTHON_BIN" benchmark_weight.py \
  --model-name Qwen/Qwen3-1.7B \
  --algorithms ans bitcomp zstd \
  --chunk-size 32768 65536 \
  --batched-codec-backends high_level low_level \
  --execution-modes sequential single_stream \
  --scope layer_window \
  --layer-range 0:8 \
  --layer-window-size 2 \
  --iters 3
```

Important options:

- `--model-name`: required model path relative to `<workspace>/model`.
- `--representations`: `raw`, `bftc`, or both. The default runs both representations. `raw` uses original safetensors shards; BFTC writes one temporary scope-matched `.bftc` package.
- `--algorithms`: `ans`, `bitcomp`, `cascaded`, `gdeflate`, `deflate`, `lz4`, `snappy`, `zstd`.
- `--chunk-size`: one or more nvCOMP chunk sizes in bytes.
- `--batched-codec-backends`: codec API/backend dimension: `high_level` or `low_level`.
- `--execution-modes`: scheduler execution dimension: `sequential`, `single_stream`, or `multi_stream`.
- `--scope`: defaults to `full_model`. Partial scopes (`single_layer`,
  `layer_window`, `all_layers`, and `tensor_names`) are retained only for
  focused diagnostics and are not part of the default matrix.
- `--package-loader`: `cpp_device`, `cpp_device_pageable`, or `cpp_mmap`. Weight and KV-cache benchmarks default to `cpp_mmap`.
- `--workspace-reuse`: defaults to `1` for the weight and KV-cache benchmarks.
- `--generate-report`: defaults to `0`. Enable it only for diagnostic runs that need BFTC internal report fields. Package loader/save I/O metrics are automatically enabled with `collect_io_metrics=generate_report`.
- `--verify`: defaults to `0`. Set to `1` to compare restored tensors with the source tensors after timing, including dtype, shape, stride, storage offset, and values.

The temporary package file is deleted after each measured flow, not at the end of the whole benchmark.

Default full sweep:

```bash
bash run_weight_matrix.sh
```

This sweeps `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B-Instruct-2507`, a raw
safetensors baseline plus all BFTC algorithms, chunk sizes
`16384 32768 65536`, LOW_LEVEL backend, and `sequential` and `single_stream`.
Every matrix cell restores the full model; partial scopes are excluded. Logs
are written under:

```text
<workspace>/BM_results/pythonAPI/weight/logs/<run_id>/
```

## KV-Cache Package Benchmark

The KV-cache benchmark is a LongBench-v2-only paired restore flow. It compares
a raw tensor baseline with the BFTC package while keeping tensor names,
shapes, dtypes, target GPU layout, and tier source aligned:

```text
local LongBench-v2 prompt
  -> model forward with use_cache=True
  -> materialized 32K-token KV tensors
  -> raw source: direct GPU layout copy / CPU H2D / mmap raw container
  -> BFTC source: offline split-compress, then GPU / CPU / file package placement
  -> online restore: raw layout copy or tensors_decompress_merge into a fresh target KV layout
  -> delete temporary L4 artifacts for that flow
```

`offline_encode_ms` is recorded separately and is not part of
`online_restore_total_ms`. This models prefix reuse and other at-rest use cases
where compression happens before an online cache hit. The raw GPU baseline also
copies into fresh output tensors; it is never treated as a zero-cost pointer alias.
For every tier, target GPU tensors are allocated before the online timer starts;
the compressed path passes those exact targets to `tensors_decompress_merge`.
Consequently, `online_restore_total_ms` compares source fetch and restoration,
not unequal output-allocation behavior.

Without `--run-id`, direct runs write to a stable per-configuration directory
and a repeated run overwrites those files:

```text
<workspace>/BM_results/pythonAPI/kvcache/results/<model_name>/kvchunk<chunk_tokens>/
  bftc_kvcache_runs.csv
  bftc_kvcache_summary.json
  bftc_kvcache_meta.json
```

`run_kvcache_matrix.sh` always passes its timestamped run ID, so matrix results
are isolated under `.../<model_name>/kvchunk<chunk_tokens>/runs/<run_id>/`.
Passing `--run-id NAME` directly uses the same rule.

The dataset is fixed to LongBench-v2 and loaded from:

```text
<workspace>/dataset/THUDM/LongBench-v2/
```

Basic example:

```bash
cd <workspace>/benchmarks/pythonAPI

"$PYTHON_BIN" benchmark_kvcache.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --batched-codec-backends low_level \
  --execution-modes single_stream \
  --representations raw bftc \
  --tiers l1_gpu l2_cpu l4_ssd \
  --package-loader cpp_device cpp_device_pageable cpp_mmap
```

Useful sweep:

```bash
"$PYTHON_BIN" benchmark_kvcache.py \
  --model-name Qwen/Qwen3-4B-Instruct-2507 \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 32768 65536 \
  --batched-codec-backends high_level low_level \
  --execution-modes sequential single_stream \
  --representations raw bftc \
  --tiers l1_gpu l2_cpu l4_ssd \
  --package-loader cpp_device_pageable cpp_mmap
```

Important options:

- `--dataset-root`: parent dataset directory. LongBench-v2 is always resolved as `<dataset-root>/THUDM/LongBench-v2`; the script does not download datasets.
- `--context-tokens`: target prompt length used for KV generation. Default is `32768`.
- `--chunk-tokens`: logical KV slicing granularity before compression. Default is `256`.
- `--representations`: `raw`, `bftc`, or both. The default runs both. Raw is emitted once per `(sample, iteration, tier)` because it is algorithm-independent.
- `--tiers`: `l1_gpu`, `l2_cpu`, `l4_ssd`.
- `--package-loader`: L4 loader sweep, one or more of `cpp_device`, `cpp_device_pageable`, `cpp_mmap`. Default is `cpp_mmap`.
- `--workspace-reuse`: defaults to `1`.
- `--batched-codec-backends`: codec API/backend dimension: `high_level` or `low_level`.
- `--execution-modes`: scheduler execution dimension: `sequential`, `single_stream`, or `multi_stream`.
- `--generate-report`: defaults to `0`. Enable it only for diagnostic runs that need BFTC internal report fields. Package loader/save I/O metrics are automatically enabled with `collect_io_metrics=generate_report`.
- `--verify`: defaults to `0`. Set to `1` to compare restored KV tensors against the generated raw KV tensors after timing, including dtype, shape, stride, storage offset, and values.

With reports enabled, the KV run CSV includes stable package-assembly and
codec-finalize timings plus compression/decompression planner batch, scratch,
and OOM-retry summaries. These fields remain `null` when reports are disabled,
so the default performance path does not pay their collection cost.

The benchmark records model forward time separately as `materialize_forward_ms`. The primary online metric is `online_restore_total_ms` (also retained as `fetch_ready_ms` for compatibility). It includes source fetch plus raw layout copy or decompression-merge, but excludes `offline_encode_ms`.

When both representations are enabled, the summary reports
`mean_paired_raw_over_bftc_online_speedup` for each compressed
configuration by pairing the same KV sample, iteration, and tier.

Raw KV tensors are saved to temporary `.safetensors` files after materialization, then loaded per measured flow and deleted automatically when the benchmark exits. The model remains resident on GPU for the whole benchmark of that model, which better matches a live serving process.

Default full sweep:

```bash
bash run_kvcache_matrix.sh
```

This sweeps `Qwen/Qwen3-4B-Instruct-2507`, LongBench-v2 32K KV generation, `chunk_tokens=128 256`, a matched raw baseline plus all BFTC algorithms, chunk sizes `16384 32768 65536`, LOW_LEVEL backend, `sequential` and `single_stream`, and the L0/L1/L2/L4 restore paths. L3 is intentionally excluded because no physical remote-memory path is measured in this benchmark. Logs are written under:

```text
<workspace>/BM_results/pythonAPI/kvcache/logs/<run_id>/
```

## TLR Entropy Characterization

This is a small representation experiment, not a performance benchmark. It
reads native checkpoint weights, generates real KV cache with the same
LongBench-v2 prompts under the requested floating-point precisions, reproduces
BFTC's exact byte split, verifies bit-exact reconstruction, and reports
pooled byte-wise Shannon entropy. It does not call nvCOMP or create a package.

```bash
"$PYTHON_BIN" benchmark_tlr_entropy.py \
  --model-name Qwen/Qwen3-1.7B \
  --context-tokens 4096 \
  --sample-limit 3 \
  --kv-precisions bf16 fp16 fp32 \
  --gpu 0
```

The script loads one KV precision at a time and releases the model before the
next precision. Native checkpoint tensors are never cast to manufacture
FP16/FP32 weight statistics. Before model loading, the script validates the
safetensors index against the available shard headers; an inconsistent index is
replaced only inside a temporary linked checkpoint view, leaving the source
model directory unchanged. Results are isolated under:

```text
<workspace>/BM_results/pythonAPI/tlr_entropy/results/<model_name>/runs/<timestamp>/
  tlr_entropy.csv
  tlr_entropy_summary.json
  tlr_entropy_meta.json
```

The reported split follows metadata version 5: `BF16=1+1` and `FP32=1+3`
bytes per element, `FP16=5+11` bytes per eight elements, `FP8 E5M2=5+3`
bytes per eight elements, and `FP8 E4M3FN=1+1` bytes per two elements.
Tail fields are tightly packed, with zero padding only in their final byte.
Entropy is measured over the resulting packed bytes, not over unpacked
exponent symbols; older FP16 entropy results therefore use a different layout.
`sm_lane*` diagnostics are populated only for BF16/FP32, whose SM fields have
whole-byte element lanes. Native FP8 checkpoint tensors are accepted by the
weight and entropy readers. KV generation still uses BF16/FP16/FP32 model
compute dtypes; core FP8 storage support does not enable FP8 model execution.

## Notes

- Raw GPU is reported as `logical_level=l0_gpu`; a BFTC package resident in GPU memory is `logical_level=l1_gpu`.
- L2 means the selected raw or compressed representation is resident in local CPU DRAM.
- L4 uses a temporary single-file representation: `.bftc` plus the selected C++ package loader for BFTC, and a matched `.bftcraw` mmap container for raw tensors.
- The weight benchmark intentionally deletes its temporary `.bftc` package after each flow.
