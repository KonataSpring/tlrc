# tensor_nvcomp PythonAPI Benchmarks

This folder contains benchmarks that call the public `tensor_nvcomp` Python API directly. Run commands from this directory:

```bash
cd <workspace>/benchmarks/pythonAPI
```

Relative paths passed on the command line are resolved from `<workspace>/`. Models are expected under `<workspace>/model`.

## Files

- `benchmark_weight.py`: integrated weight package benchmark. It compresses model weights, writes a temporary package, loads it back, restores the requested scope, records timings, then deletes the temporary package for that flow.
- `benchmark_kvcache.py`: integrated KV-cache package benchmark. It generates real KV cache from a local model and LongBench-v2, compresses it, places it in L1/L2/L3/L4 stand-ins, restores it, records timings, then deletes the temporary package file for that flow.
- `benchmark_common.py`: shared codec, scheduler, report, and model-tensor helpers used by the benchmark entry points.
- `benchmark_paths.py`: shared path and token-sanitizing helpers used by both weight and KV-cache benchmarks.
- `run_weight_matrix.sh`: convenience sweep for the weight benchmark with per-run logs.
- `run_kvcache_matrix.sh`: convenience sweep for the KV-cache benchmark with per-run logs.

## Weight Package Benchmark

The new weight benchmark is a single integrated flow:

```text
model tensors
  -> tensors_split_compress
  -> temporary single-file .tnvc package
  -> tensor_nvcomp package loader
  -> tensors_decompress_merge for single layer / selected layers / full model
  -> delete temporary package file
```

Output is written to a stable per-configuration directory (re-running the same
model + scope overwrites the same files):

```text
<workspace>/benchmarks/pythonAPI/results/tensor_nvcomp_weight/<model_name>/<scope>/
  tensor_nvcomp_weight_runs.csv
  tensor_nvcomp_weight_summary.json
  tensor_nvcomp_weight_meta.json
```

For example, `run_weight_matrix.sh` writes
`.../Qwen/Qwen3-4B-Instruct-2507/single_layer/` and
`.../Qwen/Qwen3-4B-Instruct-2507/full_model/`. Optional `--run-id` still
creates `.../<model_name>/<scope>/runs/NAME/` when invoking `benchmark_weight.py`
directly.

Basic example:

```bash
python benchmark_weight.py \
  --model-name Qwen/Qwen3-1.7B \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --batched-codec-backends low_level \
  --execution-modes single_stream \
  --scope single_layer \
  --layer-name model.layers.0
```

Useful sweeps:

```bash
python benchmark_weight.py \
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
- `--algorithms`: `ans`, `bitcomp`, `cascaded`, `gdeflate`, `deflate`, `lz4`, `snappy`, `zstd`.
- `--chunk-size`: one or more nvCOMP chunk sizes in bytes.
- `--batched-codec-backends`: codec API/backend dimension: `high_level` or `low_level`.
- `--execution-modes`: scheduler execution dimension: `sequential`, `single_stream`, or `multi_stream`.
- `--scope`: `single_layer`, `layer_window`, `all_layers`, or `full_model`.
- `--package-loader`: `cpp_device`, `cpp_device_pageable`, or `cpp_mmap`. Weight and KV-cache benchmarks default to `cpp_mmap`.
- `--workspace-reuse`: defaults to `1` for the weight and KV-cache benchmarks.
- `--generate-report`: defaults to `0`. Enable it only for diagnostic runs that need tensor_nvcomp internal report fields. Package loader/save I/O metrics are automatically enabled with `collect_io_metrics=generate_report`.
- `--verify`: defaults to `0`. Set to `1` to compare restored tensors with raw model tensors after timing.

The temporary package file is deleted after each measured flow, not at the end of the whole benchmark.

Default full sweep:

```bash
bash run_weight_matrix.sh
```

This sweeps `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B-Instruct-2507`, all tensor_nvcomp algorithms, chunk sizes `16384 32768 65536`, LOW_LEVEL backend, `sequential` and `single_stream`, plus `single_layer` (`model.layers.0`) and `full_model` restore scopes. Logs are written under:

```text
<workspace>/benchmarks/pythonAPI/logs/tensor_nvcomp_weight/<run_id>/
```

## KV-Cache Package Benchmark

The KV-cache benchmark is a LongBench-v2-only integrated flow:

```text
local LongBench-v2 prompt
  -> model forward with use_cache=True
  -> materialized 32K-token KV tensors
  -> temporary raw KV safetensors on disk
  -> per-flow raw KV load/H2D setup
  -> tensors_split_compress
  -> place compressed package in L1 GPU / L2 CPU / L3 localhost TCP / L4 temporary files
  -> fetch package from that tier
  -> tensors_decompress_merge
  -> delete temporary L4 files for that flow
```

Output is written to a stable per-configuration directory (re-running the same
model + chunk_tokens overwrites the same files):

```text
<workspace>/benchmarks/pythonAPI/results/tensor_nvcomp_kvcache/<model_name>/kvchunk<chunk_tokens>/
  tensor_nvcomp_kvcache_runs.csv
  tensor_nvcomp_kvcache_summary.json
  tensor_nvcomp_kvcache_meta.json
```

For example, `run_kvcache_matrix.sh` writes
`.../Qwen/Qwen3-4B-Instruct-2507/kvchunk128/` and
`.../Qwen/Qwen3-4B-Instruct-2507/kvchunk256/`. Optional `--run-id` still
creates `.../<model_name>/kvchunk<chunk_tokens>/runs/NAME/` when invoking `benchmark_kvcache.py`
directly.

The dataset is fixed to LongBench-v2 and loaded from:

```text
<workspace>/dataset/THUDM/LongBench-v2/
```

Basic example:

```bash
cd <workspace>/benchmarks/pythonAPI

python benchmark_kvcache.py \
  --model-name Qwen/Qwen3-1.7B \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 65536 \
  --batched-codec-backends low_level \
  --execution-modes single_stream \
  --tiers l1_gpu l2_cpu l3_remote_cpu l4_ssd \
  --limit-bandwidth-gbs 3.125 12.5 25 50 100 \
  --package-loader cpp_device cpp_device_pageable cpp_mmap
```

Useful sweep:

```bash
python benchmark_kvcache.py \
  --model-name Qwen/Qwen3-1.7B \
  --context-tokens 32768 \
  --sample-limit 1 \
  --iters 3 \
  --algorithms ans bitcomp zstd \
  --chunk-size 32768 65536 \
  --batched-codec-backends high_level low_level \
  --execution-modes sequential single_stream \
  --tiers l1_gpu l2_cpu l3_remote_cpu l4_ssd \
  --limit-bandwidth-gbs 3.125 12.5 25 50 100 \
  --package-loader cpp_device_pageable cpp_mmap
```

Important options:

- `--dataset-root`: parent dataset directory. LongBench-v2 is always resolved as `<dataset-root>/THUDM/LongBench-v2`; the script does not download datasets.
- `--context-tokens`: target prompt length used for KV generation. Default is `32768`.
- `--chunk-tokens`: logical KV slicing granularity before compression. Default is `256`.
- `--tiers`: `l1_gpu`, `l2_cpu`, `l3_remote_cpu`, `l4_ssd`.
- `--limit-bandwidth-gbs`: optional localhost TCP bandwidth caps for L3 remote CPU memory simulation.
- `--package-loader`: L4 loader sweep, one or more of `cpp_device`, `cpp_device_pageable`, `cpp_mmap`. Default is `cpp_mmap`.
- `--workspace-reuse`: defaults to `1`.
- `--batched-codec-backends`: codec API/backend dimension: `high_level` or `low_level`.
- `--execution-modes`: scheduler execution dimension: `sequential`, `single_stream`, or `multi_stream`.
- `--generate-report`: defaults to `0`. Enable it only for diagnostic runs that need tensor_nvcomp internal report fields. Package loader/save I/O metrics are automatically enabled with `collect_io_metrics=generate_report`.
- `--verify`: defaults to `0`. Set to `1` to compare restored KV tensors against the generated raw KV tensors.

The benchmark records model forward time separately as `materialize_forward_ms`. Store/fetch timings start after the raw KV tensors have already been generated.

Raw KV tensors are saved to temporary `.safetensors` files after materialization, then loaded per measured flow and deleted automatically when the benchmark exits. The model remains resident on GPU for the whole benchmark of that model, which better matches a live serving process.

Default full sweep:

```bash
bash run_kvcache_matrix.sh
```

This sweeps `Qwen/Qwen3-4B-Instruct-2507`, LongBench-v2 32K KV generation, `chunk_tokens=128 256`, all tensor_nvcomp algorithms, chunk sizes `16384 32768 65536`, LOW_LEVEL backend, `sequential` and `single_stream`, and L3 bandwidth caps `3.125 12.5 25 50` GB/s. Logs are written under:

```text
<workspace>/benchmarks/pythonAPI/logs/tensor_nvcomp_kvcache/<run_id>/
```

## Notes

- L1 means compressed package resident in GPU memory.
- L2 means compressed package resident in local CPU DRAM.
- L3 means compressed package served through localhost TCP as a remote CPU memory stand-in.
- L4 means the compressed package is written to a temporary `.tnvc` file, loaded by the C++ package loader, then deleted after the flow.
- The weight benchmark intentionally deletes its temporary `.tnvc` package after each flow.
