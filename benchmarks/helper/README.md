# Benchmark Helper Scripts

This folder contains preparation helpers used by the PythonAPI and E2E benchmark suites. Run commands from this directory:

```bash
cd <workspace>/benchmarks/helper
```

Relative path arguments are resolved from `<workspace>/`.

## Files

- `prepare_e2e_datasets.sh`: download local datasets used by the LMCache E2E benchmarks.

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

If a dataset directory already exists and is non-empty, or the ShareGPT JSON file already exists, the script prints a `Skipping ...` message and does not call `huggingface-cli download` for that item.

KV-cache generation is now handled in memory by `benchmarks/pythonAPI/benchmark_kvcache.py`; it does not save KV safetensors or a KV manifest.
