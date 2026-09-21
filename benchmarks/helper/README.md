# Benchmark Helper Scripts

This folder contains preparation helpers used by the PythonAPI and E2E benchmark suites. Run commands from this directory:

```bash
cd <workspace>/benchmarks/helper
```

Relative path arguments are resolved from `<workspace>/`.

## Files

- `prepare_e2e_datasets.sh`: download local datasets used by the LMCache E2E benchmarks.
- `prepare_e2e_samples.py`: CPU-only, tokenizer-aware selection of fixed E2E documents/conversations.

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
/opt/venvs/vllm/bin/python benchmarks/helper/prepare_e2e_samples.py
```

This performs tokenization and dataset processing only. It does not load model
weights, initialize CUDA, prefill, decode or run performance measurements.
A CPU-only environment needs transformers, tokenizers, datasets, jinja2,
sentencepiece and protobuf. Prefer matching the serving tokenizer versions.
Use --models and --sources to prepare a subset; --config selects another matrix.

Fixed files are written under:

```text
BM_results/e2e_inputs_long/<org>/<model>/scbench.json
BM_results/e2e_inputs_long/<org>/<model>/longbench.json
BM_results/e2e_inputs_long/<org>/<model>/sharegpt.json
```

They contain source IDs/row indices, the actual prepared text or original
conversation, selection settings, tokenizer versions, and per-request lengths.
Valid existing files are reused. Incompatible settings fail instead of silently
overwriting a list; use a different source_manifest_root in the config for a new
selection. Copy this folder to the server along with the datasets. The default
matrix requires these files before launching real-data experiments; direct
runners may omit --source-manifest for an isolated diagnostic.

Both preparation and E2E manifest loading require an exact tokenizer/template
fingerprint match, in addition to tokenizer class and selection settings. The
fingerprint covers the class name and bytes of tokenizer.json,
tokenizer_config.json, chat_template.jinja, special_tokens_map.json,
tokenizer.model, vocab.json and merges.txt when present. Missing or mismatched
fingerprints fail before serving, even if request token counts happen to match.
Synchronize these assets across machines, or regenerate into a new configured
source_manifest_root. Do not overwrite a stored fingerprint to bypass the check.
Existing matching fingerprints remain valid; the digest format is unchanged.

SCBench selects one shortest original body from each of its 12 task
types, for 12 records. Model-specific token lengths determine the ranking;
quotas cannot be borrowed from another task. LongBench-v2 selects eight original bodies nearest 100K (102,400)
tokens. Fill and every question must fit the total 128K (131,072) window after
reserving 256 output and 16 safety tokens. Only an over-budget selected SCBench
record is prefix-cropped, to at most 100K (102,400) body tokens; the questions,
options and chat template remain intact. Ranking uses the original body length,
not its cropped length. Fitting records are unchanged, and fill/reuse share the
same prepared body. LongBench remains original-only. The config key
scbench_overflow_body_tokens controls the crop target; 0 rejects overflow.
Cropping may remove answer evidence, so these excerpts are for storage-system
measurements, not official full-document answer-accuracy evaluation.

ShareGPT ranks eligible complete records by final measured request length and
keeps the longest eight. Measure their last three user turns, using every
preceding original user/assistant pair as history. Replay reference answers,
not generated outputs, between turns. No record is padded, cycled or truncated;
the downloaded split records are not reconstructed into unsplit conversations.
Selection is fixed per tokenizer and reused across capacities, variants and
restarts. Missing IDs or insufficient eligible records cause an error.

Manifests report all actual templated request lengths and the derived engine
window: maximum prepared input + 256 + 16, bounded by 131,072. Identical tokenizer
assets and settings reuse the scan, but different templates are checked separately.

Synthetic workloads do not need fixed source files: their trace is generated
deterministically from the token budget and seed before serving starts, targeting
100K full input tokens with a 98K minimum while reserving every measured turn.

PythonAPI KV generation remains separate: full KV safetensors are temporary;
the explicitly requested small ablation export is retained.
