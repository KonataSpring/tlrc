#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd "$SCRIPT_DIR/../.." && pwd)
DATASET_ROOT=${DATASET_ROOT:-$PROJECT_ROOT/dataset}
if [[ "$DATASET_ROOT" != /* ]]; then
  DATASET_ROOT="$PROJECT_ROOT/$DATASET_ROOT"
fi
mkdir -p "$DATASET_ROOT"

download_hf_dataset() {
  local repo="$1"
  local out="$DATASET_ROOT/$repo"
  if [[ -d "$out" ]] && find "$out" -mindepth 1 -print -quit | grep -q .; then
    echo "Skipping $repo; existing dataset directory found: $out"
    return
  fi
  echo "Downloading $repo -> $out"
  huggingface-cli download "$repo" --repo-type dataset --local-dir "$out"
}

download_hf_dataset_file() {
  local repo="$1"
  local filename="$2"
  local local_dir="$DATASET_ROOT/$repo"
  local out="$local_dir/$filename"
  if [[ -f "$out" ]]; then
    echo "Skipping $repo/$filename; existing file found: $out"
    return
  fi
  echo "Downloading $repo/$filename -> $out"
  huggingface-cli download "$repo" "$filename" --repo-type dataset --local-dir "$local_dir"
}

# Main real shared-context dataset.
download_hf_dataset "microsoft/SCBench"

# Supplementary real long-context dataset.
download_hf_dataset "THUDM/LongBench-v2"

# Real multi-session chat dataset. This is the same ShareGPT file referenced
# by vLLM's benchmark docs and SGLang's built-in ShareGPT benchmark loader.
download_hf_dataset_file \
  "anon8231489123/ShareGPT_Vicuna_unfiltered" \
  "ShareGPT_V3_unfiltered_cleaned_split.json"

cat <<EOF

Datasets prepared under:
  $DATASET_ROOT

ShareGPT path:
  $DATASET_ROOT/anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json

You can still pass an explicit alternative with:
  --dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json

The ShareGPT adapter accepts the common shape:
  [{"id": ..., "conversations": [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}, ...]}, ...]
EOF
