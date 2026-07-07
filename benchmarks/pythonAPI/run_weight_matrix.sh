#!/usr/bin/env bash
# Sweep tensor_cucomp weight package readiness for selected Qwen models.

set -Eeuo pipefail

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd "$SCRIPT_DIR/../.." && pwd)
cd "$SCRIPT_DIR"

PYTHON_BIN=${PYTHON_BIN:-python}
MODELS=${MODELS:-"Qwen/Qwen3-1.7B Qwen/Qwen3-4B-Instruct-2507"}
ALGORITHMS=${ALGORITHMS:-"ans bitcomp cascaded gdeflate deflate lz4 snappy zstd"}
ITERS=${ITERS:-10}
CHUNK_SIZES=${CHUNK_SIZES:-"16384 32768 65536"}
BATCHED_CODEC_BACKENDS=${BATCHED_CODEC_BACKENDS:-"low_level"}
EXECUTION_MODES=${EXECUTION_MODES:-"sequential single_stream"}
SCOPES=${SCOPES:-"single_layer full_model"}
SINGLE_LAYER_NAME=${SINGLE_LAYER_NAME:-"model.layers.0"}
PACKAGE_LOADER=${PACKAGE_LOADER:-"cpp_mmap"}
WORKSPACE_REUSE=${WORKSPACE_REUSE:-1}
GENERATE_REPORT=${GENERATE_REPORT:-0}
VERIFY=${VERIFY:-0}
GPU=${GPU:-0}
RUN_ID_ROOT=${RUN_ID_ROOT:-"$(date +%Y%m%d-%H%M%S)_weight"}
LOG_ROOT=${LOG_ROOT:-"$SCRIPT_DIR/logs/tensor_cucomp_weight/$RUN_ID_ROOT"}
CONTINUE_ON_ERROR=${CONTINUE_ON_ERROR:-1}
DRY_RUN=${DRY_RUN:-0}

mkdir -p "$LOG_ROOT"

sanitize_token() {
  local value="$1"
  value="${value//\//_}"
  value="${value// /_}"
  value="${value//:/_}"
  echo "$value"
}

run_logged() {
  local log_file="$1"
  shift
  echo "[$(date -Is)] $*" | tee "$log_file"
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  "$@" 2>&1 | tee -a "$log_file"
}

failures=()

for model_name in $MODELS; do
  model_token=$(sanitize_token "$model_name")
  for scope in $SCOPES; do
    # Stable per-(model, scope) directory: re-running the same matrix cell overwrites it.
    results_dir="$SCRIPT_DIR/results/tensor_cucomp_weight/${model_name}/${scope}"
    log_file="$LOG_ROOT/${model_token}_${scope}.log"
    cmd=(
      "$PYTHON_BIN" benchmark_weight.py
      --model-name "$model_name"
      --iters "$ITERS"
      --algorithms $ALGORITHMS
      --chunk-size $CHUNK_SIZES
      --batched-codec-backends $BATCHED_CODEC_BACKENDS
      --execution-modes $EXECUTION_MODES
      --package-loader "$PACKAGE_LOADER"
      --workspace-reuse "$WORKSPACE_REUSE"
      --generate-report "$GENERATE_REPORT"
      --verify "$VERIFY"
      --gpu "$GPU"
      --results-dir "$results_dir"
      --scope "$scope"
    )
    if [[ "$scope" == "single_layer" ]]; then
      cmd+=(--layer-name "$SINGLE_LAYER_NAME")
    fi

    echo "[weight] model=$model_name scope=$scope results_dir=$results_dir"
    if ! run_logged "$log_file" "${cmd[@]}"; then
      failures+=("$model_name:$scope")
      if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
        break 2
      fi
    fi
  done
done

if (( ${#failures[@]} > 0 )); then
  failure_file="$LOG_ROOT/failures.txt"
  printf '%s\n' "${failures[@]}" > "$failure_file"
  echo "Completed with failures. See $failure_file" >&2
  exit 1
fi

echo "Completed weight matrix. Logs: $LOG_ROOT"
