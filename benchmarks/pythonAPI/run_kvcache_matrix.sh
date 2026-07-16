#!/usr/bin/env bash
# Sweep raw and TensorCuComp KV-cache restore paths for Qwen/Qwen3-4B-Instruct-2507.

set -Eeuo pipefail

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd "$SCRIPT_DIR/../.." && pwd)
cd "$SCRIPT_DIR"

VLLM_VENV=${VLLM_VENV:-/opt/venvs/vllm}
PYTHON_BIN=${PYTHON_BIN:-${VLLM_PYTHON:-"$VLLM_VENV/bin/python"}}
MODEL_NAME=${MODEL_NAME:-"Qwen/Qwen3-4B-Instruct-2507"}
CONTEXT_TOKENS=${CONTEXT_TOKENS:-32768}
SAMPLE_LIMIT=${SAMPLE_LIMIT:-1}
ITERS=${ITERS:-10}
CHUNK_TOKENS_LIST=${CHUNK_TOKENS_LIST:-"128 256"}
ALGORITHMS=${ALGORITHMS:-"ans bitcomp cascaded gdeflate deflate lz4 snappy zstd"}
CHUNK_SIZES=${CHUNK_SIZES:-"16384 32768 65536"}
BATCHED_CODEC_BACKENDS=${BATCHED_CODEC_BACKENDS:-"low_level"}
EXECUTION_MODES=${EXECUTION_MODES:-"sequential single_stream"}
TIERS=${TIERS:-"l1_gpu l2_cpu l4_ssd"}
REPRESENTATIONS=${REPRESENTATIONS:-"raw tensor_cucomp"}
PACKAGE_LOADER=${PACKAGE_LOADER:-"cpp_mmap"}
WORKSPACE_REUSE=${WORKSPACE_REUSE:-1}
GENERATE_REPORT=${GENERATE_REPORT:-0}
VERIFY=${VERIFY:-0}
GPU=${GPU:-0}
RUN_ID_ROOT=${RUN_ID_ROOT:-"$(date +%Y%m%d-%H%M%S)_kvcache"}
BM_RESULTS_ROOT=${BM_RESULTS_ROOT:-"$PROJECT_ROOT/BM_results"}
if [[ "$BM_RESULTS_ROOT" != /* ]]; then
  BM_RESULTS_ROOT="$PROJECT_ROOT/$BM_RESULTS_ROOT"
fi
LOG_ROOT=${LOG_ROOT:-"$BM_RESULTS_ROOT/pythonAPI/kvcache/logs/$RUN_ID_ROOT"}
if [[ "$LOG_ROOT" != /* ]]; then
  LOG_ROOT="$PROJECT_ROOT/$LOG_ROOT"
fi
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
model_token=$(sanitize_token "$MODEL_NAME")

for chunk_tokens in $CHUNK_TOKENS_LIST; do
  results_dir="$BM_RESULTS_ROOT/pythonAPI/kvcache/results/${MODEL_NAME}/kvchunk${chunk_tokens}"
  log_file="$LOG_ROOT/${model_token}_kvchunk${chunk_tokens}.log"
  cmd=(
    "$PYTHON_BIN" benchmark_kvcache.py
    --model-name "$MODEL_NAME"
    --context-tokens "$CONTEXT_TOKENS"
    --sample-limit "$SAMPLE_LIMIT"
    --iters "$ITERS"
    --chunk-tokens "$chunk_tokens"
    --algorithms $ALGORITHMS
    --chunk-size $CHUNK_SIZES
    --batched-codec-backends $BATCHED_CODEC_BACKENDS
    --execution-modes $EXECUTION_MODES
    --representations $REPRESENTATIONS
    --tiers $TIERS
    --package-loader "$PACKAGE_LOADER"
    --workspace-reuse "$WORKSPACE_REUSE"
    --generate-report "$GENERATE_REPORT"
    --verify "$VERIFY"
    --gpu "$GPU"
    --results-dir "$results_dir"
    --run-id "$RUN_ID_ROOT"
  )

  echo "[kvcache] model=$MODEL_NAME chunk_tokens=$chunk_tokens results_dir=$results_dir/runs/$RUN_ID_ROOT"
  if ! run_logged "$log_file" "${cmd[@]}"; then
    failures+=("$MODEL_NAME:chunk_tokens=$chunk_tokens")
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      break
    fi
  fi
done

if (( ${#failures[@]} > 0 )); then
  failure_file="$LOG_ROOT/failures.txt"
  printf '%s\n' "${failures[@]}" > "$failure_file"
  echo "Completed with failures. See $failure_file" >&2
  exit 1
fi

echo "Completed KV-cache matrix. Results: $BM_RESULTS_ROOT/pythonAPI/kvcache/results"
echo "Logs: $LOG_ROOT"
