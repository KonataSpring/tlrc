#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

VLLM_CONDA_ENV=${VLLM_CONDA_ENV:-vllm}
SGLANG_CONDA_ENV=${SGLANG_CONDA_ENV:-sglang}

engine_python_cmd() {
  local engine="$1"
  ENGINE_PYTHON_CMD=()
  case "$engine" in
    vllm)
      ENGINE_PYTHON_CMD=(conda run --no-capture-output -n "$VLLM_CONDA_ENV" python)
      ;;
    sglang)
      ENGINE_PYTHON_CMD=(conda run --no-capture-output -n "$SGLANG_CONDA_ENV" python)
      ;;
    *)
      echo "Unsupported engine: $engine" >&2
      return 2
      ;;
  esac
}

MODEL_NAME=${MODEL_NAME:-Qwen/Qwen3-4B-Instruct-2507}
ENGINES=${ENGINES:-"vllm sglang"}
L1_SIZE_GB_LIST=${L1_SIZE_GB_LIST:-"8 12 20"}
MRC_SESSION_COUNTS=${MRC_SESSION_COUNTS:-"4 8 16"}
MRC_SCHEDULE_POLICY=${MRC_SCHEDULE_POLICY:-round_robin}
ITERS=${ITERS:-3}
MRC_ROUNDS=${MRC_ROUNDS:-3}
MRC_PREFILL_TURNS=${MRC_PREFILL_TURNS:-1}
TOKEN_PAIRS=${TOKEN_PAIRS:-"(16384,256)"}
REQUEST_CONCURRENCY=${REQUEST_CONCURRENCY:-4}
SCENARIOS=${SCENARIOS:-"baseline tensor_cucomp"}
RUN_ID_PREFIX=${RUN_ID_PREFIX:-$(date +%Y%m%d-%H%M%S)_multi-round-chat_sharegpt}
DATASET_PATH_ARG=()
if [[ -n "${DATASET_PATH:-}" ]]; then
  DATASET_PATH_ARG=(--dataset-path "$DATASET_PATH")
fi

for engine in $ENGINES; do
  case "$engine" in
    vllm) benchmark_script="benchmark_vllm_lmcache_tensor_cucomp.py" ;;
    sglang) benchmark_script="benchmark_sglang_lmcache_tensor_cucomp.py" ;;
    *) echo "Unsupported engine: $engine" >&2; exit 2 ;;
  esac
  engine_python_cmd "$engine"
  for l1_size_gb in $L1_SIZE_GB_LIST; do
    for sessions in $MRC_SESSION_COUNTS; do
      run_id="${RUN_ID_PREFIX}_${engine}_l1-${l1_size_gb}g_sessions-${sessions}_${MRC_SCHEDULE_POLICY}"
      echo "=== multi-round-chat_sharegpt engine=$engine l1=${l1_size_gb}GB sessions=$sessions run_id=$run_id ==="
      # shellcheck disable=SC2086
      "${ENGINE_PYTHON_CMD[@]}" "$benchmark_script" \
        --model-name "$MODEL_NAME" \
        --workload multi-round-chat \
        --data-source sharegpt \
        "${DATASET_PATH_ARG[@]}" \
        --mrc-session-count "$sessions" \
        --mrc-rounds "$MRC_ROUNDS" \
        --mrc-prefill-turns "$MRC_PREFILL_TURNS" \
        --mrc-schedule-policy "$MRC_SCHEDULE_POLICY" \
        --iters "$ITERS" \
        --request-concurrency "$REQUEST_CONCURRENCY" \
        --token-pairs $TOKEN_PAIRS \
        --lmcache-l1-size-gb "$l1_size_gb" \
        --run-id "$run_id" \
        --scenarios $SCENARIOS \
        "$@"
    done
  done
done
