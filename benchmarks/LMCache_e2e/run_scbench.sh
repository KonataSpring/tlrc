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
L1_SIZE_GB_LIST=${L1_SIZE_GB_LIST:-"16 32 48"}
ITERS=${ITERS:-5}
SAMPLE_LIMIT=${SAMPLE_LIMIT:-8}
SCBENCH_SAMPLES_PER_CONFIG=${SCBENCH_SAMPLES_PER_CONFIG:-1}
TOKEN_PAIRS=${TOKEN_PAIRS:-"(32768,256)"}
LDQA_DOCUMENT_LENGTH=${LDQA_DOCUMENT_LENGTH:-32768}
LDQA_QUERY_PER_DOCUMENT=${LDQA_QUERY_PER_DOCUMENT:-2}
LDQA_MAX_QUERIES_PER_DOCUMENT=${LDQA_MAX_QUERIES_PER_DOCUMENT:-6}
LDQA_QUESTION_TOKEN_RESERVE=${LDQA_QUESTION_TOKEN_RESERVE:-512}
REQUEST_CONCURRENCY=${REQUEST_CONCURRENCY:-3}
SCENARIOS=${SCENARIOS:-"baseline tensor_cucomp"}
RUN_ID_PREFIX=${RUN_ID_PREFIX:-$(date +%Y%m%d-%H%M%S)_long-doc-qa_scbench}

for engine in $ENGINES; do
  case "$engine" in
    vllm) benchmark_script="benchmark_vllm_lmcache_tensor_cucomp.py" ;;
    sglang) benchmark_script="benchmark_sglang_lmcache_tensor_cucomp.py" ;;
    *) echo "Unsupported engine: $engine" >&2; exit 2 ;;
  esac
  engine_python_cmd "$engine"
  for l1_size_gb in $L1_SIZE_GB_LIST; do
    run_id="${RUN_ID_PREFIX}_${engine}_l1-${l1_size_gb}g"
    echo "=== long-doc-qa_scbench engine=$engine l1=${l1_size_gb}GB run_id=$run_id ==="
    # shellcheck disable=SC2086
    "${ENGINE_PYTHON_CMD[@]}" "$benchmark_script" \
      --model-name "$MODEL_NAME" \
      --workload long-doc-qa \
      --data-source scbench \
      --sample-limit "$SAMPLE_LIMIT" \
      --scbench-samples-per-config "$SCBENCH_SAMPLES_PER_CONFIG" \
      --ldqa-document-length "$LDQA_DOCUMENT_LENGTH" \
      --ldqa-question-token-reserve "$LDQA_QUESTION_TOKEN_RESERVE" \
      --ldqa-query-per-document "$LDQA_QUERY_PER_DOCUMENT" \
      --ldqa-max-queries-per-document "$LDQA_MAX_QUERIES_PER_DOCUMENT" \
      --ldqa-shuffle-policy tile \
      --iters "$ITERS" \
      --request-concurrency "$REQUEST_CONCURRENCY" \
      --token-pairs $TOKEN_PAIRS \
      --lmcache-l1-size-gb "$l1_size_gb" \
      --run-id "$run_id" \
      --scenarios $SCENARIOS \
      "$@"
  done
done
