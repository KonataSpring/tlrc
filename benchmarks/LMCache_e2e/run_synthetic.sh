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
L1_SIZE_GB_LIST=${L1_SIZE_GB_LIST:-"8 12 20 32 48 64"}
TOKENS_PER_GB_KVCACHE=${TOKENS_PER_GB_KVCACHE:?set TOKENS_PER_GB_KVCACHE for your model, e.g. from LMCache bench config/status}
ITERS=${ITERS:-5}
TOKEN_PAIRS=${TOKEN_PAIRS:-"(32768,256)"}
LDQA_DOCUMENT_LENGTH=${LDQA_DOCUMENT_LENGTH:-10000}
LDQA_QUERY_PER_DOCUMENT=${LDQA_QUERY_PER_DOCUMENT:-2}
LDQA_SHUFFLE_POLICY=${LDQA_SHUFFLE_POLICY:-tile}
REQUEST_CONCURRENCY=${REQUEST_CONCURRENCY:-3}
SCENARIOS=${SCENARIOS:-"baseline tensor_cucomp"}
RUN_ID_PREFIX=${RUN_ID_PREFIX:-$(date +%Y%m%d-%H%M%S)_long-doc-qa_synthetic}

for engine in $ENGINES; do
  case "$engine" in
    vllm) benchmark_script="benchmark_vllm_lmcache_tensor_cucomp.py" ;;
    sglang) benchmark_script="benchmark_sglang_lmcache_tensor_cucomp.py" ;;
    *) echo "Unsupported engine: $engine" >&2; exit 2 ;;
  esac
  engine_python_cmd "$engine"
  for l1_size_gb in $L1_SIZE_GB_LIST; do
    run_id="${RUN_ID_PREFIX}_${engine}_l1-${l1_size_gb}g"
    echo "=== long-doc-qa_synthetic engine=$engine l1=${l1_size_gb}GB run_id=$run_id ==="
    # shellcheck disable=SC2086
    "${ENGINE_PYTHON_CMD[@]}" "$benchmark_script" \
      --model-name "$MODEL_NAME" \
      --workload long-doc-qa \
      --data-source synthetic \
      --tokens-per-gb-kvcache "$TOKENS_PER_GB_KVCACHE" \
      --ldqa-document-length "$LDQA_DOCUMENT_LENGTH" \
      --ldqa-query-per-document "$LDQA_QUERY_PER_DOCUMENT" \
      --ldqa-shuffle-policy "$LDQA_SHUFFLE_POLICY" \
      --iters "$ITERS" \
      --request-concurrency "$REQUEST_CONCURRENCY" \
      --token-pairs $TOKEN_PAIRS \
      --lmcache-l1-size-gb "$l1_size_gb" \
      --run-id "$run_id" \
      --scenarios $SCENARIOS \
      "$@"
  done
done
