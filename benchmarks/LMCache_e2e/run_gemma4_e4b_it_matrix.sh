#!/usr/bin/env bash
# Supplementary experiment matrix for google/gemma-4-E4B-it.
#
# Matrix structure matches run_qwen3_4b_2507_matrix.sh (stages, L1 sweeps,
# session/policy grids, retain sweep). Serving defaults are Gemma-specific:
# vLLM-only, BF16 weights/KV, lower request concurrency, and a hybrid-attention
# tokens/GiB estimate derived from the HuggingFace text_config.
#
# Stages:
#   long-doc-qa_synthetic        LMCache-style controlled shared-prefix long-doc-qa
#   multi-round-chat_synthetic   LMCache-style controlled stateful multi-round-chat
#   long-doc-qa_scbench          real shared-context long-doc-qa workload
#   long-doc-qa_longbenchv2      supplementary LongBench-v2 long-context workload
#   multi-round-chat_sharegpt    real multi-session chat workload
#
# Typical dry run:
#   DRY_RUN=1 ENGINES="vllm" ./run_gemma4_e4b_it_matrix.sh
# Typical full run (48GB-class GPU):
#   CUDA_VISIBLE_DEVICES=0 GPU_MEMORY_UTILIZATION=0.85 ./run_gemma4_e4b_it_matrix.sh
# Run only selected dataset stages (default: all stages):
#   STAGES="scbench longbenchv2" ENGINES=vllm ./run_gemma4_e4b_it_matrix.sh

set -Eeuo pipefail

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd "$SCRIPT_DIR/../.." && pwd)
cd "$SCRIPT_DIR"

# ----------------------------- user knobs -----------------------------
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

engine_python_label() {
  local engine="$1"
  engine_python_cmd "$engine"
  printf '%q ' "${ENGINE_PYTHON_CMD[@]}"
}

MODEL_NAME=${MODEL_NAME:-google/gemma-4-E4B-it}
ENGINES=${ENGINES:-"vllm"}
# Empty STAGES runs every stage below. Override with space-separated stage names
# or short aliases (scbench, longbenchv2, sharegpt, ldqa_synthetic, mrc_synthetic).
STAGES=${STAGES:-}
SCENARIOS=${SCENARIOS:-"baseline tensor_cucomp"}
RUN_ID_ROOT=${RUN_ID_ROOT:-"$(date +%Y%m%d-%H%M%S)_gemma4_e4b_it"}
BM_RESULTS_ROOT=${BM_RESULTS_ROOT:-"$PROJECT_ROOT/BM_results"}
if [[ "$BM_RESULTS_ROOT" != /* ]]; then
  BM_RESULTS_ROOT="$PROJECT_ROOT/$BM_RESULTS_ROOT"
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-"$BM_RESULTS_ROOT/LMCache_e2e/matrices/gemma4_e4b_it/$RUN_ID_ROOT"}
LOG_ROOT=${LOG_ROOT:-"$OUTPUT_ROOT/logs"}
CONTINUE_ON_ERROR=${CONTINUE_ON_ERROR:-1}
DRY_RUN=${DRY_RUN:-0}
PYTHON_BIN=${PYTHON_BIN:-python}
if [[ "$OUTPUT_ROOT" != /* ]]; then
  OUTPUT_ROOT="$PROJECT_ROOT/$OUTPUT_ROOT"
fi
if [[ "$LOG_ROOT" != /* ]]; then
  LOG_ROOT="$PROJECT_ROOT/$LOG_ROOT"
fi

# Gemma 4 E4B is a multimodal model; the benchmark prompts are text-only.
# Force BF16 for the model, and on vLLM also force BF16 KV cache to avoid
# engine defaults such as fp8 KV.  SGLang support is allowed but not the
# default; it receives only --dtype bfloat16 by default.
GEMMA_FORCE_BF16=${GEMMA_FORCE_BF16:-1}
SERVER_EXTRA_ARGS=${SERVER_EXTRA_ARGS:-}
# google/gemma-4-E4B-it requires custom model code in many serving stacks.
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-1}

# Gemma-4-E4B-it text_config (HuggingFace) used only for synthetic working-set
# estimation.  The model is not a uniform dense decoder like Qwen3-4B:
#   - 42 layers: 35 sliding_attention (window 512) + 7 full_attention
#   - sliding: num_key_value_heads=2, head_dim=256
#   - global:  head_dim=512, K=V unified on global layers
#   - num_kv_shared_layers=18 → only 24 layers materialize unique KV
# TENSOR_PARALLEL_SIZE is forwarded to the serving engine.  Override
# TOKENS_PER_GB_KVCACHE directly if your measured LMCache bytes/token differs.
GEMMA_NUM_LAYERS=${GEMMA_NUM_LAYERS:-42}
GEMMA_NUM_KV_SHARED_LAYERS=${GEMMA_NUM_KV_SHARED_LAYERS:-18}
GEMMA_SLIDING_LAYERS=${GEMMA_SLIDING_LAYERS:-35}
GEMMA_GLOBAL_LAYERS=${GEMMA_GLOBAL_LAYERS:-7}
GEMMA_SLIDING_KV_HEADS=${GEMMA_SLIDING_KV_HEADS:-2}
GEMMA_GLOBAL_KV_HEADS=${GEMMA_GLOBAL_KV_HEADS:-2}
GEMMA_SLIDING_HEAD_DIM=${GEMMA_SLIDING_HEAD_DIM:-256}
GEMMA_GLOBAL_HEAD_DIM=${GEMMA_GLOBAL_HEAD_DIM:-512}
GEMMA_KV_DTYPE_BYTES=${GEMMA_KV_DTYPE_BYTES:-2}   # bf16/fp16 KV cache
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
TOKENS_PER_GB_KVCACHE=${TOKENS_PER_GB_KVCACHE:-$("$PYTHON_BIN" - <<PY
layers = int("$GEMMA_NUM_LAYERS")
kv_shared = int("$GEMMA_NUM_KV_SHARED_LAYERS")
sliding_layers = int("$GEMMA_SLIDING_LAYERS")
global_layers = int("$GEMMA_GLOBAL_LAYERS")
sliding_kv_heads = int("$GEMMA_SLIDING_KV_HEADS")
global_kv_heads = int("$GEMMA_GLOBAL_KV_HEADS")
sliding_head_dim = int("$GEMMA_SLIDING_HEAD_DIM")
global_head_dim = int("$GEMMA_GLOBAL_HEAD_DIM")
dtype_bytes = int("$GEMMA_KV_DTYPE_BYTES")
tp = max(1, int("$TENSOR_PARALLEL_SIZE"))
unique_layers = max(1, layers - kv_shared)
# Sliding layers keep separate K/V; global layers reuse K as V.
sliding_bytes = 2 * sliding_kv_heads * sliding_head_dim * dtype_bytes * sliding_layers
global_bytes = global_kv_heads * global_head_dim * dtype_bytes * global_layers
bytes_per_token = (sliding_bytes + global_bytes) * unique_layers / layers / tp
print(int((1024**3) / bytes_per_token))
PY
)}
TOKENS_PER_GB_KVCACHE=${TOKENS_PER_GB_KVCACHE//$'\r'/}

MAX_MODEL_LEN=${MAX_MODEL_LEN:-}            # Empty means the Python runner auto-sizes from --token-pairs.
LMCACHE_CHUNK_SIZE=${LMCACHE_CHUNK_SIZE:-256}
RETAIN_PREFETCHED_SWEEP=${RETAIN_PREFETCHED_SWEEP:-"0 1"}
DEFAULT_TOKEN_PAIRS=${DEFAULT_TOKEN_PAIRS:-"(32768,256)"}
CHAT_TOKEN_PAIRS=${CHAT_TOKEN_PAIRS:-"$DEFAULT_TOKEN_PAIRS"}
CHAT_SCHEDULE_POLICIES=${CHAT_SCHEDULE_POLICIES:-"round_robin zipf"}
CHAT_SHARED_PROMPT_LENGTH=${CHAT_SHARED_PROMPT_LENGTH:-2000}
CHAT_HISTORY_LENGTH=${CHAT_HISTORY_LENGTH:-10000}
CHAT_USER_INPUT_LENGTH=${CHAT_USER_INPUT_LENGTH:-50}

# Dataset locations.  SCBench/LongBench-v2 are loaded from DATASET_ROOT/repo.
DATASET_ROOT=${DATASET_ROOT:-"$PROJECT_ROOT/dataset"}
if [[ "$DATASET_ROOT" != /* ]]; then
  DATASET_ROOT="$PROJECT_ROOT/$DATASET_ROOT"
fi
SHAREGPT_PATH=${SHAREGPT_PATH:-${DATASET_PATH:-"${DATASET_ROOT}/anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json"}}

# Common serving/runner settings.
REQUEST_TIMEOUT_S=${REQUEST_TIMEOUT_S:-900}
ENGINE_STARTUP_TIMEOUT_S=${ENGINE_STARTUP_TIMEOUT_S:-900}
LMCACHE_STARTUP_TIMEOUT_S=${LMCACHE_STARTUP_TIMEOUT_S:-180}
LMCACHE_HTTP_PORT=${LMCACHE_HTTP_PORT:-8080}
LMCACHE_MP_PORT=${LMCACHE_MP_PORT:-6555}
PORT=${PORT:-8000}
# Optional flags forwarded to the Python runner.
CUDA_VISIBLE_DEVICES_ARG=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_VISIBLE_DEVICES_ARG+=(--cuda-visible-devices "$CUDA_VISIBLE_DEVICES")
fi
TRUST_REMOTE_CODE_ARG=()
if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  TRUST_REMOTE_CODE_ARG+=(--trust-remote-code)
fi
TP_ARG=()
if [[ -n "${TENSOR_PARALLEL_SIZE:-}" ]]; then
  TP_ARG+=(--tensor-parallel-size "$TENSOR_PARALLEL_SIZE")
fi
# E4B carries ~8B total parameters with PLE tables; leave headroom on 48GB cards.
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
VLLM_MEM_ARG=()
if [[ -n "${GPU_MEMORY_UTILIZATION:-}" ]]; then
  VLLM_MEM_ARG+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
fi
SGLANG_MEM_ARG=()
if [[ -n "${MEM_FRACTION_STATIC:-}" ]]; then
  SGLANG_MEM_ARG+=(--mem-fraction-static "$MEM_FRACTION_STATIC")
fi
STORE_BATCH_CHUNKS_ARG=()
if [[ -n "${TENSOR_CUCOMP_STORE_BATCH_CHUNKS:-}" ]]; then
  STORE_BATCH_CHUNKS_ARG+=(--tensor-cucomp-store-batch-chunks "$TENSOR_CUCOMP_STORE_BATCH_CHUNKS")
fi
TENSOR_CUCOMP_BACKEND_ARG=()
if [[ -n "${TENSOR_CUCOMP_BATCHED_CODEC_BACKEND:-}" ]]; then
  TENSOR_CUCOMP_BACKEND_ARG+=(--batched-codec-backend "$TENSOR_CUCOMP_BATCHED_CODEC_BACKEND")
fi
TENSOR_CUCOMP_ALGORITHM_ARG=()
if [[ -n "${TENSOR_CUCOMP_ALGORITHM:-}" ]]; then
  TENSOR_CUCOMP_ALGORITHM_ARG+=(--algorithm "$TENSOR_CUCOMP_ALGORITHM")
fi
TENSOR_CUCOMP_EXECUTION_MODE_ARG=()
if [[ -n "${TENSOR_CUCOMP_EXECUTION_MODE:-}" ]]; then
  TENSOR_CUCOMP_EXECUTION_MODE_ARG+=(--execution-mode "$TENSOR_CUCOMP_EXECUTION_MODE")
fi
TENSOR_CUCOMP_CODEC_CHUNK_SIZE_ARG=()
if [[ -n "${TENSOR_CUCOMP_CODEC_CHUNK_SIZE:-}" ]]; then
  TENSOR_CUCOMP_CODEC_CHUNK_SIZE_ARG+=(--codec-chunk-size "$TENSOR_CUCOMP_CODEC_CHUNK_SIZE")
fi

# Full experiment matrix defaults. Override individual variables directly when
# you need a smaller debug run.
SYN_L1_SIZE_GB_LIST=${SYN_L1_SIZE_GB_LIST:-"8 16 20 24 32"}
SYN_ITERS=${SYN_ITERS:-10}
SYN_REQUEST_CONCURRENCY=${SYN_REQUEST_CONCURRENCY:-4}
SYN_TOKEN_PAIRS=${SYN_TOKEN_PAIRS:-"$DEFAULT_TOKEN_PAIRS"}
SYN_LDQA_DOCUMENT_LENGTH=${SYN_LDQA_DOCUMENT_LENGTH:-10000}
SYN_LDQA_QUERY_PER_DOCUMENT=${SYN_LDQA_QUERY_PER_DOCUMENT:-2}

SMRC_L1_SIZE_GB_LIST=${SMRC_L1_SIZE_GB_LIST:-"8 16 20 24 32"}
SMRC_SESSION_COUNTS=${SMRC_SESSION_COUNTS:-"4 8 16"}
SMRC_SCHEDULE_POLICIES=${SMRC_SCHEDULE_POLICIES:-"$CHAT_SCHEDULE_POLICIES"}
SMRC_ITERS=${SMRC_ITERS:-5}
SMRC_ROUNDS=${SMRC_ROUNDS:-4}
# Lower than Qwen: E4B weights + 32k KV need more VRAM per concurrent session.
SMRC_REQUEST_CONCURRENCY=${SMRC_REQUEST_CONCURRENCY:-2}
SMRC_TOKEN_PAIRS=${SMRC_TOKEN_PAIRS:-"$CHAT_TOKEN_PAIRS"}
SMRC_SHARED_PROMPT_LENGTH=${SMRC_SHARED_PROMPT_LENGTH:-$CHAT_SHARED_PROMPT_LENGTH}
SMRC_CHAT_HISTORY_LENGTH=${SMRC_CHAT_HISTORY_LENGTH:-$CHAT_HISTORY_LENGTH}
SMRC_USER_INPUT_LENGTH=${SMRC_USER_INPUT_LENGTH:-$CHAT_USER_INPUT_LENGTH}

# Fixed ~36 GiB raw / ~24.5 GiB compressed KV: 16G under-provisioned, 32G crossover, 48G well-provisioned.
SCB_L1_SIZE_GB_LIST=${SCB_L1_SIZE_GB_LIST:-"16 32 48"}
SCB_SAMPLE_LIMIT=${SCB_SAMPLE_LIMIT:-8}
SCB_SAMPLES_PER_CONFIG=${SCB_SAMPLES_PER_CONFIG:-1}
SCB_ITERS=${SCB_ITERS:-5}
SCB_REQUEST_CONCURRENCY=${SCB_REQUEST_CONCURRENCY:-3}
SCB_TOKEN_PAIRS=${SCB_TOKEN_PAIRS:-"$DEFAULT_TOKEN_PAIRS"}
SCB_LDQA_DOCUMENT_LENGTH=${SCB_LDQA_DOCUMENT_LENGTH:-32768}
SCB_LDQA_QUERY_PER_DOCUMENT=${SCB_LDQA_QUERY_PER_DOCUMENT:-2}
SCB_LDQA_MAX_QUERIES_PER_DOCUMENT=${SCB_LDQA_MAX_QUERIES_PER_DOCUMENT:-6}
SCB_LDQA_QUESTION_TOKEN_RESERVE=${SCB_LDQA_QUESTION_TOKEN_RESERVE:-512}

LB_L1_SIZE_GB_LIST=${LB_L1_SIZE_GB_LIST:-"16 32 48"}
LB_SAMPLE_LIMIT=${LB_SAMPLE_LIMIT:-8}
LB_ITERS=${LB_ITERS:-5}
LB_REQUEST_CONCURRENCY=${LB_REQUEST_CONCURRENCY:-2}
LB_TOKEN_PAIRS=${LB_TOKEN_PAIRS:-"$DEFAULT_TOKEN_PAIRS"}
LB_LDQA_DOCUMENT_LENGTH=${LB_LDQA_DOCUMENT_LENGTH:-32768}
LB_LDQA_QUESTION_TOKEN_RESERVE=${LB_LDQA_QUESTION_TOKEN_RESERVE:-512}

SG_L1_SIZE_GB_LIST=${SG_L1_SIZE_GB_LIST:-"16 24 32"}
SG_SESSION_COUNTS=${SG_SESSION_COUNTS:-"4 8 16"}
SG_SCHEDULE_POLICIES=${SG_SCHEDULE_POLICIES:-"$CHAT_SCHEDULE_POLICIES"}
SG_ITERS=${SG_ITERS:-5}
SG_ROUNDS=${SG_ROUNDS:-4}
# Lower than Qwen for the same VRAM reason as synthetic MRC.
SG_REQUEST_CONCURRENCY=${SG_REQUEST_CONCURRENCY:-2}
SG_TOKEN_PAIRS=${SG_TOKEN_PAIRS:-"$CHAT_TOKEN_PAIRS"}

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
FAILURES_FILE="$LOG_ROOT/failures.txt"
: > "$FAILURES_FILE"

print_config() {
  cat <<CFG
=== Gemma-4-E4B-it supplementary benchmark matrix ===
MODEL_NAME                 $MODEL_NAME
ENGINES                    $ENGINES
STAGES                     ${SELECTED_STAGES[*]}
SCENARIOS                  $SCENARIOS
MAX_MODEL_LEN              ${MAX_MODEL_LEN:-auto}
TENSOR_PARALLEL_SIZE       $TENSOR_PARALLEL_SIZE
TOKENS_PER_GB_KVCACHE      $TOKENS_PER_GB_KVCACHE
RETAIN_PREFETCHED_SWEEP    $RETAIN_PREFETCHED_SWEEP
GPU_MEMORY_UTILIZATION     $GPU_MEMORY_UTILIZATION
TENSOR_CUCOMP_ALGORITHM    ${TENSOR_CUCOMP_ALGORITHM:-ans}
TENSOR_CUCOMP_EXEC_MODE    ${TENSOR_CUCOMP_EXECUTION_MODE:-single_stream}
TENSOR_CUCOMP_CODEC_CHUNK  ${TENSOR_CUCOMP_CODEC_CHUNK_SIZE:-default}
TENSOR_CUCOMP_BACKEND      ${TENSOR_CUCOMP_BATCHED_CODEC_BACKEND:-low_level}
TRUST_REMOTE_CODE          $TRUST_REMOTE_CODE
GEMMA_FORCE_BF16           $GEMMA_FORCE_BF16
KV estimate (E4B hybrid)   unique_layers=$((GEMMA_NUM_LAYERS - GEMMA_NUM_KV_SHARED_LAYERS))/${GEMMA_NUM_LAYERS}, sliding=${GEMMA_SLIDING_LAYERS}x${GEMMA_SLIDING_KV_HEADS}h@${GEMMA_SLIDING_HEAD_DIM}, global=${GEMMA_GLOBAL_LAYERS}x${GEMMA_GLOBAL_KV_HEADS}h@${GEMMA_GLOBAL_HEAD_DIM} (K=V), dtype=${GEMMA_KV_DTYPE_BYTES}B, TP=$TENSOR_PARALLEL_SIZE
DATASET_ROOT               $DATASET_ROOT
SHAREGPT_PATH              $SHAREGPT_PATH
OUTPUT_ROOT                $OUTPUT_ROOT
LOG_ROOT                   $LOG_ROOT
RUN_ID_ROOT                $RUN_ID_ROOT
PYTHON_BIN                 $PYTHON_BIN
VLLM_CONDA_ENV             $VLLM_CONDA_ENV
SGLANG_CONDA_ENV           $SGLANG_CONDA_ENV
VLLM_PYTHON                $(engine_python_label vllm)
SGLANG_PYTHON              $(engine_python_label sglang)
DRY_RUN                    $DRY_RUN
CONTINUE_ON_ERROR          $CONTINUE_ON_ERROR
CFG
}

script_for_engine() {
  case "$1" in
    vllm) echo "benchmark_vllm_lmcache_tensor_cucomp.py" ;;
    sglang) echo "benchmark_sglang_lmcache_tensor_cucomp.py" ;;
    *) echo "Unsupported engine: $1" >&2; return 2 ;;
  esac
}

set_common_args() {
  local l1_size_gb="$1"
  COMMON_ARGS=(
    --model-name "$MODEL_NAME"
    --dataset-root "$DATASET_ROOT"
    --request-timeout-s "$REQUEST_TIMEOUT_S"
    --engine-startup-timeout-s "$ENGINE_STARTUP_TIMEOUT_S"
    --lmcache-startup-timeout-s "$LMCACHE_STARTUP_TIMEOUT_S"
    --lmcache-http-port "$LMCACHE_HTTP_PORT"
    --lmcache-mp-port "$LMCACHE_MP_PORT"
    --port "$PORT"
    --lmcache-chunk-size "$LMCACHE_CHUNK_SIZE"
    --lmcache-l1-size-gb "$l1_size_gb"
    "${CUDA_VISIBLE_DEVICES_ARG[@]}"
    "${TRUST_REMOTE_CODE_ARG[@]}"
    "${TP_ARG[@]}"
    "${VLLM_MEM_ARG[@]}"
    "${SGLANG_MEM_ARG[@]}"
    "${STORE_BATCH_CHUNKS_ARG[@]}"
    "${TENSOR_CUCOMP_BACKEND_ARG[@]}"
    "${TENSOR_CUCOMP_ALGORITHM_ARG[@]}"
    "${TENSOR_CUCOMP_EXECUTION_MODE_ARG[@]}"
    "${TENSOR_CUCOMP_CODEC_CHUNK_SIZE_ARG[@]}"
  )
  if [[ -n "$MAX_MODEL_LEN" ]]; then
    COMMON_ARGS+=(--max-model-len "$MAX_MODEL_LEN")
  fi
}

split_words() {
  # Converts a simple space-separated matrix string into WORDS_RESULT.
  # Token-pair values are represented as single shell words: "(32768,256)".
  local raw="$1"
  # shellcheck disable=SC2206
  WORDS_RESULT=( $raw )
}

ALL_STAGES=(
  long-doc-qa_synthetic
  multi-round-chat_synthetic
  long-doc-qa_scbench
  long-doc-qa_longbenchv2
  multi-round-chat_sharegpt
)

resolve_stage_name() {
  case "$1" in
    long-doc-qa_synthetic|ldqa_synthetic|syn_ldqa)
      echo "long-doc-qa_synthetic"
      ;;
    multi-round-chat_synthetic|mrc_synthetic|syn_mrc)
      echo "multi-round-chat_synthetic"
      ;;
    long-doc-qa_scbench|scbench)
      echo "long-doc-qa_scbench"
      ;;
    long-doc-qa_longbenchv2|longbench|longbenchv2)
      echo "long-doc-qa_longbenchv2"
      ;;
    multi-round-chat_sharegpt|sharegpt)
      echo "multi-round-chat_sharegpt"
      ;;
    *)
      echo "$1"
      ;;
  esac
}

build_selected_stages() {
  SELECTED_STAGES=()
  if [[ -z "${STAGES:-}" ]]; then
    SELECTED_STAGES=("${ALL_STAGES[@]}")
    return 0
  fi
  split_words "$STAGES"
  local raw normalized stage known dup
  for raw in "${WORDS_RESULT[@]}"; do
    normalized=$(resolve_stage_name "$raw")
    known=0
    for stage in "${ALL_STAGES[@]}"; do
      if [[ "$stage" == "$normalized" ]]; then
        known=1
        break
      fi
    done
    if [[ "$known" != "1" ]]; then
      echo "Unknown STAGES entry: $raw (resolved to $normalized)" >&2
      echo "Valid stages: ${ALL_STAGES[*]}" >&2
      echo "Short aliases: scbench longbenchv2 sharegpt ldqa_synthetic mrc_synthetic" >&2
      exit 2
    fi
    dup=0
    for stage in "${SELECTED_STAGES[@]}"; do
      if [[ "$stage" == "$normalized" ]]; then
        dup=1
        break
      fi
    done
    if [[ "$dup" == "0" ]]; then
      SELECTED_STAGES+=("$normalized")
    fi
  done
}

stage_selected() {
  local want="$1"
  local stage
  for stage in "${SELECTED_STAGES[@]}"; do
    if [[ "$stage" == "$want" ]]; then
      return 0
    fi
  done
  return 1
}

run_cmd() {
  local label="$1"
  shift
  local log="$LOG_ROOT/${label}.log"
  echo
  echo "=== RUN $label ==="
  printf 'Command: '
  printf '%q ' "$@"
  echo
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  if "$@" 2>&1 | tee "$log"; then
    echo "=== OK $label ==="
  else
    local status=${PIPESTATUS[0]}
    echo "=== FAIL $label status=$status log=$log ===" >&2
    echo "$label status=$status log=$log" >> "$FAILURES_FILE"
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      exit "$status"
    fi
  fi
}

scenario_selected() {
  [[ " $SCENARIOS " == *" $1 "* ]]
}

retain_label() {
  case "$1" in
    0|false|off|OFF) echo "retain-off" ;;
    1|true|on|ON) echo "retain-on" ;;
    *) echo "retain-$1" ;;
  esac
}

run_benchmark_for_scenarios() {
  local engine="$1"
  local label="$2"
  local scenarios_raw="$3"
  shift 3
  local script
  script=$(script_for_engine "$engine")
  split_words "$scenarios_raw"
  local scenario_arr=("${WORDS_RESULT[@]}")
  local extra_args=()
  if [[ "$GEMMA_FORCE_BF16" == "1" ]]; then
    case "$engine" in
      vllm) extra_args+=(--dtype bfloat16 --kv-cache-dtype bfloat16) ;;
      sglang) extra_args+=(--dtype bfloat16) ;;
    esac
  fi
  if [[ -n "$SERVER_EXTRA_ARGS" ]]; then
    # Keep this simple: space-separated server flags.  For complex JSON, set
    # GEMMA_FORCE_BF16=0 and edit this script, or run the Python runner directly.
    split_words "$SERVER_EXTRA_ARGS"
    extra_args+=("${WORDS_RESULT[@]}")
  fi
  engine_python_cmd "$engine"
  if (( ${#extra_args[@]} > 0 )); then
    run_cmd "$label" "${ENGINE_PYTHON_CMD[@]}" "$script" "$@" --output-dir "$OUTPUT_ROOT/$label" --scenarios "${scenario_arr[@]}" --server-extra-args "${extra_args[@]}"
  else
    run_cmd "$label" "${ENGINE_PYTHON_CMD[@]}" "$script" "$@" --output-dir "$OUTPUT_ROOT/$label" --scenarios "${scenario_arr[@]}"
  fi
}

run_benchmark() {
  local engine="$1"
  local label="$2"
  shift 2
  if scenario_selected baseline; then
    run_benchmark_for_scenarios "$engine" "${label}_baseline" "baseline" "$@"
  fi
  if scenario_selected tensor_cucomp; then
    for retain in $RETAIN_PREFETCHED_SWEEP; do
      local retain_args=("$@")
      local suffix
      suffix=$(retain_label "$retain")
      case "$retain" in
        1|true|on|ON) retain_args+=(--tensor-cucomp-retain-prefetched) ;;
      esac
      run_benchmark_for_scenarios "$engine" "${label}_tensor_cucomp_${suffix}" "tensor_cucomp" "${retain_args[@]}"
    done
  fi
}

run_long_doc_qa_synthetic() {
  echo "--- stage: long-doc-qa_synthetic ---"
  split_words "$SYN_TOKEN_PAIRS"; local token_pairs=("${WORDS_RESULT[@]}")
  for engine in $ENGINES; do
    for l1 in $SYN_L1_SIZE_GB_LIST; do
      local label="long-doc-qa_synthetic_${engine}_l1-${l1}g"
      set_common_args "$l1"
      run_benchmark "$engine" "$label" \
        "${COMMON_ARGS[@]}" \
        --workload long-doc-qa \
        --data-source synthetic \
        --tokens-per-gb-kvcache "$TOKENS_PER_GB_KVCACHE" \
        --ldqa-document-length "$SYN_LDQA_DOCUMENT_LENGTH" \
        --ldqa-query-per-document "$SYN_LDQA_QUERY_PER_DOCUMENT" \
        --ldqa-shuffle-policy tile \
        --iters "$SYN_ITERS" \
        --request-concurrency "$SYN_REQUEST_CONCURRENCY" \
        --token-pairs "${token_pairs[@]}" \
        --run-id "${RUN_ID_ROOT}_${label}"
    done
  done
}

run_multi_round_chat_synthetic() {
  echo "--- stage: multi-round-chat_synthetic ---"
  split_words "$SMRC_TOKEN_PAIRS"; local token_pairs=("${WORDS_RESULT[@]}")
  for engine in $ENGINES; do
    for policy in $SMRC_SCHEDULE_POLICIES; do
      for l1 in $SMRC_L1_SIZE_GB_LIST; do
        for sessions in $SMRC_SESSION_COUNTS; do
          local label="multi-round-chat_synthetic_${policy}_${engine}_l1-${l1}g_s-${sessions}"
          set_common_args "$l1"
          run_benchmark "$engine" "$label" \
            "${COMMON_ARGS[@]}" \
            --workload multi-round-chat \
            --data-source synthetic \
            --mrc-session-count "$sessions" \
            --mrc-rounds "$SMRC_ROUNDS" \
            --mrc-shared-prompt-length "$SMRC_SHARED_PROMPT_LENGTH" \
            --mrc-chat-history-length "$SMRC_CHAT_HISTORY_LENGTH" \
            --mrc-user-input-length "$SMRC_USER_INPUT_LENGTH" \
            --mrc-schedule-policy "$policy" \
            --iters "$SMRC_ITERS" \
            --request-concurrency "$SMRC_REQUEST_CONCURRENCY" \
            --token-pairs "${token_pairs[@]}" \
            --run-id "${RUN_ID_ROOT}_${label}"
        done
      done
    done
  done
}

run_long_doc_qa_scbench() {
  echo "--- stage: long-doc-qa_scbench ---"
  split_words "$SCB_TOKEN_PAIRS"; local token_pairs=("${WORDS_RESULT[@]}")
  for engine in $ENGINES; do
    for l1 in $SCB_L1_SIZE_GB_LIST; do
      local label="long-doc-qa_scbench_${engine}_l1-${l1}g"
      set_common_args "$l1"
      run_benchmark "$engine" "$label" \
        "${COMMON_ARGS[@]}" \
        --workload long-doc-qa \
        --data-source scbench \
        --sample-limit "$SCB_SAMPLE_LIMIT" \
        --scbench-samples-per-config "$SCB_SAMPLES_PER_CONFIG" \
        --ldqa-document-length "$SCB_LDQA_DOCUMENT_LENGTH" \
        --ldqa-question-token-reserve "$SCB_LDQA_QUESTION_TOKEN_RESERVE" \
        --ldqa-query-per-document "$SCB_LDQA_QUERY_PER_DOCUMENT" \
        --ldqa-max-queries-per-document "$SCB_LDQA_MAX_QUERIES_PER_DOCUMENT" \
        --ldqa-shuffle-policy tile \
        --iters "$SCB_ITERS" \
        --request-concurrency "$SCB_REQUEST_CONCURRENCY" \
        --token-pairs "${token_pairs[@]}" \
        --run-id "${RUN_ID_ROOT}_${label}"
    done
  done
}

run_long_doc_qa_longbenchv2() {
  echo "--- stage: long-doc-qa_longbenchv2 ---"
  split_words "$LB_TOKEN_PAIRS"; local token_pairs=("${WORDS_RESULT[@]}")
  for engine in $ENGINES; do
    for l1 in $LB_L1_SIZE_GB_LIST; do
      local label="long-doc-qa_longbenchv2_${engine}_l1-${l1}g"
      set_common_args "$l1"
      run_benchmark "$engine" "$label" \
        "${COMMON_ARGS[@]}" \
        --workload long-doc-qa \
        --data-source longbench \
        --sample-limit "$LB_SAMPLE_LIMIT" \
        --ldqa-document-length "$LB_LDQA_DOCUMENT_LENGTH" \
        --ldqa-question-token-reserve "$LB_LDQA_QUESTION_TOKEN_RESERVE" \
        --ldqa-query-per-document 2 \
        --ldqa-shuffle-policy tile \
        --iters "$LB_ITERS" \
        --request-concurrency "$LB_REQUEST_CONCURRENCY" \
        --token-pairs "${token_pairs[@]}" \
        --run-id "${RUN_ID_ROOT}_${label}"
    done
  done
}

run_multi_round_chat_sharegpt() {
  echo "--- stage: multi-round-chat_sharegpt ---"
  if [[ "$DRY_RUN" != "1" && ! -f "$SHAREGPT_PATH" ]]; then
    echo "ShareGPT file not found: $SHAREGPT_PATH" >&2
    echo "Run ../helper/prepare_e2e_datasets.sh to create ${DATASET_ROOT}/anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json, set SHAREGPT_PATH explicitly, or set CONTINUE_ON_ERROR=1 to skip failed stages." >&2
    if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
      echo "sharegpt missing path=$SHAREGPT_PATH" >> "$FAILURES_FILE"
      return 0
    fi
    exit 2
  fi
  split_words "$SG_TOKEN_PAIRS"; local token_pairs=("${WORDS_RESULT[@]}")
  for engine in $ENGINES; do
    for policy in $SG_SCHEDULE_POLICIES; do
      for l1 in $SG_L1_SIZE_GB_LIST; do
        for sessions in $SG_SESSION_COUNTS; do
          local label="multi-round-chat_sharegpt_${policy}_${engine}_l1-${l1}g_s-${sessions}"
          set_common_args "$l1"
          run_benchmark "$engine" "$label" \
            "${COMMON_ARGS[@]}" \
            --workload multi-round-chat \
            --data-source sharegpt \
            --dataset-path "$SHAREGPT_PATH" \
            --mrc-session-count "$sessions" \
            --mrc-rounds "$SG_ROUNDS" \
            --mrc-prefill-turns "${SG_PREFILL_TURNS:-1}" \
            --mrc-schedule-policy "$policy" \
            --iters "$SG_ITERS" \
            --request-concurrency "$SG_REQUEST_CONCURRENCY" \
            --token-pairs "${token_pairs[@]}" \
            --run-id "${RUN_ID_ROOT}_${label}"
        done
      done
    done
  done
}

build_selected_stages
print_config

stage_selected long-doc-qa_synthetic && run_long_doc_qa_synthetic
stage_selected multi-round-chat_synthetic && run_multi_round_chat_synthetic
stage_selected long-doc-qa_scbench && run_long_doc_qa_scbench
stage_selected long-doc-qa_longbenchv2 && run_long_doc_qa_longbenchv2
stage_selected multi-round-chat_sharegpt && run_multi_round_chat_sharegpt

if [[ -s "$FAILURES_FILE" ]]; then
  echo
  echo "Some runs failed. See $FAILURES_FILE"
  cat "$FAILURES_FILE"
  exit 1
fi

echo
echo "All selected Gemma-4-E4B-it benchmark runs completed. Results are under: $OUTPUT_ROOT"
echo "Logs are under: $LOG_ROOT"
