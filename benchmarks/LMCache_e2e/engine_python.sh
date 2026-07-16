#!/usr/bin/env bash

# Resolve each serving stack to its own Python interpreter. The Docker image
# provides these defaults; non-Docker environments can override either path.
VLLM_VENV=${VLLM_VENV:-/opt/venvs/vllm}
SGLANG_VENV=${SGLANG_VENV:-/opt/venvs/sglang}
VLLM_PYTHON=${VLLM_PYTHON:-"$VLLM_VENV/bin/python"}
SGLANG_PYTHON=${SGLANG_PYTHON:-"$SGLANG_VENV/bin/python"}

engine_python_cmd() {
  local engine="$1"
  local interpreter
  ENGINE_PYTHON_CMD=()
  case "$engine" in
    vllm)
      interpreter="$VLLM_PYTHON"
      ;;
    sglang)
      interpreter="$SGLANG_PYTHON"
      ;;
    *)
      echo "Unsupported engine: $engine" >&2
      return 2
      ;;
  esac
  if [[ "${DRY_RUN:-0}" != "1" ]] && ! command -v "$interpreter" >/dev/null 2>&1; then
    echo "Python interpreter for $engine is not executable: $interpreter" >&2
    echo "Override ${engine^^}_PYTHON with the correct environment path." >&2
    return 2
  fi
  ENGINE_PYTHON_CMD=("$interpreter")
}

engine_python_label() {
  local engine="$1"
  engine_python_cmd "$engine"
  printf '%q ' "${ENGINE_PYTHON_CMD[@]}"
}
