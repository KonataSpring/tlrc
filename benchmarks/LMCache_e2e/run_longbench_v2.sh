#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-${VLLM_PYTHON:-/opt/venvs/vllm/bin/python}}
exec "$PYTHON_BIN" "$SCRIPT_DIR/../common/run_matrix.py" --groups e2e --sources longbench "$@"
