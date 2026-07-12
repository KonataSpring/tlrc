#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


PAYLOAD_DIRNAME = "tensor_cucomp"
BM_RESULTS_DIRNAME = "BM_results"
PYTHON_API_DIRNAME = "pythonAPI"
WEIGHT_RESULT_DIRNAME = "weight"
KVCACHE_RESULT_DIRNAME = "kvcache"


def sanitize_token(value: str) -> str:
    out: list[str] = []
    for ch in value.strip():
        if ch.isalnum() or ch in {"-", "_", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "default"


def sanitize_model_path(model_name: str) -> Path:
    parts = [
        sanitize_token(part)
        for part in Path(model_name).parts
        if part not in {"", "."}
    ]
    if not parts:
        raise ValueError("model_name must not be empty")
    return Path(*parts)


def bm_results_root(script_dir: Path) -> Path:
    workspace_root = script_dir.resolve().parent.parent
    return workspace_root / BM_RESULTS_DIRNAME


def weight_result_dir(script_dir: Path, model_name: str) -> Path:
    return (
        bm_results_root(script_dir)
        / PYTHON_API_DIRNAME
        / WEIGHT_RESULT_DIRNAME
        / "results"
        / sanitize_model_path(model_name)
    ).resolve()


def kvcache_result_dir(script_dir: Path, model_name: str) -> Path:
    return (
        bm_results_root(script_dir)
        / PYTHON_API_DIRNAME
        / KVCACHE_RESULT_DIRNAME
        / "results"
        / sanitize_model_path(model_name)
    ).resolve()


def apply_run_id(results_dir: Path, run_id: str | None) -> Path:
    if run_id is None or not str(run_id).strip():
        return results_dir
    return results_dir / "runs" / sanitize_token(str(run_id))


def payload_dir(model_dir: Path) -> Path:
    return model_dir / PAYLOAD_DIRNAME
