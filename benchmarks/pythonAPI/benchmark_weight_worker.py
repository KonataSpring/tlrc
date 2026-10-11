#!/usr/bin/env python3
"""GPU worker for paired whole-checkpoint weight cases from common/run_matrix.py."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import (
    REPRESENTATION_CHOICES,
    append_jsonl,
    cool_gpu,
    fatal_gpu_error,
    runtime_info,
    write_csv,
    write_json,
)
import benchmark_common as cm
import benchmark_weight as weight

torch = cm.torch


def options(case: dict[str, Any], temp_root: Path) -> argparse.Namespace:
    return weight.parse_args([
        "--model-name", case["model"],
        "--gpu", str(case["gpu"]),
        "--verify", str(case["verify"]),
        "--generate-report", str(case["generate_report"]),
        "--algorithms", case.get("algorithm", "ans"),
        "--chunk-size", str(case.get("codec_chunk_size", 65536)),
        "--compression-mode", case.get("compression_mode", "exp"),
        "--workspace-reuse", str(case.get("workspace_reuse", 1)),
        "--scope", "full_model",
        "--temp-root", str(temp_root),
    ])


def main() -> int:
    bundle = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root, cases = Path(bundle["root"]), bundle["cases"]
    if not cases:
        raise ValueError("A weight worker requires at least one case")
    first = cases[0]
    if any(case["kind"] != "weight" for case in cases):
        raise ValueError("A weight worker accepts only weight cases")
    shared_fields = ("kind", "model", "gpu", "seed")
    if any(any(case[name] != first[name] for name in shared_fields) for case in cases):
        raise ValueError(f"Worker cases must share {', '.join(shared_fields)}")
    if any(case["representation"] not in REPRESENTATION_CHOICES for case in cases):
        raise ValueError("Weight representations must be raw or tlr")
    torch.cuda.set_device(first["gpu"])
    device = torch.device("cuda", first["gpu"])
    results = {case["case_id"]: [] for case in cases}
    failed = set()
    for case in cases:
        directory = root / "cases" / case["case_id"]
        write_json(directory / "status.json", {"status": "running"})
        write_json(directory / "runtime.json", {
            **runtime_info(),
            "torch_cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        })
        # A failed worker can be retried, but old partial rows must not be counted twice.
        (directory / "runs.jsonl").write_text("", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="weights-", dir=root) as temporary:
        temp_root = Path(temporary)
        args = options(first, temp_root)
        model_dir = cm.resolve_model_dir(cm.DEFAULT_MODEL_DIR, first["model"])
        start = time.perf_counter()
        tensors = cm.load_model_tensors(model_dir)
        loaded_ms = (time.perf_counter() - start) * 1000
        layers = cm.build_layer_names(tensors)
        selection = weight.resolve_window_selections_from_inputs(args, tensors, layers)[0]
        raw_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        for case in cases:
            write_json(root / "cases" / case["case_id"] / "snapshot.json", {
                "source": str(model_dir),
                "scope": "complete supported checkpoint tensors",
                "model_resident": False,
                "raw_bytes": raw_bytes,
                "tensors": [{
                    "name": name,
                    "dtype": str(t.dtype),
                    "shape": list(t.shape),
                    "bytes": t.numel() * t.element_size(),
                } for name, t in tensors.items()],
            })
        iterations = max(c["iters"] for c in cases)
        warmup = max(c["warmup"] for c in cases)
        for iteration in range(-warmup, iterations):
            order = list(cases)
            random.Random(first["seed"] + iteration).shuffle(order)
            for case in order:
                identity = case["case_id"]
                if identity in failed or iteration >= case["iters"] or iteration < -case["warmup"]:
                    continue
                directory = root / "cases" / identity
                args = options(case, temp_root)
                telemetry = cool_gpu(case["gpu"], case["cooldown_seconds"])
                append_jsonl(directory / "boundaries.jsonl", {"iteration": iteration + 1, **telemetry})
                try:
                    window_start_ns = time.time_ns()
                    torch.cuda.reset_peak_memory_stats(device)
                    common = dict(
                        args=args, model_name=case["model"], tensors=tensors,
                        layer_names=layers, selection=selection,
                        original_storage_bytes=raw_bytes, model_tensor_load_ms=loaded_ms,
                        iteration=iteration + 1,
                    )
                    if case["representation"] == "raw":
                        rows = [weight.run_one_raw_flow(model_dir=model_dir, **common)]
                    else:
                        rows = weight.run_one_tlrc_flow(
                            **common, algorithm_name=case["algorithm"],
                            chunk_size_override=case["codec_chunk_size"],
                            execution_mode="multi_stream", batched_codec_backend="low_level",
                            package_loader="cpp_mmap",
                        )
                    window_end_ns = time.time_ns()
                    for result in rows:
                        row = {
                            **asdict(result), "case_id": identity,
                            "physical_tier": case["tier"], "matrix_result_schema_version": 1,
                            "case_iteration_start_unix_ns": window_start_ns,
                            "case_iteration_end_unix_ns": window_end_ns,
                            "compression_mode": case.get("compression_mode", "raw"),
                            "page_cache_state": "uncontrolled", "warmup": iteration < 0,
                        }
                        row["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                        row["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                        if row.get("status", "ok") != "ok":
                            raise RuntimeError(str(row.get("error", row)))
                        if iteration >= 0:
                            results[identity].append(row)
                            append_jsonl(directory / "runs.jsonl", row)
                            write_csv(directory / "runs.csv", results[identity])
                    if iteration == case["iters"] - 1:
                        expected = case["iters"]
                        if len(results[identity]) != expected:
                            raise RuntimeError(f"Incomplete case: {len(results[identity])} rows, expected {expected}")
                        write_json(directory / "status.json", {"status": "complete", "rows": expected})
                except Exception as error:
                    traceback.print_exc()
                    failed.add(identity)
                    write_json(directory / "status.json", {"status": "failed", "error": repr(error)})
                    append_jsonl(root / "failures.jsonl", {"case_id": identity, "error": repr(error)})
                    if fatal_gpu_error(str(error)):
                        return 70
                    if not bundle.get("continue_on_error", False):
                        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
