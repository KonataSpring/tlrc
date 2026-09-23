"""Local checkpoint -> temporary BFTCPK01 -> measured synchronous restore.

No downloads/services. Archive creation/loading, mmap prefault, output allocation,
verification and pool cleanup are outside decode-into timing. Temporary archives
are removed even when a configuration fails; JSONL/CSV results may be retained.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

import bftc
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.tensor_bytes import assert_tensor_bitwise_equal


def emit(row: dict[str, Any]) -> None:
    print(json.dumps(row), flush=True)


def cleanup_cuda() -> None:
    gc.collect()
    bftc.shutdown_workspace_pool()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def metrics(result: Any) -> dict[str, Any]:
    planner = result.report.batch_planner
    keys = (
        "planned_batch_count", "executed_batch_count", "stream_count", "input_slot_count",
        "input_slot_capacities", "input_slot_reuse_count", "prefetched_batch_count",
        "prefetch_deferred_count", "restore_progress_completions", "restore_decode_lease_release_count",
        "restore_merge_lease_release_count", "effective_pinned_window_bytes", "pinned_window_limit_reason",
        "pinned_staging_peak_bytes", "output_staging_peak_bytes", "input_h2d_calls", "input_h2d_bytes",
        "pageable_staging_copy_bytes", "pageable_fill_ms", "pinned_window_wait_ms",
        "runtime_planning_ms", "resource_query_ms", "batch_estimate_evaluations", "oom_retry_count",
    )
    row = {key: getattr(planner, key) for key in keys}
    row["batch_tensor_counts"] = [batch.tensor_count for batch in planner.executed_batches]
    for key in ("plan_ms", "host_to_device_stage_ms", "decompress_ms", "merge_ms",
                "device_to_host_stage_ms", "codec_finalize_sync_ms", "total_ms"):
        row[key] = getattr(result.report.summary, key)
    return row


def verify(result: Any, source: dict[str, torch.Tensor]) -> None:
    if len(result.entries) != len(source):
        raise AssertionError("restore changed tensor count")
    for entry in result.entries:
        assert_tensor_bitwise_equal(entry.tensor, source[entry.name], name=entry.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=["exp", "sm", "both", "direct"], default=["exp"])
    parser.add_argument("--outputs", nargs="+", choices=["cpu", "cuda"], default=["cuda", "cpu"])
    parser.add_argument("--tensor-limit", type=int)
    parser.add_argument("--order", choices=["checkpoint", "float32_first"], default="checkpoint",
                        help="Diagnostic order only; selects the prefix before reordering and never changes values")
    parser.add_argument("--window-mib", type=int, choices=[64, 128, 256, 512], default=128)
    parser.add_argument("--fraction", type=float, default=0.9)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--summary-csv", type=Path, required=True)
    args = parser.parse_args()
    if (not args.model.is_dir() or args.repetitions < 1 or args.warmup < 0
            or not 0 < args.fraction <= 1 or (args.tensor_limit is not None and args.tensor_limit < 1)):
        parser.error("existing local model, positive repetitions/limit and fraction in (0,1] required")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    supported = {torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2}
    source: dict[str, torch.Tensor] = {}
    for shard in sorted(args.model.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if args.tensor_limit is not None and len(source) >= args.tensor_limit:
                    break
                value = handle.get_tensor(name)
                if value.dtype not in supported:
                    raise ValueError(f"Unsupported checkpoint tensor {name}: {value.dtype}")
                if name in source:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                source[name] = value.clone()
    if not source:
        raise ValueError("No local checkpoint tensors")
    if args.order == "float32_first":
        source = dict(sorted(source.items(), key=lambda item: item[1].dtype != torch.float32))
    raw_bytes = sum(value.numel() * value.element_size() for value in source.values())
    scheduler = bftc.SchedulerOptions()
    scheduler.workspace_reuse = 1
    scheduler.batch_memory_fraction = args.fraction
    scheduler.input_staging_window_bytes = args.window_mib * 1024**2
    emit({"kind": "environment", "model": str(args.model), "tensor_count": len(source),
          "tensor_limit": args.tensor_limit, "tensor_order": args.order, "raw_bytes": raw_bytes, "python": sys.version,
          "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
          "window_mib": args.window_mib, "fraction": args.fraction, "algorithm": "ANS",
          "backend": "LOW_LEVEL", "chunk_size": 65536, "workspace_reuse": 1,
          "input": "prefaulted_host_mmap", "output_allocation_in_timing": False})
    summaries = []
    any_failed = False
    for mode in args.modes:
        with tempfile.TemporaryDirectory(prefix="bftc-restore-") as directory:
            root = Path(directory).resolve()
            archive = root / "weights.bftc"
            package = loaded = compressed = result = outputs = None
            try:
                begin = time.perf_counter()
                compressed = bftc.tensors_split_compress(source, compression_mode=mode,
                    scheduler=scheduler, output_location="cpu", generate_report=False)
                compress_ms = (time.perf_counter() - begin) * 1000
                saved = bftc.save_compression_package_to_file(compressed.package, archive,
                    collect_io_metrics=True, return_result=True)
                emit({"kind": "archive_created", "mode": mode, "path": str(archive),
                      "file_bytes": saved.file_bytes, "compress_ms": compress_ms,
                      "save_ms": saved.total_wall_ms})
                compressed = None
                cleanup_cuda()
                loaded = bftc.load_compression_package_from_file(archive, target="host_mmap",
                    collect_io_metrics=True, return_result=True)
                package = loaded.package
                # Touch every mapped page before timing. Disk/page-fault latency
                # is explicitly not part of this resident-input decode experiment.
                for payload in (package.exp_payload, package.sm_payload):
                    if payload.numel():
                        payload[::4096].sum().item()
                payload = None
                emit({"kind": "archive_loaded", "mode": mode, "load_ms": loaded.total_wall_ms})
                for device in args.outputs:
                    begin = time.perf_counter()
                    outputs = {name: torch.empty_like(value, device=device) for name, value in source.items()}
                    torch.cuda.synchronize()
                    emit({"kind": "output_allocated", "mode": mode, "output": device,
                          "allocation_ms": (time.perf_counter() - begin) * 1000})
                    rows: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
                    failed: set[int] = set()
                    verified: set[int] = set()
                    for iteration in range(-args.warmup, args.repetitions):
                        for enabled in ([0, 1] if iteration % 2 == 0 else [1, 0]):
                            if enabled in failed:
                                continue
                            cleanup_cuda()
                            scheduler.enable_input_prefetch = enabled
                            context = {"mode": mode, "output": device, "prefetch": enabled,
                                       "iteration": iteration, "window_mib": args.window_mib,
                                       "tensor_order": args.order}
                            begin = time.perf_counter()
                            try:
                                result = bftc.tensors_decompress_merge(package, outputs=outputs,
                                    scheduler=scheduler, generate_report=True)
                                wall_ms = (time.perf_counter() - begin) * 1000
                                row = {"kind": "sample", **context, "wall_ms": wall_ms, **metrics(result)}
                                emit(row)
                                if iteration >= 0:
                                    if enabled not in verified:
                                        verify(result, source)
                                        verified.add(enabled)
                                        emit({"kind": "verification", **context, "bit_exact": True,
                                              "tensor_count": len(source)})
                                    rows[enabled].append(row)
                            except Exception as error:
                                failed.add(enabled)
                                any_failed = True
                                emit({"kind": "failure", **context, "error": str(error)})
                            finally:
                                result = None
                    for enabled, samples in rows.items():
                        summary = {"mode": mode, "output": device, "prefetch": enabled,
                                   "tensor_order": args.order,
                                   "window_mib": args.window_mib, "samples": len(samples),
                                   "failed": enabled in failed, "bit_exact": enabled in verified}
                        if samples:
                            for field in ("wall_ms", "decompress_ms", "merge_ms", "host_to_device_stage_ms",
                                          "device_to_host_stage_ms", "input_slot_count", "input_slot_reuse_count",
                                          "restore_progress_completions", "restore_decode_lease_release_count",
                                          "restore_merge_lease_release_count", "output_staging_peak_bytes",
                                          "executed_batch_count", "pinned_staging_peak_bytes", "input_h2d_calls"):
                                summary[f"median_{field}"] = statistics.median(sample[field] for sample in samples)
                            summary["min_wall_ms"] = min(sample["wall_ms"] for sample in samples)
                            summary["max_wall_ms"] = max(sample["wall_ms"] for sample in samples)
                        emit({"kind": "summary", **summary})
                        summaries.append(summary)
                    outputs = None
                    cleanup_cuda()
            finally:
                result = outputs = package = loaded = compressed = None
                gc.collect()
                # This exact generated archive is the only explicit deletion;
                # source checkpoint shards were opened read-only and never changed.
                if archive.parent.resolve() != root or archive.is_symlink():
                    raise RuntimeError("Unexpected temporary archive path")
                if archive.exists():
                    archive.unlink()
                emit({"kind": "archive_deleted", "mode": mode, "path": str(archive),
                      "exists": archive.exists()})
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in summaries for field in row))
    with args.summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    return int(any_failed)


if __name__ == "__main__":
    raise SystemExit(main())
