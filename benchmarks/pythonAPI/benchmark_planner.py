"""Offline local-checkpoint planner ablation; never downloads or starts a model server.

Output is JSON lines on stdout. Loading, verification and pool cleanup are outside
the timed synchronous compression API; both variants use identical pinned staging.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from itertools import product
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any, Mapping

import bftc
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.tensor_bytes import assert_tensor_bitwise_equal


def emit(row: dict[str, Any]) -> None:
    print(json.dumps(row), flush=True)


def rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


class Samples:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.free, self.total = torch.cuda.mem_get_info()
        self.rss = rss_bytes()
        self.min_free = self.free
        self.max_rss = self.rss
        self.thread = threading.Thread(target=self.run)

    def run(self) -> None:
        torch.cuda.set_device(0)
        while not self.stop.wait(0.02):
            self.sample()

    def sample(self) -> None:
        self.min_free = min(self.min_free, torch.cuda.mem_get_info()[0])
        self.max_rss = max(self.max_rss, rss_bytes())

    def finish(self) -> None:
        self.sample()
        self.stop.set()
        self.thread.join()


def summarize_planner(result: bftc.CompressionResult) -> dict[str, Any]:
    planner = result.report.batch_planner
    keys = ["runtime_planning_ms", "resource_query_ms", "batch_estimate_evaluations", "resolved_byte_budget", "host_available_bytes", "host_staging_budget_bytes",
        "planned_pinned_window_bytes", "requested_pinned_window_bytes", "effective_pinned_window_bytes",
        "pinned_window_limit_reason", "input_slot_count", "input_slot_capacities",
        "input_slot_reuse_count", "input_slot_growth_count", "input_slot_fallback_count",
        "input_slot_fallback_reason", "pageable_fill_ms", "pinned_window_wait_ms", "lookahead_reserve_bytes", "dma_async_engine_count",
        "host_cgroup_limited", "planned_batch_count", "executed_batch_count",
        "prefetched_batch_count", "prefetch_deferred_count", "pinned_staging_peak_bytes",
        "input_h2d_calls", "input_h2d_bytes", "input_staging_padding_bytes",
        "pageable_staging_copy_bytes", "pinned_staging_allocation_count",
        "pinned_staging_retry_count", "pinned_window_wait_count", "memory_admission_replans",
        "staging_peak_bytes", "output_staging_peak_bytes", "adopted_payload_bytes",
        "assembly_device_copy_bytes", "retained_output_capacity_bytes", "retired_session_bytes",
        "max_estimated_global_memory_bytes", "oom_retry_count"]
    row = {key: getattr(planner, key) for key in keys}
    row["batch_tensor_counts"] = [b.tensor_count for b in planner.executed_batches]
    row["batch_input_bytes"] = [b.input_storage_bytes for b in planner.executed_batches]
    row["batch_estimated_bytes"] = [b.estimated_total_bytes for b in planner.executed_batches]
    summary = result.report.summary
    row.update({key: getattr(summary, key) for key in ["plan_ms", "host_to_device_stage_ms",
        "split_ms", "compress_ms", "codec_finalize_sync_ms", "package_assembly_ms",
        "device_to_host_stage_ms", "total_ms"]})
    return row


def verify(package: bftc.CompressionPackage, source: Mapping[str, torch.Tensor],
           scheduler: bftc.SchedulerOptions) -> None:
    # One selected tensor at a time avoids allocating a second complete model on GPU.
    for name, expected in source.items():
        restored = bftc.tensors_decompress_merge(package,
            selection={"tensor_names": [name], "decompress_all": False},
            scheduler=scheduler, generate_report=False)
        entry = restored.entries[0]
        actual = entry.tensor
        assert_tensor_bitwise_equal(actual, expected, name=name)
        del restored, actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.9])
    parser.add_argument("--outputs", nargs="+", choices=["cpu", "cuda"], default=["cuda", "cpu"])
    parser.add_argument("--windows-mib", nargs="+", type=int, choices=[64, 128, 256, 512], default=[64, 128, 256])
    parser.add_argument("--modes", nargs="+", choices=["exp", "sm", "both", "direct"], default=["exp"])
    parser.add_argument("--tensor-limit", type=int, default=None)
    parser.add_argument("--summary-csv", type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.model.is_dir() or args.repetitions < 1 or args.warmup < 0:
        parser.error("existing model directory and positive repetitions required")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    supported = {torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2}
    source = {}
    skipped = []
    start = time.perf_counter()
    for shard in sorted(args.model.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if args.tensor_limit is not None and len(source) >= args.tensor_limit:
                    break
                value = handle.get_tensor(name)
                if value.dtype not in supported:
                    skipped.append({"name": name, "dtype": str(value.dtype)})
                    del value
                    continue
                source[name] = value.clone()
                del value
    if not source:
        raise RuntimeError("No local supported checkpoint tensors")
    raw_bytes = sum(t.numel() * t.element_size() for t in source.values())
    emit({"kind": "environment", "model": str(args.model), "tensor_count": len(source),
        "raw_bytes": raw_bytes, "load_seconds": time.perf_counter() - start,
        "skipped": skipped, "python": sys.version, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "device_capability": torch.cuda.get_device_capability(0),
        "pinned_memory_fraction": 0.90, "algorithm": "ANS", "modes": args.modes,
        "windows_mib": args.windows_mib, "tensor_limit": args.tensor_limit, "chunk_size": 65536,
        "workspace_reuse": 1, "gpu_sample_interval_ms": 20})
    configurations = list(product(args.modes, args.fractions, args.outputs, args.windows_mib, [0, 1]))
    rows: dict[tuple, list[dict[str, Any]]] = {key: [] for key in configurations}
    verified: set[tuple] = set()
    failed: set[tuple] = set()
    for iteration in range(-args.warmup, args.repetitions):
        # Rotate all configurations, not just the prefetch switch, to avoid
        # always measuring the largest window after the GPU has warmed up.
        shift = (iteration + args.warmup) % len(configurations)
        order = configurations[shift:] + configurations[:shift]
        if iteration % 2:
            order = list(reversed(order))
        for key in order:
            mode, fraction, output, window_mib, enabled = key
            if key in failed:
                continue
            gc.collect()
            bftc.shutdown_workspace_pool()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            scheduler = bftc.SchedulerOptions()
            scheduler.workspace_reuse = 1
            scheduler.batch_memory_fraction = fraction
            scheduler.enable_input_prefetch = enabled
            scheduler.input_staging_window_bytes = window_mib * 1024**2
            samples = Samples()
            samples.thread.start()
            result = None
            context = {"mode": mode, "fraction": fraction, "output": output,
                       "window_mib": window_mib, "prefetch": enabled, "iteration": iteration}
            begin = time.perf_counter()
            try:
                result = bftc.tensors_split_compress(source, scheduler=scheduler,
                    output_location=output, compression_mode=mode, generate_report=True)
                elapsed_ms = (time.perf_counter() - begin) * 1000
            except Exception as error:
                failed.add(key)
                emit({"kind": "failure", **context, "error": str(error)})
                continue
            finally:
                samples.finish()
            row = {"kind": "sample", **context, "wall_ms": elapsed_ms,
                   "payload_bytes": result.package.exp_payload.numel() + result.package.sm_payload.numel(),
                   "gpu_free_before": samples.free,
                   "sampled_gpu_peak_additional": samples.free - samples.min_free,
                   "sampled_rss_peak_additional": samples.max_rss - samples.rss,
                   **summarize_planner(result)}
            emit(row)
            if row["pageable_staging_copy_bytes"] != raw_bytes:
                raise RuntimeError("Planner ablation re-uploaded or omitted source bytes")
            if iteration >= 0:
                rows[key].append(row)
                if args.verify and key not in verified:
                    verify(result.package, source, scheduler)
                    verified.add(key)
                    emit({"kind": "verification", **context, "tensors": len(source), "bit_exact": True})
            del result
    summaries = []
    for key, samples in rows.items():
        mode, fraction, output, window_mib, enabled = key
        summary = {"kind": "summary", "mode": mode, "fraction": fraction, "output": output,
                   "window_mib": window_mib, "prefetch": enabled, "samples": len(samples),
                   "failed": key in failed, "bit_exact": key in verified}
        if samples:
            times = [sample["wall_ms"] for sample in samples]
            summary.update(median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times))
            for field in ("effective_pinned_window_bytes", "input_h2d_calls", "input_h2d_bytes",
                          "pageable_fill_ms", "pinned_window_wait_ms", "pinned_staging_peak_bytes",
                          "staging_peak_bytes", "input_slot_count", "input_slot_reuse_count",
                          "executed_batch_count", "runtime_planning_ms"):
                summary[field] = statistics.median(sample[field] for sample in samples)
            summary["window_limited"] = any(sample["pinned_window_limit_reason"] not in ("", "small_task")
                                             for sample in samples)
        emit(summary)
        summaries.append(summary)
    if args.summary_csv:
        args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(field for row in summaries for field in row))
        with args.summary_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
