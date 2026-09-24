"""Project core reports mapped to host counters."""
from __future__ import annotations
from typing import Any

def _report_to_stats(report: Any | None) -> dict[str, int | float] | None:
    if report is None:
        return None
    summary = getattr(report, "summary", None)
    planner = getattr(report, "batch_planner", None)
    if summary is None and planner is None:
        return None
    stage_keys = (
        "split_ms",
        "compress_ms",
        "decompress_ms",
        "merge_ms",
        "validation_ms",
        "selection_ms",
        "plan_ms",
        "host_to_device_stage_ms",
        "device_to_host_stage_ms",
        "output_alloc_ms",
        "python_marshal_ms",
        "write_ms",
        "read_ms",
        "package_assembly_ms",
        "codec_finalize_sync_ms",
    )
    stage_stats = {
        key: float(getattr(summary, key, 0.0) if summary else 0.0)
        for key in stage_keys
    }
    total_ms = float(getattr(summary, "total_ms", 0.0) if summary else 0.0)
    exported_stage_stats = dict(stage_stats)
    exported_stage_stats["codec_compress_ms"] = exported_stage_stats.pop("compress_ms")
    exported_stage_stats["codec_decompress_ms"] = exported_stage_stats.pop(
        "decompress_ms"
    )
    extended = {
        name: getattr(planner, name, 0) if planner else 0
        for name in (
            "assembly_device_copy_bytes", "input_h2d_bytes", "input_h2d_calls",
            "output_d2h_bytes", "output_d2h_calls",
            "output_staging_peak_bytes", "staging_peak_bytes", "adopted_payload_bytes",
            "runtime_planning_ms", "resource_query_ms", "restore_progress_completions",
        )
    }
    return {
        **extended,
        **exported_stage_stats,
        "total_ms": total_ms,
        "planned_batch_count": int(
            getattr(planner, "planned_batch_count", 0) if planner else 0
        ),
        "executed_batch_count": int(
            getattr(planner, "executed_batch_count", 0) if planner else 0
        ),
        "max_estimated_batch_bytes": int(
            getattr(planner, "max_estimated_batch_bytes", 0) if planner else 0
        ),
        "estimated_final_exp_payload_bytes": int(
            getattr(planner, "estimated_final_exp_payload_bytes", 0)
            if planner
            else 0
        ),
        "estimated_final_sm_payload_bytes": int(
            getattr(planner, "estimated_final_sm_payload_bytes", 0)
            if planner
            else 0
        ),
        "estimated_retained_exp_output_bytes": int(
            getattr(planner, "estimated_retained_exp_output_bytes", 0)
            if planner
            else 0
        ),
        "estimated_package_assembly_peak_bytes": int(
            getattr(planner, "estimated_package_assembly_peak_bytes", 0)
            if planner
            else 0
        ),
        "max_estimated_round_global_bytes": int(
            getattr(planner, "max_estimated_round_global_bytes", 0)
            if planner
            else 0
        ),
        "max_estimated_global_memory_bytes": int(
            getattr(planner, "max_estimated_global_memory_bytes", 0)
            if planner
            else 0
        ),
        "estimated_global_peak_exceeds_budget": int(
            getattr(planner, "estimated_global_peak_exceeds_budget", 0)
            if planner
            else 0
        ),
        "max_actual_scratch_peak_bytes": int(
            getattr(planner, "max_actual_scratch_peak_bytes", 0)
            if planner
            else 0
        ),
        "total_actual_scratch_allocated_bytes": int(
            getattr(planner, "total_actual_scratch_allocated_bytes", 0)
            if planner
            else 0
        ),
        "total_actual_scratch_allocation_count": int(
            getattr(planner, "total_actual_scratch_allocation_count", 0)
            if planner
            else 0
        ),
    }


_REPORT_MAX_KEYS = {
    "adapter_device_payload_bytes",
    "output_staging_peak_bytes",
    "staging_peak_bytes",
    "max_estimated_batch_bytes",
    "estimated_package_assembly_peak_bytes",
    "max_estimated_round_global_bytes",
    "max_estimated_global_memory_bytes",
    "max_actual_scratch_peak_bytes",
    "estimated_global_peak_exceeds_budget",
}


def _merge_report_stats(
    acc: dict[str, int | float] | None,
    stats: dict[str, int | float] | None,
) -> dict[str, int | float] | None:
    if not stats:
        return acc
    if acc is None:
        return dict(stats)
    for key, value in stats.items():
        if key in _REPORT_MAX_KEYS:
            acc[key] = max(float(acc.get(key, 0.0)), float(value))
        else:
            acc[key] = float(acc.get(key, 0.0)) + float(value)
    return acc
