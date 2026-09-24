# SPDX-License-Identifier: Apache-2.0
"""tlrc compressed-at-rest metrics for LMCache MP mode."""

# ------------------for lmcache+tlrc------------------
from __future__ import annotations

from typing import Any
import threading


class TlrcMetrics:
    """Thread-safe cumulative counters for LMCache tlrc mode."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, int | float] = {
            "store_attempt_count": 0,
            "store_success_count": 0,
            "store_existing_key_count": 0,
            "store_failure_count": 0,
            "store_raw_bytes_total": 0,
            "store_success_raw_bytes_total": 0,
            "store_blob_bytes_total": 0,
            "store_total_ms_sum": 0.0,
            "store_split_compress_api_ms_sum": 0.0,
            "store_compact_blob_allocate_ms_sum": 0.0,
            "store_compact_blob_write_ms_sum": 0.0,
            "store_max_total_ms": 0.0,
            "store_gather_batch_count": 0,
            "store_gather_chunk_count": 0,
            "store_gather_ms_sum": 0.0,
            "store_gather_enqueue_ms_sum": 0.0,
            "store_report_count": 0,
            "store_report_split_ms_sum": 0.0,
            "store_report_codec_compress_ms_sum": 0.0,
            "store_report_plan_ms_sum": 0.0,
            "store_report_package_assembly_ms_sum": 0.0,
            "store_report_codec_finalize_sync_ms_sum": 0.0,
            "store_report_total_ms_sum": 0.0,
            "store_report_planned_batch_count_total": 0,
            "store_report_executed_batch_count_total": 0,
            "store_report_max_estimated_batch_bytes": 0,
            "store_report_max_actual_scratch_peak_bytes": 0,
            "store_report_total_actual_scratch_allocated_bytes": 0,
            "store_report_total_actual_scratch_allocation_count": 0,
            "retrieve_compressed_attempt_count": 0,
            "retrieve_compressed_success_count": 0,
            "retrieve_compressed_error_count": 0,
            "retrieve_compressed_raw_bytes_total": 0,
            "retrieve_compressed_blob_bytes_total": 0,
            "retrieve_compressed_total_ms_sum": 0.0,
            "retrieve_decompress_merge_api_ms_sum": 0.0,
            "retrieve_compressed_max_total_ms": 0.0,
            "retrieve_report_count": 0,
            "retrieve_report_codec_decompress_ms_sum": 0.0,
            "retrieve_report_merge_ms_sum": 0.0,
            "retrieve_report_plan_ms_sum": 0.0,
            "retrieve_report_total_ms_sum": 0.0,
            "retrieve_report_planned_batch_count_total": 0,
            "retrieve_report_executed_batch_count_total": 0,
            "retrieve_report_max_estimated_batch_bytes": 0,
            "retrieve_report_max_actual_scratch_peak_bytes": 0,
            "retrieve_report_total_actual_scratch_allocated_bytes": 0,
            "retrieve_report_total_actual_scratch_allocation_count": 0,
            "retrieve_raw_fallback_count": 0,
            "retrieve_raw_fallback_bytes_total": 0,
            "retrieve_error_tensor_count_mismatch_count": 0,
            "retrieve_error_shape_mismatch_count": 0,
            "retrieve_error_dtype_mismatch_count": 0,
            "retrieve_error_cuda_count": 0,
            "retrieve_error_nvcomp_count": 0,
            "retrieve_error_other_count": 0,
        }
        self._last_retrieve_error_type = ""
        self._last_retrieve_error_message = ""

    def _update(
        self,
        updates: dict[str, int | float],
        *,
        maxima: dict[str, int | float] | None = None,
        last_error: tuple[str, str] | None = None,
    ) -> None:
        with self._lock:
            for key, value in updates.items():
                self._values[key] = self._values.get(key, 0) + value
            for key, value in (maxima or {}).items():
                self._values[key] = max(self._values.get(key, 0), value)
            if last_error is not None:
                self._last_retrieve_error_type = last_error[0]
                self._last_retrieve_error_message = last_error[1]

    def record_store(
        self,
        *,
        success: bool,
        existing_key: bool,
        raw_bytes: int,
        blob_bytes: int,
        total_ms: float,
        compress_ms: float,
        allocate_ms: float,
        blob_write_ms: float,
    ) -> None:
        updates: dict[str, int | float] = {
            "store_attempt_count": 1,
            "store_raw_bytes_total": raw_bytes,
            "store_success_raw_bytes_total": raw_bytes if success else 0,
            "store_blob_bytes_total": blob_bytes if success else 0,
            "store_total_ms_sum": total_ms,
            "store_split_compress_api_ms_sum": compress_ms,
            "store_compact_blob_allocate_ms_sum": allocate_ms,
            "store_compact_blob_write_ms_sum": blob_write_ms,
        }
        if success:
            updates["store_success_count"] = 1
        elif existing_key:
            updates["store_existing_key_count"] = 1
        else:
            updates["store_failure_count"] = 1
        self._update(updates, maxima={"store_max_total_ms": total_ms})

    def record_store_gather(
        self,
        *,
        batch_size: int,
        gather_ms: float,
        gather_enqueue_ms: float,
    ) -> None:
        if batch_size <= 0:
            return
        self._update(
            {
                "store_gather_batch_count": 1,
                "store_gather_chunk_count": int(batch_size),
                "store_gather_ms_sum": float(gather_ms),
                "store_gather_enqueue_ms_sum": float(gather_enqueue_ms),
            }
        )

    def record_store_report(self, stats: dict[str, int | float] | None) -> None:
        if not stats:
            return
        self.record_adapter_report("store", stats)
        self._update(
            {
                "store_report_count": 1,
                "store_report_split_ms_sum": float(stats.get("split_ms", 0.0)),
                "store_report_codec_compress_ms_sum": float(
                    stats.get("codec_compress_ms", 0.0)
                ),
                "store_report_plan_ms_sum": float(stats.get("plan_ms", 0.0)),
                "store_report_package_assembly_ms_sum": float(
                    stats.get("package_assembly_ms", 0.0)
                ),
                "store_report_codec_finalize_sync_ms_sum": float(
                    stats.get("codec_finalize_sync_ms", 0.0)
                ),
                "store_report_total_ms_sum": float(stats.get("total_ms", 0.0)),
                "store_report_planned_batch_count_total": int(
                    stats.get("planned_batch_count", 0)
                ),
                "store_report_executed_batch_count_total": int(
                    stats.get("executed_batch_count", 0)
                ),
                "store_report_total_actual_scratch_allocated_bytes": int(
                    stats.get("total_actual_scratch_allocated_bytes", 0)
                ),
                "store_report_total_actual_scratch_allocation_count": int(
                    stats.get("total_actual_scratch_allocation_count", 0)
                ),
            },
            maxima={
                "store_report_max_estimated_batch_bytes": int(
                    stats.get("max_estimated_batch_bytes", 0)
                ),
                "store_report_max_actual_scratch_peak_bytes": int(
                    stats.get("max_actual_scratch_peak_bytes", 0)
                ),
            },
        )

    def record_retrieve_report(self, stats: dict[str, int | float] | None) -> None:
        if not stats:
            return
        self.record_adapter_report("retrieve", stats)
        self._update(
            {
                "retrieve_report_count": 1,
                "retrieve_report_codec_decompress_ms_sum": float(
                    stats.get("codec_decompress_ms", 0.0)
                ),
                "retrieve_report_merge_ms_sum": float(stats.get("merge_ms", 0.0)),
                "retrieve_report_plan_ms_sum": float(stats.get("plan_ms", 0.0)),
                "retrieve_report_total_ms_sum": float(stats.get("total_ms", 0.0)),
                "retrieve_report_planned_batch_count_total": int(
                    stats.get("planned_batch_count", 0)
                ),
                "retrieve_report_executed_batch_count_total": int(
                    stats.get("executed_batch_count", 0)
                ),
                "retrieve_report_total_actual_scratch_allocated_bytes": int(
                    stats.get("total_actual_scratch_allocated_bytes", 0)
                ),
                "retrieve_report_total_actual_scratch_allocation_count": int(
                    stats.get("total_actual_scratch_allocation_count", 0)
                ),
            },
            maxima={
                "retrieve_report_max_estimated_batch_bytes": int(
                    stats.get("max_estimated_batch_bytes", 0)
                ),
                "retrieve_report_max_actual_scratch_peak_bytes": int(
                    stats.get("max_actual_scratch_peak_bytes", 0)
                ),
            },
        )

    def record_adapter_report(self, phase: str, stats: dict[str, int | float] | None) -> None:
        """Extended core/adapter intervals and transfer counts, when enabled."""
        if not stats:
            return
        fields = (
            "adapter_prepare_ms", "adapter_core_ms", "adapter_metadata_ms",
            "adapter_device_allocate_ms", "adapter_h2d_enqueue_ms", "adapter_h2d_gpu_ms",
            "adapter_h2d_bytes", "adapter_h2d_calls", "adapter_d2h_enqueue_ms",
            "adapter_d2h_bytes", "adapter_d2h_calls", "adapter_d2h_wait_ms", "adapter_prefix_bytes",
            "adapter_geometry_cache_hits",
        )
        updates = {f"{phase}_{field}_sum": stats[field] for field in fields if field in stats}
        for field in ("assembly_device_copy_bytes", "input_h2d_bytes", "input_h2d_calls",
                      "output_d2h_bytes", "output_d2h_calls",
                      "adopted_payload_bytes", "runtime_planning_ms", "resource_query_ms",
                      "restore_progress_completions"):
            if field in stats:
                updates[f"{phase}_core_{field}_sum"] = stats[field]
        maxima = {}
        for field in ("adapter_device_payload_bytes", "output_staging_peak_bytes", "staging_peak_bytes"):
            if field in stats:
                maxima[f"{phase}_{field}_max"] = stats[field]
        self._update(updates, maxima=maxima)

    def record_retrieve_raw_fallback(self, *, raw_bytes: int) -> None:
        self._update(
            {
                "retrieve_raw_fallback_count": 1,
                "retrieve_raw_fallback_bytes_total": raw_bytes,
            }
        )

    def record_retrieve_compressed(
        self,
        *,
        success: bool,
        raw_bytes: int,
        blob_bytes: int,
        total_ms: float,
        decompress_ms: float,
        error: BaseException | None = None,
    ) -> None:
        updates: dict[str, int | float] = {
            "retrieve_compressed_attempt_count": 1,
            "retrieve_compressed_success_count": 1 if success else 0,
            "retrieve_compressed_error_count": 0 if success else 1,
            "retrieve_compressed_raw_bytes_total": raw_bytes,
            "retrieve_compressed_blob_bytes_total": blob_bytes,
            "retrieve_compressed_total_ms_sum": total_ms,
            "retrieve_decompress_merge_api_ms_sum": decompress_ms,
        }
        last_error: tuple[str, str] | None = None
        if not success:
            reason = _classify_retrieve_error(error)
            updates[f"retrieve_error_{reason}_count"] = 1
            last_error = (
                type(error).__name__ if error else "",
                _short_error_message(error),
            )
        self._update(
            updates,
            maxima={"retrieve_compressed_max_total_ms": total_ms},
            last_error=last_error,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            values = dict(self._values)
            last_error_type = self._last_retrieve_error_type
            last_error_message = self._last_retrieve_error_message
        store_blob = int(values.get("store_blob_bytes_total", 0))
        retrieve_blob = int(values.get("retrieve_compressed_blob_bytes_total", 0))
        values["store_compression_ratio"] = (
            float(values.get("store_success_raw_bytes_total", 0)) / store_blob
            if store_blob > 0
            else 0.0
        )
        values["retrieve_compressed_compression_ratio"] = (
            float(values.get("retrieve_compressed_raw_bytes_total", 0)) / retrieve_blob
            if retrieve_blob > 0
            else 0.0
        )
        values["retrieve_last_error_type"] = last_error_type
        values["retrieve_last_error_message"] = last_error_message
        return values


def _short_error_message(error: BaseException | None) -> str:
    if error is None:
        return ""
    message = str(error).replace("\n", " ").strip()
    return message[:240]


def _classify_retrieve_error(error: BaseException | None) -> str:
    if error is None:
        return "other"
    text = f"{type(error).__name__}: {error}".lower()
    if "tensor count" in text or "memory object count" in text:
        return "tensor_count_mismatch"
    if "shape" in text:
        return "shape_mismatch"
    if "dtype" in text:
        return "dtype_mismatch"
    if "nvcomp" in text:
        return "nvcomp"
    if "cuda" in text or "cuda error" in text:
        return "cuda"
    return "other"


# ------------------for lmcache+tlrc------------------
