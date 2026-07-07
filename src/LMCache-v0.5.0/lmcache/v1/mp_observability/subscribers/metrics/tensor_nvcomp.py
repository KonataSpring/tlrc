# SPDX-License-Identifier: Apache-2.0

"""OTel metrics subscriber for tensor_nvcomp compressed-at-rest events."""

# Future
from __future__ import annotations

# Third Party
from opentelemetry import metrics

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber


def _int_metadata(event: Event, key: str, default: int = 0) -> int:
    value = event.metadata.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_metadata(event: Event, key: str, default: float = 0.0) -> float:
    value = event.metadata.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class TensorNvcompMetricsSubscriber(EventSubscriber):
    """Maintains OTel metrics for LMCache tensor_nvcomp mode."""

    def __init__(self) -> None:
        meter = metrics.get_meter("lmcache.tensor_nvcomp")

        self._store_attempts = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_attempts",
            description="Total tensor_nvcomp compressed store attempts.",
            unit="objects",
        )
        self._store_successes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_successes",
            description="Total tensor_nvcomp compressed store successes.",
            unit="objects",
        )
        self._store_failures = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_failures",
            description="Total tensor_nvcomp compressed store failures.",
            unit="objects",
        )
        self._store_existing = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_existing_keys",
            description="Total tensor_nvcomp stores skipped by existing L1 keys.",
            unit="objects",
        )
        self._store_raw_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_raw_bytes",
            description="Total raw bytes considered by tensor_nvcomp store.",
            unit="bytes",
        )
        self._store_blob_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_blob_bytes",
            description="Total compressed blob bytes stored by tensor_nvcomp.",
            unit="bytes",
        )
        self._store_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_latency_ms",
            description="tensor_nvcomp store latency per compressed batch.",
            unit="ms",
        )
        self._store_compress_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_compress_latency_ms",
            description="tensor_nvcomp split/compress API latency per batch.",
            unit="ms",
        )
        self._store_allocate_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_allocate_latency_ms",
            description="tensor_nvcomp compressed L1 allocation latency per batch.",
            unit="ms",
        )
        self._store_blob_write_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_blob_write_latency_ms",
            description="tensor_nvcomp compact blob write latency per batch.",
            unit="ms",
        )

        self._retrieve_attempts = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_retrieve_attempts",
            description="Total tensor_nvcomp compressed retrieve attempts.",
            unit="objects",
        )
        self._retrieve_successes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_retrieve_successes",
            description="Total tensor_nvcomp compressed retrieve successes.",
            unit="objects",
        )
        self._retrieve_failures = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_retrieve_failures",
            description="Total tensor_nvcomp compressed retrieve failures.",
            unit="objects",
        )
        self._retrieve_raw_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_retrieve_raw_bytes",
            description="Total raw bytes represented by compressed retrieves.",
            unit="bytes",
        )
        self._retrieve_blob_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_retrieve_blob_bytes",
            description="Total compressed blob bytes read by tensor_nvcomp retrieve.",
            unit="bytes",
        )
        self._retrieve_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_retrieve_latency_ms",
            description="tensor_nvcomp retrieve latency per compressed batch.",
            unit="ms",
        )
        self._retrieve_decompress_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_retrieve_decompress_latency_ms",
            description="tensor_nvcomp decompress/merge API latency per batch.",
            unit="ms",
        )

        self._store_gather_batches = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_gather_batches",
            description="Total tensor_nvcomp GPU staging gather batches.",
            unit="batches",
        )
        self._store_gather_chunks = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_store_gather_chunks",
            description="Total chunks gathered for tensor_nvcomp compressed store.",
            unit="chunks",
        )
        self._store_gather_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_gather_latency_ms",
            description="tensor_nvcomp store gather latency per batch.",
            unit="ms",
        )
        self._store_gather_enqueue_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_store_gather_enqueue_latency_ms",
            description="tensor_nvcomp store gather kernel enqueue latency per batch.",
            unit="ms",
        )

        self._prefetch_compact_attempts = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_compact_attempts",
            description="Total tensor_nvcomp prefetched blob compaction attempts.",
            unit="objects",
        )
        self._prefetch_compact_successes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_compact_successes",
            description="Total tensor_nvcomp prefetched blob compaction successes.",
            unit="objects",
        )
        self._prefetch_compact_failures = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_compact_failures",
            description="Total tensor_nvcomp prefetched blob compaction failures.",
            unit="objects",
        )
        self._prefetch_compact_fallbacks = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_compact_fallbacks",
            description="Total tensor_nvcomp prefetch compactions kept in capacity storage.",
            unit="objects",
        )
        self._prefetch_capacity_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_capacity_bytes",
            description="Total capacity bytes seen by tensor_nvcomp prefetch compaction.",
            unit="bytes",
        )
        self._prefetch_blob_bytes = meter.create_counter(
            "lmcache_mp.tensor_nvcomp_prefetch_blob_bytes",
            description="Total compact blob bytes after tensor_nvcomp prefetch compaction.",
            unit="bytes",
        )
        self._prefetch_compact_latency = meter.create_histogram(
            "lmcache_mp.tensor_nvcomp_prefetch_compact_latency_ms",
            description="tensor_nvcomp prefetch blob compaction copy latency.",
            unit="ms",
        )

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {
            EventType.TENSOR_NVCOMP_STORE: self._on_store,
            EventType.TENSOR_NVCOMP_RETRIEVE: self._on_retrieve,
            EventType.TENSOR_NVCOMP_STORE_GATHER: self._on_store_gather,
            EventType.TENSOR_NVCOMP_PREFETCH_COMPACT: self._on_prefetch_compact,
        }

    def _on_store(self, event: Event) -> None:
        self._store_attempts.add(_int_metadata(event, "attempt_count"))
        self._store_successes.add(_int_metadata(event, "success_count"))
        self._store_failures.add(_int_metadata(event, "failure_count"))
        self._store_existing.add(_int_metadata(event, "existing_key_count"))
        self._store_raw_bytes.add(_int_metadata(event, "raw_bytes_total"))
        self._store_blob_bytes.add(_int_metadata(event, "blob_bytes_total"))
        self._store_latency.record(_float_metadata(event, "total_ms"))
        self._store_compress_latency.record(_float_metadata(event, "compress_ms"))
        self._store_allocate_latency.record(_float_metadata(event, "allocate_ms"))
        self._store_blob_write_latency.record(_float_metadata(event, "blob_write_ms"))

    def _on_retrieve(self, event: Event) -> None:
        self._retrieve_attempts.add(_int_metadata(event, "attempt_count"))
        self._retrieve_successes.add(_int_metadata(event, "success_count"))
        self._retrieve_failures.add(_int_metadata(event, "failure_count"))
        self._retrieve_raw_bytes.add(_int_metadata(event, "raw_bytes_total"))
        self._retrieve_blob_bytes.add(_int_metadata(event, "blob_bytes_total"))
        self._retrieve_latency.record(_float_metadata(event, "total_ms"))
        self._retrieve_decompress_latency.record(
            _float_metadata(event, "decompress_ms")
        )

    def _on_store_gather(self, event: Event) -> None:
        self._store_gather_batches.add(1)
        self._store_gather_chunks.add(_int_metadata(event, "batch_size"))
        self._store_gather_latency.record(_float_metadata(event, "gather_ms"))
        self._store_gather_enqueue_latency.record(
            _float_metadata(event, "gather_enqueue_ms")
        )

    def _on_prefetch_compact(self, event: Event) -> None:
        self._prefetch_compact_attempts.add(_int_metadata(event, "attempt_count", 1))
        self._prefetch_compact_successes.add(_int_metadata(event, "success_count"))
        self._prefetch_compact_failures.add(_int_metadata(event, "failure_count"))
        self._prefetch_compact_fallbacks.add(_int_metadata(event, "fallback_count"))
        self._prefetch_capacity_bytes.add(_int_metadata(event, "capacity_bytes"))
        self._prefetch_blob_bytes.add(_int_metadata(event, "blob_bytes"))
        self._prefetch_compact_latency.record(_float_metadata(event, "copy_ms"))
