# SPDX-License-Identifier: Apache-2.0
"""tlrc compressed-at-rest controller for LMCache MP mode."""

# ------------------for lmcache+tlrc------------------
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Sequence
import time

import torch

from lmcache.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_compression_blob import (
    CompressedMemoryObj,
    _byte_layout_desc,
    _logical_bytes,
)
from lmcache.v1.distributed.l1_compression_metrics import TlrcMetrics
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

if TYPE_CHECKING:
    from lmcache.v1.distributed.config import TlrcModeConfig
    from lmcache.v1.distributed.l1_manager import L1Manager

logger = init_logger(__name__)


class L1CompressionController:
    """Runs tlrc directly from LMCache GPU staging slots."""

    def __init__(self, l1_manager: "L1Manager", config: "TlrcModeConfig") -> None:
        if config.type != "tlrc":
            raise ValueError(f"unsupported tlrc mode type: {config.type!r}")
        module = import_module("tlrc.integrations.lmcache.codec")
        self._codec = module.create_tlrc_blob_codec(config.kwargs)
        self._store_batch_chunks = config.store_batch_chunks
        self._l1_manager = l1_manager
        self._metrics = TlrcMetrics()
        self._event_bus = get_event_bus()

    @property
    def store_batch_chunks(self) -> int:
        return self._store_batch_chunks

    @property
    def batch_bytes(self) -> int:
        return self._codec.batch_bytes

    def report_status(self) -> dict[str, Any]:
        return {
            "is_healthy": True,
            "store_batch_chunks": self._store_batch_chunks,
            "metrics": self._metrics.snapshot(),
        }

    def should_store_gpu_staging(self, key: ObjectKey) -> bool:
        return not self._l1_manager.contains_key(key)

    def record_store_gather(
        self,
        *,
        batch_size: int,
        gather_ms: float,
        gather_enqueue_ms: float,
    ) -> None:
        self._metrics.record_store_gather(
            batch_size=batch_size,
            gather_ms=gather_ms,
            gather_enqueue_ms=gather_enqueue_ms,
        )
        self._publish_metrics_event(
            EventType.TLRC_STORE_GATHER,
            {
                "batch_size": int(batch_size),
                "gather_ms": float(gather_ms),
                "gather_enqueue_ms": float(gather_enqueue_ms),
            },
        )

    def store_gpu_staging_batch(
        self,
        items: Sequence[tuple[ObjectKey, Sequence[torch.Tensor]]],
        raw_layout_desc: MemoryLayoutDesc,
        *,
        external_stream: int,
    ) -> tuple[list[tuple[ObjectKey, int | None]], list[ObjectKey]]:
        """Compress gathered chunks into exact-sized host destinations.

        Each item pairs one ObjectKey with the contiguous CUDA staging views
        of its chunk. Whole chunks are batched by bytes; each chunk has its own
        self-contained L1 blob, so the
        per-key cache object model is unchanged.

        Returns ``(results, alloc_failed_keys)`` where ``results`` maps each
        key (in input order) to the inserted blob's physical size, or None
        when the key was skipped (already present) or failed.
        """
        if not items:
            return [], []
        keys = [key for key, _ in items]
        raw_bytes = _logical_bytes(raw_layout_desc)
        total_t0 = time.perf_counter()

        staged: list[CompressedMemoryObj | None] = [None] * len(items)
        blob_bytes_by_key = [0] * len(items)
        alloc_failed_keys: list[ObjectKey] = []
        allocate_ms, blob_write_ms = 0.0, 0.0
        visited: set[int] = set()

        def allocate(index: int, layout: Any) -> MemoryObj | None:
            nonlocal allocate_ms
            if index < 0 or index >= len(items) or index in visited:
                raise ValueError("invalid or duplicate TLRC destination index")
            visited.add(index)
            size = int(layout.serialized_size)
            if size <= 0:
                raise ValueError("tlrc blob size must be positive")
            blob_bytes_by_key[index] = size
            if size > raw_bytes:
                return None  # Admission remains host policy, with no allocation.
            start = time.perf_counter()
            try:
                storage = self._allocate_one_untracked(
                    _byte_layout_desc(size),
                    error_message="not enough L1 memory for compressed KV blob")
            except MemoryError:
                alloc_failed_keys.append(keys[index])
                return None
            finally:
                allocate_ms += (time.perf_counter() - start) * 1000
            try:
                staged[index] = CompressedMemoryObj(storage, raw_layout_desc, size)
            except BaseException:
                self._l1_manager.free_untracked([storage])
                raise
            return staged[index]

        compress_t0 = time.perf_counter()
        try:
            report_stats = self._codec.compress_tensor_groups_into(
                [tensors for _, tensors in items], allocate, external_stream=external_stream)
            if len(visited) != len(items):
                raise RuntimeError("tlrc returned an unexpected blob count")
            # The native call has completed every write and protects destinations
            # through exceptional stream draining. No controller CUDA wait.
            compress_ms = (time.perf_counter() - compress_t0) * 1000
            self._metrics.record_store_report(report_stats)
        except BaseException:
            self._release_untracked_noexcept([obj for obj in staged if obj is not None],
                                             context="failed direct tlrc store")
            total_ms = (time.perf_counter() - total_t0) * 1000
            compress_ms = (time.perf_counter() - compress_t0) * 1000
            for index in range(len(keys)):
                self._metrics.record_store(
                    success=False, existing_key=False, raw_bytes=raw_bytes,
                    blob_bytes=blob_bytes_by_key[index], total_ms=total_ms / len(keys),
                    compress_ms=compress_ms / len(keys), allocate_ms=allocate_ms / len(keys),
                    blob_write_ms=0.0)
            self._publish_store_event(
                attempt_count=len(keys), success_count=0, existing_key_count=0,
                raw_bytes_total=raw_bytes * len(keys), blob_bytes_total=0,
                total_ms=total_ms, compress_ms=compress_ms, allocate_ms=allocate_ms,
                blob_write_ms=0.0)
            raise

        results: list[tuple[ObjectKey, int | None]] = []
        existing_flags: list[bool] = []
        inserted_keys: list[ObjectKey] = []
        try:
            for index, (key, compressed_obj) in enumerate(
                zip(keys, staged, strict=True)
            ):
                if compressed_obj is None:
                    results.append((key, None))
                    existing_flags.append(False)
                    continue
                physical_size = compressed_obj.get_physical_size()
                if self._l1_manager.insert_unpublished_if_absent(
                    key,
                    compressed_obj,
                ):
                    # L1 now owns the object. Keep the writes unpublished until
                    # the transfer module has completed the whole prefix batch.
                    staged[index] = None
                    inserted_keys.append(key)
                    results.append((key, physical_size))
                    existing_flags.append(False)
                else:
                    self._l1_manager.free_untracked([compressed_obj])
                    staged[index] = None
                    results.append((key, None))
                    existing_flags.append(True)
        except BaseException:
            # The caller cannot publish a partially returned result. Roll back
            # every unpublished insertion from this call and release all
            # candidates whose ownership was not transferred to L1.
            try:
                self._l1_manager.discard_unpublished_writes(inserted_keys)
            except Exception:
                logger.exception("Failed to roll back tlrc unpublished L1 writes")
            remaining = [obj for obj in staged if obj is not None]
            if remaining:
                try:
                    self._l1_manager.free_untracked(remaining)
                except Exception:
                    logger.exception("Failed to release tlrc staged L1 objects")
            raise

        try:
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            for index, (_, physical_size) in enumerate(results):
                self._metrics.record_store(
                    success=physical_size is not None,
                    existing_key=existing_flags[index],
                    raw_bytes=raw_bytes,
                    blob_bytes=blob_bytes_by_key[index],
                    total_ms=total_ms / len(keys),
                    compress_ms=compress_ms / len(keys),
                    allocate_ms=allocate_ms / len(keys),
                    blob_write_ms=blob_write_ms / len(keys),
                )
            success_count = sum(
                1 for _, physical_size in results if physical_size is not None
            )
            existing_key_count = sum(1 for flag in existing_flags if flag)
            self._publish_store_event(
                attempt_count=len(keys),
                success_count=success_count,
                existing_key_count=existing_key_count,
                raw_bytes_total=raw_bytes * len(keys),
                blob_bytes_total=sum(
                    int(physical_size)
                    for _, physical_size in results
                    if physical_size is not None
                ),
                total_ms=total_ms,
                compress_ms=compress_ms,
                allocate_ms=allocate_ms,
                blob_write_ms=blob_write_ms,
            )
        except BaseException:
            # Ownership has moved into unpublished L1 entries, but the caller
            # has not yet received the key list needed to publish or discard
            # them. Keep that handoff atomic even if observability fails.
            try:
                self._l1_manager.discard_unpublished_writes(inserted_keys)
            except Exception:
                logger.exception(
                    "Failed to roll back tlrc L1 writes after post-insert failure"
                )
            raise
        return results, alloc_failed_keys

    def restore_gpu_staging_batch(
        self,
        memory_objs: Sequence[MemoryObj],
        tensor_groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> list[bool]:
        """Decompress all compressed blobs of one retrieve batch together.

        Returns one flag per input object: True when the object was a
        compressed blob and has been restored into its CUDA views; False for
        raw objects, which the caller must copy through the original H2D
        fallback path.
        """
        if len(memory_objs) != len(tensor_groups):
            raise ValueError(
                "memory object count must match GPU tensor group count: "
                f"{len(memory_objs)} vs {len(tensor_groups)}"
            )
        restored = [False] * len(memory_objs)
        compressed_indices = [
            index
            for index, memory_obj in enumerate(memory_objs)
            if isinstance(memory_obj, CompressedMemoryObj)
        ]
        compressed_index_set = set(compressed_indices)
        for index, memory_obj in enumerate(memory_objs):
            if index not in compressed_index_set:
                self._metrics.record_retrieve_raw_fallback(
                    raw_bytes=int(memory_obj.get_size())
                )
        if not compressed_indices:
            return restored

        srcs = [memory_objs[index] for index in compressed_indices]
        groups = [tensor_groups[index] for index in compressed_indices]
        total_t0 = time.perf_counter()
        decompress_ms = 0.0
        error: BaseException | None = None
        try:
            decompress_t0 = time.perf_counter()
            report_stats = self._codec.decompress_blobs_to_tensor_groups(
                srcs,
                groups,
                external_stream=external_stream,
            )
            self._metrics.record_retrieve_report(report_stats)
            decompress_ms = (time.perf_counter() - decompress_t0) * 1000.0
        except BaseException as exc:
            error = exc
            raise
        finally:
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            for src in srcs:
                self._metrics.record_retrieve_compressed(
                    success=error is None,
                    raw_bytes=int(src.raw_size),
                    blob_bytes=int(src.get_physical_size()),
                    total_ms=total_ms / len(srcs),
                    decompress_ms=decompress_ms / len(srcs),
                    error=error,
                )
            self._publish_retrieve_event(
                attempt_count=len(srcs),
                success_count=len(srcs) if error is None else 0,
                raw_bytes_total=sum(int(src.raw_size) for src in srcs),
                blob_bytes_total=sum(int(src.get_physical_size()) for src in srcs),
                total_ms=total_ms,
                decompress_ms=decompress_ms,
            )
        for index in compressed_indices:
            restored[index] = True
        return restored

    def max_serialized_size(self, raw_layout_desc: MemoryLayoutDesc) -> int:
        """Largest blob admitted by the existing compressed-store policy."""
        return _logical_bytes(raw_layout_desc)

    def serialized_layout(
        self,
        serialized_size: int,
        raw_layout_desc: MemoryLayoutDesc,
    ) -> MemoryLayoutDesc:
        """Build the exact byte layout reported by the selected L2 object."""
        max_size = self.max_serialized_size(raw_layout_desc)
        if serialized_size <= 0 or serialized_size > max_size:
            raise ValueError(
                "tlrc serialized size must be in "
                f"[1, {max_size}], got {serialized_size}"
            )
        return _byte_layout_desc(serialized_size)

    def _allocate_one_untracked(
        self,
        layout_desc: MemoryLayoutDesc,
        *,
        error_message: str,
    ) -> MemoryObj:
        """Allocate exactly one object or release every partial allocation."""
        err, objects = self._l1_manager.allocate_untracked(layout_desc, 1)
        if err == L1Error.SUCCESS and len(objects) == 1:
            return objects[0]

        self._release_untracked_noexcept(
            objects,
            context="partial L1 allocation",
        )
        raise MemoryError(error_message)

    def _release_untracked_noexcept(
        self,
        objects: Sequence[MemoryObj],
        *,
        context: str,
    ) -> None:
        """Best-effort rollback that never masks the primary failure."""
        if not objects:
            return
        try:
            free_result = self._l1_manager.free_untracked(list(objects))
            if free_result != L1Error.SUCCESS:
                logger.error(
                    "Failed to release %s: %s",
                    context,
                    free_result,
                )
        except Exception:
            logger.exception("Failed to release %s", context)

    def wrap_prefetched_blob(
        self,
        storage: MemoryObj,
        raw_layout_desc: MemoryLayoutDesc,
    ) -> CompressedMemoryObj:
        """Validate and wrap an exact-size L2 blob without copying it."""
        loaded_size = int(storage.get_size())
        if loaded_size <= 0:
            raise ValueError(
                f"prefetched tlrc blob has a non-positive size: {loaded_size}"
            )
        declared_size = int(self._codec.declared_blob_size(storage))
        if declared_size != loaded_size:
            raise ValueError(
                "prefetched tlrc blob size mismatch: "
                f"lookup/load reserved {loaded_size} bytes, container declares "
                f"{declared_size}"
            )
        return CompressedMemoryObj(storage, raw_layout_desc, declared_size)

    def close(self) -> None:
        """Nothing to release; kept for the StorageManager close protocol."""
        return

    def _publish_store_event(
        self,
        *,
        attempt_count: int,
        success_count: int,
        existing_key_count: int,
        raw_bytes_total: int,
        blob_bytes_total: int,
        total_ms: float,
        compress_ms: float,
        allocate_ms: float,
        blob_write_ms: float,
    ) -> None:
        self._publish_metrics_event(
            EventType.TLRC_STORE,
            {
                "attempt_count": int(attempt_count),
                "success_count": int(success_count),
                "failure_count": int(
                    max(0, attempt_count - success_count - existing_key_count)
                ),
                "existing_key_count": int(existing_key_count),
                "raw_bytes_total": int(raw_bytes_total),
                "blob_bytes_total": int(blob_bytes_total),
                "total_ms": float(total_ms),
                "compress_ms": float(compress_ms),
                "allocate_ms": float(allocate_ms),
                "blob_write_ms": float(blob_write_ms),
            },
        )

    def _publish_retrieve_event(
        self,
        *,
        attempt_count: int,
        success_count: int,
        raw_bytes_total: int,
        blob_bytes_total: int,
        total_ms: float,
        decompress_ms: float,
    ) -> None:
        self._publish_metrics_event(
            EventType.TLRC_RETRIEVE,
            {
                "attempt_count": int(attempt_count),
                "success_count": int(success_count),
                "failure_count": int(max(0, attempt_count - success_count)),
                "raw_bytes_total": int(raw_bytes_total),
                "blob_bytes_total": int(blob_bytes_total),
                "total_ms": float(total_ms),
                "decompress_ms": float(decompress_ms),
            },
        )

    def _publish_metrics_event(
        self, event_type: EventType, metadata: dict[str, int | float]
    ) -> None:
        if self._event_bus.has_subscribers(event_type):
            self._event_bus.publish(Event(event_type=event_type, metadata=metadata))


# ------------------for lmcache+tlrc------------------
