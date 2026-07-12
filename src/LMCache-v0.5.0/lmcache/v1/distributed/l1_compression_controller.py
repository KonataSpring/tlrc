# SPDX-License-Identifier: Apache-2.0
"""tensor_cucomp compressed-at-rest controller for LMCache MP mode."""

# ------------------for lmcache+tensor_cucomp------------------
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
from lmcache.v1.distributed.l1_compression_metrics import TensorCuCompMetrics
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

if TYPE_CHECKING:
    from lmcache.v1.distributed.config import TensorCuCompModeConfig
    from lmcache.v1.distributed.l1_manager import L1Manager

logger = init_logger(__name__)


class L1CompressionController:
    """Runs tensor_cucomp directly from LMCache GPU staging slots."""

    def __init__(
        self, l1_manager: "L1Manager", config: "TensorCuCompModeConfig"
    ) -> None:
        if config.type != "tensor_cucomp":
            raise ValueError(f"unsupported tensor_cucomp mode type: {config.type!r}")
        module = import_module("tensor_cucomp.integrations.lmcache")
        self._codec = module.create_tensor_cucomp_blob_codec(config.kwargs)
        self._store_batch_chunks = config.store_batch_chunks
        self._l1_manager = l1_manager
        self._metrics = TensorCuCompMetrics()
        self._event_bus = get_event_bus()

    @property
    def store_batch_chunks(self) -> int:
        return self._store_batch_chunks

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
            EventType.TENSOR_CUCOMP_STORE_GATHER,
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
        """Compress a batch of gathered chunks in one codec call.

        Each item pairs one ObjectKey with the contiguous CUDA staging views
        of its chunk. All chunks share one ``tensors_split_compress`` call;
        every chunk still becomes its own self-contained L1 blob, so the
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

        try:
            compress_t0 = time.perf_counter()
            parts_list, report_stats = (
                self._codec.compress_tensor_groups_to_parts_with_report(
                    [tensors for _, tensors in items],
                    external_stream=external_stream,
                )
            )
            if len(parts_list) != len(items):
                raise RuntimeError(
                    "tensor_cucomp returned an unexpected blob count: "
                    f"{len(parts_list)} for {len(items)} input chunks"
                )
            self._metrics.record_store_report(report_stats)
            compress_ms = (time.perf_counter() - compress_t0) * 1000.0
        except Exception:
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            for _ in keys:
                self._metrics.record_store(
                    success=False,
                    existing_key=False,
                    raw_bytes=raw_bytes,
                    blob_bytes=0,
                    total_ms=total_ms / len(keys),
                    compress_ms=0.0,
                    allocate_ms=0.0,
                    blob_write_ms=0.0,
                )
            self._publish_store_event(
                attempt_count=len(keys),
                success_count=0,
                existing_key_count=0,
                raw_bytes_total=raw_bytes * len(keys),
                blob_bytes_total=0,
                total_ms=total_ms,
                compress_ms=0.0,
                allocate_ms=0.0,
                blob_write_ms=0.0,
            )
            raise

        # Stage every blob first. write_blob_parts() enqueues async D2H
        # copies from the shared device package into the pinned L1 blobs,
        # so nothing may be inserted or freed before the stream sync below.
        staged: list[CompressedMemoryObj | None] = [None] * len(items)
        rollback_objects: list[MemoryObj] = []
        blob_bytes_by_key: list[int] = [0] * len(items)
        alloc_failed_keys: list[ObjectKey] = []
        allocate_ms = 0.0
        blob_write_ms = 0.0
        write_error: BaseException | None = None
        for index, ((key, _), parts) in enumerate(
            zip(items, parts_list, strict=True)
        ):
            if write_error is not None:
                continue
            try:
                serialized_size = int(parts.serialized_size)
                if serialized_size <= 0:
                    raise ValueError(
                        "tensor_cucomp blob size must be positive, got "
                        f"{serialized_size} for {key}"
                    )
                blob_bytes_by_key[index] = serialized_size
                # L2 prefetch reserves one raw-sized byte buffer before the L2
                # adapter starts its load. The current L2 lookup contract does
                # not return each stored object's byte length, so publishing an
                # expanded blob would make a later L2 -> L1 load target too small.
                # Skip that cache object instead of admitting an unreloadable blob.
                if serialized_size > raw_bytes:
                    logger.warning(
                        "Skipping expanded tensor_cucomp KV blob for %s: "
                        "%d serialized bytes exceed the %d-byte raw capacity",
                        key,
                        serialized_size,
                        raw_bytes,
                    )
                    continue
                compressed_obj, one_allocate_ms, one_write_ms = (
                    self._allocate_compressed_obj(
                        parts,
                        raw_layout_desc,
                        external_stream=external_stream,
                        rollback_objects=rollback_objects,
                    )
                )
                allocate_ms += one_allocate_ms
                blob_write_ms += one_write_ms
                staged[index] = compressed_obj
            except MemoryError:
                logger.warning(
                    "Not enough L1 memory for compressed KV blob of %s", key
                )
                alloc_failed_keys.append(key)
            except BaseException as exc:
                write_error = exc

        # Drain the enqueued D2H copies before publishing or freeing any
        # blob, and before dropping the parts that keep the shared device
        # package alive.
        try:
            if any(obj is not None for obj in staged) or rollback_objects:
                self._codec.synchronize_external_stream(external_stream)
        except BaseException:
            del parts_list
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            self._release_untracked_noexcept(
                [obj for obj in staged if obj is not None] + rollback_objects,
                context="failed tensor_cucomp store stream synchronization",
            )
            rollback_objects.clear()
            for index in range(len(staged)):
                self._metrics.record_store(
                    success=False,
                    existing_key=False,
                    raw_bytes=raw_bytes,
                    blob_bytes=blob_bytes_by_key[index],
                    total_ms=total_ms / len(keys),
                    compress_ms=compress_ms / len(keys),
                    allocate_ms=allocate_ms / len(keys),
                    blob_write_ms=blob_write_ms / len(keys),
                )
            self._publish_store_event(
                attempt_count=len(keys),
                success_count=0,
                existing_key_count=0,
                raw_bytes_total=raw_bytes * len(keys),
                blob_bytes_total=0,
                total_ms=total_ms,
                compress_ms=compress_ms,
                allocate_ms=allocate_ms,
                blob_write_ms=blob_write_ms,
            )
            raise
        del parts_list

        if write_error is not None:
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            self._release_untracked_noexcept(
                [obj for obj in staged if obj is not None] + rollback_objects,
                context="failed tensor_cucomp blob staging",
            )
            rollback_objects.clear()
            for index in range(len(staged)):
                self._metrics.record_store(
                    success=False,
                    existing_key=False,
                    raw_bytes=raw_bytes,
                    blob_bytes=blob_bytes_by_key[index],
                    total_ms=total_ms / len(keys),
                    compress_ms=compress_ms / len(keys),
                    allocate_ms=allocate_ms / len(keys),
                    blob_write_ms=blob_write_ms / len(keys),
                )
            self._publish_store_event(
                attempt_count=len(keys),
                success_count=0,
                existing_key_count=0,
                raw_bytes_total=raw_bytes * len(keys),
                blob_bytes_total=0,
                total_ms=total_ms,
                compress_ms=compress_ms,
                allocate_ms=allocate_ms,
                blob_write_ms=blob_write_ms,
            )
            raise write_error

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
                logger.exception(
                    "Failed to roll back tensor_cucomp unpublished L1 writes"
                )
            remaining = [obj for obj in staged if obj is not None]
            if remaining:
                try:
                    self._l1_manager.free_untracked(remaining)
                except Exception:
                    logger.exception(
                        "Failed to release tensor_cucomp staged L1 objects"
                    )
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
                    "Failed to roll back tensor_cucomp L1 writes after "
                    "post-insert failure"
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

    def estimate_serialized_layout(
        self, raw_layout_desc: MemoryLayoutDesc
    ) -> MemoryLayoutDesc:
        # Prefetch L1 reserve sizing: same per-chunk raw KV footprint as baseline.
        return _byte_layout_desc(_logical_bytes(raw_layout_desc))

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

    def _allocate_compressed_obj(
        self,
        parts: Any,
        raw_layout_desc: MemoryLayoutDesc,
        *,
        external_stream: int,
        rollback_objects: list[MemoryObj],
    ) -> tuple[CompressedMemoryObj, float, float]:
        serialized_size = int(parts.serialized_size)
        allocate_t0 = time.perf_counter()
        storage = self._allocate_one_untracked(
            _byte_layout_desc(serialized_size),
            error_message="not enough L1 memory for compressed KV blob",
        )
        allocate_ms = (time.perf_counter() - allocate_t0) * 1000.0
        blob_write_ms = 0.0
        try:
            tensor = storage.tensor
            if tensor is None:
                raise ValueError("compressed KV storage must be tensor-backed")
            write_t0 = time.perf_counter()
            written = int(
                self._codec.write_blob_parts(
                    parts,
                    storage,
                    external_stream=external_stream,
                )
            )
            blob_write_ms = (time.perf_counter() - write_t0) * 1000.0
            if written != serialized_size:
                raise ValueError(
                    f"tensor_cucomp blob writer returned {written} bytes, "
                    f"expected {serialized_size}"
                )
            return (
                CompressedMemoryObj(storage, raw_layout_desc, serialized_size),
                allocate_ms,
                blob_write_ms,
            )
        except BaseException:
            # write_blob_parts() may already have enqueued a D2H copy into this
            # pinned allocation. Keep it alive until the caller drains the
            # external stream, then release it with the rest of the transaction.
            rollback_objects.append(storage)
            raise

    def compact_prefetched_blob(
        self,
        storage: MemoryObj,
        raw_layout_desc: MemoryLayoutDesc,
    ) -> tuple[CompressedMemoryObj, bool]:
        """Validate an L2 blob and compact its capacity buffer when possible.

        Returns the compressed object and whether the caller should release
        the original capacity-sized storage after replacing the L1 entry.
        """
        capacity_bytes = int(storage.get_physical_size())
        blob_bytes = 0
        copy_ms = 0.0
        success = False
        fallback = False
        try:
            declared_size = int(self._codec.declared_blob_size(storage))
            blob_bytes = declared_size
            if declared_size <= 0 or declared_size > capacity_bytes:
                raise ValueError(
                    "prefetched tensor_cucomp blob declares an invalid size: "
                    f"{declared_size} for capacity {capacity_bytes}"
                )
            if declared_size == capacity_bytes:
                success = True
                return (
                    CompressedMemoryObj(storage, raw_layout_desc, declared_size),
                    False,
                )

            try:
                compact_storage = self._allocate_one_untracked(
                    _byte_layout_desc(declared_size),
                    error_message=(
                        "not enough L1 memory to compact prefetched KV blob"
                    ),
                )
            except MemoryError:
                logger.warning(
                    "Not enough L1 memory to compact prefetched KV blob; "
                    "keeping its capacity-sized storage"
                )
                success = True
                fallback = True
                return (
                    CompressedMemoryObj(storage, raw_layout_desc, declared_size),
                    False,
                )

            compact_storage_owned = True
            try:
                if int(compact_storage.get_physical_size()) >= capacity_bytes:
                    retained_obj = CompressedMemoryObj(
                        storage, raw_layout_desc, declared_size
                    )
                    free_result = self._l1_manager.free_untracked(
                        [compact_storage]
                    )
                    if free_result != L1Error.SUCCESS:
                        raise RuntimeError(
                            "failed to release non-beneficial compact buffer: "
                            f"{free_result}"
                        )
                    compact_storage_owned = False
                    success = True
                    return retained_obj, False
                source = storage.tensor
                target = compact_storage.tensor
                if source is None or target is None:
                    raise ValueError("compressed KV storage must be tensor-backed")
                copy_t0 = time.perf_counter()
                target.flatten().copy_(source.flatten()[:declared_size])
                copy_ms = (time.perf_counter() - copy_t0) * 1000.0
                compact_obj = CompressedMemoryObj(
                    compact_storage, raw_layout_desc, declared_size
                )
                compact_storage_owned = False
                success = True
                return compact_obj, True
            except BaseException:
                if compact_storage_owned:
                    self._release_untracked_noexcept(
                        [compact_storage],
                        context="failed tensor_cucomp prefetch compaction",
                    )
                raise
        finally:
            self._metrics.record_prefetch_compact(
                success=success,
                fallback=fallback,
                capacity_bytes=capacity_bytes,
                blob_bytes=blob_bytes if success else 0,
                copy_ms=copy_ms,
            )
            self._publish_metrics_event(
                EventType.TENSOR_CUCOMP_PREFETCH_COMPACT,
                {
                    "attempt_count": 1,
                    "success_count": 1 if success else 0,
                    "failure_count": 0 if success else 1,
                    "fallback_count": 1 if fallback else 0,
                    "capacity_bytes": int(capacity_bytes),
                    "blob_bytes": int(blob_bytes if success else 0),
                    "copy_ms": float(copy_ms),
                },
            )

    def discard_compacted_blob(
        self,
        compressed_obj: CompressedMemoryObj,
        owns_new_storage: bool,
    ) -> None:
        """Release a compact prefetch candidate that was not installed."""
        if owns_new_storage:
            self._release_untracked_noexcept(
                [compressed_obj],
                context="discarded tensor_cucomp prefetch candidate",
            )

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
            EventType.TENSOR_CUCOMP_STORE,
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
            EventType.TENSOR_CUCOMP_RETRIEVE,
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

# ------------------for lmcache+tensor_cucomp------------------
