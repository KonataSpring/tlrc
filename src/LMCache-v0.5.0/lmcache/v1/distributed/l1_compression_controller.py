# SPDX-License-Identifier: Apache-2.0
"""tensor_nvcomp compressed-at-rest controller for LMCache MP mode."""

# ------------------for lmcache+tensor_nvcomp------------------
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
from lmcache.v1.distributed.l1_compression_metrics import TensorNvcompMetrics
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

if TYPE_CHECKING:
    from lmcache.v1.distributed.config import TensorNvcompModeConfig
    from lmcache.v1.distributed.l1_manager import L1Manager

logger = init_logger(__name__)


class L1CompressionController:
    """Runs tensor_nvcomp directly from LMCache GPU staging slots."""

    def __init__(
        self, l1_manager: "L1Manager", config: "TensorNvcompModeConfig"
    ) -> None:
        if config.type != "tensor_nvcomp":
            raise ValueError(f"unsupported tensor_nvcomp mode type: {config.type!r}")
        module = import_module("tensor_nvcomp.integrations.lmcache")
        self._codec = module.create_tensor_nvcomp_blob_codec(config.kwargs)
        self._store_batch_chunks = config.store_batch_chunks
        self._l1_manager = l1_manager
        self._metrics = TensorNvcompMetrics()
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
            EventType.TENSOR_NVCOMP_STORE_GATHER,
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
        staged: list[CompressedMemoryObj | None] = []
        blob_bytes_by_key: list[int] = []
        alloc_failed_keys: list[ObjectKey] = []
        allocate_ms = 0.0
        blob_write_ms = 0.0
        write_error: BaseException | None = None
        for (key, _), parts in zip(items, parts_list, strict=True):
            blob_bytes_by_key.append(int(parts.serialized_size))
            if write_error is not None:
                staged.append(None)
                continue
            try:
                compressed_obj, one_allocate_ms, one_write_ms = (
                    self._allocate_compressed_obj(
                        parts,
                        raw_layout_desc,
                        external_stream=external_stream,
                    )
                )
                allocate_ms += one_allocate_ms
                blob_write_ms += one_write_ms
                staged.append(compressed_obj)
            except MemoryError:
                logger.warning(
                    "Not enough L1 memory for compressed KV blob of %s", key
                )
                alloc_failed_keys.append(key)
                staged.append(None)
            except Exception as exc:
                write_error = exc
                staged.append(None)

        # Drain the enqueued D2H copies before publishing or freeing any
        # blob, and before dropping the parts that keep the shared device
        # package alive.
        try:
            self._codec.synchronize_external_stream(external_stream)
        except Exception:
            del parts_list
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            for index, compressed_obj in enumerate(staged):
                if compressed_obj is not None:
                    self._l1_manager.free_untracked([compressed_obj])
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
            for index, compressed_obj in enumerate(staged):
                if compressed_obj is not None:
                    self._l1_manager.free_untracked([compressed_obj])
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
        for key, compressed_obj in zip(keys, staged, strict=True):
            if compressed_obj is None:
                results.append((key, None))
                existing_flags.append(False)
                continue
            physical_size = compressed_obj.get_physical_size()
            if self._l1_manager.insert_unpublished_if_absent(
                key,
                compressed_obj,
            ):
                results.append((key, physical_size))
                existing_flags.append(False)
            else:
                self._l1_manager.free_untracked([compressed_obj])
                results.append((key, None))
                existing_flags.append(True)

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        for index, (key, physical_size) in enumerate(results):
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
        success_count = sum(1 for _, physical_size in results if physical_size is not None)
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
        except Exception as exc:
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

    def restore_gpu_staging(
        self,
        obj: MemoryObj,
        tensors: Sequence[torch.Tensor],
        *,
        external_stream: int,
    ) -> bool:
        """Restore a compressed L1 blob directly into contiguous CUDA views."""
        if not isinstance(obj, CompressedMemoryObj):
            self._metrics.record_retrieve_raw_fallback(raw_bytes=int(obj.get_size()))
            return False
        total_t0 = time.perf_counter()
        decompress_ms = 0.0
        succeeded = False
        error: Exception | None = None
        try:
            decompress_t0 = time.perf_counter()
            report_stats = self._codec.decompress_to_tensors(
                obj,
                tensors,
                external_stream=external_stream,
            )
            self._metrics.record_retrieve_report(report_stats)
            decompress_ms = (time.perf_counter() - decompress_t0) * 1000.0
            succeeded = True
            return True
        except Exception as exc:
            error = exc
            raise
        finally:
            self._metrics.record_retrieve_compressed(
                success=succeeded,
                raw_bytes=int(obj.raw_size),
                blob_bytes=int(obj.get_physical_size()),
                total_ms=(time.perf_counter() - total_t0) * 1000.0,
                decompress_ms=decompress_ms,
                error=error,
            )
            self._publish_retrieve_event(
                attempt_count=1,
                success_count=1 if succeeded else 0,
                raw_bytes_total=int(obj.raw_size),
                blob_bytes_total=int(obj.get_physical_size()),
                total_ms=(time.perf_counter() - total_t0) * 1000.0,
                decompress_ms=decompress_ms,
            )

    def estimate_serialized_layout(
        self, raw_layout_desc: MemoryLayoutDesc
    ) -> MemoryLayoutDesc:
        # Prefetch L1 reserve sizing: same per-chunk raw KV footprint as baseline.
        return _byte_layout_desc(_logical_bytes(raw_layout_desc))

    def _allocate_compressed_obj(
        self,
        parts: Any,
        raw_layout_desc: MemoryLayoutDesc,
        *,
        external_stream: int,
    ) -> tuple[CompressedMemoryObj, float, float]:
        serialized_size = int(parts.serialized_size)
        allocate_t0 = time.perf_counter()
        err, objects = self._l1_manager.allocate_untracked(
            _byte_layout_desc(serialized_size), 1
        )
        allocate_ms = (time.perf_counter() - allocate_t0) * 1000.0
        if err != L1Error.SUCCESS or len(objects) != 1:
            raise MemoryError("not enough L1 memory for compressed KV blob")
        storage = objects[0]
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
                    f"tensor_nvcomp blob writer returned {written} bytes, "
                    f"expected {serialized_size}"
                )
            return (
                CompressedMemoryObj(storage, raw_layout_desc, serialized_size),
                allocate_ms,
                blob_write_ms,
            )
        except Exception:
            self._l1_manager.free_untracked([storage])
            raise

    def compact_prefetched_blob(
        self,
        storage: MemoryObj,
        raw_layout_desc: MemoryLayoutDesc,
        bytes_read: int | None,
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
            if bytes_read is not None:
                if bytes_read <= 0:
                    raise ValueError("loaded compressed KV blob is empty")
                _narrow_byte_memory_obj(storage, bytes_read)
            declared_size = int(self._codec.declared_blob_size(storage))
            blob_bytes = declared_size
            if bytes_read is not None and declared_size != bytes_read:
                raise ValueError(
                    f"compressed KV blob declares {declared_size} bytes, "
                    f"but L2 loaded {bytes_read}"
                )

            err, compact_objects = self._l1_manager.allocate_untracked(
                _byte_layout_desc(declared_size), 1
            )
            if err != L1Error.SUCCESS or len(compact_objects) != 1:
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

            compact_storage = compact_objects[0]
            try:
                source = storage.tensor
                target = compact_storage.tensor
                if source is None or target is None:
                    raise ValueError("compressed KV storage must be tensor-backed")
                copy_t0 = time.perf_counter()
                target.flatten().copy_(source.flatten()[:declared_size])
                copy_ms = (time.perf_counter() - copy_t0) * 1000.0
                success = True
                return (
                    CompressedMemoryObj(
                        compact_storage, raw_layout_desc, declared_size
                    ),
                    True,
                )
            except Exception:
                self._l1_manager.free_untracked([compact_storage])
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
                EventType.TENSOR_NVCOMP_PREFETCH_COMPACT,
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
            EventType.TENSOR_NVCOMP_STORE,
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
            EventType.TENSOR_NVCOMP_RETRIEVE,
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

# ------------------for lmcache+tensor_nvcomp------------------
