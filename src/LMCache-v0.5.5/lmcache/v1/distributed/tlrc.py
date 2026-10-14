# SPDX-License-Identifier: Apache-2.0
"""Optional GPU codec hook. Storage, transfers and policy remain LMCache-owned."""
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
import threading
import time
from typing import Any

import torch

from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.gpu_connector.gpu_ops import (
    lmcache_memcpy_async_d2h,
    lmcache_memcpy_async_h2d,
)
from lmcache.v1.memory_management import TensorMemoryObj


def byte_layout(size: int) -> MemoryLayoutDesc:
    if type(size) is not int or size <= 0:
        raise ValueError("Compressed object length must be a positive integer")
    return MemoryLayoutDesc(shapes=[torch.Size([size])], dtypes=[torch.uint8])


@dataclass
class StoreBatchState:
    """Capacity feedback scoped to one host store, across its object groups."""

    reservations: dict[Any, Any]
    capacity_exhausted: bool = False
    skipped_existing: int = 0
    skipped_capacity: int = 0


class TlrcBridge:
    """One object per codec call, using the host's current CUDA stream."""
    def __init__(
        self, options: dict[str, object], *, policy_optimizations: bool = False,
    ) -> None:
        if type(policy_optimizations) is not bool:
            raise ValueError("policy_optimizations must be a boolean")
        self._policy_optimizations = policy_optimizations
        module = import_module("tlrc.integrations.lmcache.codec")
        self._codec = module.create_tlrc_blob_codec(
            options, policy_optimizations=policy_optimizations)
        self._lock = threading.Lock()
        self._metrics = Counter({name: 0 for name in (
            "encode_attempts", "encode_successes", "encode_errors",
            "store_submitted_objects", "store_rejected_objects", "store_copy_errors",
            "store_capacity_rejections", "store_conflict_rejections",
            "store_skipped_existing_objects", "store_skipped_capacity_objects",
            "store_raw_bytes", "store_blob_bytes", "encode_ms",
            "decode_attempts", "decode_successes", "decode_errors",
            "decode_raw_bytes", "decode_blob_bytes", "restore_ms",
        )})

    def _record(self, **values: int | float) -> None:
        with self._lock:
            self._metrics.update(values)

    def report_status(self) -> dict[str, int | float]:
        with self._lock:
            result = dict(self._metrics)
        result["compression_ratio"] = (
            result["store_raw_bytes"] / result["store_blob_bytes"]
            if result["store_blob_bytes"] else 0.0)
        return result

    def should_encode(self, key: Any, manager: Any, batch: StoreBatchState) -> bool:
        """Check before gather/encode; actual reservation still arbitrates races."""
        if not self._policy_optimizations:
            return True
        if batch.capacity_exhausted:
            batch.skipped_capacity += 1
            return False
        if not manager.is_new_write_candidate(key):
            batch.skipped_existing += 1
            return False
        return True

    def finish_store_batch(self, batch: StoreBatchState) -> None:
        """Publish cheap skip counts once the host completes or aborts its batch."""
        if batch.skipped_existing or batch.skipped_capacity:
            self._record(
                store_skipped_existing_objects=batch.skipped_existing,
                store_skipped_capacity_objects=batch.skipped_capacity,
            )

    def store(self, tensors: list[torch.Tensor], key: Any, manager: Any,
              stream: torch.cuda.Stream, batch: StoreBatchState) -> Any | None:
        started = time.perf_counter()
        self._record(encode_attempts=1)
        try:
            blob = self._codec.encode(tensors, external_stream=stream.cuda_stream)
        except Exception:
            self._record(encode_errors=1)
            raise
        completed: dict[str, int | float] = {
            "encode_successes": 1,
            "encode_ms": (time.perf_counter() - started) * 1000,
        }
        # Use the ordinary reservation and allocator. Larger-than-raw results
        # are not discarded by a codec-specific admission policy.
        try:
            reserved = manager.reserve_write_results(
                [key], byte_layout(blob.numel()), "new")
            error, obj = reserved[key]
            if obj is None:
                completed["store_rejected_objects"] = 1
                if error == L1Error.OUT_OF_MEMORY:
                    batch.capacity_exhausted = True
                    completed["store_capacity_rejections"] = 1
                elif error == L1Error.KEY_NOT_WRITABLE:
                    completed["store_conflict_rejections"] = 1
                else:
                    raise RuntimeError(f"Unexpected L1 store reservation result: {error}")
                return None
            # Publish ownership to the enclosing host store before any DMA.
            # Its error path drains once and aborts all unpublished objects,
            # including an object whose copy fails inside this hook.
            batch.reservations[key] = obj
            try:
                blob.record_stream(stream)
                lmcache_memcpy_async_d2h(blob, obj)
            except Exception:
                completed["store_copy_errors"] = 1
                raise
            completed.update(
                store_submitted_objects=1,
                store_raw_bytes=sum(t.numel()*t.element_size() for t in tensors),
                store_blob_bytes=blob.numel(),
            )
            return obj
        finally:
            self._record(**completed)

    def restore(self, obj: Any, tensors: list[torch.Tensor],
                stream: torch.cuda.Stream) -> None:
        started = time.perf_counter()
        self._record(decode_attempts=1)
        blob = None
        try:
            info = self._inspect_stored(obj)
            blob = self._codec.allocate_decode_buffer(info, tensors[0].device)
            lmcache_memcpy_async_h2d(obj, blob)
            self._codec.decode(blob, info, tensors,
                               external_stream=stream.cuda_stream)
        except Exception:
            # Drain only work submitted by this hook before the host unwinds
            # its read context. Upstream TTL/lock policy is not replaced.
            stream.synchronize()
            self._record(decode_errors=1)
            raise
        self._record(decode_successes=1,
                     decode_raw_bytes=sum(t.numel()*t.element_size() for t in tensors),
                     decode_blob_bytes=obj.get_size(),
                     restore_ms=(time.perf_counter()-started)*1000)

    def validate_stored(self, obj: Any) -> None:
        self._inspect_stored(obj)

    def _inspect_stored(self, obj: Any) -> Any:
        if not isinstance(obj, TensorMemoryObj):
            raise ValueError("TLRC requires a tensor-backed CPU MemoryObj")
        if self._policy_optimizations:
            return obj.inspect_cached(self._codec, self._codec.inspect)
        if not obj.is_valid():
            raise ValueError("Cannot inspect an invalidated MemoryObj")
        return self._codec.inspect(obj.raw_data.view(torch.uint8)[:obj.get_size()])
