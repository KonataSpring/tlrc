# SPDX-License-Identifier: Apache-2.0
"""Optional GPU codec hook. Storage, transfers and policy remain LMCache-owned."""
from collections import Counter
from importlib import import_module
import threading
import time
from typing import Any

import torch

from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.gpu_connector.gpu_ops import (
    lmcache_memcpy_async_d2h,
    lmcache_memcpy_async_h2d,
)


def byte_layout(size: int) -> MemoryLayoutDesc:
    if type(size) is not int or size <= 0:
        raise ValueError("Compressed object length must be a positive integer")
    return MemoryLayoutDesc(shapes=[torch.Size([size])], dtypes=[torch.uint8])


class TlrcBridge:
    """One object per codec call, using the host's current CUDA stream."""
    def __init__(self, options: dict[str, object]) -> None:
        module = import_module("tlrc.integrations.lmcache.codec")
        self._codec = module.create_tlrc_blob_codec(options)
        self._lock = threading.Lock()
        self._metrics = Counter({name: 0 for name in (
            "encode_attempts", "encode_successes", "encode_errors",
            "store_submitted_objects", "store_rejected_objects", "store_copy_errors",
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

    def store(self, tensors: list[torch.Tensor], key: Any, manager: Any,
              stream: torch.cuda.Stream) -> Any | None:
        started = time.perf_counter()
        self._record(encode_attempts=1)
        try:
            blob = self._codec.encode(tensors, external_stream=stream.cuda_stream)
        except Exception:
            self._record(encode_errors=1)
            raise
        self._record(encode_successes=1, encode_ms=(time.perf_counter()-started)*1000)
        # Use the ordinary reservation and allocator. Larger-than-raw results
        # are not discarded by a codec-specific admission policy.
        reserved = manager.reserve_write([key], byte_layout(blob.numel()), "new")
        obj = reserved.get(key)
        if obj is None:
            self._record(store_rejected_objects=1)
            return None
        try:
            lmcache_memcpy_async_d2h(blob, obj)
            # Torch owns this output allocation. Its standard stream tracking
            # protects it until LMCache's async D2H has finished, without a pool
            # or a separate work queue in the codec adapter.
            blob.record_stream(stream)
        except Exception:
            stream.synchronize()
            self._record(store_copy_errors=1)
            raise
        self._record(store_submitted_objects=1,
                     store_raw_bytes=sum(t.numel()*t.element_size() for t in tensors),
                     store_blob_bytes=blob.numel())
        return obj

    def restore(self, obj: Any, tensors: list[torch.Tensor],
                stream: torch.cuda.Stream) -> None:
        started = time.perf_counter()
        self._record(decode_attempts=1)
        blob = None
        try:
            source = obj.raw_tensor.view(torch.uint8)[:obj.get_size()]
            info = self._codec.inspect(source)
            blob = torch.empty(obj.get_size(), dtype=torch.uint8,
                               device=tensors[0].device)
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
        self._codec.inspect(obj.raw_tensor.view(torch.uint8)[:obj.get_size()])
