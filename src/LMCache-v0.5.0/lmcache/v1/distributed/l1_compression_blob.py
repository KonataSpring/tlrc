# SPDX-License-Identifier: Apache-2.0
"""Compressed tensor_cucomp L1 blob wrappers and layout helpers."""

# ------------------for lmcache+tensor_cucomp------------------
from __future__ import annotations

import torch

from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.memory_management import MemoryFormat, MemoryObj, MemoryObjMetadata

def _copy_layout_desc(layout_desc: MemoryLayoutDesc) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(
        shapes=list(layout_desc.shapes),
        dtypes=list(layout_desc.dtypes),
    )


def _byte_layout_desc(size: int) -> MemoryLayoutDesc:
    if size < 0:
        raise ValueError("byte buffer size must be non-negative")
    return MemoryLayoutDesc(shapes=[torch.Size([size])], dtypes=[torch.uint8])


def _logical_bytes(layout_desc: MemoryLayoutDesc) -> int:
    return sum(
        int(shape.numel()) * int(dtype.itemsize)
        for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
    )


def _narrow_byte_memory_obj(obj: MemoryObj, size: int) -> None:
    if size < 0 or size > obj.get_size():
        raise ValueError(
            f"cannot narrow byte buffer with capacity {obj.get_size()} to {size}"
        )
    metadata = obj.metadata
    metadata.shape = torch.Size([size])
    metadata.dtype = torch.uint8
    metadata.shapes = [torch.Size([size])]
    metadata.dtypes = [torch.uint8]
    if hasattr(obj, "group_prefix_sum"):
        obj.group_prefix_sum = [0, size]  # type: ignore[attr-defined]


class CompressedMemoryObj(MemoryObj):
    """Allocator-owned tensor_cucomp blob plus its original KV layout."""

    def __init__(
        self,
        storage: MemoryObj,
        raw_layout_desc: MemoryLayoutDesc,
        compressed_size: int,
    ) -> None:
        _narrow_byte_memory_obj(storage, compressed_size)
        super().__init__(storage.metadata)
        self._storage = storage
        self.raw_data = storage.raw_data
        self.raw_layout_desc = _copy_layout_desc(raw_layout_desc)
        self.raw_size = _logical_bytes(raw_layout_desc)

    def invalidate(self):
        self._storage.invalidate()

    def allocator_owned_obj(self) -> MemoryObj:
        return self._storage.allocator_owned_obj()

    def is_valid(self):
        return self._storage.is_valid()

    def get_size(self) -> int:
        return self._storage.get_size()

    def get_shape(self) -> torch.Size:
        return self._storage.get_shape()

    def get_dtype(self) -> torch.dtype | None:
        return self._storage.get_dtype()

    def get_shapes(self) -> list[torch.Size]:
        return self._storage.get_shapes()

    def get_dtypes(self) -> list[torch.dtype]:
        return self._storage.get_dtypes()

    def get_memory_format(self) -> MemoryFormat:
        return self._storage.get_memory_format()

    def get_physical_size(self) -> int:
        return self._storage.get_physical_size()

    def set_used_size(self, n: int) -> None:
        self._storage.set_used_size(n)

    @property
    def variable_size_load_allowed(self) -> bool:
        return self._storage.variable_size_load_allowed

    def allow_variable_size_load(self) -> bool:
        return self._storage.allow_variable_size_load()

    def pin(self) -> bool:
        return self._storage.pin()

    def ref_count_up(self):
        self._storage.ref_count_up()

    def unpin(self) -> bool:
        return self._storage.unpin()

    def ref_count_down(self):
        self._storage.ref_count_down()

    def get_ref_count(self) -> int:
        return self._storage.get_ref_count()

    def get_num_tokens(self) -> int:
        # Compressed blobs do not expose a KV-shaped tensor. Callers that
        # need the original layout should use raw_layout_desc.
        return 0

    @property
    def metadata(self) -> MemoryObjMetadata:
        return self._storage.metadata

    @property
    def tensor(self) -> torch.Tensor | None:
        return self._storage.tensor

    @property
    def byte_array(self) -> memoryview:
        return self._storage.byte_array

    @property
    def data_ptr(self) -> int:
        return self._storage.data_ptr

    @property
    def is_pinned(self) -> bool:
        return self._storage.is_pinned

    @property
    def can_evict(self) -> bool:
        return self._storage.can_evict

    @property
    def raw_tensor(self) -> torch.Tensor | None:
        return self._storage.raw_tensor

    def get_tensor(self, index: int) -> torch.Tensor | None:
        return self._storage.get_tensor(index)

    def parent(self):
        return self._storage.parent()

# ------------------for lmcache+tensor_cucomp------------------
