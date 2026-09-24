"""Bounded immutable geometry reuse and whole-object byte admission."""
from collections import OrderedDict
from dataclasses import dataclass
from collections.abc import Iterator, Sequence

import torch

from bftc.types import TensorEntry


def byte_batches(sizes: Sequence[int], budget: int) -> Iterator[tuple[int, int]]:
    """Greedy whole-key prefixes; an oversized key progresses alone."""
    begin, used = 0, 0
    for index, size in enumerate(sizes):
        if index > begin and used + size > budget:
            yield begin, index
            begin, used = index, 0
        used += size
    if begin < len(sizes):
        yield begin, len(sizes)


@dataclass(frozen=True)
class GroupGeometry:
    sizes: tuple[int, ...]
    names: tuple[tuple[str, str, int], ...]


class GeometryCache:
    """At most 32 signatures; no tensors, pointers, offsets or allocator owners."""
    def __init__(self) -> None:
        self._entries: OrderedDict[tuple, GroupGeometry] = OrderedDict()

    def entries(self, groups: Sequence[Sequence[torch.Tensor]]) -> tuple[list[TensorEntry], tuple[int, ...], bool]:
        signature = tuple(tuple((tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()))
                                for tensor in group) for group in groups)
        if any(not group for group in signature):
            raise ValueError("each BFTC tensor group must contain at least one tensor")
        geometry = self._entries.get(signature)
        hit = geometry is not None
        if geometry is None:
            names = []
            for group_index, group in enumerate(groups):
                for local_index in range(len(group)):
                    names.append((f"lmcache.batch.{group_index}.{local_index}",
                                  f"lmcache.batch.{group_index}", len(names)))
            geometry = GroupGeometry(tuple(map(len, groups)), tuple(names))
            if len(names) <= 4096:
                self._entries[signature] = geometry
                if len(self._entries) > 32:
                    self._entries.popitem(last=False)
        else:
            self._entries.move_to_end(signature)
        tensors = (tensor for group in groups for tensor in group)
        return [TensorEntry(name, tensor, layer, index)
                for tensor, (name, layer, index) in zip(tensors, geometry.names, strict=True)], geometry.sizes, hit
