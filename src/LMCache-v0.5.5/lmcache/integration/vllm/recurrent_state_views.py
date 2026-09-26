# SPDX-License-Identifier: Apache-2.0
# ------------------for lmcache+tlrc------------------
"""Typed transfer views over vLLM's unified recurrent-state pages.

The layout is vLLM 0.29 MambaBase.bind_kv_cache: contiguous state regions
inside each [B, 1, 1, C] byte row, with a possibly larger inter-block stride.
Only state bytes are gathered/scattered. Padding and sibling layer storage
remain untouched in the engine allocation.
"""

from collections.abc import Mapping, Sequence
from math import prod
from typing import Any

import torch

from lmcache.integration.vllm.kv_cache_groups import _is_cachable_mamba_spec
from lmcache.v1.multiprocess.group_view import EngineGroupInfo


def typed_state_views(raw: torch.Tensor, spec: Any) -> list[torch.Tensor]:
    """Expose one physical slot per snapshot, retaining the original storage."""
    if (
        raw.dtype != torch.int8
        or raw.ndim != 4
        or tuple(raw.shape[1:3]) != (1, 1)
        or raw.shape[0] == 0
        or raw.stride(-1) != 1
    ):
        raise ValueError("Recurrent state requires an int8 [blocks, 1, 1, bytes] view")
    shapes, dtypes = tuple(spec.shapes), tuple(spec.dtypes)
    if not shapes or len(shapes) != len(dtypes):
        raise ValueError("Recurrent state shapes/dtypes must be nonempty and paired")
    sizes = []
    for shape, dtype in zip(shapes, dtypes, strict=True):
        if not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Recurrent state dimensions must be positive integers")
        sizes.append(prod(shape) * dtype.itemsize)
    if sum(sizes) != raw.shape[-1] or sum(sizes) > spec.page_size_bytes:
        raise ValueError("Recurrent state descriptors must exactly cover the content row")
    if raw.stride(0) < spec.page_size_bytes:
        raise ValueError("Recurrent page stride overlaps the declared page")
    result = []
    offset = 0
    for size, dtype in zip(sizes, dtypes, strict=True):
        width = dtype.itemsize
        if (raw.storage_offset() + offset) % width or raw.stride(0) % width:
            raise ValueError("Recurrent state offset/page stride is not dtype-aligned")
        # A slice/view preserves ownership and validates storage bounds. No
        # numeric conversion, allocation, copy, or model-name inference.
        state = raw[:, 0, 0, offset:offset + size].view(dtype)
        elements = size // width
        result.append(state.as_strided(
            (raw.shape[0], 1, 1, elements),
            (state.stride(0), elements, elements, 1),
        ))
        offset += size
    return result


def expand_recurrent_state_views(
    raw_caches: Mapping[str, Any],
    transfer_caches: Mapping[str, torch.Tensor],
    engine_infos: Sequence[EngineGroupInfo],
    kv_cache_config: Any,
    layout_hints: Any,
) -> tuple[dict[str, torch.Tensor], list[EngineGroupInfo]]:
    """Rebucket typed states without changing engine block IDs or windows."""
    from lmcache.utils import EngineType
    from lmcache.v1.gpu_connector.utils import (
        normalize_and_discover_per_layer_formats,
    )
    from lmcache.v1.kv_layer_groups import (
        EXCLUDED_ENGINE_GROUP,
        group_layers_by_identity,
    )

    specs = {}
    for group in getattr(kv_cache_config, "kv_cache_groups", ()) or ():
        spec = group.kv_cache_spec
        leaves = getattr(spec, "kv_cache_specs", None)
        for name in group.layer_names:
            specs[name] = leaves[name] if leaves is not None else spec
    by_index = {index: info for info in engine_infos for index in info.layer_indices}
    expanded: dict[str, torch.Tensor] = {}
    owners: list[EngineGroupInfo | None] = []
    changed = False
    for index, (name, tensor) in enumerate(transfer_caches.items()):
        info, spec = by_index.get(index), specs.get(name)
        raw = raw_caches[name]
        if (
            info is not None and info.recurrent_state
            and _is_cachable_mamba_spec(spec) and isinstance(raw, torch.Tensor)
            and raw.ndim == 4
        ):
            for part, view in enumerate(typed_state_views(raw, spec)):
                key = f"{name}.lmcache_state.{part}"
                if key in expanded or key in transfer_caches:
                    raise ValueError(f"Recurrent state registration name collision: {key}")
                expanded[key] = view
                owners.append(info)
            changed = True
        else:
            expanded[name] = tensor
            owners.append(info)
    if not changed:
        return dict(transfer_caches), list(engine_infos)

    group_indices: dict[int, list[int]] = {}
    for index, info in enumerate(owners):
        if info is not None:
            group_indices.setdefault(info.engine_group_id, []).append(index)
    normalized, formats = normalize_and_discover_per_layer_formats(
        list(expanded.values()), list(group_indices.values()), EngineType.VLLM,
        layout_hints,
    )
    grouped = group_layers_by_identity(
        normalized, formats,
        [EXCLUDED_ENGINE_GROUP if info is None else info.engine_group_id
         for info in owners],
    )
    result = []
    for identity, indices in grouped:
        info = owners[indices[0]]
        assert info is not None
        policy = (info.tokens_per_block, info.sw_size_tokens,
                  info.extra_object_group_tag, info.recurrent_state)
        for index in indices:
            other = owners[index]
            assert other is not None
            if policy != (other.tokens_per_block, other.sw_size_tokens,
                          other.extra_object_group_tag, other.recurrent_state):
                raise ValueError("Typed state regrouping would mix cache policies")
        result.append(EngineGroupInfo(
            engine_group_id=identity.engine_group_idx,
            layer_indices=tuple(indices), tokens_per_block=info.tokens_per_block,
            sw_size_tokens=info.sw_size_tokens,
            extra_object_group_tag=info.extra_object_group_tag,
            recurrent_state=info.recurrent_state,
        ))
    return expanded, result
