"""Canonical package grouping, rebasing and placement; no host objects."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence
import torch
import bftc as _bftc
from bftc.types import TensorEntry

_BLOB_TENSOR_PREFIX = "lmcache.gpu_staging"
_CODEC_OPT_SIGNATURE_FIELDS = (
    "algorithm",
    "data_type",
    "chunk_size",
    "cascaded_internal_chunk_bytes",
    "cascaded_rles",
    "cascaded_deltas",
    "cascaded_use_bp",
    "bitcomp_algorithm",
    "deflate_algorithm",
    "gdeflate_algorithm",
    "ans_scheme",
    "checksum_mode",
    "bitstream_mode",
    "decompress_backend",
    "sort_before_hw_decompress",
)



@dataclass(frozen=True)
class BftcBlobLayout:
    """Exact per-key container geometry; carries no live payload storage."""
    prefix: bytes
    exp_offset: int
    exp_bytes: int
    sm_offset: int
    sm_bytes: int
    tensor_indices: tuple[int, ...]

    @property
    def serialized_size(self) -> int:
        return len(self.prefix) + self.exp_bytes + self.sm_bytes


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    remainder = value % alignment
    return value if remainder == 0 else value + (alignment - remainder)


def _ranges_tight(ranges: list[tuple[int, int]], total: int) -> bool:
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            return False
        cursor = end
    return cursor == total


def _codec_opts_signature(codec_opts: Any) -> tuple[str, ...]:
    # These fields were integer IDs before their public strong-type migration.
    # Keep grouping signatures independent of the enum's Python display name.
    return tuple(
        str(int(value)) if isinstance(value, (_bftc.BitcompAlgorithm, _bftc.DeflateAlgorithm))
        else str(value)
        for value in (getattr(codec_opts, field) for field in _CODEC_OPT_SIGNATURE_FIELDS)
    )


def _blob_merge_signature(meta: Any) -> tuple[str, ...]:
    descs = _descriptors_sorted(meta)
    backends = {
        str(backend)
        for desc in descs
        for kind, backend in (
            (desc.exp_storage_kind, desc.exp_codec_backend),
            (desc.sm_storage_kind, desc.sm_codec_backend),
        )
        if kind == _bftc.StoredPartKind.COMPRESSED
    }
    if len(backends) != 1:
        raise ValueError(
            "bftc blob metadata must use a uniform compressed-part backend"
        )
    return _codec_opts_signature(meta.codec_opts) + (str(meta.compression_mode), next(iter(backends)),)


def _descriptors_sorted(meta: Any) -> list[Any]:
    return sorted(meta.tensors, key=lambda desc: int(desc.tensor_index))


def _clone_descriptor(desc: Any) -> Any:
    return _bftc.TensorPartDescriptor(desc)


def _payload_span(
    offsets_and_sizes: list[tuple[int, int]],
) -> tuple[int, int]:
    """Return the [start, end) byte span covering all non-empty payload parts."""
    spans = [(off, off + size) for off, size in offsets_and_sizes if size > 0]
    if not spans:
        return 0, 0
    return min(start for start, _ in spans), max(end for _, end in spans)


def _build_group_blob_layout(
    parent_meta: Any,
    group_descs: list[Any],
) -> BftcBlobLayout:
    """Build one self-contained per-chunk blob from a batched package slice."""
    exp_start, exp_end = _payload_span(
        [(int(d.exp_payload_offset), int(d.exp_stored_bytes)) for d in group_descs]
    )
    sm_start, sm_end = _payload_span(
        [(int(d.sm_payload_offset), int(d.sm_stored_bytes)) for d in group_descs]
    )
    source_base = min(
        (int(d.source_storage_byte_offset) for d in group_descs), default=0
    )

    sub_descs: list[Any] = []
    exp_ranges: list[tuple[int, int]] = []
    sm_ranges: list[tuple[int, int]] = []
    original_bytes = 0
    for index, desc in enumerate(group_descs):
        out = _clone_descriptor(desc)
        out.tensor_index = index
        out.name = f"{_BLOB_TENSOR_PREFIX}.{index}"
        out.layer_name = _BLOB_TENSOR_PREFIX
        out.source_storage_byte_offset = (
            int(desc.source_storage_byte_offset) - source_base
        )
        out.exp_payload_offset = (
            int(desc.exp_payload_offset) - exp_start
            if int(desc.exp_stored_bytes) > 0
            else 0
        )
        out.sm_payload_offset = (
            int(desc.sm_payload_offset) - sm_start
            if int(desc.sm_stored_bytes) > 0
            else 0
        )
        if int(out.exp_stored_bytes) > 0:
            exp_ranges.append(
                (int(out.exp_payload_offset),
                 int(out.exp_payload_offset) + int(out.exp_stored_bytes))
            )
        if int(out.sm_stored_bytes) > 0:
            sm_ranges.append(
                (int(out.sm_payload_offset),
                 int(out.sm_payload_offset) + int(out.sm_stored_bytes))
            )
        original_bytes += int(desc.source_storage_byte_size)
        sub_descs.append(out)

    exp_bytes = exp_end - exp_start
    sm_bytes = sm_end - sm_start
    sub_meta = _bftc.CompressionPackageMeta()
    sub_meta.version = int(parent_meta.version)
    sub_meta.compression_mode = parent_meta.compression_mode
    sub_meta.codec_opts = parent_meta.codec_opts
    sub_meta.original_packed_storage_bytes = original_bytes
    sub_meta.tensor_count = len(sub_descs)
    sub_meta.exp_payload_bytes = exp_bytes
    sub_meta.sm_payload_bytes = sm_bytes
    sub_meta.payload_alignment = int(parent_meta.payload_alignment)
    sub_meta.payload_holes = not (
        _ranges_tight(exp_ranges, exp_bytes) and _ranges_tight(sm_ranges, sm_bytes)
    )
    sub_meta.tensors = sub_descs

    prefix = _bftc.serialize_compression_package_container_prefix(sub_meta)
    return BftcBlobLayout(prefix, exp_start, exp_bytes, sm_start, sm_bytes,
                          tuple(int(d.tensor_index) for d in group_descs))


def split_group_layouts(
    meta: Any,
    group_sizes: Sequence[int],
) -> list[BftcBlobLayout]:
    """Derive per-key container geometry from actual encoded metadata."""
    descs = _descriptors_sorted(meta)
    if sum(group_sizes) != len(descs):
        raise ValueError(
            "batched bftc package tensor count does not match groups: "
            f"{len(descs)} vs {sum(group_sizes)}"
        )
    parts_list: list[BftcBlobLayout] = []
    cursor = 0
    for size in group_sizes:
        group_descs = descs[cursor : cursor + size]
        cursor += size
        parts_list.append(
            _build_group_blob_layout(meta, group_descs)
        )
    return parts_list



def plan_blob_placements(
    bucket: Sequence[tuple[int, Any, torch.Tensor, torch.Tensor]],
) -> tuple[int, int, list[tuple[int, int, int]], int, int]:
    # Device pointers handed to the codec must preserve every blob's
    # internal payload alignment, so blob base offsets are rounded up to
    # the strictest alignment present in the bucket.
    base_alignment = max(
        [8] + [max(1, int(meta.payload_alignment)) for _, meta, _, _ in bucket]
    )
    placements: list[tuple[int, int, int]] = []
    exp_total = 0
    sm_total = 0
    source_total = 0
    for _, meta, exp_view, sm_view in bucket:
        exp_base = _align_up(exp_total, base_alignment)
        sm_base = _align_up(sm_total, base_alignment)
        placements.append((exp_base, sm_base, source_total))
        exp_total = exp_base + int(exp_view.numel())
        sm_total = sm_base + int(sm_view.numel())
        source_total += int(meta.original_packed_storage_bytes)


    return exp_total, sm_total, placements, source_total, base_alignment

def merge_blob_metadata(
    bucket: Sequence[tuple[int, Any, torch.Tensor, torch.Tensor]],
    groups: Sequence[Sequence[torch.Tensor]],
    placements: Sequence[tuple[int, int, int]],
    source_total: int, exp_total: int, sm_total: int, base_alignment: int,
) -> tuple[Any, list[TensorEntry]]:
    merged_meta = _bftc.CompressionPackageMeta()
    first_meta = bucket[0][1]
    merged_meta.version = int(first_meta.version)
    merged_meta.compression_mode = first_meta.compression_mode
    merged_meta.codec_opts = first_meta.codec_opts
    merged_meta.original_packed_storage_bytes = source_total
    merged_meta.exp_payload_bytes = exp_total
    merged_meta.sm_payload_bytes = sm_total
    # Both encoded fields preserve alignment across independent blob spans.
    merged_meta.payload_alignment = base_alignment
    merged_meta.payload_holes = True

    merged_descs: list[Any] = []
    outputs: list[TensorEntry] = []
    global_index = 0
    for (blob_index, meta, _, _), (exp_base, sm_base, source_base) in zip(
        bucket, placements, strict=True
    ):
        blob_descs = _descriptors_sorted(meta)
        tensors = groups[blob_index]
        for desc, tensor in zip(blob_descs, tensors, strict=True):
            out = _clone_descriptor(desc)
            out.tensor_index = global_index
            out.name = f"lmcache.merge.{blob_index}.{int(desc.tensor_index)}"
            out.layer_name = f"lmcache.merge.{blob_index}"
            out.exp_payload_offset = int(desc.exp_payload_offset) + exp_base
            out.sm_payload_offset = int(desc.sm_payload_offset) + sm_base
            out.source_storage_byte_offset = (
                int(desc.source_storage_byte_offset) + source_base
            )
            merged_descs.append(out)
            outputs.append(
                TensorEntry(
                    name=out.name,
                    tensor=tensor,
                    layer_name=out.layer_name,
                    tensor_index=global_index,
                )
            )
            global_index += 1
    merged_meta.tensor_count = global_index
    merged_meta.tensors = merged_descs


    return merged_meta, outputs
