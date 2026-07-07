# ------------------for lmcache+tensor_nvcomp------------------
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Sequence

import torch

import tensor_nvcomp as _tnv
from tensor_nvcomp.types import TensorEntry

from lmcache.v1.memory_management import MemoryObj

_BLOB_MAGIC = b"TNVCLMC1"
_BLOB_VERSION = 1
_BLOB_HEADER = struct.Struct("<8sIQQQQ")
# Per-blob tensor naming shared by the store and retrieve paths. Every blob is
# self-contained: descriptors are renumbered 0..G-1 with these names so blobs
# produced by batched compression stay byte-compatible with blobs produced by
# the original one-call-per-chunk path.
_BLOB_TENSOR_PREFIX = "lmcache.gpu_staging"
_OPTION_KEYS = {
    "algorithm",
    "batch_memory_fraction",
    "batched_codec_backend",
    "chunk_size",
    "codec_chunk_size",
    "execution_mode",
    "generate_report",
    "gpu",
    "max_concurrent_streams",
    "workspace_reuse",
}
# Fields that define decompression compatibility between blobs. Blobs whose
# codec options differ must not share one merged decompress call.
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
class _TensorNvcompBlobOptions:
    codec: Any
    scheduler: Any
    gpu: int
    generate_report: bool


@dataclass(frozen=True)
class TensorNvcompBlobParts:
    """Compact blob components that can be copied without a giant bytes object."""

    header: bytes
    metadata: bytes
    exp_payload: torch.Tensor
    sm_payload: torch.Tensor

    @property
    def serialized_size(self) -> int:
        return (
            len(self.header)
            + len(self.metadata)
            + int(self.exp_payload.numel())
            + int(self.sm_payload.numel())
        )


def _normalize_enum_name(value: object) -> str:
    return str(value).strip().replace("-", "_").replace(" ", "_").upper()


def _enum_value(enum_type: Any, value: object) -> Any:
    try:
        if isinstance(value, enum_type):
            return value
    except TypeError:
        pass
    name = _normalize_enum_name(value)
    try:
        return getattr(enum_type, name)
    except AttributeError as exc:
        raise ValueError(f"Unknown {enum_type.__name__} value: {value!r}") from exc


def _make_options(kwargs: dict[str, object]) -> _TensorNvcompBlobOptions:
    unknown_keys = sorted(set(kwargs) - _OPTION_KEYS)
    if unknown_keys:
        raise ValueError(
            "unsupported tensor_nvcomp LMCache option(s): "
            + ", ".join(unknown_keys)
        )
    codec = _tnv.CodecOptions()
    codec.algorithm = _enum_value(
        _tnv.CodecAlgorithm, kwargs.get("algorithm", "ans")
    )
    if "codec_chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["codec_chunk_size"])
    elif "chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["chunk_size"])

    scheduler = _tnv.SchedulerOptions()
    scheduler.execution_mode = _enum_value(
        _tnv.ExecutionMode, kwargs.get("execution_mode", "SINGLE_STREAM")
    )
    if "batched_codec_backend" in kwargs:
        scheduler.batched_codec_backend = _enum_value(
            _tnv.BatchedCodecBackend, kwargs["batched_codec_backend"]
        )
    # Default to the event-guarded workspace pool: it removes the per-call
    # cudaMalloc/cudaFree of split scratch and staging buffers, whose implicit
    # device-wide synchronization serializes otherwise-independent streams.
    scheduler.workspace_reuse = int(bool(kwargs.get("workspace_reuse", True)))
    scheduler.batch_memory_fraction = float(kwargs.get("batch_memory_fraction", 0.90))
    if "max_concurrent_streams" in kwargs:
        scheduler.max_concurrent_streams = int(kwargs["max_concurrent_streams"])

    gpu_value = kwargs.get("gpu")
    gpu = int(torch.cuda.current_device() if gpu_value is None else gpu_value)
    if gpu < 0:
        raise ValueError("gpu must be non-negative")

    return _TensorNvcompBlobOptions(
        codec=codec,
        scheduler=scheduler,
        gpu=gpu,
        generate_report=bool(kwargs.get("generate_report", False)),
    )


def _entries_from_tensors(
    tensors: Sequence[torch.Tensor], *, prefix: str
) -> list[TensorEntry]:
    if not tensors:
        raise ValueError("tensor_nvcomp blob codec requires at least one tensor")
    return [
        TensorEntry(
            name=f"{prefix}.{index}",
            tensor=tensor,
            layer_name=prefix,
            tensor_index=index,
        )
        for index, tensor in enumerate(tensors)
    ]


def _scheduler_with_external_stream(scheduler: Any, external_stream: int) -> Any:
    if external_stream <= 0:
        raise ValueError("external_stream must be a non-zero CUDA stream handle")
    cloned = _tnv.SchedulerOptions()
    cloned.execution_mode = scheduler.execution_mode
    cloned.max_concurrent_streams = scheduler.max_concurrent_streams
    cloned.batch_memory_fraction = scheduler.batch_memory_fraction
    cloned.batched_codec_backend = scheduler.batched_codec_backend
    cloned.workspace_reuse = scheduler.workspace_reuse
    cloned.pinned_host_outputs = scheduler.pinned_host_outputs
    cloned.use_default_stream = 0
    cloned.external_stream = external_stream
    return cloned


def _byte_tensor_to_bytes(tensor: torch.Tensor, n: int) -> bytes:
    if tensor.dtype != torch.uint8:
        raise ValueError("tensor_nvcomp blob buffers must be torch.uint8")
    if n < 0 or n > tensor.numel():
        raise ValueError("requested byte slice is outside tensor bounds")
    return tensor[:n].detach().cpu().contiguous().numpy().tobytes()


def _flat_byte_tensor(tensor: torch.Tensor, *, role: str) -> torch.Tensor:
    if tensor.dtype != torch.uint8:
        raise ValueError(f"tensor_nvcomp {role} must be torch.uint8")
    if not tensor.is_contiguous():
        raise ValueError(f"tensor_nvcomp {role} must be contiguous")
    return tensor.detach().view(-1)


def _copy_bytes_to_flat_tensor(flat: torch.Tensor, offset: int, payload: bytes) -> int:
    if not payload:
        return offset
    end = offset + len(payload)
    if end > flat.numel():
        raise ValueError("tensor_nvcomp blob exceeds destination capacity")
    src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    flat[offset:end].copy_(src)
    return end


def _write_blob_parts_to_flat_tensor(
    flat: torch.Tensor,
    parts: TensorNvcompBlobParts,
    *,
    external_stream: int | None = None,
    gpu: int | None = None,
) -> int:
    flat = _flat_byte_tensor(flat, role="blob destination")
    if parts.serialized_size > flat.numel():
        raise ValueError(
            f"tensor_nvcomp blob requires {parts.serialized_size} bytes, "
            f"but destination has {flat.numel()} bytes"
        )
    offset = _copy_bytes_to_flat_tensor(flat, 0, parts.header)
    offset = _copy_bytes_to_flat_tensor(flat, offset, parts.metadata)
    for payload in (parts.exp_payload, parts.sm_payload):
        payload_flat = _flat_byte_tensor(payload, role="blob payload")
        end = offset + payload_flat.numel()
        # CUDA payloads are written with an async D2H copy enqueued on the
        # caller-provided stream. The caller must synchronize that same stream
        # (see TensorNvcompBlobCodec.synchronize_external_stream) before
        # publishing the blob.
        if payload_flat.is_cuda and external_stream is not None:
            device = torch.device(
                "cuda",
                payload_flat.get_device() if gpu is None else int(gpu),
            )
            ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
            with torch.cuda.device(device), torch.cuda.stream(ext_stream):
                flat[offset:end].copy_(payload_flat, non_blocking=True)
        else:
            flat[offset:end].copy_(
                payload_flat,
                non_blocking=bool(payload_flat.is_cuda),
            )
        offset = end
    return int(offset)


def _declared_blob_size(src_tensor: torch.Tensor) -> int:
    flat = _flat_byte_tensor(src_tensor, role="blob source")
    if flat.numel() < _BLOB_HEADER.size:
        raise ValueError("tensor_nvcomp blob is smaller than the header")
    header_bytes = _byte_tensor_to_bytes(flat, _BLOB_HEADER.size)
    magic, version, meta_len, exp_len, sm_len, _ = _BLOB_HEADER.unpack(header_bytes)
    if magic != _BLOB_MAGIC:
        raise ValueError("tensor_nvcomp blob has an invalid magic")
    if version != _BLOB_VERSION:
        raise ValueError(f"unsupported tensor_nvcomp blob version: {version}")
    total = _BLOB_HEADER.size + meta_len + exp_len + sm_len
    if total > flat.numel():
        raise ValueError(
            f"tensor_nvcomp blob declares {total} bytes, "
            f"but source has {flat.numel()} bytes"
        )
    return int(total)


def _parse_blob_views(
    src_tensor: torch.Tensor,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """Parse one blob into (meta, exp_view, sm_view) without copying payloads."""
    flat = _flat_byte_tensor(src_tensor, role="blob source")
    if flat.numel() < _BLOB_HEADER.size:
        raise ValueError("tensor_nvcomp blob is smaller than the header")

    header_bytes = _byte_tensor_to_bytes(flat, _BLOB_HEADER.size)
    magic, version, meta_len, exp_len, sm_len, tensor_count = _BLOB_HEADER.unpack(
        header_bytes
    )
    if magic != _BLOB_MAGIC:
        raise ValueError("tensor_nvcomp blob has an invalid magic")
    if version != _BLOB_VERSION:
        raise ValueError(f"unsupported tensor_nvcomp blob version: {version}")

    total = _BLOB_HEADER.size + meta_len + exp_len + sm_len
    if total > flat.numel():
        raise ValueError(
            f"tensor_nvcomp blob declares {total} bytes, "
            f"but source has {flat.numel()} bytes"
        )

    offset = _BLOB_HEADER.size
    meta_bytes = _byte_tensor_to_bytes(flat[offset : offset + meta_len], meta_len)
    offset += meta_len
    exp_payload = flat[offset : offset + exp_len]
    offset += exp_len
    sm_payload = flat[offset : offset + sm_len]

    meta = _tnv.deserialize_compression_package_meta_binary(meta_bytes)
    if int(meta.tensor_count) != int(tensor_count):
        raise ValueError("tensor_nvcomp blob tensor_count does not match metadata")
    if int(meta.exp_payload_bytes) != int(exp_len):
        raise ValueError("tensor_nvcomp blob EXP length does not match metadata")
    if int(meta.sm_payload_bytes) != int(sm_len):
        raise ValueError("tensor_nvcomp blob SM length does not match metadata")
    return meta, exp_payload, sm_payload


def _unpack_blob_to_package(src_tensor: torch.Tensor) -> Any:
    meta, exp_payload, sm_payload = _parse_blob_views(src_tensor)
    package = _tnv.CompressionPackage()
    package.exp_payload = exp_payload
    package.sm_payload = sm_payload
    package.meta = meta
    return package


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
    return tuple(
        str(getattr(codec_opts, field)) for field in _CODEC_OPT_SIGNATURE_FIELDS
    )


def _blob_merge_signature(meta: Any) -> tuple[str, ...]:
    descs = _descriptors_sorted(meta)
    backends = {str(desc.exp_codec_backend) for desc in descs}
    if len(backends) != 1:
        raise ValueError(
            "tensor_nvcomp blob metadata must use a uniform exp_codec_backend"
        )
    return _codec_opts_signature(meta.codec_opts) + (next(iter(backends)),)


def _report_to_stats(report: Any | None) -> dict[str, int | float] | None:
    if report is None:
        return None
    summary = getattr(report, "summary", None)
    planner = getattr(report, "batch_planner", None)
    if summary is None and planner is None:
        return None
    stage_keys = (
        "split_ms",
        "compress_ms",
        "decompress_ms",
        "merge_ms",
        "validation_ms",
        "selection_ms",
        "plan_ms",
        "host_to_device_stage_ms",
        "device_to_host_stage_ms",
        "output_alloc_ms",
        "python_marshal_ms",
        "write_ms",
        "read_ms",
        "package_assembly_ms",
        "codec_finalize_sync_ms",
    )
    stage_stats = {
        key: float(getattr(summary, key, 0.0) if summary else 0.0)
        for key in stage_keys
    }
    total_ms = float(getattr(summary, "total_ms", 0.0) if summary else 0.0)
    exported_stage_stats = dict(stage_stats)
    exported_stage_stats["codec_compress_ms"] = exported_stage_stats.pop("compress_ms")
    exported_stage_stats["codec_decompress_ms"] = exported_stage_stats.pop(
        "decompress_ms"
    )
    return {
        **exported_stage_stats,
        "total_ms": total_ms,
        "planned_batch_count": int(
            getattr(planner, "planned_batch_count", 0) if planner else 0
        ),
        "executed_batch_count": int(
            getattr(planner, "executed_batch_count", 0) if planner else 0
        ),
        "max_estimated_batch_bytes": int(
            getattr(planner, "max_estimated_batch_bytes", 0) if planner else 0
        ),
        "estimated_final_exp_payload_bytes": int(
            getattr(planner, "estimated_final_exp_payload_bytes", 0)
            if planner
            else 0
        ),
        "estimated_final_sm_payload_bytes": int(
            getattr(planner, "estimated_final_sm_payload_bytes", 0)
            if planner
            else 0
        ),
        "estimated_retained_exp_output_bytes": int(
            getattr(planner, "estimated_retained_exp_output_bytes", 0)
            if planner
            else 0
        ),
        "estimated_package_assembly_peak_bytes": int(
            getattr(planner, "estimated_package_assembly_peak_bytes", 0)
            if planner
            else 0
        ),
        "max_estimated_round_global_bytes": int(
            getattr(planner, "max_estimated_round_global_bytes", 0)
            if planner
            else 0
        ),
        "max_estimated_global_memory_bytes": int(
            getattr(planner, "max_estimated_global_memory_bytes", 0)
            if planner
            else 0
        ),
        "estimated_global_peak_exceeds_budget": int(
            getattr(planner, "estimated_global_peak_exceeds_budget", 0)
            if planner
            else 0
        ),
        "max_actual_scratch_peak_bytes": int(
            getattr(planner, "max_actual_scratch_peak_bytes", 0)
            if planner
            else 0
        ),
        "total_actual_scratch_allocated_bytes": int(
            getattr(planner, "total_actual_scratch_allocated_bytes", 0)
            if planner
            else 0
        ),
        "total_actual_scratch_allocation_count": int(
            getattr(planner, "total_actual_scratch_allocation_count", 0)
            if planner
            else 0
        ),
    }


_REPORT_MAX_KEYS = {
    "max_estimated_batch_bytes",
    "max_actual_scratch_peak_bytes",
    "estimated_global_peak_exceeds_budget",
}


def _merge_report_stats(
    acc: dict[str, int | float] | None,
    stats: dict[str, int | float] | None,
) -> dict[str, int | float] | None:
    if not stats:
        return acc
    if acc is None:
        return dict(stats)
    for key, value in stats.items():
        if key in _REPORT_MAX_KEYS:
            acc[key] = max(float(acc.get(key, 0.0)), float(value))
        else:
            acc[key] = float(acc.get(key, 0.0)) + float(value)
    return acc


def _descriptors_sorted(meta: Any) -> list[Any]:
    return sorted(meta.tensors, key=lambda desc: int(desc.tensor_index))


def _clone_descriptor(desc: Any) -> Any:
    out = _tnv.TensorPartDescriptor()
    out.tensor_index = int(desc.tensor_index)
    out.name = desc.name
    out.layer_name = desc.layer_name
    out.precision = desc.precision
    out.layout = desc.layout
    out.source_storage_byte_offset = int(desc.source_storage_byte_offset)
    out.source_storage_byte_size = int(desc.source_storage_byte_size)
    out.exp_storage_kind = desc.exp_storage_kind
    out.exp_codec_backend = desc.exp_codec_backend
    out.exp_logical_bytes = int(desc.exp_logical_bytes)
    out.exp_stored_bytes = int(desc.exp_stored_bytes)
    out.exp_payload_offset = int(desc.exp_payload_offset)
    out.exp_low_level_subchunk_compressed_sizes = [
        int(size) for size in desc.exp_low_level_subchunk_compressed_sizes
    ]
    out.sm_storage_kind = desc.sm_storage_kind
    out.sm_logical_bytes = int(desc.sm_logical_bytes)
    out.sm_stored_bytes = int(desc.sm_stored_bytes)
    out.sm_payload_offset = int(desc.sm_payload_offset)
    return out


def _payload_span(
    offsets_and_sizes: list[tuple[int, int]],
) -> tuple[int, int]:
    """Return the [start, end) byte span covering all non-empty payload parts."""
    spans = [(off, off + size) for off, size in offsets_and_sizes if size > 0]
    if not spans:
        return 0, 0
    return min(start for start, _ in spans), max(end for _, end in spans)


def _build_group_blob_parts(
    parent_meta: Any,
    group_descs: list[Any],
    exp_flat: torch.Tensor,
    sm_flat: torch.Tensor,
) -> TensorNvcompBlobParts:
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
    sub_meta = _tnv.CompressionPackageMeta()
    sub_meta.version = int(parent_meta.version)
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

    meta_bytes = _tnv.serialize_compression_package_meta_binary(sub_meta)
    header = _BLOB_HEADER.pack(
        _BLOB_MAGIC,
        _BLOB_VERSION,
        len(meta_bytes),
        exp_bytes,
        sm_bytes,
        len(sub_descs),
    )
    return TensorNvcompBlobParts(
        header=header,
        metadata=meta_bytes,
        exp_payload=exp_flat[exp_start:exp_end],
        sm_payload=sm_flat[sm_start:sm_end],
    )


def _split_package_to_group_parts(
    package: Any,
    group_sizes: Sequence[int],
) -> list[TensorNvcompBlobParts]:
    """Slice one batched compression package into per-chunk blob parts."""
    descs = _descriptors_sorted(package.meta)
    if sum(group_sizes) != len(descs):
        raise ValueError(
            "batched tensor_nvcomp package tensor count does not match groups: "
            f"{len(descs)} vs {sum(group_sizes)}"
        )
    exp_flat = _flat_byte_tensor(package.exp_payload, role="batched EXP payload")
    sm_flat = _flat_byte_tensor(package.sm_payload, role="batched SM payload")
    parts_list: list[TensorNvcompBlobParts] = []
    cursor = 0
    for size in group_sizes:
        group_descs = descs[cursor : cursor + size]
        cursor += size
        parts_list.append(
            _build_group_blob_parts(package.meta, group_descs, exp_flat, sm_flat)
        )
    return parts_list


class TensorNvcompBlobCodec:
    """Reusable compact-blob codec for LMCache tensor_nvcomp mode."""

    def __init__(self, options: _TensorNvcompBlobOptions):
        self._options = options

    def compress_tensor_groups_to_parts(
        self,
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> list[TensorNvcompBlobParts]:
        parts, _ = self.compress_tensor_groups_to_parts_with_report(
            groups,
            external_stream=external_stream,
        )
        return parts

    def compress_tensor_groups_to_parts_with_report(
        self,
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> tuple[list[TensorNvcompBlobParts], dict[str, int | float] | None]:
        """Compress many chunks in ONE codec call and split per-chunk blobs.

        Each inner sequence holds the GPU staging views of one chunk; the
        returned list maps 1:1 onto ``groups``. Every returned blob is fully
        self-contained.

        The EXP/SM payloads of the returned parts are zero-copy CUDA views
        into the shared PyTorch-owned batched package. ``write_blob_parts``
        enqueues async D2H copies for them; callers MUST call
        ``synchronize_external_stream`` after writing all blobs of a batch and
        BEFORE publishing any of them, and must keep the parts alive until
        that synchronization returns.
        """
        if not groups:
            return [], None
        entries: list[TensorEntry] = []
        group_sizes: list[int] = []
        next_index = 0
        for group_index, group in enumerate(groups):
            tensors = list(group)
            if not tensors:
                raise ValueError(
                    "tensor_nvcomp batched compression requires at least one "
                    f"tensor per chunk (chunk {group_index} is empty)"
                )
            group_sizes.append(len(tensors))
            for local_index, tensor in enumerate(tensors):
                entries.append(
                    TensorEntry(
                        name=f"lmcache.batch.{group_index}.{local_index}",
                        tensor=tensor,
                        layer_name=f"lmcache.batch.{group_index}",
                        tensor_index=next_index,
                    )
                )
                next_index += 1
        scheduler = _scheduler_with_external_stream(
            self._options.scheduler, external_stream
        )
        with torch.cuda.device(self._options.gpu):
            result = _tnv.tensors_split_compress(
                entries,
                codec=self._options.codec,
                scheduler=scheduler,
                output_location="cuda",
                generate_report=self._options.generate_report,
            )
            return (
                _split_package_to_group_parts(result.package, group_sizes),
                _report_to_stats(getattr(result, "report", None)),
            )

    def synchronize_external_stream(self, external_stream: int) -> None:
        """Block until all work enqueued on the external stream completed."""
        if external_stream <= 0:
            raise ValueError("external_stream must be a non-zero CUDA stream handle")
        device = torch.device("cuda", self._options.gpu)
        torch.cuda.ExternalStream(int(external_stream), device=device).synchronize()

    def write_blob_parts(
        self,
        parts: TensorNvcompBlobParts,
        dst: MemoryObj,
        *,
        external_stream: int | None = None,
    ) -> int:
        dst_tensor = dst.tensor
        if dst_tensor is None:
            raise ValueError("tensor_nvcomp blob destination must be tensor-backed")
        return _write_blob_parts_to_flat_tensor(
            dst_tensor,
            parts,
            external_stream=external_stream,
            gpu=self._options.gpu,
        )

    def decompress_to_tensors(
        self,
        src: MemoryObj,
        tensors: Sequence[torch.Tensor],
        *,
        external_stream: int,
    ) -> dict[str, int | float] | None:
        src_tensor = src.tensor
        if src_tensor is None:
            raise ValueError("tensor_nvcomp blob source must be tensor-backed")
        package = _unpack_blob_to_package(src_tensor)
        outputs = _entries_from_tensors(tensors, prefix="lmcache.gpu_staging")
        scheduler = _scheduler_with_external_stream(
            self._options.scheduler, external_stream
        )
        with torch.cuda.device(self._options.gpu):
            result = _tnv.tensors_decompress_merge(
                package,
                outputs=outputs,
                scheduler=scheduler,
                generate_report=self._options.generate_report,
            )
        return _report_to_stats(getattr(result, "report", None))

    def decompress_blobs_to_tensor_groups(
        self,
        srcs: Sequence[MemoryObj],
        groups: Sequence[Sequence[torch.Tensor]],
        *,
        external_stream: int,
    ) -> dict[str, int | float] | None:
        """Decompress many blobs into their GPU staging views in few calls.

        Blobs are merged into one device-resident package per codec-option
        signature, so the common case (one codec config) costs a single
        ``tensors_decompress_merge`` call for the whole batch. Outputs are
        valid when this returns (the merge call synchronizes internally).
        """
        if len(srcs) != len(groups):
            raise ValueError(
                "tensor_nvcomp batched decompression requires one tensor group "
                f"per blob: {len(srcs)} blobs vs {len(groups)} groups"
            )
        if not srcs:
            return None
        specs: list[tuple[int, Any, torch.Tensor, torch.Tensor]] = []
        for blob_index, src in enumerate(srcs):
            src_tensor = src.tensor
            if src_tensor is None:
                raise ValueError("tensor_nvcomp blob source must be tensor-backed")
            meta, exp_view, sm_view = _parse_blob_views(src_tensor)
            if int(meta.tensor_count) != len(groups[blob_index]):
                raise ValueError(
                    "tensor_nvcomp blob tensor count must match GPU tensor "
                    f"view count: {int(meta.tensor_count)} vs "
                    f"{len(groups[blob_index])}"
                )
            specs.append((blob_index, meta, exp_view, sm_view))

        buckets: dict[tuple[str, ...], list[tuple[int, Any, torch.Tensor, torch.Tensor]]] = {}
        for spec in specs:
            buckets.setdefault(_blob_merge_signature(spec[1]), []).append(spec)
        report_stats: dict[str, int | float] | None = None
        for bucket in buckets.values():
            report_stats = _merge_report_stats(
                report_stats,
                self._decompress_blob_bucket(bucket, groups, external_stream),
            )
        return report_stats

    def _decompress_blob_bucket(
        self,
        bucket: list[tuple[int, Any, torch.Tensor, torch.Tensor]],
        groups: Sequence[Sequence[torch.Tensor]],
        external_stream: int,
    ) -> dict[str, int | float] | None:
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
            placements.append((exp_base, sm_total, source_total))
            exp_total = exp_base + int(exp_view.numel())
            sm_total += int(sm_view.numel())
            source_total += int(meta.original_packed_storage_bytes)

        device = torch.device("cuda", self._options.gpu)
        ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
        with torch.cuda.device(self._options.gpu), torch.cuda.stream(ext_stream):
            # torch's caching allocator is stream-ordered for the allocating
            # stream, so these staging buffers never trigger a device-wide
            # cudaMalloc/cudaFree synchronization.
            dev_exp = torch.empty(exp_total, dtype=torch.uint8, device=device)
            dev_sm = torch.empty(sm_total, dtype=torch.uint8, device=device)
            for (_, _, exp_view, sm_view), (exp_base, sm_base, _) in zip(
                bucket, placements, strict=True
            ):
                if exp_view.numel() > 0:
                    dev_exp[exp_base : exp_base + exp_view.numel()].copy_(
                        exp_view, non_blocking=True
                    )
                if sm_view.numel() > 0:
                    dev_sm[sm_base : sm_base + sm_view.numel()].copy_(
                        sm_view, non_blocking=True
                    )

        merged_meta = _tnv.CompressionPackageMeta()
        first_meta = bucket[0][1]
        merged_meta.version = int(first_meta.version)
        merged_meta.codec_opts = first_meta.codec_opts
        merged_meta.original_packed_storage_bytes = source_total
        merged_meta.exp_payload_bytes = exp_total
        merged_meta.sm_payload_bytes = sm_total
        # Offsets below are explicit; declare the loosest alignment and skip
        # the tight-packing check (alignment gaps sit between blob spans).
        merged_meta.payload_alignment = 1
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

        package = _tnv.CompressionPackage()
        package.exp_payload = dev_exp
        package.sm_payload = dev_sm
        package.meta = merged_meta
        scheduler = _scheduler_with_external_stream(
            self._options.scheduler, external_stream
        )
        with torch.cuda.device(self._options.gpu):
            result = _tnv.tensors_decompress_merge(
                package,
                outputs=outputs,
                scheduler=scheduler,
                generate_report=self._options.generate_report,
            )
        return _report_to_stats(getattr(result, "report", None))

    def declared_blob_size(self, src: MemoryObj) -> int:
        src_tensor = src.tensor
        if src_tensor is None:
            raise ValueError("tensor_nvcomp blob source must be tensor-backed")
        return _declared_blob_size(src_tensor)


def create_tensor_nvcomp_blob_codec(
    kwargs: dict[str, object] | None = None,
) -> TensorNvcompBlobCodec:
    return TensorNvcompBlobCodec(_make_options(dict(kwargs or {})))


__all__ = [
    "TensorNvcompBlobParts",
    "TensorNvcompBlobCodec",
    "create_tensor_nvcomp_blob_codec",
]
# ------------------for lmcache+tensor_nvcomp------------------
