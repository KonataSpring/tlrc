from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import _C
from ._options import (
    enum_value,
    normalize_output_location,
    normalize_package_load_target,
    normalize_package_load_staging_memory,
)
from .types import CompressionResult, DecompressionResult, SegmentedCompressionResult, TensorEntry


def _ensure_codec_options(codec: Any | None) -> Any:
    if codec is None:
        return _C.CodecOptions()
    if isinstance(codec, _C.CodecOptions):
        return codec
    raise TypeError("codec must be a bftc.CodecOptions or None")


def _ensure_scheduler_options(scheduler: Any | None) -> Any:
    if scheduler is None:
        return _C.SchedulerOptions()
    if isinstance(scheduler, _C.SchedulerOptions):
        return scheduler
    raise TypeError("scheduler must be a bftc.SchedulerOptions or None")


def _ensure_layer_names(layer_names: dict[str, str] | None) -> dict[str, str] | None:
    if layer_names is None:
        return None
    if isinstance(layer_names, dict):
        return layer_names
    raise TypeError("layer_names must be a dict from tensor name to layer name or None")


def _build_selection(selection: Any | None) -> Any:
    if selection is None:
        return _C.DecompressSelection()
    if isinstance(selection, _C.DecompressSelection):
        return selection
    if isinstance(selection, dict):
        out = _C.DecompressSelection()
        if "tensor_names" in selection:
            out.tensor_names = list(selection["tensor_names"])
        if "layer_names" in selection:
            out.layer_names = list(selection["layer_names"])
        if "tensor_indices" in selection:
            out.tensor_indices = list(selection["tensor_indices"])
        if "decompress_all" in selection:
            out.decompress_all = int(bool(selection["decompress_all"]))
        else:
            out.decompress_all = int(
                not (out.tensor_names or out.layer_names or out.tensor_indices)
            )
        return out
    raise TypeError(
        "selection must be a bftc.DecompressSelection, a dict, or None"
    )


def serialize_compression_package_meta_binary(meta: _C.CompressionPackageMeta) -> bytes:
    return bytes(_C.serialize_compression_package_meta_binary(meta))


def deserialize_compression_package_meta_binary(
    payload: bytes | bytearray | memoryview,
) -> _C.CompressionPackageMeta:
    if isinstance(payload, memoryview):
        payload = payload.tobytes()
    elif isinstance(payload, bytearray):
        payload = bytes(payload)
    elif not isinstance(payload, bytes):
        raise TypeError(
            "payload must be bytes, bytearray, or memoryview for "
            "deserialize_compression_package_meta_binary"
        )
    return _C.deserialize_compression_package_meta_binary(payload)


def serialize_compression_package_container_prefix(
    meta: _C.CompressionPackageMeta,
) -> bytes:
    """Serialize the canonical BFTCPK01 header and binary metadata prefix."""
    return bytes(_C.serialize_compression_package_container_prefix(meta))


def inspect_compression_package_container(
    container: Any,
) -> _C.CompressionPackageContainerInfo:
    """Inspect a contiguous CPU uint8 BFTCPK01 container without copying payloads."""
    return _C._inspect_compression_package_container(container)


def compression_package_container_declared_size(container: Any) -> int:
    """Validate a complete BFTCPK01 backing buffer without decoding metadata.

    Extra buffer capacity is allowed, but a header/metadata prefix alone is not
    sufficient. For an existing package, its canonical serialized size is the
    prefix length plus meta.exp_payload_bytes plus meta.sm_payload_bytes.
    """
    return int(_C._compression_package_container_declared_size(container))


def load_compression_package_from_file(
    package_path: str | Any,
    *,
    target: str | Any = "device_staged",
    gpu: int = 0,
    staging_chunk_bytes: int = 512 * 1024 * 1024,
    staging_memory: str | Any = "pinned",
    use_default_stream: bool = False,
    collect_io_metrics: bool = False,
    return_result: bool = False,
) -> Any:
    opts = _C.PackageLoadOptions()
    opts.target = normalize_package_load_target(target)
    opts.gpu = int(gpu)
    opts.staging_chunk_bytes = int(staging_chunk_bytes)
    opts.staging_memory = normalize_package_load_staging_memory(staging_memory)
    opts.use_default_stream = int(bool(use_default_stream))
    opts.collect_io_metrics = int(bool(collect_io_metrics))

    result = _C._load_compression_package_from_file(str(package_path), opts)
    if return_result:
        return result
    return result.package


def save_compression_package_to_file(
    package: Any,
    package_path: str | Any,
    *,
    staging_chunk_bytes: int = 512 * 1024 * 1024,
    use_default_stream: bool = False,
    collect_io_metrics: bool = False,
    return_result: bool = False,
) -> Any:
    opts = _C.PackageSaveOptions()
    opts.staging_chunk_bytes = int(staging_chunk_bytes)
    opts.use_default_stream = int(bool(use_default_stream))
    opts.collect_io_metrics = int(bool(collect_io_metrics))

    result = _C._save_compression_package_to_file(package, str(package_path), opts)
    if return_result:
        return result
    return None


def tensors_split_compress(
    entries: Sequence[TensorEntry] | Sequence[dict[str, Any]] | dict[str, Any],
    *,
    layer_names: dict[str, str] | None = None,
    codec: Any | None = None,
    scheduler: Any | None = None,
    output_location: str = "cuda",
    generate_report: bool = False,
    compression_mode: str | Any = "exp",
) -> CompressionResult:
    if not isinstance(compression_mode, _C.CompressionMode):
        if not isinstance(compression_mode, str):
            raise TypeError("compression_mode must be a string or bftc.CompressionMode")
    compression_mode = enum_value(_C.CompressionMode, compression_mode, field="compression_mode")
    package, report = _C._tensors_split_compress(
        entries,
        _ensure_layer_names(layer_names),
        _ensure_codec_options(codec),
        _ensure_scheduler_options(scheduler),
        normalize_output_location(output_location),
        bool(generate_report),
        compression_mode,
    )
    return CompressionResult(package=package, report=report)


def tensors_decompress_merge(
    package: Any,
    *,
    selection: Any | None = None,
    outputs: Sequence[TensorEntry] | Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    scheduler: Any | None = None,
    generate_report: bool = False,
) -> DecompressionResult:
    raw_entries, report = _C._tensors_decompress_merge(
        package,
        _build_selection(selection),
        outputs,
        _ensure_scheduler_options(scheduler),
        bool(generate_report),
    )

    entries = [
        TensorEntry(
            name=name,
            tensor=tensor,
            layer_name=layer_name,
            tensor_index=tensor_index,
        )
        for name, tensor, layer_name, tensor_index in raw_entries
    ]
    return DecompressionResult(entries=entries, report=report)


def tensors_split_compress_to_segments(
    entries: Sequence[TensorEntry] | Sequence[dict[str, Any]] | dict[str, Any],
    destination_allocator: Any,
    *, layer_names: dict[str, str] | None = None, codec: Any | None = None,
    scheduler: Any | None = None, compression_mode: str | Any = "exp",
    generate_report: bool = False,
) -> SegmentedCompressionResult:
    """Encode directly into HOST segments returned by allocator(actual_metadata).

    The callback returns PayloadDestinations and may explicitly discard tensors.
    Caller-owned destination storage must remain live until return or exception;
    no object may be published before the synchronous operation succeeds.
    """
    if not callable(destination_allocator):
        raise TypeError("destination_allocator must be callable")
    mode = enum_value(_C.CompressionMode, compression_mode, field="compression_mode")
    meta, report = _C._tensors_split_compress_to_segments(
        entries, _ensure_layer_names(layer_names), _ensure_codec_options(codec),
        _ensure_scheduler_options(scheduler), bool(generate_report), mode, destination_allocator,
    )
    return SegmentedCompressionResult(meta, report)


def tensors_decompress_merge_segments(
    meta: Any,
    exp_segments: Sequence[Any],
    sm_segments: Sequence[Any],
    *,
    selection: Any | None = None,
    outputs: Sequence[TensorEntry] | Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    scheduler: Any | None = None,
    generate_report: bool = False,
) -> DecompressionResult:
    """Restore from borrowed section segments; source owners must live until return.

    Segments are ordered nonoverlapping logical ranges; a tensor's complete stored
    field must fit in a segment. PayloadSegment retains its tensor storage, while
    an external allocator's read locks remain the caller's responsibility.
    """
    raw_entries, report = _C._tensors_decompress_merge_segments(
        meta, list(exp_segments), list(sm_segments), _build_selection(selection), outputs,
        _ensure_scheduler_options(scheduler), bool(generate_report),
    )
    entries = [TensorEntry(name=name, tensor=tensor, layer_name=layer, tensor_index=index)
               for name, tensor, layer, index in raw_entries]
    return DecompressionResult(entries=entries, report=report)
