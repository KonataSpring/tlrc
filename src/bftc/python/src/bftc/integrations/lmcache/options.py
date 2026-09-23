"""LMCache-specific option normalization and stream selection."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch
import bftc as _bftc

_OPTION_KEYS = {
    "compression_mode",
    "algorithm",
    "batch_memory_fraction",
    "pinned_memory_fraction",
    "input_staging_window_bytes",
    "enable_input_prefetch",
    "batched_codec_backend",
    "chunk_size",
    "codec_chunk_size",
    "execution_mode",
    "generate_report",
    "gpu",
    "workspace_reuse",
}

@dataclass(frozen=True)
class _BftcBlobOptions:
    codec: Any
    scheduler: Any
    gpu: int
    generate_report: bool
    compression_mode: Any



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


def _binary_flag(kwargs: dict[str, object], key: str, default: bool) -> bool:
    value = kwargs.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"bftc LMCache option {key!r} must be boolean or 0/1")


def _make_options(kwargs: dict[str, object]) -> _BftcBlobOptions:
    unknown_keys = sorted(set(kwargs) - _OPTION_KEYS)
    if unknown_keys:
        raise ValueError(
            "unsupported bftc LMCache option(s): "
            + ", ".join(unknown_keys)
        )
    compression_mode = _enum_value(_bftc.CompressionMode, kwargs.get("compression_mode", "exp"))
    if compression_mode == _bftc.CompressionMode.NONE:
        raise ValueError("NONE uses the native LMCache raw path; disable bftc_mode")
    codec = _bftc.CodecOptions()
    codec.algorithm = _enum_value(
        _bftc.CodecAlgorithm, kwargs.get("algorithm", "ans")
    )
    if "codec_chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["codec_chunk_size"])
    elif "chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["chunk_size"])
    if int(codec.chunk_size) <= 0:
        raise ValueError("bftc LMCache chunk size must be positive")

    scheduler = _bftc.SchedulerOptions()
    scheduler.execution_mode = _enum_value(
        _bftc.ExecutionMode, kwargs.get("execution_mode", "MULTI_STREAM")
    )
    if "batched_codec_backend" in kwargs:
        scheduler.batched_codec_backend = _enum_value(
            _bftc.BatchedCodecBackend, kwargs["batched_codec_backend"]
        )
    if scheduler.batched_codec_backend != _bftc.BatchedCodecBackend.LOW_LEVEL:
        raise ValueError("Unsupported or retired BFTC codec backend")
    # Default to the event-guarded workspace pool: it removes the per-call
    # cudaMalloc/cudaFree of split scratch and staging buffers, whose implicit
    # device-wide synchronization serializes otherwise-independent streams.
    scheduler.workspace_reuse = int(_binary_flag(kwargs, "workspace_reuse", True))
    scheduler.enable_input_prefetch = int(_binary_flag(kwargs, "enable_input_prefetch", True))
    scheduler.pinned_memory_fraction = float(kwargs.get("pinned_memory_fraction", 0.90))
    window = kwargs.get("input_staging_window_bytes", 128 * 1024**2)
    if isinstance(window, bool) or not isinstance(window, int) or window not in {
        size * 1024**2 for size in (64, 128, 256, 512)
    }:
        raise ValueError("input_staging_window_bytes must be 64, 128, 256 or 512 MiB")
    scheduler.input_staging_window_bytes = window
    if not (0.0 < scheduler.pinned_memory_fraction <= 1.0):
        raise ValueError("bftc LMCache pinned_memory_fraction must be in (0, 1]")
    scheduler.batch_memory_fraction = float(kwargs.get("batch_memory_fraction", 0.90))
    if not (0.0 < scheduler.batch_memory_fraction <= 1.0):
        raise ValueError(
            "bftc LMCache batch_memory_fraction must be in (0, 1]"
        )

    gpu_value = kwargs.get("gpu")
    gpu = int(torch.cuda.current_device() if gpu_value is None else gpu_value)
    if gpu < 0:
        raise ValueError("gpu must be non-negative")

    return _BftcBlobOptions(
        codec=codec,
        scheduler=scheduler,
        gpu=gpu,
        generate_report=_binary_flag(kwargs, "generate_report", False),
        compression_mode=compression_mode,
    )


def _scheduler_with_external_stream(scheduler: Any, external_stream: int) -> Any:
    if external_stream <= 0:
        raise ValueError("external_stream must be a non-zero CUDA stream handle")
    cloned = _bftc.SchedulerOptions()
    cloned.execution_mode = scheduler.execution_mode
    cloned.enable_input_prefetch = scheduler.enable_input_prefetch
    cloned.pinned_memory_fraction = scheduler.pinned_memory_fraction
    cloned.input_staging_window_bytes = scheduler.input_staging_window_bytes
    cloned.batch_memory_fraction = scheduler.batch_memory_fraction
    cloned.batched_codec_backend = scheduler.batched_codec_backend
    cloned.workspace_reuse = scheduler.workspace_reuse
    cloned.pinned_host_outputs = scheduler.pinned_host_outputs
    cloned.use_default_stream = 0
    cloned.external_stream = external_stream
    return cloned
