"""LMCache-specific option normalization and stream selection."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch
import tlrc as _tlrc
from tlrc._options import enum_value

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
    "batch_bytes",
}

@dataclass(frozen=True)
class _TlrcBlobOptions:
    codec: Any
    scheduler: Any
    gpu: int
    generate_report: bool
    compression_mode: Any
    batch_bytes: int



def _binary_flag(kwargs: dict[str, object], key: str, default: bool) -> bool:
    value = kwargs.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"tlrc LMCache option {key!r} must be boolean or 0/1")


def _make_options(kwargs: dict[str, object]) -> _TlrcBlobOptions:
    unknown_keys = sorted(set(kwargs) - _OPTION_KEYS)
    if unknown_keys:
        raise ValueError(
            "unsupported tlrc LMCache option(s): "
            + ", ".join(unknown_keys)
        )
    compression_mode = enum_value(_tlrc.CompressionMode, kwargs.get("compression_mode", "exp"))
    if compression_mode == _tlrc.CompressionMode.NONE:
        raise ValueError("NONE uses the native LMCache raw path; disable tlrc_mode")
    codec = _tlrc.CodecOptions()
    codec.algorithm = enum_value(
        _tlrc.CodecAlgorithm, kwargs.get("algorithm", "ans")
    )
    if "codec_chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["codec_chunk_size"])
    elif "chunk_size" in kwargs:
        codec.chunk_size = int(kwargs["chunk_size"])
    if int(codec.chunk_size) <= 0:
        raise ValueError("tlrc LMCache chunk size must be positive")

    scheduler = _tlrc.SchedulerOptions()
    scheduler.execution_mode = enum_value(
        _tlrc.ExecutionMode, kwargs.get("execution_mode", "MULTI_STREAM")
    )
    if "batched_codec_backend" in kwargs:
        scheduler.batched_codec_backend = enum_value(
            _tlrc.BatchedCodecBackend, kwargs["batched_codec_backend"]
        )
    # Default to the event-guarded workspace pool: it removes the per-call
    # cudaMalloc/cudaFree of split scratch and staging buffers, whose implicit
    # device-wide synchronization serializes otherwise-independent streams.
    scheduler.workspace_reuse = int(_binary_flag(kwargs, "workspace_reuse", True))
    scheduler.enable_input_prefetch = int(_binary_flag(kwargs, "enable_input_prefetch", True))
    scheduler.pinned_memory_fraction = float(kwargs.get("pinned_memory_fraction", 0.90))
    window = kwargs.get("input_staging_window_bytes", scheduler.input_staging_window_bytes)
    if isinstance(window, bool) or not isinstance(window, int) or window not in scheduler.supported_input_staging_window_bytes:
        raise ValueError("input_staging_window_bytes is not a supported window size")
    scheduler.input_staging_window_bytes = window
    if not (0.0 < scheduler.pinned_memory_fraction <= 1.0):
        raise ValueError("tlrc LMCache pinned_memory_fraction must be in (0, 1]")
    scheduler.batch_memory_fraction = float(kwargs.get("batch_memory_fraction", 0.90))
    if not (0.0 < scheduler.batch_memory_fraction <= 1.0):
        raise ValueError(
            "tlrc LMCache batch_memory_fraction must be in (0, 1]"
        )

    gpu_value = kwargs.get("gpu")
    gpu = int(torch.cuda.current_device() if gpu_value is None else gpu_value)
    if gpu < 0:
        raise ValueError("gpu must be non-negative")

    batch_bytes = kwargs.get("batch_bytes", 128 << 20)
    if isinstance(batch_bytes, bool) or not isinstance(batch_bytes, int) or batch_bytes <= 0:
        raise ValueError("batch_bytes must be a positive integer")
    return _TlrcBlobOptions(
        codec=codec,
        scheduler=scheduler,
        gpu=gpu,
        generate_report=_binary_flag(kwargs, "generate_report", False),
        compression_mode=compression_mode,
        batch_bytes=batch_bytes,
    )


def _scheduler_with_external_stream(scheduler: Any, external_stream: int) -> Any:
    if external_stream <= 0:
        raise ValueError("external_stream must be a non-zero CUDA stream handle")
    cloned = _tlrc.SchedulerOptions()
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
