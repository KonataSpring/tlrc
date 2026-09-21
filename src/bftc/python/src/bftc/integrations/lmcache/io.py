"""Byte views and stream-ordered copies through the public BFTC API."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
import torch
import bftc as _bftc
if TYPE_CHECKING:
    from .package import BftcBlobParts

def _flat_byte_tensor(tensor: torch.Tensor, *, role: str) -> torch.Tensor:
    if tensor.dtype != torch.uint8:
        raise ValueError(f"bftc {role} must be torch.uint8")
    if not tensor.is_contiguous():
        raise ValueError(f"bftc {role} must be contiguous")
    return tensor.detach().view(-1)


def _copy_bytes_to_flat_tensor(flat: torch.Tensor, offset: int, payload: bytes) -> int:
    if not payload:
        return offset
    end = offset + len(payload)
    if end > flat.numel():
        raise ValueError("bftc blob exceeds destination capacity")
    src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    flat[offset:end].copy_(src)
    return end


def _write_blob_parts_to_flat_tensor(
    flat: torch.Tensor,
    parts: BftcBlobParts,
    *,
    external_stream: int | None = None,
    gpu: int | None = None,
) -> int:
    flat = _flat_byte_tensor(flat, role="blob destination")
    if parts.serialized_size > flat.numel():
        raise ValueError(
            f"bftc blob requires {parts.serialized_size} bytes, "
            f"but destination has {flat.numel()} bytes"
        )
    offset = _copy_bytes_to_flat_tensor(flat, 0, parts.prefix)
    for payload in (parts.exp_payload, parts.sm_payload):
        payload_flat = _flat_byte_tensor(payload, role="blob payload")
        end = offset + payload_flat.numel()
        # CUDA payloads are written with an async D2H copy enqueued on the
        # caller-provided stream. The caller must synchronize that same stream
        # (see BftcBlobCodec.synchronize_external_stream) before
        # publishing the blob.
        if payload_flat.is_cuda and external_stream is not None:
            payload_gpu = int(payload_flat.get_device())
            if gpu is not None and payload_gpu != int(gpu):
                raise ValueError(
                    "bftc blob payload device does not match the "
                    f"configured GPU: cuda:{payload_gpu} vs cuda:{int(gpu)}"
                )
            device = torch.device(
                "cuda",
                payload_gpu,
            )
            ext_stream = torch.cuda.ExternalStream(int(external_stream), device=device)
            with torch.cuda.device(device), torch.cuda.stream(ext_stream):
                flat[offset:end].copy_(payload_flat, non_blocking=True)
        else:
            flat[offset:end].copy_(
                payload_flat,
                # Without an explicit stream handle there is no completion
                # contract for an asynchronous D2H. Keep this fallback
                # blocking so the payload can be released safely on return.
                non_blocking=False,
            )
        offset = end
    return int(offset)


def _declared_blob_size(src_tensor: torch.Tensor) -> int:
    flat = _flat_byte_tensor(src_tensor, role="blob source")
    return int(_bftc.compression_package_container_declared_size(flat))


def _parse_blob_views(
    src_tensor: torch.Tensor,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """Parse one blob into (meta, exp_view, sm_view) without copying payloads."""
    flat = _flat_byte_tensor(src_tensor, role="blob source")
    info = _bftc.inspect_compression_package_container(flat)
    exp_payload = flat[int(info.exp_offset) : int(info.exp_offset + info.exp_bytes)]
    sm_payload = flat[int(info.sm_offset) : int(info.sm_offset + info.sm_bytes)]
    return info.meta, exp_payload, sm_payload



def synchronize_external_stream(external_stream: int, gpu: int) -> None:
    """Wait for all copies on the caller's CUDA stream."""
    if external_stream <= 0:
        raise ValueError("external_stream must be a non-zero CUDA stream handle")
    device = torch.device("cuda", gpu)
    torch.cuda.ExternalStream(int(external_stream), device=device).synchronize()
