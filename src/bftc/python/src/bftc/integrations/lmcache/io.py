"""Byte views and stream-ordered copies through the public BFTC API."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any
import torch
import bftc as _bftc
if TYPE_CHECKING:
    from .package import BftcBlobLayout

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


def prepare_blob_destination(tensor: torch.Tensor, layout: BftcBlobLayout,
                             host_transfer: tuple[int, int]) -> list[Any | None]:
    """Write CPU metadata and expose final HOST fields without payload copies."""
    flat = _flat_byte_tensor(tensor, role="blob destination")
    if flat.is_cuda:
        raise ValueError("blob destination must reside on CPU")
    if flat.numel() < layout.serialized_size:
        raise ValueError("bftc blob exceeds destination capacity")
    offset = _copy_bytes_to_flat_tensor(flat, 0, layout.prefix)
    segments = []
    for logical_offset, size in ((layout.exp_offset, layout.exp_bytes),
                                 (layout.sm_offset, layout.sm_bytes)):
        segments.append(_bftc.PayloadSegment(flat[offset:offset + size], logical_offset,
                                             host_transfer[0] + offset, host_transfer[1]) if size else None)
        offset += size
    return segments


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
