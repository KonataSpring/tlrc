"""Canonical container assembly and inspection using public TLRC contracts."""
from typing import Any

import torch
import tlrc


def inspect_host_blob(blob: torch.Tensor) -> Any:
    if blob.is_cuda or blob.dtype != torch.uint8 or not blob.is_contiguous():
        raise ValueError("Stored TLRC blob must be contiguous CPU uint8")
    flat = blob.view(-1)
    if int(tlrc.tlr_package_container_declared_size(flat)) != flat.numel():
        raise ValueError("Stored TLRC container length does not match allocation")
    return tlrc.inspect_tlr_package_container(flat)


def assemble_device_blob(package: Any) -> torch.Tensor:
    """Build one device container, including its small host-generated prefix.

    No KV payload crosses the host/device boundary here. Prefix upload and
    device-to-device assembly are part of representing one encoded object.
    The caller completes the stream before releasing the source package.
    """
    prefix = tlrc.serialize_tlr_package_container_prefix(package.meta)
    exp, sm = package.exp_payload, package.sm_payload
    if not exp.is_cuda or not sm.is_cuda:
        raise ValueError("LMCache codec requires DEVICE package payloads")
    blob = torch.empty(len(prefix) + exp.numel() + sm.numel(),
                       dtype=torch.uint8, device=exp.device)
    header = torch.frombuffer(bytearray(prefix), dtype=torch.uint8)
    blob[:len(prefix)].copy_(header)
    cursor = len(prefix)
    blob[cursor:cursor + exp.numel()].copy_(exp)
    cursor += exp.numel()
    blob[cursor:].copy_(sm)
    return blob


def device_package(blob: torch.Tensor, info: Any) -> Any:
    if not blob.is_cuda or blob.dtype != torch.uint8 or not blob.is_contiguous():
        raise ValueError("Decode requires a contiguous CUDA uint8 container")
    expected = int(info.sm_offset + info.sm_bytes)
    if blob.numel() != expected:
        raise ValueError("Device container length differs from validated host metadata")
    return tlrc.TlrPackage(
        info.meta,
        # The canonical byte-container prefix is not a device alignment
        # promise. Separate allocator-backed fields satisfy the codec boundary
        # without changing the persisted format or moving KV bytes via HOST.
        exp_payload=blob[int(info.exp_offset):int(info.exp_offset + info.exp_bytes)].clone(),
        sm_payload=blob[int(info.sm_offset):int(info.sm_offset + info.sm_bytes)].clone())
