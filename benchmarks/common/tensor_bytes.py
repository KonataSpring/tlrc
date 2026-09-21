"""Bit-exact logical tensor bytes shared by benchmark validation and raw I/O."""
from __future__ import annotations

import torch


def tensor_context(tensor: torch.Tensor, name: str = "") -> str:
    strided = tensor.layout == torch.strided
    stride = tuple(tensor.stride()) if strided else None
    offset = tensor.storage_offset() if strided else None
    return (
        f"tensor {name!r} (dtype={tensor.dtype}, shape={tuple(tensor.shape)}, "
        f"stride={stride}, storage_offset={offset}, "
        f"device={tensor.device})"
    )


def logical_tensor_bytes(tensor: torch.Tensor, *, name: str = "") -> torch.Tensor:
    """Return 1-D uint8 logical bytes on CPU, without numerical dtype conversion.

    Flatten BEFORE changing element width. A scalar becomes one logical element,
    while empty tensors remain empty. Singleton/empty views can be 'contiguous'
    with a non-unit last stride, so contiguous() alone is not sufficient.
    """
    try:
        if tensor.layout != torch.strided:
            raise TypeError("only strided tensors have supported logical byte views")
        flat = tensor.detach().reshape(-1)
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        return flat.view(torch.uint8).cpu()
    except Exception as error:
        raise ValueError(f"Cannot obtain logical bytes for {tensor_context(tensor, name)}") from error


def assert_tensor_bitwise_equal(
    actual: torch.Tensor, expected: torch.Tensor, *, name: str = ""
) -> None:
    """Check layout before flattening, then compare exact encodings (including NaNs)."""
    for field, got, want in (
        ("dtype", actual.dtype, expected.dtype),
        ("shape", tuple(actual.shape), tuple(expected.shape)),
        ("stride", tuple(actual.stride()), tuple(expected.stride())),
        ("storage_offset", actual.storage_offset(), expected.storage_offset()),
    ):
        if got != want:
            raise AssertionError(
                f"{tensor_context(actual, name)}: {field} mismatch {got!r} != {want!r}"
            )
    if not torch.equal(
        logical_tensor_bytes(actual, name=name), logical_tensor_bytes(expected, name=name)
    ):
        raise AssertionError(f"Bitwise mismatch for {tensor_context(actual, name)}")
