from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    FLOAT_DTYPES, assert_selected_equal, logical_tensor_bytes,
    make_bit_tensor, make_codec, make_scheduler,
)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]
FIELD_BITS = {torch.float16: (5, 10), torch.bfloat16: (8, 7), torch.float32: (8, 23),
              torch.float8_e4m3fn: (4, 3), torch.float8_e5m2: (5, 2)}


def reference_fields(tensor):
    raw = logical_tensor_bytes(tensor).tolist()
    width = tensor.element_size()
    exp_bits, mant_bits = FIELD_BITS[tensor.dtype]
    exponents, residuals = [], []
    for offset in range(0, len(raw), width):
        bits = int.from_bytes(bytes(raw[offset:offset + width]), "little")
        exponents.append((bits >> mant_bits) & ((1 << exp_bits) - 1))
        residuals.append(((bits >> (width * 8 - 1)) << mant_bits) | (bits & ((1 << mant_bits) - 1)))

    def pack(values, bits):
        output = bytearray((len(values) * bits + 7) // 8)
        for index, value in enumerate(values):
            # Deliberately scalar and independent of the CUDA cluster implementation.
            for bit in range(bits):
                position = index * bits + bit
                output[position // 8] |= ((value >> bit) & 1) << (position % 8)
        return torch.tensor(list(output), dtype=torch.uint8)

    return pack(exponents, exp_bits), pack(residuals, mant_bits + 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("execution", [bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.SINGLE_STREAM,
                                       bftc.ExecutionMode.MULTI_STREAM])
def test_cluster_boundaries_and_scalar_fallback_against_bit_reference(dtype, execution):
    source = {}
    for size in (0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257):
        source[f"contiguous_{size}"] = make_bit_tensor(dtype, size, "cuda")
    base = make_bit_tensor(dtype, 2048, "cuda")
    source["unaligned_offset"] = base[1:258]
    source["strided_offset"] = base[1:515:2]
    source["transpose"] = base[:1024].reshape(16, 64).t()
    refs = {name: reference_fields(tensor) for name, tensor in source.items()}
    scheduler = make_scheduler(execution=execution)
    for mode, raw_part, field_index in (("exp", "sm", 1), ("sm", "exp", 0)):
        compressed = bftc.tensors_split_compress(source, compression_mode=mode,
            scheduler=scheduler, codec=make_codec(bftc.CodecAlgorithm.ANS), output_location="cpu")
        for desc in compressed.package.meta.tensors:
            exp, sm = refs[desc.name]
            assert desc.exp_logical_bytes == exp.numel()
            assert desc.sm_logical_bytes == sm.numel()
            payload = getattr(compressed.package, f"{raw_part}_payload")
            offset = getattr(desc, f"{raw_part}_payload_offset")
            size = getattr(desc, f"{raw_part}_stored_bytes")
            assert torch.equal(payload[offset:offset + size], refs[desc.name][field_index])
        assert_selected_equal(source, bftc.tensors_decompress_merge(compressed.package, scheduler=scheduler).entries)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_all_small_format_encodings_and_fp32_edge_patterns(dtype):
    width = torch.empty((), dtype=dtype).element_size()
    if width < 4:
        storage = torch.arange(1 << (8 * width), dtype=torch.int32).to(torch.uint8 if width == 1 else torch.int16)
        tensor = storage.view(dtype).to("cuda")
    else:
        tensor = make_bit_tensor(dtype, 65537, "cuda")
    source = {"bits": tensor}
    compressed = bftc.tensors_split_compress(source, codec=make_codec(bftc.CodecAlgorithm.ANS))
    assert_selected_equal(source, bftc.tensors_decompress_merge(compressed.package).entries)
