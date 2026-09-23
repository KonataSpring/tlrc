from __future__ import annotations

from collections.abc import Iterable

import torch

import bftc


ALL_CODEC_ALGORITHMS = [
    bftc.CodecAlgorithm.ANS,
    bftc.CodecAlgorithm.BITCOMP,
    bftc.CodecAlgorithm.CASCADED,
    bftc.CodecAlgorithm.GDEFLATE,
    bftc.CodecAlgorithm.DEFLATE,
    bftc.CodecAlgorithm.LZ4,
    bftc.CodecAlgorithm.SNAPPY,
    bftc.CodecAlgorithm.ZSTD,
]


def make_sample_tensors(device: str | torch.device) -> dict[str, torch.Tensor]:
    device = torch.device(device)

    fp32_base = torch.arange(30, dtype=torch.float32, device=device).reshape(5, 6)
    fp16_base = torch.arange(16, dtype=torch.float16, device=device).reshape(4, 4)
    bf16_base = (
        torch.arange(18, dtype=torch.float32, device=device).to(torch.bfloat16).reshape(3, 6)
    )

    return {
        "layer0.fp32": fp32_base[:, 1:5],
        "layer0.fp16": fp16_base.t(),
        "layer1.bf16": bf16_base[:, 2:6],
    }


def layer_names_for(tensors: dict[str, torch.Tensor]) -> dict[str, str]:
    return {name: name.split(".", 1)[0] for name in tensors}


def required_storage_elems(tensor: torch.Tensor) -> int:
    if tensor.dim() == 0:
        return int(tensor.storage_offset() + 1)
    if any(int(size) == 0 for size in tensor.size()):
        return 0

    max_off = int(tensor.storage_offset())
    for size, stride in zip(tensor.size(), tensor.stride()):
        max_off += (int(size) - 1) * int(stride)
    return max_off + 1


def allocate_reuse_tensor_like(
    tensor: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    device = torch.device(device)
    storage = torch.empty(
        (required_storage_elems(tensor),),
        dtype=tensor.dtype,
        device=device,
    )
    return storage.as_strided(
        tuple(tensor.size()),
        tuple(tensor.stride()),
        int(tensor.storage_offset()),
    )


def copy_preserving_layout(
    tensor: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    out = allocate_reuse_tensor_like(tensor, device)
    out.copy_(tensor.detach().to(device))
    return out


def cpu_copy_preserving_layout(tensor: torch.Tensor) -> torch.Tensor:
    return copy_preserving_layout(tensor, "cpu")


def make_codec(algorithm: object) -> object:
    codec = bftc.CodecOptions()
    codec.algorithm = algorithm
    codec.data_type = bftc.DataType.CHAR
    codec.chunk_size = 32 * 1024
    codec.checksum_mode = bftc.ChecksumPolicy.NO_CHECKSUM
    codec.bitstream_mode = bftc.BitstreamKind.NVCOMP_NATIVE
    codec.decompress_backend = "cuda"
    codec.sort_before_hw_decompress = 0

    if algorithm == bftc.CodecAlgorithm.ANS:
        codec.ans_scheme = bftc.ANSCompressionType.RANS
    elif algorithm == bftc.CodecAlgorithm.BITCOMP:
        codec.bitcomp_algorithm = bftc.BitcompAlgorithm.DEFAULT
    elif algorithm == bftc.CodecAlgorithm.CASCADED:
        codec.cascaded_internal_chunk_bytes = 4096
        codec.cascaded_rles = 1
        codec.cascaded_deltas = 1
        codec.cascaded_use_bp = 1
    elif algorithm == bftc.CodecAlgorithm.DEFLATE:
        codec.deflate_algorithm = bftc.DeflateAlgorithm.LOW_COMPRESSION
    elif algorithm == bftc.CodecAlgorithm.GDEFLATE:
        codec.gdeflate_algorithm = bftc.DeflateAlgorithm.LOW_COMPRESSION

    return codec


def logical_tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """Return logical element bytes on CPU without changing dtype or source layout."""
    flat = tensor.detach().reshape(-1)
    # Reshape can preserve a non-unit stride. Even singleton/empty views may
    # be considered contiguous with stride != 1, so contiguous() is not enough.
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8).cpu()


def assert_selected_equal(
    expected: dict[str, torch.Tensor],
    result_entries: Iterable[bftc.TensorEntry],
) -> None:
    seen: set[str] = set()
    for entry in result_entries:
        assert entry.name in expected
        assert entry.name not in seen, f"Duplicate restored tensor: {entry.name}"
        seen.add(entry.name)
        assert entry.tensor.dtype == expected[entry.name].dtype
        assert tuple(entry.tensor.size()) == tuple(expected[entry.name].size())
        assert tuple(entry.tensor.stride()) == tuple(expected[entry.name].stride())
        assert int(entry.tensor.storage_offset()) == int(expected[entry.name].storage_offset())
        # Compare logical bits, including NaN payloads and signed zero, only
        # after checking that the original layouts match.
        got_bytes = logical_tensor_bytes(entry.tensor)
        expected_bytes = logical_tensor_bytes(expected[entry.name])
        assert torch.equal(got_bytes, expected_bytes), f"Bitwise mismatch: {entry.name}"
    assert seen == set(expected), f"Missing restored tensors: {sorted(set(expected) - seen)}"


FLOAT_DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.float8_e5m2]
COMPRESSION_MODES = ["none", "direct", "exp", "sm", "both"]


def make_bit_tensor(dtype: torch.dtype, count: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """No floating-point casts: preserve special encodings on all GPU architectures."""
    width = torch.empty((), dtype=dtype).element_size()
    exponent, mantissa = {torch.bfloat16: (8, 7), torch.float16: (5, 10), torch.float32: (8, 23),
                          torch.float8_e4m3fn: (4, 3), torch.float8_e5m2: (5, 2)}[dtype]
    sign = 1 << (width * 8 - 1)
    exp_mask = ((1 << exponent) - 1) << mantissa
    specials = [0, sign, 1, sign | 1, exp_mask, sign | exp_mask,
                exp_mask | 1, exp_mask | (1 << (mantissa - 1)), (1 << (width * 8)) - 1]
    words = (torch.arange(count, dtype=torch.int64) * 1664525 + 1013904223) & ((1 << (width * 8)) - 1)
    n = min(count, len(specials))
    words[:n] = torch.tensor(specials[:n], dtype=torch.int64)
    integer_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[width]
    return words.to(integer_dtype).view(dtype).to(device)


def make_mixed_bit_tensors(device: str | torch.device) -> dict[str, torch.Tensor]:
    return {f"layer{i}.bits": make_bit_tensor(dtype, 33, device) for i, dtype in enumerate(FLOAT_DTYPES)}


def make_scheduler(backend=None, execution=None, reuse: int = 1):
    scheduler = bftc.SchedulerOptions()
    scheduler.batched_codec_backend = backend if backend is not None else bftc.BatchedCodecBackend.LOW_LEVEL
    scheduler.execution_mode = execution if execution is not None else bftc.ExecutionMode.MULTI_STREAM
    scheduler.workspace_reuse = reuse
    return scheduler


def rebuild_package_with_binary_meta(package: object) -> object:
    meta_bytes = bftc.serialize_compression_package_meta_binary(package.meta)
    rebuilt = bftc.CompressionPackage()
    rebuilt.exp_payload = package.exp_payload
    rebuilt.sm_payload = package.sm_payload
    rebuilt.meta = bftc.deserialize_compression_package_meta_binary(meta_bytes)
    return rebuilt


def make_tail_bit_tensors(device: str | torch.device = "cuda") -> dict[str, torch.Tensor]:
    return {
        f"layer{i}.n{n}": make_bit_tensor(dtype, n, device)
        for i, dtype in enumerate(FLOAT_DTYPES)
        for n in (0, 1, 7, 33)
    }
