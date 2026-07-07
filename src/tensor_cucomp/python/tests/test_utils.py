from __future__ import annotations

from collections.abc import Iterable

import torch

import tensor_cucomp


ALL_CODEC_ALGORITHMS = [
    tensor_cucomp.CodecAlgorithm.ANS,
    tensor_cucomp.CodecAlgorithm.BITCOMP,
    tensor_cucomp.CodecAlgorithm.CASCADED,
    tensor_cucomp.CodecAlgorithm.GDEFLATE,
    tensor_cucomp.CodecAlgorithm.DEFLATE,
    tensor_cucomp.CodecAlgorithm.LZ4,
    tensor_cucomp.CodecAlgorithm.SNAPPY,
    tensor_cucomp.CodecAlgorithm.ZSTD,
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
    codec = tensor_cucomp.CodecOptions()
    codec.algorithm = algorithm
    codec.data_type = tensor_cucomp.DataType.CHAR
    codec.chunk_size = 32 * 1024
    codec.checksum_mode = tensor_cucomp.ChecksumPolicy.NO_CHECKSUM
    codec.bitstream_mode = tensor_cucomp.BitstreamKind.NVCOMP_NATIVE
    codec.decompress_backend = "cuda"
    codec.sort_before_hw_decompress = 0

    if algorithm == tensor_cucomp.CodecAlgorithm.ANS:
        codec.ans_scheme = tensor_cucomp.ANSCompressionType.RANS
    elif algorithm == tensor_cucomp.CodecAlgorithm.BITCOMP:
        codec.bitcomp_algorithm = 0
    elif algorithm == tensor_cucomp.CodecAlgorithm.CASCADED:
        codec.cascaded_internal_chunk_bytes = 2048
        codec.cascaded_rles = 1
        codec.cascaded_deltas = 1
        codec.cascaded_use_bp = 1
    elif algorithm == tensor_cucomp.CodecAlgorithm.DEFLATE:
        codec.deflate_algorithm = 1
    elif algorithm == tensor_cucomp.CodecAlgorithm.GDEFLATE:
        codec.gdeflate_algorithm = 1

    return codec


def assert_selected_equal(
    expected: dict[str, torch.Tensor],
    result_entries: Iterable[tensor_cucomp.TensorEntry],
) -> None:
    for entry in result_entries:
        assert entry.name in expected
        assert entry.tensor.dtype == expected[entry.name].dtype
        assert tuple(entry.tensor.size()) == tuple(expected[entry.name].size())
        assert tuple(entry.tensor.stride()) == tuple(expected[entry.name].stride())
        assert int(entry.tensor.storage_offset()) == int(expected[entry.name].storage_offset())
        assert torch.equal(entry.tensor, expected[entry.name])


def rebuild_package_with_binary_meta(package: object) -> object:
    meta_bytes = tensor_cucomp.serialize_compression_package_meta_binary(package.meta)
    rebuilt = tensor_cucomp.CompressionPackage()
    rebuilt.exp_payload = package.exp_payload
    rebuilt.sm_payload = package.sm_payload
    rebuilt.meta = tensor_cucomp.deserialize_compression_package_meta_binary(meta_bytes)
    return rebuilt
