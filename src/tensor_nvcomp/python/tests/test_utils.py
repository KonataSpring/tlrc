from __future__ import annotations

from collections.abc import Iterable

import torch

import tensor_nvcomp


ALL_CODEC_ALGORITHMS = [
    tensor_nvcomp.CodecAlgorithm.ANS,
    tensor_nvcomp.CodecAlgorithm.BITCOMP,
    tensor_nvcomp.CodecAlgorithm.CASCADED,
    tensor_nvcomp.CodecAlgorithm.GDEFLATE,
    tensor_nvcomp.CodecAlgorithm.DEFLATE,
    tensor_nvcomp.CodecAlgorithm.LZ4,
    tensor_nvcomp.CodecAlgorithm.SNAPPY,
    tensor_nvcomp.CodecAlgorithm.ZSTD,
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
    codec = tensor_nvcomp.CodecOptions()
    codec.algorithm = algorithm
    codec.data_type = tensor_nvcomp.DataType.CHAR
    codec.chunk_size = 32 * 1024
    codec.checksum_mode = tensor_nvcomp.ChecksumPolicy.NO_CHECKSUM
    codec.bitstream_mode = tensor_nvcomp.BitstreamKind.NVCOMP_NATIVE
    codec.decompress_backend = "cuda"
    codec.sort_before_hw_decompress = 0

    if algorithm == tensor_nvcomp.CodecAlgorithm.ANS:
        codec.ans_scheme = tensor_nvcomp.ANSCompressionType.RANS
    elif algorithm == tensor_nvcomp.CodecAlgorithm.BITCOMP:
        codec.bitcomp_algorithm = 0
    elif algorithm == tensor_nvcomp.CodecAlgorithm.CASCADED:
        codec.cascaded_internal_chunk_bytes = 2048
        codec.cascaded_rles = 1
        codec.cascaded_deltas = 1
        codec.cascaded_use_bp = 1
    elif algorithm == tensor_nvcomp.CodecAlgorithm.DEFLATE:
        codec.deflate_algorithm = 1
    elif algorithm == tensor_nvcomp.CodecAlgorithm.GDEFLATE:
        codec.gdeflate_algorithm = 1

    return codec


def assert_selected_equal(
    expected: dict[str, torch.Tensor],
    result_entries: Iterable[tensor_nvcomp.TensorEntry],
) -> None:
    for entry in result_entries:
        assert entry.name in expected
        assert entry.tensor.dtype == expected[entry.name].dtype
        assert tuple(entry.tensor.size()) == tuple(expected[entry.name].size())
        assert tuple(entry.tensor.stride()) == tuple(expected[entry.name].stride())
        assert int(entry.tensor.storage_offset()) == int(expected[entry.name].storage_offset())
        assert torch.equal(entry.tensor, expected[entry.name])


def rebuild_package_with_binary_meta(package: object) -> object:
    meta_bytes = tensor_nvcomp.serialize_compression_package_meta_binary(package.meta)
    rebuilt = tensor_nvcomp.CompressionPackage()
    rebuilt.exp_payload = package.exp_payload
    rebuilt.sm_payload = package.sm_payload
    rebuilt.meta = tensor_nvcomp.deserialize_compression_package_meta_binary(meta_bytes)
    return rebuilt
