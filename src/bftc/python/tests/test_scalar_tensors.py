"""Rank-0 is a real tensor layout, not a rank-1 singleton or an empty tensor."""
from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    FLOAT_DTYPES, COMPRESSION_MODES, allocate_reuse_tensor_like,
    assert_selected_equal, make_bit_tensor, make_scheduler, rebuild_package_with_binary_meta,
)


def scalar_inputs(device):
    source = {}
    for i, dtype in enumerate(FLOAT_DTYPES):
        source[f"scalar{i}"] = make_bit_tensor(dtype, 1, device)[0]
        source[f"offset{i}"] = make_bit_tensor(dtype, 16, device)[6]
    source["singleton"] = make_bit_tensor(torch.bfloat16, 1, device)
    source["empty"] = make_bit_tensor(torch.float16, 0, device)
    return source


def test_scalar_layout_counts_and_invalid_extents():
    layout = bftc.TensorLayout()
    assert layout.rank == 1 and layout.numel() == 0
    layout.rank = 0
    assert layout.numel() == 1 and layout.required_storage_elems() == 1
    layout.storage_offset = 7
    assert layout.required_storage_elems() == 8
    layout.storage_offset = -1
    with pytest.raises((ValueError, RuntimeError)):
        layout.required_storage_elems()
    layout.storage_offset = 2**63 - 1
    with pytest.raises((ValueError, RuntimeError, OverflowError)):
        layout.required_storage_elems()
    layout.storage_offset = 0
    layout.is_contiguous = False
    with pytest.raises((ValueError, RuntimeError)):
        layout.required_storage_elems()
    for rank in (-1, 9):
        layout.rank = rank
        with pytest.raises((ValueError, RuntimeError)):
            layout.numel()


def none_scalar_meta():
    meta = bftc.CompressionPackageMeta()
    meta.compression_mode = bftc.CompressionMode.NONE
    meta.tensor_count = 1
    meta.original_packed_storage_bytes = 2
    meta.exp_payload_bytes = 2
    desc = bftc.TensorPartDescriptor()
    desc.name = "scalar"
    desc.layout.rank = 0
    desc.precision = bftc.TensorPrecision.BF16
    desc.source_storage_byte_size = 2
    desc.exp_storage_kind = bftc.StoredPartKind.RAW
    desc.sm_storage_kind = bftc.StoredPartKind.RAW
    desc.exp_logical_bytes = desc.exp_stored_bytes = 2
    meta.tensors = [desc]
    return meta


def test_scalar_binary_metadata_cpu_roundtrip_and_rejection():
    meta = none_scalar_meta()
    encoded = bftc.serialize_compression_package_meta_binary(meta)
    restored = bftc.deserialize_compression_package_meta_binary(encoded)
    assert restored.version == 6
    assert restored.tensors[0].layout.rank == 0
    assert restored.tensors[0].layout.numel() == 1
    for field, value in (("rank", -1), ("rank", 9), ("storage_offset", -1),
                         ("storage_offset", 1), ("is_contiguous", False)):
        bad = none_scalar_meta()
        tensors = list(bad.tensors)
        setattr(tensors[0].layout, field, value)
        bad.tensors = tensors
        with pytest.raises((ValueError, RuntimeError, OverflowError)):
            bftc.serialize_compression_package_meta_binary(bad)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("execution", [
    bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.SINGLE_STREAM,
    bftc.ExecutionMode.MULTI_STREAM,
])
@pytest.mark.parametrize("backend", [
    bftc.BatchedCodecBackend.LOW_LEVEL, bftc.BatchedCodecBackend.HIGH_LEVEL,
])
def test_scalar_matrix_bit_exact_metadata_and_output_reuse(mode, execution, backend):
    source = scalar_inputs("cuda")
    scheduler = make_scheduler(backend=backend, execution=execution)
    compressed = bftc.tensors_split_compress(
        source, compression_mode=mode, scheduler=scheduler, generate_report=True)
    package = rebuild_package_with_binary_meta(compressed.package)
    for desc in package.meta.tensors:
        assert desc.layout.rank == source[desc.name].ndim
        assert desc.layout.numel() == source[desc.name].numel()
    restored = bftc.tensors_decompress_merge(package, scheduler=scheduler)
    assert_selected_equal(source, restored.entries)
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda")
               for name, tensor in reversed(list(source.items()))}
    reused = bftc.tensors_decompress_merge(package, outputs=outputs, scheduler=scheduler)
    assert_selected_equal(source, reused.entries)
    for entry in reused.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()


@pytest.mark.cuda
@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("target", ["host_mmap", "device_staged"])
def test_scalar_host_input_file_roundtrip_and_selection(tmp_path, mode, target):
    source = scalar_inputs("cpu")
    result = bftc.tensors_split_compress(source, compression_mode=mode, output_location="cpu")
    path = tmp_path / "scalar.bftc"
    bftc.save_compression_package_to_file(result.package, path)
    package = bftc.load_compression_package_from_file(path, target=target)
    expected = {name: source[name] for name in ("scalar0", "offset2", "singleton", "empty")}
    restored = bftc.tensors_decompress_merge(package, selection={
        "tensor_names": list(expected), "decompress_all": False,
    })
    assert_selected_equal(expected, restored.entries)
    assert restored.entries[0].tensor.shape == torch.Size([])


@pytest.mark.cuda
def test_scalar_and_singleton_cache_identity():
    for scalar in (True, False, True):
        tensor = make_bit_tensor(torch.bfloat16, 1, "cuda")
        tensor = tensor[0] if scalar else tensor
        package = bftc.tensors_split_compress({"same_name": tensor}).package
        assert_selected_equal({"same_name": tensor}, bftc.tensors_decompress_merge(package).entries)
