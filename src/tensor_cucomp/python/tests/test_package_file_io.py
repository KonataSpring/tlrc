from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tensor_cucomp
from test_utils import assert_selected_equal, layer_names_for, make_codec, make_sample_tensors


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="tensor_cucomp package I/O tests require a CUDA-capable runtime",
)


def _make_cuda_package() -> tuple[object, dict[str, torch.Tensor]]:
    inputs = make_sample_tensors("cuda")
    scheduler = tensor_cucomp.SchedulerOptions()
    scheduler.execution_mode = tensor_cucomp.ExecutionMode.SINGLE_STREAM
    scheduler.batched_codec_backend = tensor_cucomp.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1

    compressed = tensor_cucomp.tensors_split_compress(
        inputs,
        layer_names=layer_names_for(inputs),
        codec=make_codec(tensor_cucomp.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=False,
    )
    return compressed.package, inputs


def test_single_file_package_save_and_device_staged_load_with_io_metrics(
    tmp_path: Path,
) -> None:
    package, expected = _make_cuda_package()
    package_path = tmp_path / "roundtrip.tccp"

    save_result = tensor_cucomp.save_compression_package_to_file(
        package,
        package_path,
        collect_io_metrics=True,
        return_result=True,
    )
    assert package_path.is_file()
    assert save_result.total_wall_ms > 0.0
    assert save_result.file_bytes > 0
    assert save_result.exp_bytes == package.meta.exp_payload_bytes
    assert save_result.sm_bytes == package.meta.sm_payload_bytes
    assert save_result.meta_bytes > 0

    load_result = tensor_cucomp.load_compression_package_from_file(
        package_path,
        target="device_staged",
        staging_memory="pinned",
        collect_io_metrics=True,
        return_result=True,
    )
    assert load_result.total_wall_ms > 0.0
    assert load_result.meta_bytes == save_result.meta_bytes
    assert load_result.exp_bytes == package.meta.exp_payload_bytes
    assert load_result.sm_bytes == package.meta.sm_payload_bytes
    assert load_result.package.exp_payload.is_cuda
    assert load_result.package.sm_payload.is_cuda

    restored = tensor_cucomp.tensors_decompress_merge(load_result.package)
    assert_selected_equal(expected, restored.entries)


def test_package_io_metrics_are_zero_when_disabled(tmp_path: Path) -> None:
    package, _ = _make_cuda_package()
    package_path = tmp_path / "no_metrics.tccp"

    save_result = tensor_cucomp.save_compression_package_to_file(
        package,
        package_path,
        collect_io_metrics=False,
        return_result=True,
    )
    assert save_result.total_wall_ms == 0.0
    assert save_result.device_to_host_ms == 0.0
    assert save_result.file_bytes > 0

    load_result = tensor_cucomp.load_compression_package_from_file(
        package_path,
        target="device_staged",
        staging_memory="pageable",
        collect_io_metrics=False,
        return_result=True,
    )
    assert load_result.total_wall_ms == 0.0
    assert load_result.payload_read_ms == 0.0
    assert load_result.host_to_device_ms == 0.0
    assert load_result.exp_bytes == package.meta.exp_payload_bytes
    assert load_result.sm_bytes == package.meta.sm_payload_bytes


def test_single_file_package_host_mmap_load_roundtrip(tmp_path: Path) -> None:
    package, expected = _make_cuda_package()
    package_path = tmp_path / "mmap.tccp"

    tensor_cucomp.save_compression_package_to_file(package, package_path)
    loaded_package = tensor_cucomp.load_compression_package_from_file(
        package_path,
        target="host_mmap",
    )

    assert loaded_package.exp_payload.device.type == "cpu"
    assert loaded_package.sm_payload.device.type == "cpu"
    assert loaded_package.meta.tensor_count == package.meta.tensor_count

    restored = tensor_cucomp.tensors_decompress_merge(loaded_package)
    assert_selected_equal(expected, restored.entries)


def test_memory_container_inspection_matches_file_container(tmp_path: Path) -> None:
    package, _ = _make_cuda_package()
    package_path = tmp_path / "canonical-container.tccp"
    save_result = tensor_cucomp.save_compression_package_to_file(
        package,
        package_path,
        return_result=True,
    )

    file_bytes = bytearray(package_path.read_bytes())
    container = torch.frombuffer(file_bytes, dtype=torch.uint8)
    info = tensor_cucomp.inspect_compression_package_container(container)
    prefix = tensor_cucomp.serialize_compression_package_container_prefix(
        package.meta
    )

    assert bytes(file_bytes[:8]) == b"TCCPKG01"
    assert isinstance(info, tensor_cucomp.CompressionPackageContainerInfo)
    assert bytes(file_bytes[: len(prefix)]) == prefix
    assert info.meta_offset == 64
    assert info.exp_offset == len(prefix)
    assert info.sm_offset == info.exp_offset + info.exp_bytes
    assert info.total_bytes == len(file_bytes) == save_result.file_bytes
    assert info.meta_bytes == save_result.meta_bytes
    assert info.exp_bytes == package.meta.exp_payload_bytes
    assert info.sm_bytes == package.meta.sm_payload_bytes
    assert info.meta.tensor_count == package.meta.tensor_count

    capacity_buffer = torch.cat(
        [container, torch.zeros(127, dtype=torch.uint8)]
    )
    capacity_info = tensor_cucomp.inspect_compression_package_container(
        capacity_buffer
    )
    assert capacity_info.total_bytes == len(file_bytes)
    assert (
        tensor_cucomp.compression_package_container_declared_size(capacity_buffer)
        == len(file_bytes)
    )


def test_memory_container_inspection_rejects_invalid_header(tmp_path: Path) -> None:
    package, _ = _make_cuda_package()
    package_path = tmp_path / "invalid-container.tccp"
    tensor_cucomp.save_compression_package_to_file(package, package_path)
    container = torch.frombuffer(bytearray(package_path.read_bytes()), dtype=torch.uint8)

    bad_magic = container.clone()
    bad_magic[0] = 0
    with pytest.raises(ValueError, match="magic"):
        tensor_cucomp.inspect_compression_package_container(bad_magic)

    with pytest.raises(ValueError, match="fixed header"):
        tensor_cucomp.inspect_compression_package_container(container[:63])

    with pytest.raises(ValueError, match="backing storage"):
        tensor_cucomp.compression_package_container_declared_size(container[:-1])

    bad_offsets = container.clone()
    bad_offsets[32:40] = 0
    with pytest.raises(ValueError, match="contiguous"):
        tensor_cucomp.compression_package_container_declared_size(bad_offsets)

    bad_metadata = container.clone()
    bad_metadata[64] = 0
    assert (
        tensor_cucomp.compression_package_container_declared_size(bad_metadata)
        == container.numel()
    )
    with pytest.raises(ValueError, match="metadata"):
        tensor_cucomp.inspect_compression_package_container(bad_metadata)


def test_file_loader_rejects_trailing_container_bytes(tmp_path: Path) -> None:
    package, _ = _make_cuda_package()
    package_path = tmp_path / "trailing-container.tccp"
    tensor_cucomp.save_compression_package_to_file(package, package_path)
    package_path.write_bytes(package_path.read_bytes() + b"\x00")

    with pytest.raises(ValueError, match="exactly"):
        tensor_cucomp.load_compression_package_from_file(
            package_path,
            target="host_mmap",
        )
