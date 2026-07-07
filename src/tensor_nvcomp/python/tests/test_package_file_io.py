from __future__ import annotations

from pathlib import Path

import pytest
import torch

import tensor_nvcomp
from test_utils import assert_selected_equal, layer_names_for, make_codec, make_sample_tensors


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="tensor_nvcomp package I/O tests require a CUDA-capable runtime",
)


def _make_cuda_package() -> tuple[object, dict[str, torch.Tensor]]:
    inputs = make_sample_tensors("cuda")
    scheduler = tensor_nvcomp.SchedulerOptions()
    scheduler.execution_mode = tensor_nvcomp.ExecutionMode.SINGLE_STREAM
    scheduler.batched_codec_backend = tensor_nvcomp.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1

    compressed = tensor_nvcomp.tensors_split_compress(
        inputs,
        layer_names=layer_names_for(inputs),
        codec=make_codec(tensor_nvcomp.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=False,
    )
    return compressed.package, inputs


def test_single_file_package_save_and_device_staged_load_with_io_metrics(
    tmp_path: Path,
) -> None:
    package, expected = _make_cuda_package()
    package_path = tmp_path / "roundtrip.tnvc"

    save_result = tensor_nvcomp.save_compression_package_to_file(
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

    load_result = tensor_nvcomp.load_compression_package_from_file(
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

    restored = tensor_nvcomp.tensors_decompress_merge(load_result.package)
    assert_selected_equal(expected, restored.entries)


def test_package_io_metrics_are_zero_when_disabled(tmp_path: Path) -> None:
    package, _ = _make_cuda_package()
    package_path = tmp_path / "no_metrics.tnvc"

    save_result = tensor_nvcomp.save_compression_package_to_file(
        package,
        package_path,
        collect_io_metrics=False,
        return_result=True,
    )
    assert save_result.total_wall_ms == 0.0
    assert save_result.device_to_host_ms == 0.0
    assert save_result.file_bytes > 0

    load_result = tensor_nvcomp.load_compression_package_from_file(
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
    package_path = tmp_path / "mmap.tnvc"

    tensor_nvcomp.save_compression_package_to_file(package, package_path)
    loaded_package = tensor_nvcomp.load_compression_package_from_file(
        package_path,
        target="host_mmap",
    )

    assert loaded_package.exp_payload.device.type == "cpu"
    assert loaded_package.sm_payload.device.type == "cpu"
    assert loaded_package.meta.tensor_count == package.meta.tensor_count

    restored = tensor_nvcomp.tensors_decompress_merge(loaded_package)
    assert_selected_equal(expected, restored.entries)
