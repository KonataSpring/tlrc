from __future__ import annotations

import pytest
import torch

import tensor_cucomp
from test_utils import assert_selected_equal, layer_names_for, make_codec, make_sample_tensors


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="tensor_cucomp backend scheduler matrix tests require a CUDA-capable runtime",
)


@pytest.mark.parametrize(
    "mode",
    [
        tensor_cucomp.ExecutionMode.SEQUENTIAL,
        tensor_cucomp.ExecutionMode.SINGLE_STREAM,
        tensor_cucomp.ExecutionMode.MULTI_STREAM,
    ],
)
@pytest.mark.parametrize(
    "backend",
    [
        tensor_cucomp.BatchedCodecBackend.HIGH_LEVEL,
        tensor_cucomp.BatchedCodecBackend.LOW_LEVEL,
    ],
)
def test_backend_and_execution_mode_matrix_roundtrip(
    backend: object,
    mode: object,
) -> None:
    source = make_sample_tensors("cuda")

    scheduler = tensor_cucomp.SchedulerOptions()
    scheduler.execution_mode = mode
    scheduler.batched_codec_backend = backend
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1
    if mode == tensor_cucomp.ExecutionMode.MULTI_STREAM:
        scheduler.max_concurrent_streams = 2

    compressed = tensor_cucomp.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(tensor_cucomp.CodecAlgorithm.LZ4),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
    )
    assert compressed.report is not None
    assert compressed.report.codec_runtime_info.requested_batched_backend == backend

    restored = tensor_cucomp.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    assert_selected_equal(source, restored.entries)


def test_low_level_sequential_roundtrip_is_explicitly_supported() -> None:
    source = {
        "layer0.tensor": torch.arange(
            64,
            dtype=torch.float16,
            device="cuda",
        ).reshape(8, 8)
    }
    scheduler = tensor_cucomp.SchedulerOptions()
    scheduler.execution_mode = tensor_cucomp.ExecutionMode.SEQUENTIAL
    scheduler.batched_codec_backend = tensor_cucomp.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1

    compressed = tensor_cucomp.tensors_split_compress(
        source,
        layer_names={"layer0.tensor": "layer0"},
        codec=make_codec(tensor_cucomp.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=True,
    )
    assert compressed.report is not None
    assert compressed.report.codec_runtime_info.requested_batched_backend == (
        tensor_cucomp.BatchedCodecBackend.LOW_LEVEL
    )

    restored = tensor_cucomp.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    assert_selected_equal(source, restored.entries)
