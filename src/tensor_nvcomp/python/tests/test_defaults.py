from __future__ import annotations

import pytest
import torch

import tensor_nvcomp
from test_utils import (
    assert_selected_equal,
    copy_preserving_layout,
    layer_names_for,
    make_codec,
    make_sample_tensors,
)


def test_public_default_options_match_core_policy() -> None:
    scheduler = tensor_nvcomp.SchedulerOptions()
    assert scheduler.execution_mode == tensor_nvcomp.ExecutionMode.SINGLE_STREAM
    assert scheduler.batched_codec_backend == tensor_nvcomp.BatchedCodecBackend.LOW_LEVEL
    assert scheduler.workspace_reuse == 0

    load_opts = tensor_nvcomp.PackageLoadOptions()
    assert load_opts.target == tensor_nvcomp.PackageLoadTarget.DEVICE_STAGED
    assert load_opts.staging_memory == tensor_nvcomp.PackageLoadStagingMemory.PINNED
    assert load_opts.collect_io_metrics == 0

    save_opts = tensor_nvcomp.PackageSaveOptions()
    assert save_opts.collect_io_metrics == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="default CUDA package output test requires a CUDA-capable runtime",
)
def test_default_split_compress_uses_cuda_output_and_low_level_backend() -> None:
    inputs = make_sample_tensors("cpu")

    compressed = tensor_nvcomp.tensors_split_compress(
        inputs,
        layer_names=layer_names_for(inputs),
        codec=make_codec(tensor_nvcomp.CodecAlgorithm.ANS),
        generate_report=True,
    )

    assert compressed.package.exp_payload.is_cuda
    assert compressed.package.sm_payload.is_cuda
    assert compressed.report is not None
    assert compressed.report.batch_planner.execution_mode == (
        tensor_nvcomp.ExecutionMode.SINGLE_STREAM
    )
    assert compressed.report.codec_runtime_info.requested_batched_backend == (
        tensor_nvcomp.BatchedCodecBackend.LOW_LEVEL
    )
    assert compressed.report.codec_runtime_info.effective_batched_backend == (
        tensor_nvcomp.BatchedCodecBackend.LOW_LEVEL
    )

    restored = tensor_nvcomp.tensors_decompress_merge(
        compressed.package,
        generate_report=False,
    )

    assert restored.report is None
    assert_selected_equal(
        {
            name: copy_preserving_layout(tensor, "cuda")
            for name, tensor in inputs.items()
        },
        restored.entries,
    )
