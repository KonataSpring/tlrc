from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    assert_selected_equal,
    copy_preserving_layout,
    layer_names_for,
    make_codec,
    make_sample_tensors,
)


def test_public_default_options_match_core_policy() -> None:
    scheduler = bftc.SchedulerOptions()
    assert scheduler.execution_mode == bftc.ExecutionMode.MULTI_STREAM
    assert scheduler.enable_input_prefetch == 1
    assert scheduler.pinned_memory_fraction == 0.90
    assert scheduler.input_staging_window_bytes == 128 * 1024**2
    assert scheduler.batched_codec_backend == bftc.BatchedCodecBackend.LOW_LEVEL
    assert scheduler.workspace_reuse == 0
    assert bftc.CompressionPackageMeta().version == 6
    assert bftc.CompressionPackageMeta().compression_mode == bftc.CompressionMode.EXP
    assert bftc.CodecOptions().cascaded_rles == 4
    assert bftc.CodecOptions().cascaded_deltas == 2

    load_opts = bftc.PackageLoadOptions()
    assert load_opts.target == bftc.PackageLoadTarget.DEVICE_STAGED
    assert load_opts.staging_memory == bftc.PackageLoadStagingMemory.PINNED
    assert load_opts.collect_io_metrics == 0

    save_opts = bftc.PackageSaveOptions()
    assert save_opts.collect_io_metrics == 0


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="default CUDA package output test requires a CUDA-capable runtime",
)
def test_default_split_compress_uses_cuda_output_and_low_level_backend() -> None:
    inputs = make_sample_tensors("cpu")

    compressed = bftc.tensors_split_compress(
        inputs,
        layer_names=layer_names_for(inputs),
        codec=make_codec(bftc.CodecAlgorithm.ANS),
        generate_report=True,
    )

    assert compressed.package.exp_payload.is_cuda
    assert compressed.package.sm_payload.is_cuda
    assert compressed.report is not None
    assert compressed.package.meta.compression_mode == bftc.CompressionMode.EXP
    assert compressed.report.batch_planner.execution_mode == (
        bftc.ExecutionMode.MULTI_STREAM
    )
    assert compressed.report.codec_runtime_info.requested_batched_backend == (
        bftc.BatchedCodecBackend.LOW_LEVEL
    )
    assert compressed.report.codec_runtime_info.effective_batched_backend == (
        bftc.BatchedCodecBackend.LOW_LEVEL
    )

    restored = bftc.tensors_decompress_merge(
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
