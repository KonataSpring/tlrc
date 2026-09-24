from __future__ import annotations

import pytest
import torch

import tlrc
from test_utils import (
    assert_selected_equal,
    copy_preserving_layout,
    layer_names_for,
    make_codec,
    make_sample_tensors,
)


def test_public_default_options_match_core_policy() -> None:
    scheduler = tlrc.SchedulerOptions()
    assert scheduler.execution_mode == tlrc.ExecutionMode.MULTI_STREAM
    assert scheduler.enable_input_prefetch == 1
    assert scheduler.pinned_memory_fraction == 0.90
    assert scheduler.input_staging_window_bytes == 128 * 1024**2
    assert scheduler.batched_codec_backend == tlrc.BatchedCodecBackend.LOW_LEVEL
    assert scheduler.workspace_reuse == 0
    assert tlrc.TlrPackageMeta().version == 6
    assert tlrc.TlrPackageMeta().compression_mode == tlrc.CompressionMode.EXP
    assert tlrc.CodecOptions().cascaded_rles == 4
    assert tlrc.CodecOptions().cascaded_deltas == 2

    load_opts = tlrc.PackageLoadOptions()
    assert load_opts.target == tlrc.PackageLoadTarget.DEVICE_STAGED
    assert load_opts.staging_memory == tlrc.PackageLoadStagingMemory.PINNED
    assert load_opts.collect_io_metrics == 0

    save_opts = tlrc.PackageSaveOptions()
    assert save_opts.collect_io_metrics == 0


def test_public_encode_decode_names_and_distribution() -> None:
    from importlib.metadata import version
    assert version("tlrc") == "0.3.0"
    assert callable(tlrc.encode) and callable(tlrc.decode)
    for name in ("tensors_split_compress", "tensors_decompress_merge",
                 "CompressionPackage", "CompressionResult", "DecompressionResult"):
        assert not hasattr(tlrc, name)
    for name in ("_tensors_split_compress", "_tensors_decompress_merge"):
        assert not hasattr(tlrc._C, name)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="default CUDA package output test requires a CUDA-capable runtime",
)
def test_default_split_compress_uses_cuda_output_and_low_level_backend() -> None:
    inputs = make_sample_tensors("cpu")

    compressed = tlrc.encode(
        inputs,
        layer_names=layer_names_for(inputs),
        codec=make_codec(tlrc.CodecAlgorithm.ANS),
        generate_report=True,
    )

    assert compressed.package.exp_payload.is_cuda
    assert compressed.package.sm_payload.is_cuda
    assert compressed.report is not None
    assert compressed.package.meta.compression_mode == tlrc.CompressionMode.EXP
    assert compressed.report.batch_planner.execution_mode == (
        tlrc.ExecutionMode.MULTI_STREAM
    )
    assert compressed.report.codec_runtime_info.requested_batched_backend == (
        tlrc.BatchedCodecBackend.LOW_LEVEL
    )
    assert compressed.report.codec_runtime_info.effective_batched_backend == (
        tlrc.BatchedCodecBackend.LOW_LEVEL
    )

    restored = tlrc.decode(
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
