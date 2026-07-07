from __future__ import annotations

import pytest
import torch

import tensor_cucomp
from test_utils import layer_names_for, make_codec, make_sample_tensors


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="TensorCuComp report switch tests require a CUDA-capable runtime",
)


def test_generate_report_false_keeps_compute_report_disabled() -> None:
    source = make_sample_tensors("cuda")
    scheduler = tensor_cucomp.SchedulerOptions()
    scheduler.execution_mode = tensor_cucomp.ExecutionMode.SINGLE_STREAM
    scheduler.batched_codec_backend = tensor_cucomp.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1

    compressed = tensor_cucomp.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(tensor_cucomp.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=False,
    )
    assert compressed.report is None

    restored = tensor_cucomp.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=False,
    )
    assert restored.report is None


def test_generate_report_true_populates_planner_and_scratch_fields() -> None:
    source = make_sample_tensors("cuda")
    scheduler = tensor_cucomp.SchedulerOptions()
    scheduler.execution_mode = tensor_cucomp.ExecutionMode.SINGLE_STREAM
    scheduler.batched_codec_backend = tensor_cucomp.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1

    compressed = tensor_cucomp.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(tensor_cucomp.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
    )
    assert compressed.report is not None
    planner = compressed.report.batch_planner
    assert planner.enabled == 1
    assert planner.executed_batch_count >= 1
    assert len(planner.executed_batches) == planner.executed_batch_count
    assert planner.max_actual_scratch_peak_bytes >= 0
    assert planner.total_actual_scratch_allocated_bytes >= 0
    assert planner.total_actual_scratch_allocation_count >= 0

    for batch in planner.executed_batches:
        assert batch.actual_scratch_peak_bytes >= 0
        assert batch.actual_scratch_total_allocated_bytes >= 0
        assert batch.actual_scratch_allocation_count >= 0
        assert batch.actual_scratch_free_count >= 0
        assert batch.actual_scratch_max_single_allocation_bytes >= 0

    restored = tensor_cucomp.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    dec_planner = restored.report.batch_planner
    assert dec_planner.enabled == 1
    assert dec_planner.executed_batch_count >= 1
    assert dec_planner.max_actual_scratch_peak_bytes >= 0
