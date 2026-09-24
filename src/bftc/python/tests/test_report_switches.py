from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    COMPRESSION_MODES, assert_selected_equal, layer_names_for, make_codec,
    make_sample_tensors, make_tail_bit_tensors,
)


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="BFTC report switch tests require a CUDA-capable runtime",
)]


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
def test_generate_report_false_keeps_compute_report_disabled(mode) -> None:
    source = make_sample_tensors("cuda")
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.MULTI_STREAM
    scheduler.batched_codec_backend = bftc.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1

    compressed = bftc.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(bftc.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=False,
        compression_mode=mode,
    )
    assert compressed.report is None

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=False,
    )
    assert restored.report is None


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("budget_fraction", [0.90, 1e-8])
def test_generate_report_true_populates_planner_and_scratch_fields(mode, budget_fraction) -> None:
    source = make_tail_bit_tensors() if budget_fraction < 1e-7 else make_sample_tensors("cuda")
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.MULTI_STREAM
    scheduler.batched_codec_backend = bftc.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1
    scheduler.batch_memory_fraction = budget_fraction

    compressed = bftc.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(bftc.CodecAlgorithm.ANS),
        scheduler=scheduler,
        compression_mode=mode,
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

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    assert_selected_equal(source, restored.entries)
    dec_planner = restored.report.batch_planner
    assert dec_planner.enabled == 1
    assert dec_planner.executed_batch_count >= 1
    assert dec_planner.max_actual_scratch_peak_bytes >= 0

    if budget_fraction < 1e-7:
        for compression, report in ((True, compressed.report), (False, restored.report)):
            planner = report.batch_planner
            assert planner.estimated_global_peak_exceeds_budget
            assert all(count == 1 for count in planner.round_planned_active_stream_counts)
            for batch in planner.executed_batches:
                assert batch.tensor_count == len(batch.tensor_indices)
                assert batch.tensor_count >= 1
                if batch.tensor_count > 1:
                    # Retained control capacity can admit multiple DIRECT
                    # restores with zero additional scratch, even when the
                    # soft budget is already exhausted by retained buffers.
                    assert not compression and mode == "direct"
                    assert batch.actual_scratch_allocation_count == 0
                assert batch.estimated_variable_bytes == max(
                    batch.estimated_split_phase_bytes, batch.estimated_codec_phase_bytes,
                    batch.estimated_pack_phase_bytes, batch.estimated_compact_phase_bytes)
                if not compression:
                    assert batch.estimated_split_phase_bytes == 0
                assert batch.total_ms >= 0
