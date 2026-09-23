from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    assert_selected_equal, layer_names_for, make_bit_tensor,
    make_codec, make_sample_tensors, make_scheduler, make_tail_bit_tensors,
    rebuild_package_with_binary_meta,
)


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="bftc backend scheduler matrix tests require a CUDA-capable runtime",
)]


@pytest.mark.parametrize(
    "mode",
    [
        bftc.ExecutionMode.SEQUENTIAL,
        bftc.ExecutionMode.MULTI_STREAM,
    ],
)
@pytest.mark.parametrize(
    "backend",
    [

        bftc.BatchedCodecBackend.LOW_LEVEL,
    ],
)
def test_backend_and_execution_mode_matrix_roundtrip(
    backend: object,
    mode: object,
) -> None:
    source = make_sample_tensors("cuda")

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = mode
    scheduler.batched_codec_backend = backend
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1

    compressed = bftc.tensors_split_compress(
        source,
        layer_names=layer_names_for(source),
        codec=make_codec(bftc.CodecAlgorithm.LZ4),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
    )
    assert compressed.report is not None
    assert compressed.report.codec_runtime_info.requested_batched_backend == backend

    restored = bftc.tensors_decompress_merge(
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
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SEQUENTIAL
    scheduler.batched_codec_backend = bftc.BatchedCodecBackend.LOW_LEVEL
    scheduler.workspace_reuse = 1

    compressed = bftc.tensors_split_compress(
        source,
        layer_names={"layer0.tensor": "layer0"},
        codec=make_codec(bftc.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=True,
    )
    assert compressed.report is not None
    assert compressed.report.codec_runtime_info.requested_batched_backend == (
        bftc.BatchedCodecBackend.LOW_LEVEL
    )

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("mode", [bftc.ExecutionMode.SEQUENTIAL,
                                  bftc.ExecutionMode.MULTI_STREAM])
@pytest.mark.parametrize("backend", [
                                     bftc.BatchedCodecBackend.LOW_LEVEL])
@pytest.mark.parametrize("reuse", [0, 1])
@pytest.mark.parametrize("location", ["cpu", "cuda"])
def test_empty_exp_entries_in_shared_and_empty_payloads(mode, backend, reuse, location):
    scheduler = make_scheduler(backend=backend, execution=mode, reuse=reuse)
    source = {
        "empty_first": torch.empty(0, dtype=torch.float16, device="cuda"),
        "nonempty_first": make_bit_tensor(torch.float16, 33, "cuda"),
        "empty_middle": torch.empty((2, 0, 3), dtype=torch.float16, device="cuda"),
        "nonempty_last": make_bit_tensor(torch.float16, 17, "cuda"),
        "empty_last": torch.empty(0, dtype=torch.float16, device="cuda"),
    }
    empty = {name: tensor for name, tensor in source.items() if tensor.numel() == 0}
    for tensors in (source, empty):
        compressed = bftc.tensors_split_compress(
            tensors, scheduler=scheduler, codec=make_codec(bftc.CodecAlgorithm.ANS),
            compression_mode="exp", output_location=location, generate_report=True,
        )
        meta = compressed.package.meta
        assert (meta.exp_payload_bytes > 0) == (tensors is source)
        for desc in meta.tensors:
            if tensors[desc.name].numel() == 0:
                assert desc.exp_logical_bytes == desc.exp_stored_bytes == 0
                assert desc.sm_logical_bytes == desc.sm_stored_bytes == 0
                assert not desc.exp_low_level_subchunk_compressed_sizes
        restored = bftc.tensors_decompress_merge(
            compressed.package, scheduler=scheduler, generate_report=True,
        )
        assert restored.report is not None
        assert_selected_equal(tensors, restored.entries)
        # Empty-only selection must also work when its backing payload is nonempty.
        if tensors is source:
            selected = bftc.tensors_decompress_merge(
                compressed.package, scheduler=scheduler,
                selection={"tensor_names": list(empty), "decompress_all": False},
            )
            assert_selected_equal(empty, selected.entries)


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("execution", [
    bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.MULTI_STREAM,
])
def test_tensor_group_order_pairing_and_assembly_bounds(mode, execution):
    source = make_tail_bit_tensors()
    scheduler = make_scheduler(execution=execution)
    result = bftc.tensors_split_compress(
        source, compression_mode=mode, scheduler=scheduler, generate_report=True)
    package = rebuild_package_with_binary_meta(result.package)
    restored = bftc.tensors_decompress_merge(
        package, scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, restored.entries)
    assert [m.name for m in result.report.per_tensor] == list(source)
    expected_tasks = 15 * (2 if mode == "both" else 1)
    for report in (result.report, restored.report):
        assert report.batch_planner.task_count == expected_tasks
        planner = report.batch_planner
        assert planner.stream_count == 1  # GPU-resident inputs need no transfer stream.
        batches = planner.planned_batches
        assert all(0 <= batch.stream_index < planner.stream_count for batch in batches)
        assert sorted(index for batch in batches for index in batch.tensor_indices) == [
            index for index, tensor in enumerate(source.values()) if tensor.numel()
        ]
        assert sum(b.tensor_count for b in batches) == 15
        if execution == bftc.ExecutionMode.SEQUENTIAL:
            assert all(b.tensor_count == 1 for b in batches)
        if mode == "both":
            assert all(b.end - b.begin == 2 * b.tensor_count for b in batches)
    assert result.report.batch_planner.estimated_final_exp_payload_bytes >= package.meta.exp_payload_bytes
    assert result.report.batch_planner.estimated_final_sm_payload_bytes >= package.meta.sm_payload_bytes
    assert result.report.batch_planner.estimated_package_assembly_peak_bytes >= (
        result.report.batch_planner.estimated_retained_exp_output_bytes
        + result.report.batch_planner.estimated_final_exp_payload_bytes
    )
