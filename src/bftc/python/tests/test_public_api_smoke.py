from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import (
    ALL_CODEC_ALGORITHMS,
    allocate_reuse_tensor_like as _allocate_reuse_tensor_like,
    assert_selected_equal as _assert_selected_equal,
    copy_preserving_layout as _copy_preserving_layout,
    cpu_copy_preserving_layout as _cpu_copy_preserving_layout,
    layer_names_for as _layer_names_for,
    make_codec as _make_codec,
    make_sample_tensors as _make_sample_tensors,
    rebuild_package_with_binary_meta as _rebuild_package_with_binary_meta,
)


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="bftc Python smoke tests require a CUDA-capable runtime",
)]

def test_cpu_input_cuda_output_metadata_and_report_smoke() -> None:
    inputs = _make_sample_tensors("cpu")
    layer_names = _layer_names_for(inputs)

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SEQUENTIAL
    scheduler.workspace_reuse = 1
    scheduler.pinned_host_outputs = 1
    scheduler.use_default_stream = 1

    compressed = bftc.tensors_split_compress(
        inputs,
        layer_names=layer_names,
        codec=_make_codec(bftc.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=True,
    )

    assert isinstance(compressed, bftc.CompressionResult)
    assert compressed.report is not None
    assert compressed.package.meta.tensor_count == len(inputs)
    assert isinstance(compressed.package.meta.payload_holes, bool)
    assert compressed.package.meta.payload_alignment > 0

    rebuilt_package = _rebuild_package_with_binary_meta(compressed.package)
    assert rebuilt_package.meta.tensor_count == compressed.package.meta.tensor_count
    assert rebuilt_package.meta.exp_payload_bytes == compressed.package.meta.exp_payload_bytes
    assert rebuilt_package.meta.payload_holes == compressed.package.meta.payload_holes
    assert (
        rebuilt_package.meta.payload_alignment
        == compressed.package.meta.payload_alignment
    )

    selection = {
        "layer_names": ["layer0"],
        "decompress_all": False,
    }

    dec_scheduler = bftc.SchedulerOptions()
    dec_scheduler.execution_mode = bftc.ExecutionMode.SEQUENTIAL
    dec_scheduler.workspace_reuse = 1
    dec_scheduler.use_default_stream = 1

    restored = bftc.tensors_decompress_merge(
        rebuilt_package,
        selection=selection,
        scheduler=dec_scheduler,
        generate_report=True,
    )

    assert isinstance(restored, bftc.DecompressionResult)
    assert restored.report is not None
    assert set(restored.to_dict().keys()) == {"layer0.fp32", "layer0.fp16"}
    _assert_selected_equal(
        {
            k: _copy_preserving_layout(v, "cuda")
            for k, v in inputs.items()
            if layer_names[k] == "layer0"
        },
        restored.entries,
    )


def test_cuda_output_reuse_tensorentry_sequence_smoke() -> None:
    device = torch.device("cuda:0")
    inputs = _make_sample_tensors(device)
    layer_names = _layer_names_for(inputs)

    entries = [
        bftc.TensorEntry(
            name=name,
            tensor=tensor,
            layer_name=layer_names[name],
            tensor_index=index,
        )
        for index, (name, tensor) in enumerate(inputs.items())
    ]

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
    scheduler.batched_codec_backend = (
        bftc.BatchedCodecBackend.HIGH_LEVEL
    )
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 0
    scheduler.external_stream = int(torch.cuda.current_stream(device).cuda_stream)

    compressed = bftc.tensors_split_compress(
        entries,
        codec=_make_codec(bftc.CodecAlgorithm.CASCADED),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=False,
    )

    selection = bftc.DecompressSelection()
    selection.tensor_indices = [0, 2]
    selection.decompress_all = 0

    expected = {
        "layer0.fp32": inputs["layer0.fp32"],
        "layer1.bf16": inputs["layer1.bf16"],
    }
    reuse_outputs = [
        bftc.TensorEntry(
            name=name,
            tensor=_allocate_reuse_tensor_like(tensor, device),
            layer_name=layer_names[name],
            tensor_index=index,
        )
        for index, (name, tensor) in zip((0, 2), expected.items(), strict=True)
    ]

    dec_scheduler = bftc.SchedulerOptions()
    dec_scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
    dec_scheduler.batched_codec_backend = (
        bftc.BatchedCodecBackend.HIGH_LEVEL
    )
    dec_scheduler.workspace_reuse = 1

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        selection=selection,
        outputs=reuse_outputs,
        scheduler=dec_scheduler,
        generate_report=False,
    )

    assert restored.report is None
    _assert_selected_equal(expected, restored.entries)
    for entry, reuse in zip(restored.entries, reuse_outputs, strict=True):
        assert entry.tensor.is_cuda
        assert int(entry.tensor.untyped_storage().data_ptr()) == int(
            reuse.tensor.untyped_storage().data_ptr()
        )
        assert int(entry.tensor.storage_offset()) == int(reuse.tensor.storage_offset())


def test_output_reuse_sequence_of_dict_entries_smoke() -> None:
    inputs = {
        "layer0.tensor": torch.arange(12, dtype=torch.float32, device="cuda").reshape(3, 4)
    }

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SEQUENTIAL
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1

    compressed = bftc.tensors_split_compress(
        inputs,
        layer_names={"layer0.tensor": "layer0"},
        codec=_make_codec(bftc.CodecAlgorithm.ANS),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=False,
    )

    reuse_tensor = _allocate_reuse_tensor_like(inputs["layer0.tensor"], "cpu")
    restored = bftc.tensors_decompress_merge(
        compressed.package,
        selection={"tensor_names": ["layer0.tensor"], "decompress_all": False},
        outputs=[
            {
                "name": "layer0.tensor",
                "tensor": reuse_tensor,
                "tensor_index": 0,
            }
        ],
        scheduler=scheduler,
        generate_report=False,
    )

    assert restored.entries[0].tensor.device.type == "cpu"
    _assert_selected_equal(
        {"layer0.tensor": inputs["layer0.tensor"].cpu()},
        restored.entries,
    )


@pytest.mark.parametrize("compression_mode", ["exp", "sm", "both", "direct"])
def test_byte_budget_batch_planner_report_SINGLE_STREAM_smoke(compression_mode) -> None:
    inputs = _make_sample_tensors("cuda")
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1
    scheduler.batch_memory_fraction = 1e-9

    compressed = bftc.tensors_split_compress(
        inputs,
        layer_names=_layer_names_for(inputs),
        codec=_make_codec(bftc.CodecAlgorithm.ZSTD),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
        compression_mode=compression_mode,
    )
    assert compressed.report is not None
    planner = compressed.report.batch_planner
    fields = 2 if compression_mode == "both" else 1
    assert planner.task_count == len(inputs) * fields
    assert planner.enabled == 1
    assert planner.execution_mode == bftc.ExecutionMode.SINGLE_STREAM
    assert planner.resolved_byte_budget >= 1
    assert planner.executed_batch_count >= planner.planned_batch_count >= 1
    assert planner.max_estimated_batch_bytes > 0
    assert planner.max_actual_scratch_peak_bytes >= 0
    assert planner.total_actual_scratch_allocated_bytes >= 0
    assert planner.total_actual_scratch_allocation_count >= 0
    assert len(planner.executed_batches) == planner.executed_batch_count
    for batch in planner.executed_batches:
        assert 0 <= int(batch.begin) < int(batch.end)
        fields = 2 if compression_mode == "both" else 1
        assert int(batch.end) - int(batch.begin) == fields * int(batch.tensor_count)
        assert len(batch.tensor_indices) == int(batch.tensor_count)
        assert len(batch.task_indices) == fields * int(batch.tensor_count)
        assert int(batch.byte_budget) == int(planner.resolved_byte_budget)
        assert int(batch.estimated_total_bytes) >= int(batch.estimated_variable_bytes)
        assert int(batch.estimated_variable_bytes) == max(
            int(batch.estimated_split_phase_bytes),
            int(batch.estimated_codec_phase_bytes),
            int(batch.estimated_pack_phase_bytes),
            int(batch.estimated_compact_phase_bytes),
        )
        assert batch.estimated_bound_source == "low_level"
        assert int(batch.actual_scratch_peak_bytes) >= 0
        assert int(batch.actual_scratch_total_allocated_bytes) >= 0
        assert int(batch.actual_scratch_allocation_count) >= 0
        assert int(batch.actual_scratch_free_count) >= 0


@pytest.mark.parametrize("compression_mode", ["exp", "sm", "both", "direct"])
def test_byte_budget_auto_resolved_budget_and_report_multistream_smoke(compression_mode) -> None:
    source = _make_sample_tensors("cuda")
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.MULTI_STREAM
    scheduler.max_concurrent_streams = 2
    scheduler.batch_memory_fraction = 0.25
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1

    compressed = bftc.tensors_split_compress(
        source,
        layer_names=_layer_names_for(source),
        codec=_make_codec(bftc.CodecAlgorithm.LZ4),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
        compression_mode=compression_mode,
    )
    assert compressed.report is not None
    planner = compressed.report.batch_planner
    fields = 2 if compression_mode == "both" else 1
    assert planner.task_count == len(source) * fields
    assert planner.enabled == 1
    assert planner.execution_mode == bftc.ExecutionMode.MULTI_STREAM
    assert planner.resolved_byte_budget >= 1
    assert planner.stream_count == 2
    assert planner.max_rounds >= 1
    assert planner.executed_batch_count >= planner.planned_batch_count >= 1
    assert planner.max_actual_scratch_peak_bytes >= 0
    assert len(planner.executed_batches) == planner.executed_batch_count

    dec_scheduler = bftc.SchedulerOptions()
    dec_scheduler.execution_mode = bftc.ExecutionMode.MULTI_STREAM
    dec_scheduler.max_concurrent_streams = 2
    dec_scheduler.batch_memory_fraction = 0.25
    dec_scheduler.workspace_reuse = 1
    dec_scheduler.use_default_stream = 1

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        scheduler=dec_scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    dec_planner = restored.report.batch_planner
    assert dec_planner.enabled == 1
    assert dec_planner.execution_mode == bftc.ExecutionMode.MULTI_STREAM
    assert dec_planner.resolved_byte_budget >= 1
    assert dec_planner.executed_batch_count >= dec_planner.planned_batch_count >= 1
    assert dec_planner.max_actual_scratch_peak_bytes >= 0
    for batch in dec_planner.executed_batches:
        assert int(batch.estimated_split_phase_bytes) == 0
        assert int(batch.estimated_codec_phase_bytes) == int(batch.estimated_variable_bytes)
        assert batch.estimated_bound_source == "none"
        assert int(batch.actual_scratch_peak_bytes) >= 0
    _assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize(
    "mode",
    [
        bftc.ExecutionMode.SINGLE_STREAM,
        bftc.ExecutionMode.MULTI_STREAM,
    ],
)
def test_split_merge_correctness_modes_smoke(mode: object) -> None:
    source = _make_sample_tensors("cuda")
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = mode
    scheduler.workspace_reuse = 1
    if mode == bftc.ExecutionMode.MULTI_STREAM:
        scheduler.max_concurrent_streams = 2

    compressed = bftc.tensors_split_compress(
        source,
        layer_names=_layer_names_for(source),
        codec=_make_codec(bftc.CodecAlgorithm.ZSTD),
        scheduler=scheduler,
        output_location="cuda",
        generate_report=True,
    )
    assert compressed.report is not None

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        scheduler=scheduler,
        generate_report=True,
    )
    assert restored.report is not None
    assert restored.report.batch_planner.split_merge_oom_retry_count >= 0
    _assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
def test_all_public_codec_algorithms_smoke(algorithm: object) -> None:
    inputs = {
        "layer0.tensor": torch.arange(12, dtype=torch.float16, device="cuda").reshape(3, 4)
    }

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
    scheduler.workspace_reuse = 1

    compressed = bftc.tensors_split_compress(
        inputs,
        layer_names={"layer0.tensor": "layer0"},
        codec=_make_codec(algorithm),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=False,
    )

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        selection={"tensor_names": ["layer0.tensor"], "decompress_all": False},
        scheduler=scheduler,
        generate_report=False,
    )

    assert restored.report is None
    _assert_selected_equal(inputs, restored.entries)


@pytest.mark.parametrize(
    "mode",
    [
        bftc.ExecutionMode.SEQUENTIAL,
        bftc.ExecutionMode.SINGLE_STREAM,
        bftc.ExecutionMode.MULTI_STREAM,
    ],
)
def test_scheduler_modes_and_dict_entry_forms_smoke(
    mode: object,
) -> None:
    source = _make_sample_tensors("cuda")
    entries = [
        {
            "name": name,
            "tensor": tensor,
            "layer_name": _layer_names_for(source)[name],
            "tensor_index": index,
        }
        for index, (name, tensor) in enumerate(source.items())
    ]

    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = mode
    scheduler.workspace_reuse = 1
    scheduler.use_default_stream = 1
    if mode == bftc.ExecutionMode.SINGLE_STREAM:
        scheduler.batched_codec_backend = (
            bftc.BatchedCodecBackend.HIGH_LEVEL
        )
    if mode == bftc.ExecutionMode.MULTI_STREAM:
        scheduler.max_concurrent_streams = 2

    compressed = bftc.tensors_split_compress(
        entries,
        codec=_make_codec(bftc.CodecAlgorithm.ZSTD),
        scheduler=scheduler,
        output_location="cpu",
        generate_report=False,
    )

    selected_name = "layer0.fp16"
    reuse_output = {
        selected_name: _allocate_reuse_tensor_like(source[selected_name], "cpu")
    }

    dec_scheduler = bftc.SchedulerOptions()
    dec_scheduler.execution_mode = mode
    dec_scheduler.workspace_reuse = 1
    dec_scheduler.use_default_stream = 1
    if mode == bftc.ExecutionMode.SINGLE_STREAM:
        dec_scheduler.batched_codec_backend = (
            bftc.BatchedCodecBackend.HIGH_LEVEL
        )
    if mode == bftc.ExecutionMode.MULTI_STREAM:
        dec_scheduler.max_concurrent_streams = 2

    restored = bftc.tensors_decompress_merge(
        compressed.package,
        selection={"tensor_names": [selected_name], "decompress_all": False},
        outputs=reuse_output,
        scheduler=dec_scheduler,
        generate_report=False,
    )

    assert restored.entries[0].tensor.device.type == "cpu"
    _assert_selected_equal(
        {selected_name: _cpu_copy_preserving_layout(source[selected_name])},
        restored.entries,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
