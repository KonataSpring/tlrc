"""Small, explicit acceptance slice for the unified core executor (not a full suite)."""
from __future__ import annotations

import gc

import pytest
import torch

import bftc
from test_utils import (
    FLOAT_DTYPES, allocate_reuse_tensor_like, assert_selected_equal,
    make_bit_tensor, make_scheduler, rebuild_package_with_binary_meta,
)

pytestmark = pytest.mark.cuda


def small_inputs():
    return {
        f"layer{i}.n{n}": make_bit_tensor(dtype, n, "cuda")
        for i, dtype in enumerate(FLOAT_DTYPES)
        for n in (0, 1, 7, 33)
    }


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("execution", [
    bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.SINGLE_STREAM,
    bftc.ExecutionMode.MULTI_STREAM,
])
@pytest.mark.parametrize("backend", [
    bftc.BatchedCodecBackend.LOW_LEVEL, bftc.BatchedCodecBackend.HIGH_LEVEL,
])
def test_encoded_matrix(mode, execution, backend):
    source = small_inputs()
    scheduler = make_scheduler(backend, execution)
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
        assert planner.stream_count == (2 if execution == bftc.ExecutionMode.MULTI_STREAM else 1)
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_none_independent_copy_ignores_unused_codec(device):
    source = {"x": make_bit_tensor(torch.float16, 33, device)}
    expected = {"x": source["x"].clone()}
    codec = bftc.CodecOptions()
    codec.chunk_size = 0
    result = bftc.tensors_split_compress(
        source, codec=codec, compression_mode="none", output_location=device, generate_report=True)
    assert result.report.batch_planner.task_count == 0
    source["x"].zero_()
    assert_selected_equal(expected, bftc.tensors_decompress_merge(result.package).entries)


@pytest.mark.parametrize("mode", ["none", "direct"])
def test_raw_offset_span_and_reused_output(mode):
    base = make_bit_tensor(torch.float16, 257, "cuda")
    source = {"contiguous": base[3:36], "strided": base[1:82:2]}
    package = bftc.tensors_split_compress(source, compression_mode=mode).package
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda") for name, tensor in source.items()}
    result = bftc.tensors_decompress_merge(package, outputs=outputs)
    assert_selected_equal(source, result.entries)
    for entry in result.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()


def test_both_selection_union_and_output_order():
    entries = [
        bftc.TensorEntry("z", make_bit_tensor(torch.float16, 33, "cuda"), "L0", 17),
        bftc.TensorEntry("a", make_bit_tensor(torch.float32, 7, "cuda"), "L1", 3),
        bftc.TensorEntry("m", make_bit_tensor(torch.bfloat16, 1, "cuda"), "L1", 8),
        bftc.TensorEntry("unused", make_bit_tensor(torch.float32, 7, "cuda"), "L2", 42),
    ]
    package = bftc.tensors_split_compress(entries, compression_mode="both").package
    selected = {"tensor_names": ["z"], "layer_names": ["L1"],
                "tensor_indices": [3], "decompress_all": False}
    result = bftc.tensors_decompress_merge(package, selection=selected)
    assert [e.tensor_index for e in result.entries] == [17, 3, 8]
    outputs = [bftc.TensorEntry(e.name, torch.empty_like(e.tensor), e.layer_name, e.tensor_index)
               for e in reversed(entries[:3])]
    result = bftc.tensors_decompress_merge(package, selection=selected, outputs=outputs)
    assert_selected_equal({e.name: e.tensor for e in entries[:3]}, result.entries)


@pytest.mark.parametrize("reports", [False, True])
@pytest.mark.parametrize("backend", [bftc.BatchedCodecBackend.LOW_LEVEL, bftc.BatchedCodecBackend.HIGH_LEVEL])
def test_external_stream_reports_and_owner_lifetime(reports, backend):
    stream = torch.cuda.Stream()
    scheduler = make_scheduler(backend=backend, execution=bftc.ExecutionMode.MULTI_STREAM)
    scheduler.external_stream = stream.cuda_stream
    scheduler.batch_memory_fraction = 1e-8  # Force isolated whole-group rounds.
    with torch.cuda.stream(stream):
        source = {f"x{i}": make_bit_tensor(torch.float16, 33 + i, "cuda") for i in range(4)}
        compressed = bftc.tensors_split_compress(
            source, compression_mode="both", scheduler=scheduler, generate_report=reports)
        package = rebuild_package_with_binary_meta(compressed.package)
        del compressed
        gc.collect()
        result = bftc.tensors_decompress_merge(
            package, scheduler=scheduler, generate_report=reports)
    assert (result.report is not None) == reports
    del package
    gc.collect()
    assert_selected_equal(source, result.entries)


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_phase_reports_and_global_round_budget(mode):
    source = small_inputs()
    scheduler = make_scheduler(execution=bftc.ExecutionMode.MULTI_STREAM)
    scheduler.batch_memory_fraction = 1e-8
    compressed = bftc.tensors_split_compress(
        source, compression_mode=mode, scheduler=scheduler, generate_report=True)
    restored = bftc.tensors_decompress_merge(
        compressed.package, scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, restored.entries)
    for compression, report in ((True, compressed.report), (False, restored.report)):
        planner = report.batch_planner
        assert planner.estimated_global_peak_exceeds_budget
        assert all(count == 1 for count in planner.round_planned_active_stream_counts)
        for batch in planner.executed_batches:
            assert batch.tensor_count == 1
            assert len(batch.tensor_indices) == 1
            assert batch.estimated_variable_bytes == max(
                batch.estimated_split_phase_bytes, batch.estimated_codec_phase_bytes,
                batch.estimated_pack_phase_bytes, batch.estimated_compact_phase_bytes)
            if not compression:
                assert batch.estimated_split_phase_bytes == 0
            assert batch.total_ms >= 0


@pytest.mark.parametrize("backend", [
    bftc.BatchedCodecBackend.LOW_LEVEL, bftc.BatchedCodecBackend.HIGH_LEVEL])
def test_direct_mixed_alignment_with_reused_outputs(backend):
    base = make_bit_tensor(torch.float16, 193, "cuda")
    source = {"aligned": base[:64], "offset": base[1:65], "tail": base[3:68]}
    scheduler = make_scheduler(backend=backend)
    package = bftc.tensors_split_compress(
        source, compression_mode="direct", scheduler=scheduler).package
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda") for name, tensor in source.items()}
    result = bftc.tensors_decompress_merge(package, scheduler=scheduler, outputs=outputs)
    assert_selected_equal(source, result.entries)
    for entry in result.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()


@pytest.mark.parametrize("backend", [
    bftc.BatchedCodecBackend.LOW_LEVEL, bftc.BatchedCodecBackend.HIGH_LEVEL])
def test_payload_padding_is_zero_after_gather(backend):
    source = small_inputs()
    scheduler = make_scheduler(backend=backend, execution=bftc.ExecutionMode.MULTI_STREAM)
    codec = bftc.CodecOptions()
    codec.algorithm = bftc.CodecAlgorithm.SNAPPY
    codec.chunk_size = 32  # Exercise internal subchunk padding as well as section gaps.
    package = bftc.tensors_split_compress(
        source, codec=codec, compression_mode="both", scheduler=scheduler).package
    internal_padding_bytes = 0
    for field in ("exp", "sm"):
        payload = getattr(package, f"{field}_payload").cpu()
        end = 0
        for desc in package.meta.tensors:
            begin = getattr(desc, f"{field}_payload_offset")
            size = getattr(desc, f"{field}_stored_bytes")
            if not size:
                continue
            assert torch.count_nonzero(payload[end:begin]).item() == 0
            end = begin + size
            if backend == bftc.BatchedCodecBackend.LOW_LEVEL:
                chunks = list(getattr(desc, f"{field}_low_level_subchunk_compressed_sizes"))
                assert chunks
                cursor = (4 + 4 * len(chunks) + 7) // 8 * 8
                assert torch.count_nonzero(payload[begin:begin + cursor]).item() == 0
                for chunk in chunks:
                    aligned = (cursor + 7) // 8 * 8
                    assert torch.count_nonzero(payload[begin + cursor:begin + aligned]).item() == 0
                    internal_padding_bytes += aligned - cursor
                    cursor = aligned + chunk
                assert cursor == size
    if backend == bftc.BatchedCodecBackend.LOW_LEVEL:
        assert internal_padding_bytes > 0  # Ensure the padding checks actually execute.
    assert_selected_equal(source, bftc.tensors_decompress_merge(package, scheduler=scheduler).entries)
