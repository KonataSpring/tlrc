import pytest
import torch
import bftc
from test_utils import assert_selected_equal, make_scheduler

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("source_device", ["cpu", "cuda"])
@pytest.mark.parametrize("output_device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("execution", [bftc.ExecutionMode.SEQUENTIAL,
                                      bftc.ExecutionMode.MULTI_STREAM])
def test_four_location_paths_retire_staging_and_preserve_input(
    source_device, output_device, mode, execution
):
    source = {f"t{i}": torch.arange(4096, dtype=torch.float32, device=source_device)
              for i in range(4)}
    pointers = [t.data_ptr() for t in source.values()]
    scheduler = make_scheduler(execution=execution)
    scheduler.batch_memory_fraction = 1e-8  # Soft target forces complete-group windows.
    result = bftc.tensors_split_compress(
        source, compression_mode=mode, output_location=output_device,
        scheduler=scheduler, generate_report=True)
    report = result.report.batch_planner
    assert result.package.exp_payload.device.type == output_device
    assert result.package.sm_payload.device.type == output_device
    expected_stage = 4096 * 4 if source_device == "cpu" else 0
    # No active staging owners remain; stream-ordered frees can still be pending
    # at admission and must remain accounted until their completion events fire.
    assert 0 <= report.staging_bytes_at_assembly <= report.staging_peak_bytes
    if source_device == "cuda":
        assert report.staging_bytes_at_assembly == 0
    if expected_stage:
        # Whole-group staging admits the physical capacity; a larger cached
        # block cannot silently increase it. Logical traffic excludes padding.
        assert report.staging_peak_bytes == expected_stage
        assert report.staging_peak_bytes == max(report.input_slot_capacities)
        assert report.input_h2d_bytes == expected_stage * len(source)
    else:
        assert report.staging_peak_bytes == 0
    assert report.retired_session_bytes > 0
    assert report.retained_output_capacity_bytes > 0
    assert report.executed_batch_count == len(source)
    assert [t.data_ptr() for t in source.values()] == pointers
    assert all(torch.equal(t, torch.arange(4096, dtype=t.dtype, device=t.device)) for t in source.values())
    restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
    assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("reuse", [0, 1])
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_completed_pinned_windows_follow_reuse_and_shutdown(reuse, mode):
    scheduler = make_scheduler()
    scheduler.workspace_reuse = reuse
    scheduler.input_staging_window_bytes = 64 * 1024**2
    source = {"a": torch.arange(259, dtype=torch.float32)}
    bftc.shutdown_workspace_pool()
    try:
        for iteration in range(2):
            encoded = bftc.tensors_split_compress(
                source, scheduler=scheduler, compression_mode=mode,
                output_location="cpu", generate_report=True)
            expected_allocations = 0 if reuse and iteration else 2
            assert encoded.report.batch_planner.pinned_staging_allocation_count == expected_allocations
        # Planner clips tiny requests to their own input sizes; encoded and raw
        # requests need not have the same window geometry. Warm each separately.
        bftc.shutdown_workspace_pool()
        for iteration in range(2):
            decoded = bftc.tensors_decompress_merge(
                encoded.package, scheduler=scheduler, generate_report=True)
            expected_allocations = 0 if reuse and iteration else 2
            assert decoded.report.batch_planner.pinned_staging_allocation_count == expected_allocations
            assert_selected_equal(source, decoded.entries)
        bftc.shutdown_workspace_pool()
        encoded = bftc.tensors_split_compress(
            source, scheduler=scheduler, compression_mode=mode,
            output_location="cpu", generate_report=True)
        assert encoded.report.batch_planner.pinned_staging_allocation_count == 2
    finally:
        bftc.shutdown_workspace_pool()


@pytest.mark.parametrize("reports", [False, True])
def test_mixed_cpu_gpu_inputs_external_stream_and_report_switch(reports):
    stream = torch.cuda.Stream()
    scheduler = make_scheduler(execution=bftc.ExecutionMode.MULTI_STREAM)
    scheduler.external_stream = stream.cuda_stream
    scheduler.batch_memory_fraction = 1e-8
    with torch.cuda.stream(stream):
        source = {"host": torch.arange(257, dtype=torch.bfloat16),
                  "device": torch.arange(129, dtype=torch.float32, device="cuda")}
        result = bftc.tensors_split_compress(
            source, compression_mode="both", output_location="cpu",
            scheduler=scheduler, generate_report=reports)
        restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
    assert (result.report is not None) == reports
    assert_selected_equal(source, restored.entries)
