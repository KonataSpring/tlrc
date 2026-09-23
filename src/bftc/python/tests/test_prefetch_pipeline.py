import pytest
import torch

import bftc
from test_utils import assert_selected_equal, make_scheduler


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_pageable_batch_uses_one_transfer(mode):
    source = {f"t{i}": torch.arange(33, dtype=torch.float32) + i for i in range(100)}
    scheduler = make_scheduler()
    result = bftc.tensors_split_compress(source, compression_mode=mode,
        scheduler=scheduler, output_location="cpu", generate_report=True)
    planner = result.report.batch_planner
    assert planner.executed_batch_count == 1
    assert planner.input_h2d_calls == 1
    assert planner.pageable_staging_copy_bytes == 100 * 33 * 4
    assert planner.input_h2d_bytes == 99 * 256 + 33 * 4
    assert planner.input_staging_padding_bytes == 99 * (256 - 33 * 4)
    restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler, generate_report=True)
    assert restored.report.batch_planner.input_h2d_calls == 1
    assert_selected_equal(source, restored.entries)


@pytest.mark.cuda
@pytest.mark.parametrize("enabled", [0, 1])
def test_mixed_pinned_pageable_and_gpu_inputs(enabled):
    source = {"page0": torch.arange(33, dtype=torch.float32),
              "pinned": torch.arange(17, dtype=torch.float32).pin_memory(),
              "page1": torch.arange(13, dtype=torch.float32),
              "device": torch.arange(27, dtype=torch.float32, device="cuda")}
    scheduler = make_scheduler()
    scheduler.enable_input_prefetch = enabled
    result = bftc.tensors_split_compress(source, scheduler=scheduler, generate_report=True)
    assert result.report.batch_planner.input_h2d_calls == 2  # One packed + one direct pinned.
    assert result.report.batch_planner.pageable_staging_copy_bytes == (33 + 13) * 4
    restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
    assert_selected_equal(source, restored.entries)


def test_retired_scheduler_surface():
    assert bftc.SchedulerOptions().input_staging_window_bytes == 128 * 1024**2
    assert not hasattr(bftc.ExecutionMode, "SINGLE_STREAM")
    assert not hasattr(bftc.SchedulerOptions(), "max_concurrent_streams")
    assert bftc.SchedulerOptions().execution_mode == bftc.ExecutionMode.MULTI_STREAM
    from bftc.integrations.lmcache.codec import create_bftc_blob_codec
    with pytest.raises((ValueError, TypeError)):
        create_bftc_blob_codec({"execution_mode": "single_stream"})
    with pytest.raises((ValueError, TypeError)):
        create_bftc_blob_codec({"max_concurrent_streams": 4})


@pytest.mark.cuda
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_cpu_prefetch_and_selected_restore(pinned, mode):
    source = {f"t{i}": torch.arange(524289, dtype=torch.float32).pin_memory()
              if pinned else torch.arange(524289, dtype=torch.float32) for i in range(4)}
    scheduler = make_scheduler()
    scheduler.batch_memory_fraction = 0.01
    result = bftc.tensors_split_compress(source, compression_mode=mode,
        output_location="cpu", scheduler=scheduler, generate_report=True)
    planner = result.report.batch_planner
    assert planner.stream_count == 2
    assert all(batch.stream_index == 0 for batch in planner.executed_batches)
    assert planner.pinned_staging_peak_bytes <= planner.host_staging_budget_bytes
    assert planner.planned_pinned_window_bytes <= planner.host_staging_budget_bytes // 2
    if pinned:
        assert planner.pinned_staging_peak_bytes == 0
    restored = bftc.tensors_decompress_merge(result.package, selection={"tensor_names": ["t3", "t1"],
        "decompress_all": False}, scheduler=scheduler, generate_report=True)
    assert_selected_equal({"t1": source["t1"], "t3": source["t3"]}, restored.entries)
    assert restored.report.batch_planner.stream_count == 2


@pytest.mark.cuda
def test_gpu_inputs_do_not_create_transfer_work():
    source = {"t": torch.arange(129, device="cuda", dtype=torch.bfloat16)}
    result = bftc.tensors_split_compress(source, output_location="cuda", generate_report=True)
    planner = result.report.batch_planner
    assert planner.stream_count == 1
    assert planner.prefetched_batch_count == planner.pinned_staging_peak_bytes == 0
    scheduler = make_scheduler()
    scheduler.execution_mode = bftc.ExecutionMode(1)
    with pytest.raises((ValueError, RuntimeError), match="retired|execution_mode"):
        bftc.tensors_split_compress(source, scheduler=scheduler)


@pytest.mark.cuda
@pytest.mark.parametrize("reports", [False, True])
def test_lookahead_across_direct_runs_and_external_stream(reports):
    source = {"float": torch.arange(16385, dtype=torch.float32).pin_memory(),
              "half": torch.arange(1003, dtype=torch.float16).pin_memory()}
    pointers = [tensor.data_ptr() for tensor in source.values()]
    stream = torch.cuda.Stream()
    scheduler = make_scheduler()
    scheduler.external_stream = stream.cuda_stream
    with torch.cuda.stream(stream):
        result = bftc.tensors_split_compress(source, compression_mode="direct",
            scheduler=scheduler, output_location="cpu", generate_report=reports)
        restored = bftc.tensors_decompress_merge(result.package,
            scheduler=scheduler, generate_report=reports)
    assert_selected_equal(source, restored.entries)
    assert [tensor.data_ptr() for tensor in source.values()] == pointers
    if reports:
        assert result.report.batch_planner.prefetched_batch_count == 1
        assert result.report.batch_planner.pinned_staging_peak_bytes == 0
        assert restored.report.batch_planner.prefetched_batch_count == 1


@pytest.mark.cuda
@pytest.mark.parametrize("enabled", [0, 1])
def test_greedy_no_prefetch_control_keeps_fixed_window_path(enabled):
    source = {"a": torch.arange(2049, dtype=torch.float32),
              "b": torch.arange(1003, dtype=torch.float16)}
    scheduler = make_scheduler()
    scheduler.enable_input_prefetch = enabled
    result = bftc.tensors_split_compress(source, compression_mode="direct", scheduler=scheduler,
                                        output_location="cpu", generate_report=True)
    planner = result.report.batch_planner
    assert planner.stream_count == 1 + enabled
    assert planner.prefetched_batch_count == enabled
    assert planner.pageable_staging_copy_bytes == sum(t.numel() * t.element_size() for t in source.values())
    assert planner.pinned_staging_peak_bytes > 0
    assert planner.pinned_staging_peak_bytes <= planner.host_staging_budget_bytes
    restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
    assert_selected_equal(source, restored.entries)


@pytest.mark.cuda
@pytest.mark.parametrize("field,value", [("enable_input_prefetch", 2), ("pinned_memory_fraction", 0),
                                       ("pinned_memory_fraction", 1.1),
                                       ("input_staging_window_bytes", 32 * 1024**2),
                                       ("input_staging_window_bytes", 0)])
def test_joint_budget_options_reject_invalid_values(field, value):
    scheduler = make_scheduler()
    setattr(scheduler, field, value)
    with pytest.raises((ValueError, RuntimeError), match=field):
        bftc.tensors_split_compress({"a": torch.ones(7)}, scheduler=scheduler)


@pytest.mark.cuda
def test_prefetch_orders_after_external_gpu_to_pinned_host_producer():
    stream = torch.cuda.Stream()
    host = torch.empty(1048577, dtype=torch.float32, pin_memory=True)
    scheduler = make_scheduler()
    scheduler.external_stream = stream.cuda_stream
    with torch.cuda.stream(stream):
        source = torch.arange(host.numel(), dtype=torch.float32, device="cuda")
        # Keep the producer pending while the host submits compression. The
        # transfer stream must inherit this dependency, not race the D2H write.
        torch.cuda._sleep(10_000_000)
        host.copy_(source, non_blocking=True)
        result = bftc.tensors_split_compress({"a": host}, scheduler=scheduler,
                                            output_location="cuda", generate_report=False)
        restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
    assert torch.equal(restored.entries[0].tensor, source)


@pytest.mark.cuda
@pytest.mark.parametrize("window_mib", [64, 128, 256, 512])
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_fixed_window_options_and_multiple_batches(window_mib, mode):
    source = {f"t{i}": torch.arange(262145, dtype=torch.float32) + i for i in range(4)}
    scheduler = make_scheduler()
    scheduler.input_staging_window_bytes = window_mib * 1024**2
    # Force multiple complete-group batches independently of GPU capacity.
    free_bytes, _ = torch.cuda.mem_get_info()
    scheduler.batch_memory_fraction = min(0.001, 4 * 1024**2 / free_bytes)
    result = bftc.tensors_split_compress(source, scheduler=scheduler,
        compression_mode=mode, output_location="cpu", generate_report=True)
    report = result.report.batch_planner
    assert report.requested_pinned_window_bytes == window_mib * 1024**2
    assert 0 < report.effective_pinned_window_bytes <= report.requested_pinned_window_bytes
    assert report.pinned_staging_peak_bytes <= 2 * report.effective_pinned_window_bytes
    assert report.pageable_staging_copy_bytes == sum(t.numel() * t.element_size() for t in source.values())
    assert report.executed_batch_count > 1
    assert report.input_slot_count <= (2 if mode == "direct" else 1)
    assert report.input_slot_reuse_count > 0
    restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler, generate_report=False)
    assert_selected_equal(source, restored.entries)
