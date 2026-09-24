"""Restore progress and compressed-input last-reader contracts."""
import pytest
import torch

import tlrc
from test_utils import assert_selected_equal, make_scheduler

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("output_device", ["cpu", "cuda"])
@pytest.mark.parametrize("reports", [False, True])
@pytest.mark.parametrize("prefetch", [0, 1])
def test_restore_releases_input_at_last_reader(mode, output_device, reports, prefetch):
    source = {f"t{i}": torch.arange(65537, dtype=torch.float32) + i for i in range(4)}
    package = tlrc.encode(source, compression_mode=mode, output_location="cpu").package
    outputs = {name: torch.empty_like(value, device=output_device) for name, value in source.items()}
    scheduler = make_scheduler()
    scheduler.batch_memory_fraction = 1e-8
    scheduler.enable_input_prefetch = prefetch
    stream = torch.cuda.Stream()
    scheduler.external_stream = stream.cuda_stream
    result = tlrc.decode(package, outputs=outputs,
        scheduler=scheduler, generate_report=reports)
    assert_selected_equal(source, result.entries)
    if reports:
        planner = result.report.batch_planner
        assert planner.executed_batch_count == len(source)
        assert planner.restore_decode_lease_release_count == (len(source) if mode in ("both", "direct") else 0)
        assert planner.restore_merge_lease_release_count == (len(source) if mode in ("exp", "sm") else 0)
        assert 0 <= planner.restore_progress_completions <= planner.prefetched_batch_count
        assert planner.input_slot_reuse_count > 0


@pytest.mark.parametrize("mode,raw_part", [("exp", "sm_payload"), ("sm", "exp_payload")])
@pytest.mark.parametrize("output_device", ["cpu", "cuda"])
@pytest.mark.parametrize("reports", [False, True])
def test_mixed_package_locations_restore_bit_exact(mode, raw_part, output_device, reports):
    source = {"x": torch.arange(1027, dtype=torch.float16)}
    package = tlrc.encode(source, compression_mode=mode, output_location="cpu").package
    raw = getattr(package, raw_part).cuda()
    setattr(package, raw_part, raw)
    outputs = {name: torch.empty_like(value, device=output_device) for name, value in source.items()}
    result = tlrc.decode(package, outputs=outputs, generate_report=reports)
    assert_selected_equal(source, result.entries)
    assert getattr(package, raw_part).data_ptr() == raw.data_ptr()
    assert (result.report is not None) == reports
