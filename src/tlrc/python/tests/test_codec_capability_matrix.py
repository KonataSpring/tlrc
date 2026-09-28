"""Cross-codec contracts for shared planners, staging and segmented destinations."""
import pytest
import torch
import tlrc

from test_utils import (
    ALL_CODEC_ALGORITHMS, assert_selected_equal, make_codec, make_bit_tensor, make_mixed_bit_tensors,
    make_scheduler, rebuild_package_with_binary_meta,
)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("reuse", [0, 1])
def test_ans_direct_fp8_single_byte_patterns_and_chunk_tail(reuse):
    """Every E4M3 bit pattern and a one-byte codec tail survive allocation reuse."""
    scheduler = tlrc.SchedulerOptions()
    scheduler.workspace_reuse = reuse
    values = torch.arange(256, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    source = {str(index): values[index:index + 1] for index in range(256)}
    source["tail"] = torch.arange(65537, device="cuda").to(torch.uint8).view(torch.float8_e4m3fn)
    for _ in range(2):
        package = tlrc.encode(
            source, compression_mode="direct", scheduler=scheduler).package
        restored = tlrc.decode(package, scheduler=scheduler)
        assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("execution", [tlrc.ExecutionMode.SEQUENTIAL, tlrc.ExecutionMode.MULTI_STREAM])
@pytest.mark.parametrize("location", ["cpu", "cuda"])
def test_all_codecs_shared_execution(algorithm, mode, execution, location):
    source = make_mixed_bit_tensors(location)
    source["empty"] = torch.empty(0, dtype=torch.float16, device=location)
    source["scalar"] = torch.tensor(-0.0, device=location)
    source["offset"] = make_bit_tensor(torch.float16, 37, location)[3:20]
    source["strided"] = make_bit_tensor(torch.float32, 41, location)[1:30:2]
    scheduler = make_scheduler(execution=execution)
    encoded = tlrc.encode(source, codec=make_codec(algorithm),
        scheduler=scheduler, compression_mode=mode, output_location=location)
    package = rebuild_package_with_binary_meta(encoded.package)
    for reports in (False, True):
        restored = tlrc.decode(package, scheduler=scheduler, generate_report=reports)
        assert_selected_equal(source, restored.entries)
        assert (restored.report is not None) == reports


@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_all_codecs_segmented_host_destination(algorithm, mode):
    source = make_mixed_bit_tensors("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler = make_scheduler()
    scheduler.external_stream = stream.cuda_stream
    owners = []
    def allocate(meta):
        destination = tlrc.PayloadDestinations()
        for part in ("exp", "sm"):
            size = getattr(meta, f"{part}_payload_bytes")
            buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            owners.append(buffer)
            setattr(destination, f"{part}_segments", [tlrc.PayloadSegment(buffer, 0)] if size else [])
        owners.append(destination)
        return destination
    encoded = tlrc.encode(source, destination_allocator=allocate, output_location="cpu", codec=make_codec(algorithm),
        scheduler=scheduler, compression_mode=mode)
    outputs = {name: torch.empty_like(tensor) for name, tensor in source.items()}
    decoded = tlrc.decode(encoded.package, scheduler=scheduler, outputs=outputs)
    assert_selected_equal(source, decoded.entries)


@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("reuse", [0, 1])
@pytest.mark.parametrize("execution", [tlrc.ExecutionMode.SEQUENTIAL, tlrc.ExecutionMode.MULTI_STREAM])
def test_unaligned_device_payloads(algorithm, mode, segmented, reuse, execution):
    """Only misaligned codec inputs are copied; RAW fields remain borrowed."""
    source = make_mixed_bit_tensors("cuda")
    source["tail"] = make_bit_tensor(torch.bfloat16, 65537, "cuda")
    scheduler = make_scheduler(reuse=reuse, execution=execution)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler.external_stream = stream.cuda_stream
    encoded = tlrc.encode(source, codec=make_codec(algorithm), scheduler=scheduler,
                          compression_mode=mode).package
    with torch.cuda.stream(stream):
        def unaligned(payload):
            storage = torch.empty(payload.numel() + 1, dtype=torch.uint8, device="cuda")
            view = storage[1:]
            view.copy_(payload)
            return view
        fields = [unaligned(encoded.exp_payload), unaligned(encoded.sm_payload)]
        if segmented:
            sections = []
            for field, part in zip(fields, ("exp", "sm"), strict=True):
                sections.append([
                    tlrc.PayloadSegment(
                        field[getattr(d, f"{part}_payload_offset"):
                              getattr(d, f"{part}_payload_offset") + getattr(d, f"{part}_stored_bytes")],
                        getattr(d, f"{part}_payload_offset"))
                    for d in encoded.meta.tensors if getattr(d, f"{part}_stored_bytes")
                ])
            package = tlrc.TlrPackage(encoded.meta, exp_segments=sections[0], sm_segments=sections[1])
        else:
            package = tlrc.TlrPackage(encoded.meta, exp_payload=fields[0], sm_payload=fields[1])
        for reports in (True, False):
            restored = tlrc.decode(package, scheduler=scheduler, generate_report=reports)
            assert_selected_equal(source, restored.entries)
            if reports:
                report = restored.report.batch_planner
                assert report.input_h2d_bytes == 0
                assert report.pinned_staging_peak_bytes == 0
                assert report.stream_count == 1
                assert restored.report.summary.host_to_device_stage_ms == 0
                compressed_bytes = (
                    (encoded.exp_payload.numel() if mode != "sm" else 0)
                    + (encoded.sm_payload.numel() if mode in ("sm", "both") else 0))
                # Coalesced runs may read bounded gaps; distinct dtype runs can
                # read the same intervening bytes. Those gaps remain admitted
                # slot padding, not copies of an entire RAW payload section.
                assert report.input_d2d_bytes <= compressed_bytes + 512 * len(encoded.meta.tensors)
                if algorithm == tlrc.CodecAlgorithm.ANS:
                    assert report.input_d2d_bytes > 0
                    assert report.staging_peak_bytes > 0
                    assert restored.report.summary.device_to_device_stage_ms > 0


def test_aligned_device_payloads_stay_borrowed():
    source = make_mixed_bit_tensors("cuda")
    package = tlrc.encode(source).package
    result = tlrc.decode(package, generate_report=True)
    assert_selected_equal(source, result.entries)
    assert result.report.batch_planner.input_d2d_bytes == 0
    assert result.report.batch_planner.input_d2d_calls == 0
