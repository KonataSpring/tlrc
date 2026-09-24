"""Cross-codec contracts for shared planners, staging and segmented destinations."""
import pytest
import torch
import bftc

from test_utils import (
    ALL_CODEC_ALGORITHMS, assert_selected_equal, make_codec, make_bit_tensor, make_mixed_bit_tensors,
    make_scheduler, rebuild_package_with_binary_meta,
)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("reuse", [0, 1])
def test_ans_direct_fp8_single_byte_patterns_and_chunk_tail(reuse):
    """Every E4M3 bit pattern and a one-byte codec tail survive allocation reuse."""
    scheduler = bftc.SchedulerOptions()
    scheduler.workspace_reuse = reuse
    values = torch.arange(256, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    source = {str(index): values[index:index + 1] for index in range(256)}
    source["tail"] = torch.arange(65537, device="cuda").to(torch.uint8).view(torch.float8_e4m3fn)
    for _ in range(2):
        package = bftc.tensors_split_compress(
            source, compression_mode="direct", scheduler=scheduler).package
        restored = bftc.tensors_decompress_merge(package, scheduler=scheduler)
        assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("execution", [bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.MULTI_STREAM])
@pytest.mark.parametrize("location", ["cpu", "cuda"])
def test_all_codecs_shared_execution(algorithm, mode, execution, location):
    source = make_mixed_bit_tensors(location)
    source["empty"] = torch.empty(0, dtype=torch.float16, device=location)
    source["scalar"] = torch.tensor(-0.0, device=location)
    source["offset"] = make_bit_tensor(torch.float16, 37, location)[3:20]
    source["strided"] = make_bit_tensor(torch.float32, 41, location)[1:30:2]
    scheduler = make_scheduler(execution=execution)
    encoded = bftc.tensors_split_compress(source, codec=make_codec(algorithm),
        scheduler=scheduler, compression_mode=mode, output_location=location)
    package = rebuild_package_with_binary_meta(encoded.package)
    for reports in (False, True):
        restored = bftc.tensors_decompress_merge(package, scheduler=scheduler, generate_report=reports)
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
        destination = bftc.PayloadDestinations()
        for part in ("exp", "sm"):
            size = getattr(meta, f"{part}_payload_bytes")
            buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            owners.append(buffer)
            setattr(destination, f"{part}_segments", [bftc.PayloadSegment(buffer, 0)] if size else [])
        owners.append(destination)
        return destination
    encoded = bftc.tensors_split_compress_to_segments(source, allocate, codec=make_codec(algorithm),
        scheduler=scheduler, compression_mode=mode)
    destination = owners[-1]
    outputs = {name: torch.empty_like(tensor) for name, tensor in source.items()}
    decoded = bftc.tensors_decompress_merge_segments(encoded.meta,
        destination.exp_segments, destination.sm_segments, scheduler=scheduler, outputs=outputs)
    assert_selected_equal(source, decoded.entries)
