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


@pytest.mark.parametrize("algorithm,variant", [
    (algorithm, tlrc.BitcompAlgorithm.DEFAULT) for algorithm in ALL_CODEC_ALGORITHMS
] + [(tlrc.CodecAlgorithm.BITCOMP, tlrc.BitcompAlgorithm.SPARSE)])
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("reuse", [0, 1])
@pytest.mark.parametrize("execution", [tlrc.ExecutionMode.SEQUENTIAL, tlrc.ExecutionMode.MULTI_STREAM])
def test_packed_input_alignment(algorithm, variant, mode, segmented, reuse, execution):
    """Four-byte-aligned inputs still need staging; aligned/RAW fields do not."""
    codec = make_codec(algorithm)
    codec.bitcomp_algorithm = variant
    source = {
        "fp32": make_bit_tensor(torch.float32, 65539, "cuda"),
        "bf16": make_bit_tensor(torch.bfloat16, 65537, "cuda"),
    }
    scheduler = make_scheduler(reuse=reuse, execution=execution)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler.external_stream = stream.cuda_stream
    with torch.cuda.stream(stream):
        encoded = tlrc.encode(source, codec=codec, scheduler=scheduler,
                              compression_mode=mode).package
        metadata = tlrc.serialize_tlr_package_meta_binary(encoded.meta)
        # Exercise all residues plus the fully borrowed case, with independent
        # section origins. In EXP/SM, moving only the RAW field must not stage it.
        for exp_shift, sm_shift in [(0, 0)] + [(i, (i + 4) % 8) for i in range(8)]:
            fields = []
            for payload, shift in zip((encoded.exp_payload, encoded.sm_payload),
                                      (exp_shift, sm_shift), strict=True):
                backing = torch.empty(payload.numel() + 8, dtype=torch.uint8, device="cuda")
                view = backing[shift:shift + payload.numel()]
                view.copy_(payload)
                fields.append(view)
            if segmented:
                sections = [
                    [tlrc.PayloadSegment(field[getattr(d, f"{part}_payload_offset"):
                                              getattr(d, f"{part}_payload_offset") +
                                              getattr(d, f"{part}_stored_bytes")],
                                         getattr(d, f"{part}_payload_offset"))
                     for d in encoded.meta.tensors if getattr(d, f"{part}_stored_bytes")]
                    for field, part in zip(fields, ("exp", "sm"), strict=True)
                ]
                package = tlrc.TlrPackage(encoded.meta, exp_segments=sections[0], sm_segments=sections[1])
            else:
                package = tlrc.TlrPackage(encoded.meta, exp_payload=fields[0], sm_payload=fields[1])
            restored = tlrc.decode(package, scheduler=scheduler, generate_report=True)
            assert_selected_equal(source, restored.entries)
            report = restored.report.batch_planner
            needs_copy = (bool(exp_shift) and mode != "sm") or (
                bool(sm_shift) and mode in ("sm", "both"))
            assert (report.input_d2d_bytes > 0) == needs_copy
            assert (report.input_d2d_calls > 0) == needs_copy
            assert report.input_h2d_bytes == 0
            assert report.pinned_staging_peak_bytes == 0
            assert tlrc.serialize_tlr_package_meta_binary(package.meta) == metadata


@pytest.mark.parametrize("algorithm,variant", [
    (algorithm, tlrc.BitcompAlgorithm.DEFAULT) for algorithm in ALL_CODEC_ALGORITHMS
] + [(tlrc.CodecAlgorithm.BITCOMP, tlrc.BitcompAlgorithm.SPARSE)])
def test_canonical_container_at_every_device_origin(algorithm, variant):
    """Canonical sections need not have the same absolute alignment in a blob."""
    codec = make_codec(algorithm)
    codec.bitcomp_algorithm = variant
    source = {f"state{i}": make_bit_tensor(torch.float32, 65537 + i, "cuda") for i in range(3)}
    encoded = tlrc.encode(source, codec=codec, compression_mode="both").package
    prefix = torch.frombuffer(bytearray(tlrc.serialize_tlr_package_container_prefix(encoded.meta)),
                              dtype=torch.uint8)
    host = torch.cat((prefix, encoded.exp_payload.cpu(), encoded.sm_payload.cpu()))
    info = tlrc.inspect_tlr_package_container(host)
    scheduler = make_scheduler()
    stream = torch.cuda.Stream()
    scheduler.external_stream = stream.cuda_stream
    with torch.cuda.stream(stream):
        for shift in range(8):
            storage = torch.empty(host.numel() + 8, dtype=torch.uint8, device="cuda")
            blob = storage[shift:shift + host.numel()]
            blob.copy_(host)
            exp = blob[info.exp_offset:info.exp_offset + info.exp_bytes]
            sm = blob[info.sm_offset:info.sm_offset + info.sm_bytes]
            package = tlrc.TlrPackage(info.meta, exp_payload=exp, sm_payload=sm)
            restored = tlrc.decode(package, scheduler=scheduler, generate_report=True)
            assert_selected_equal(source, restored.entries)
            assert (restored.report.batch_planner.input_d2d_bytes > 0) == bool(
                exp.data_ptr() % 8 or sm.data_ptr() % 8)
