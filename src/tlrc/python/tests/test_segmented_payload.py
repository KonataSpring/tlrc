"""Borrowed logical section ranges share the normal core restore contract."""
import gc

import tlrc
import pytest
import torch

from test_utils import (
    COMPRESSION_MODES, allocate_reuse_tensor_like, assert_selected_equal,
    make_mixed_bit_tensors, make_scheduler,
)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA")]


def segments_for(package, location):
    sections = []
    host_bytes = 0
    for part in ("exp", "sm"):
        segments = []
        for index, descriptor in enumerate(package.meta.tensors):
            offset = getattr(descriptor, f"{part}_payload_offset")
            size = getattr(descriptor, f"{part}_stored_bytes")
            if not size:
                continue
            tensor = getattr(package, f"{part}_payload")[offset:offset + size]
            host = location != "cuda" and (location != "mixed" or index % 2 == 0)
            if host:
                tensor = tensor.cpu()
                if location in ("pinned", "mixed"):
                    tensor = tensor.pin_memory()
                host_bytes += size
            segments.append(tlrc.PayloadSegment(tensor, offset))
        sections.append(segments)
    return sections, host_bytes


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("segmented", [False, True])
def test_payload_locations_are_validated_for_each_call(mode, segmented):
    source = make_mixed_bit_tensors("cuda")
    encoded = tlrc.encode(source, compression_mode=mode).package
    package = tlrc.TlrPackage(encoded.meta)
    # Reuse the same package/metadata while replacing its backing allocations.
    # Location information must not survive the validation/execution phase.
    for location in ("cpu", "cuda", "cpu"):
        fields = [tensor.to(location) for tensor in (encoded.exp_payload, encoded.sm_payload)]
        if segmented:
            package.exp_segments = [tlrc.PayloadSegment(fields[0], 0)] if fields[0].numel() else []
            package.sm_segments = [tlrc.PayloadSegment(fields[1], 0)] if fields[1].numel() else []
        else:
            package.exp_payload, package.sm_payload = fields
        restored = tlrc.decode(package, generate_report=True)
        assert_selected_equal(source, restored.entries)
        if mode != "none":
            if location == "cuda":
                assert restored.report.batch_planner.input_h2d_bytes == 0
            else:
                assert restored.report.batch_planner.input_h2d_bytes > 0


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("location", ["cpu", "pinned", "cuda", "mixed"])
@pytest.mark.parametrize("execution", [tlrc.ExecutionMode.SEQUENTIAL, tlrc.ExecutionMode.MULTI_STREAM])
def test_segmented_restore_modes_layouts_and_owners(mode, location, execution):
    source = make_mixed_bit_tensors("cuda")
    source["empty"] = torch.empty(0, dtype=torch.float16, device="cuda")
    source["strided"] = source["layer1.bits"][1:30:2]
    scheduler = make_scheduler(execution=execution)
    package = tlrc.encode(source, compression_mode=mode).package
    meta = tlrc.deserialize_tlr_package_meta_binary(
        tlrc.serialize_tlr_package_meta_binary(package.meta))
    sections, host_bytes = segments_for(package, location)
    del package
    gc.collect()  # Only segments retain the compressed source storage.
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda")
               for name, tensor in reversed(list(source.items()))}
    result = tlrc.decode(tlrc.TlrPackage(meta, exp_segments=sections[0], sm_segments=sections[1]),
        outputs=outputs, scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, result.entries)
    assert all(entry.tensor.data_ptr() == outputs[entry.name].data_ptr()
               for entry in result.entries)
    if mode != "none":
        assert result.report.batch_planner.input_h2d_bytes >= host_bytes
        if location == "cuda":
            assert result.report.batch_planner.input_h2d_bytes == 0
            assert result.report.batch_planner.staging_peak_bytes == 0
        else:
            assert result.report.batch_planner.staging_peak_bytes > 0
    selected = {"layer1.bits": source["layer1.bits"], "layer3.bits": source["layer3.bits"]}
    result = tlrc.decode(tlrc.TlrPackage(meta, exp_segments=sections[0], sm_segments=sections[1]),
        selection={"tensor_names": list(selected), "decompress_all": False})
    assert_selected_equal(selected, result.entries)


@pytest.mark.parametrize("invalid", ["overlap", "reversed", "missing", "split_field", "past_end", "device_registration"])
def test_segmented_invalid_ranges_rejected(invalid):
    source = {"a": torch.zeros(257, device="cuda"), "b": torch.ones(257, device="cuda")}
    package = tlrc.encode(source, compression_mode="both").package
    sections, _ = segments_for(package, "cuda")
    first = sections[0][0]
    if invalid == "overlap":
        sections[0].insert(0, first)
    elif invalid == "reversed":
        sections[0].reverse()
    elif invalid == "missing":
        sections[0] = sections[0][1:]
    elif invalid == "split_field":
        sections[0][:1] = [tlrc.PayloadSegment(first.buffer[:1], first.offset),
                          tlrc.PayloadSegment(first.buffer[1:], first.offset + 1)]
    elif invalid == "past_end":
        sections[0][-1].offset = package.meta.exp_payload_bytes
    else:
        first.host_registration_bytes = 64 << 20
    with pytest.raises((RuntimeError, ValueError)):
        tlrc.decode(tlrc.TlrPackage(package.meta, exp_segments=sections[0], sm_segments=sections[1]))


@pytest.mark.parametrize("prefetch", [0, 1])
def test_segmented_budget_batches_and_external_stream(prefetch):
    source = {f"tensor{i}": torch.full((65537,), i, dtype=torch.bfloat16, device="cuda")
              for i in range(8)}
    package = tlrc.encode(source, compression_mode="both").package
    sections, host_bytes = segments_for(package, "pinned")
    scheduler = make_scheduler()
    scheduler.batch_memory_fraction = 1e-8  # Indivisible groups must still progress.
    scheduler.enable_input_prefetch = prefetch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler.external_stream = stream.cuda_stream
    result = tlrc.decode(tlrc.TlrPackage(package.meta, exp_segments=sections[0], sm_segments=sections[1]),
        scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, result.entries)
    planner = result.report.batch_planner
    assert planner.executed_batch_count == len(source)
    assert planner.input_h2d_bytes == host_bytes
    assert planner.staging_peak_bytes > 0
    # Completion and source lifetime do not depend on reporting.
    silent = tlrc.decode(tlrc.TlrPackage(package.meta, exp_segments=sections[0], sm_segments=sections[1]),
        scheduler=scheduler, generate_report=False)
    assert silent.report is None
    assert_selected_equal(source, silent.entries)


@pytest.mark.parametrize("location", ["cpu", "cuda", "mixed"])
def test_segmented_and_mixed_sections_save_roundtrip(location, tmp_path):
    source = {"a": torch.ones(257, device="cuda"), "b": torch.zeros(31, device="cuda")}
    flat = tlrc.encode(source, compression_mode="both").package
    sections, _ = segments_for(flat, location)
    for mixed_section in (False, True):
        package = tlrc.TlrPackage(flat.meta, exp_segments=sections[0],
            sm_segments=None if mixed_section else sections[1],
            sm_payload=flat.sm_payload if mixed_section else None)
        path = tmp_path / "segmented.tlr"
        tlrc.save_tlr_package_to_file(package, path, staging_chunk_bytes=17)
        loaded = tlrc.load_tlr_package_from_file(path, target="host_mmap")
        assert loaded.exp_segments is None and loaded.sm_segments is None
        assert_selected_equal(source, tlrc.decode(loaded).entries)
        exp = loaded.exp_payload
        previous = 0
        for segment in sections[0]:
            assert not torch.count_nonzero(exp[previous:segment.offset])
            assert torch.equal(exp[segment.offset:segment.offset + segment.buffer.numel()], segment.buffer.cpu())
            previous = segment.offset + segment.buffer.numel()
        assert not torch.count_nonzero(exp[previous:])


@pytest.mark.parametrize("invalid", ["conflict", "explicit_empty", "missing", "bad_discard"])
def test_invalid_package_rejected_before_file_overwrite(invalid, tmp_path):
    source = {"a": torch.ones(257, device="cuda")}
    flat = tlrc.encode(source, compression_mode="both").package
    sections, _ = segments_for(flat, "cpu")
    package = tlrc.TlrPackage(flat.meta, exp_segments=sections[0], sm_segments=sections[1])
    if invalid == "conflict":
        package.exp_payload = flat.exp_payload
    elif invalid == "explicit_empty":
        package.exp_segments = []
    elif invalid == "missing":
        package.exp_segments = None
    else:
        package.discarded_tensor_indices = [999]
    path = tmp_path / "existing.tlr"
    path.write_bytes(b"preserve")
    with pytest.raises((ValueError, RuntimeError)):
        tlrc.save_tlr_package_to_file(package, path)
    assert path.read_bytes() == b"preserve"
    with pytest.raises((ValueError, RuntimeError)):
        tlrc.decode(package)

@pytest.mark.parametrize("prefetch", [0, 1])
@pytest.mark.parametrize("mode", ["exp", "both"])
def test_mixed_host_and_unaligned_device_budget(prefetch, mode):
    source = {f"tensor{i}": torch.full((65537,), i, dtype=torch.bfloat16, device="cuda")
              for i in range(8)}
    flat = tlrc.encode(source, compression_mode=mode).package
    sections, host_bytes = segments_for(flat, "mixed")
    for segments in sections:
        for segment in segments:
            if segment.buffer.is_cuda:
                storage = torch.empty(segment.buffer.numel() + 1, dtype=torch.uint8, device="cuda")
                view = storage[1:]
                view.copy_(segment.buffer)
                segment.buffer = view
    package = tlrc.TlrPackage(flat.meta, exp_segments=sections[0], sm_segments=sections[1])
    del flat, sections
    gc.collect()
    scheduler = make_scheduler()
    scheduler.batch_memory_fraction = 1e-8
    scheduler.enable_input_prefetch = prefetch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler.external_stream = stream.cuda_stream
    result = tlrc.decode(package, scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, result.entries)
    report = result.report.batch_planner
    assert report.executed_batch_count == len(source)
    assert report.input_h2d_bytes == host_bytes
    assert report.input_d2d_bytes > 0
    assert report.staging_peak_bytes > 0
    selected = {name: tensor for name, tensor in source.items() if name in ("tensor1", "tensor4")}
    result = tlrc.decode(package, scheduler=scheduler,
        selection={"tensor_names": list(selected), "decompress_all": False})
    assert_selected_equal(selected, result.entries)
