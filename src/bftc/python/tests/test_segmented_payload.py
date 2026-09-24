"""Borrowed logical section ranges share the normal core restore contract."""
import gc

import bftc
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
            segments.append(bftc.PayloadSegment(tensor, offset))
        sections.append(segments)
    return sections, host_bytes


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("location", ["cpu", "pinned", "cuda", "mixed"])
@pytest.mark.parametrize("execution", [bftc.ExecutionMode.SEQUENTIAL, bftc.ExecutionMode.MULTI_STREAM])
def test_segmented_restore_modes_layouts_and_owners(mode, location, execution):
    source = make_mixed_bit_tensors("cuda")
    source["empty"] = torch.empty(0, dtype=torch.float16, device="cuda")
    source["strided"] = source["layer1.bits"][1:30:2]
    scheduler = make_scheduler(execution=execution)
    package = bftc.tensors_split_compress(source, compression_mode=mode).package
    meta = bftc.deserialize_compression_package_meta_binary(
        bftc.serialize_compression_package_meta_binary(package.meta))
    sections, host_bytes = segments_for(package, location)
    del package
    gc.collect()  # Only segments retain the compressed source storage.
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda")
               for name, tensor in reversed(list(source.items()))}
    result = bftc.tensors_decompress_merge_segments(meta, *sections,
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
    result = bftc.tensors_decompress_merge_segments(meta, *sections,
        selection={"tensor_names": list(selected), "decompress_all": False})
    assert_selected_equal(selected, result.entries)


@pytest.mark.parametrize("invalid", ["overlap", "reversed", "missing", "split_field", "past_end", "device_registration"])
def test_segmented_invalid_ranges_rejected(invalid):
    source = {"a": torch.zeros(257, device="cuda"), "b": torch.ones(257, device="cuda")}
    package = bftc.tensors_split_compress(source, compression_mode="both").package
    sections, _ = segments_for(package, "cuda")
    first = sections[0][0]
    if invalid == "overlap":
        sections[0].insert(0, first)
    elif invalid == "reversed":
        sections[0].reverse()
    elif invalid == "missing":
        sections[0] = sections[0][1:]
    elif invalid == "split_field":
        sections[0][:1] = [bftc.PayloadSegment(first.buffer[:1], first.offset),
                          bftc.PayloadSegment(first.buffer[1:], first.offset + 1)]
    elif invalid == "past_end":
        sections[0][-1].offset = package.meta.exp_payload_bytes
    else:
        first.host_registration_bytes = 64 << 20
    with pytest.raises((RuntimeError, ValueError)):
        bftc.tensors_decompress_merge_segments(package.meta, *sections)


@pytest.mark.parametrize("prefetch", [0, 1])
def test_segmented_budget_batches_and_external_stream(prefetch):
    source = {f"tensor{i}": torch.full((65537,), i, dtype=torch.bfloat16, device="cuda")
              for i in range(8)}
    package = bftc.tensors_split_compress(source, compression_mode="both").package
    sections, host_bytes = segments_for(package, "pinned")
    scheduler = make_scheduler()
    scheduler.batch_memory_fraction = 1e-8  # Indivisible groups must still progress.
    scheduler.enable_input_prefetch = prefetch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scheduler.external_stream = stream.cuda_stream
    result = bftc.tensors_decompress_merge_segments(package.meta, *sections,
        scheduler=scheduler, generate_report=True)
    assert_selected_equal(source, result.entries)
    planner = result.report.batch_planner
    assert planner.executed_batch_count == len(source)
    assert planner.input_h2d_bytes == host_bytes
    assert planner.staging_peak_bytes > 0
    # Completion and source lifetime do not depend on reporting.
    silent = bftc.tensors_decompress_merge_segments(package.meta, *sections,
        scheduler=scheduler, generate_report=False)
    assert silent.report is None
    assert_selected_equal(source, silent.entries)
