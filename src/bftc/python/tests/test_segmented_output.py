"""Actual-size external HOST destinations and synchronous failure ownership."""
import bftc
import pytest
import torch

from test_utils import assert_selected_equal, make_mixed_bit_tensors

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def destination_factory(owners, *, discard=(), invalid=None):
    def allocate(meta):
        destination = bftc.PayloadDestinations()
        destination.discarded_tensor_indices = list(discard)
        for part in ("exp", "sm"):
            sections = []
            for desc in meta.tensors:
                size = getattr(desc, f"{part}_stored_bytes")
                if not size or desc.tensor_index in discard:
                    continue
                data = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                owners.append(data)
                sections.append(bftc.PayloadSegment(data, getattr(desc, f"{part}_payload_offset")))
            setattr(destination, f"{part}_segments", sections)
        if invalid == "missing":
            destination.exp_segments = []
        elif invalid == "duplicate_discard":
            destination.discarded_tensor_indices = [0, 0]
        elif invalid == "device":
            segments = destination.exp_segments
            segments[0].buffer = segments[0].buffer.cuda()
            destination.exp_segments = segments
        elif invalid == "callback":
            raise RuntimeError("controlled allocator failure")
        owners.append(destination)
        return destination
    return allocate


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("reports", [False, True])
def test_host_sink_roundtrip_and_discard(mode, reports):
    inputs = make_mixed_bit_tensors("cuda")
    inputs["empty"] = torch.empty(0, device="cuda", dtype=torch.float16)
    owners = []
    result = bftc.tensors_split_compress_to_segments(
        inputs, destination_factory(owners, discard=(1,)),
        compression_mode=mode, generate_report=reports)
    if reports:
        assert result.report.batch_planner.assembly_device_copy_bytes == 0
        assert result.report.batch_planner.assembly_required_additional_bytes == 0
        assert result.report.batch_planner.output_d2h_bytes > 0
    else:
        assert result.report is None
    destination = owners[-1]
    expected = {name: tensor for index, (name, tensor) in enumerate(inputs.items()) if index != 1}
    restored = bftc.tensors_decompress_merge_segments(result.meta,
        destination.exp_segments, destination.sm_segments,
        selection={"tensor_names": list(expected), "decompress_all": False})
    assert_selected_equal(expected, restored.entries)


@pytest.mark.parametrize("invalid", ["missing", "duplicate_discard", "device", "callback"])
def test_host_sink_error_and_subsequent_success(invalid):
    inputs = {"a": torch.zeros(33, dtype=torch.bfloat16, device="cuda")}
    with pytest.raises((ValueError, RuntimeError)):
        bftc.tensors_split_compress_to_segments(inputs, destination_factory([], invalid=invalid))
    owners = []
    result = bftc.tensors_split_compress_to_segments(inputs, destination_factory(owners))
    destination = owners[-1]
    assert_selected_equal(inputs, bftc.tensors_decompress_merge_segments(result.meta,
        destination.exp_segments, destination.sm_segments).entries)
