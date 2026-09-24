"""Actual-size external HOST destinations and synchronous failure ownership."""
import gc
import weakref

import tlrc
import pytest
import torch

from test_utils import assert_selected_equal, make_mixed_bit_tensors

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def destination_factory(owners, *, discard=(), invalid=None):
    def allocate(meta):
        destination = tlrc.PayloadDestinations()
        destination.discarded_tensor_indices = list(discard)
        for part in ("exp", "sm"):
            sections = []
            for desc in meta.tensors:
                size = getattr(desc, f"{part}_stored_bytes")
                if not size or desc.tensor_index in discard:
                    continue
                data = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                owners.append(data)
                sections.append(tlrc.PayloadSegment(data, getattr(desc, f"{part}_payload_offset")))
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
    result = tlrc.encode(
        inputs, destination_allocator=destination_factory(owners, discard=(1,)), output_location="cpu",
        compression_mode=mode, generate_report=reports)
    if reports:
        assert result.report.batch_planner.assembly_device_copy_bytes == 0
        assert result.report.batch_planner.assembly_required_additional_bytes == 0
        assert result.report.batch_planner.output_d2h_bytes > 0
    else:
        assert result.report is None
    expected = {name: tensor for index, (name, tensor) in enumerate(inputs.items()) if index != 1}
    restored = tlrc.decode(result.package,
        selection={"tensor_names": list(expected), "decompress_all": False})
    assert_selected_equal(expected, restored.entries)
    with pytest.raises((ValueError, RuntimeError), match="discarded"):
        tlrc.decode(result.package)


@pytest.mark.parametrize("invalid", ["missing", "duplicate_discard", "device", "callback"])
def test_host_sink_error_and_subsequent_success(invalid):
    inputs = {"a": torch.zeros(33, dtype=torch.bfloat16, device="cuda")}
    with pytest.raises((ValueError, RuntimeError)):
        tlrc.encode(inputs, destination_allocator=destination_factory([], invalid=invalid), output_location="cpu")
    owners = []
    result = tlrc.encode(inputs, destination_allocator=destination_factory(owners), output_location="cpu")
    assert_selected_equal(inputs, tlrc.decode(result.package).entries)


def test_destination_owners_live_with_package():
    source = {"a": torch.ones(257, device="cuda")}
    owners = []
    result = tlrc.encode(source, output_location="cpu",
        destination_allocator=destination_factory(owners))
    refs = [weakref.ref(value) for value in owners if isinstance(value, torch.Tensor)]
    pointers = [part.buffer.data_ptr() for part in result.package.exp_segments]
    assert pointers == [owners[0].data_ptr()]
    owners.clear()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert_selected_equal(source, tlrc.decode(result.package).entries)
    del result
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_all_discarded_package_is_explicit_and_cannot_overwrite_file(tmp_path):
    source = {"a": torch.ones(257, device="cuda"), "empty": torch.empty(0, device="cuda")}
    result = tlrc.encode(source, output_location="cpu",
        destination_allocator=destination_factory([], discard=(0, 1)))
    package = result.package
    assert package.exp_segments == [] and package.sm_segments == []
    assert package.discarded_tensor_indices == [0, 1]
    for name in source:
        with pytest.raises((ValueError, RuntimeError), match="discarded"):
            tlrc.decode(package, selection={"tensor_names": [name]})
    path = tmp_path / "existing.tlr"
    path.write_bytes(b"preserve")
    with pytest.raises((ValueError, RuntimeError), match="discarded"):
        tlrc.save_tlr_package_to_file(package, path)
    assert path.read_bytes() == b"preserve"


@pytest.mark.parametrize("mode,location", [("none", "cpu"), ("exp", "cuda")])
def test_destination_allocator_rejects_incompatible_request(mode, location):
    def unexpected(meta):
        pytest.fail("allocator called before request rejection")
    with pytest.raises((ValueError, RuntimeError), match="destination_allocator"):
        tlrc.encode({"a": torch.ones(17, device="cuda")},
            compression_mode=mode, output_location=location, destination_allocator=unexpected)


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_empty_segmented_package_roundtrip(mode, tmp_path):
    source = {"empty": torch.empty(0, device="cuda")}
    encoded = tlrc.encode(source, compression_mode=mode, output_location="cpu",
        destination_allocator=destination_factory([]))
    assert encoded.package.exp_segments == [] and encoded.package.sm_segments == []
    assert encoded.package.discarded_tensor_indices == []
    assert_selected_equal(source, tlrc.decode(encoded.package).entries)
    path = tmp_path / "empty.tlr"
    tlrc.save_tlr_package_to_file(encoded.package, path)
    loaded = tlrc.load_tlr_package_from_file(path, target="host_mmap")
    assert_selected_equal(source, tlrc.decode(loaded).entries)
