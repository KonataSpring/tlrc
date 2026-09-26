"""Signed quantized values use raw or direct representations without casting."""
import pytest
import torch

import tlrc
from test_scalar_tensors import none_scalar_meta
from test_utils import assert_selected_equal


def test_int8_metadata_and_split_domain():
    assert int(tlrc.TensorPrecision.INT8) == 5
    meta = none_scalar_meta()
    desc = meta.tensors[0]
    desc.precision = tlrc.TensorPrecision.INT8
    desc.source_storage_byte_size = 1
    desc.exp_logical_bytes = desc.exp_stored_bytes = 1
    meta.tensors = [desc]
    meta.original_packed_storage_bytes = meta.exp_payload_bytes = 1
    restored = tlrc.deserialize_tlr_package_meta_binary(
        tlrc.serialize_tlr_package_meta_binary(meta))
    assert restored.tensors[0].precision == tlrc.TensorPrecision.INT8
    for mode in (tlrc.CompressionMode.EXP, tlrc.CompressionMode.SM,
                 tlrc.CompressionMode.BOTH):
        meta.compression_mode = mode
        with pytest.raises((ValueError, RuntimeError), match="INT8"):
            tlrc.serialize_tlr_package_meta_binary(meta)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["none", "direct"])
def test_int8_signed_layouts_and_segmented_restore(mode):
    bits = torch.arange(-128, 128, dtype=torch.int16, device="cuda").to(torch.int8)
    source = {"values": bits, "offset": bits[7:80], "strided": bits[3:90:3],
              "scalar": bits[9], "empty": bits[:0]}
    package = tlrc.encode(source, compression_mode=mode, output_location="cpu").package
    metadata = tlrc.deserialize_tlr_package_meta_binary(
        tlrc.serialize_tlr_package_meta_binary(package.meta))
    assert all(d.precision == tlrc.TensorPrecision.INT8 for d in metadata.tensors)
    segmented = tlrc.TlrPackage(
        metadata, exp_segments=[tlrc.PayloadSegment(package.exp_payload, 0)],
        sm_segments=[])
    restored = tlrc.decode(segmented)
    assert_selected_equal(source, restored.entries)
    selected = tlrc.decode(segmented, selection={"tensor_names": ["scalar"]})
    assert_selected_equal({"scalar": source["scalar"]}, selected.entries)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["exp", "sm", "both"])
def test_int8_rejects_floating_representations(mode):
    with pytest.raises((ValueError, RuntimeError), match="INT8"):
        tlrc.encode({"q": torch.ones(16, dtype=torch.int8, device="cuda")},
                    compression_mode=mode)
