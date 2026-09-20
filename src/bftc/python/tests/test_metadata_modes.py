from __future__ import annotations

import struct

import pytest
import torch

import bftc
from test_utils import (COMPRESSION_MODES, assert_selected_equal, make_bit_tensor,
                        make_codec, make_mixed_bit_tensors, make_scheduler)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def clone_meta(meta):
    return bftc.deserialize_compression_package_meta_binary(bftc.serialize_compression_package_meta_binary(meta))


def assert_meta_equal(left, right):
    for field in ("version", "compression_mode", "tensor_count", "original_packed_storage_bytes",
                  "exp_payload_bytes", "sm_payload_bytes", "payload_holes", "payload_alignment"):
        assert getattr(left, field) == getattr(right, field)
    assert left.codec_opts.algorithm == right.codec_opts.algorithm
    assert left.codec_opts.chunk_size == right.codec_opts.chunk_size
    fields = ("tensor_index", "name", "layer_name", "precision", "source_storage_byte_offset",
              "source_storage_byte_size", "exp_storage_kind", "exp_codec_backend", "exp_codec_data_type",
              "direct_byte_fallback", "exp_logical_bytes", "exp_stored_bytes", "exp_payload_offset",
              "exp_low_level_subchunk_compressed_sizes", "sm_storage_kind", "sm_codec_backend",
              "sm_logical_bytes", "sm_stored_bytes", "sm_payload_offset", "sm_low_level_subchunk_compressed_sizes")
    assert len(left.tensors) == len(right.tensors)
    for original, copied in zip(left.tensors, right.tensors, strict=True):
        for field in fields:
            assert getattr(original, field) == getattr(copied, field), field
        for field in ("rank", "sizes", "strides", "storage_offset", "is_contiguous"):
            assert getattr(original.layout, field) == getattr(copied.layout, field), field


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("location", ["cpu", "cuda"])
@pytest.mark.parametrize("target", ["host_mmap", "device_staged"])
def test_v6_file_roundtrip_for_all_modes(tmp_path, mode, location, target):
    source = make_mixed_bit_tensors("cuda")
    # Multi-subchunk SM and EXP exercise both sidecar arrays, not just header presence.
    source["large.fp32"] = make_bit_tensor(torch.float32, 65537, "cuda")
    codec = make_codec(bftc.CodecAlgorithm.ANS)
    codec.chunk_size = 65536
    compressed = bftc.tensors_split_compress(source, codec=codec,
        compression_mode=mode, output_location=location, scheduler=make_scheduler())
    package = compressed.package
    binary = bftc.serialize_compression_package_meta_binary(package.meta)
    assert binary[:8] == b"BFTCMTA1"
    assert struct.unpack_from("<I", binary, 8)[0] == 6
    assert_meta_equal(package.meta, clone_meta(package.meta))
    filename = tmp_path / "package.bftc"
    saved = bftc.save_compression_package_to_file(package, filename, return_result=True)
    prefix = bftc.serialize_compression_package_container_prefix(package.meta)
    exact_size = len(prefix) + package.meta.exp_payload_bytes + package.meta.sm_payload_bytes
    assert exact_size == saved.file_bytes == filename.stat().st_size
    # Prefix is sufficient for size arithmetic, not for a backing-storage validation API.
    with pytest.raises(ValueError, match="backing storage"):
        bftc.compression_package_container_declared_size(torch.frombuffer(bytearray(prefix), dtype=torch.uint8))
    loaded = bftc.load_compression_package_from_file(filename, target=target)
    assert_meta_equal(package.meta, loaded.meta)
    restored = bftc.tensors_decompress_merge(loaded)
    assert_selected_equal(source, restored.entries)
    subset = {"layer4.bits": source["layer4.bits"], "large.fp32": source["large.fp32"]}
    selected = bftc.tensors_decompress_merge(loaded,
        selection={"tensor_names": list(subset), "decompress_all": False})
    assert_selected_equal(subset, selected.entries)


@pytest.fixture
def both_package():
    return bftc.tensors_split_compress({"x": make_bit_tensor(torch.float32, 65537, "cuda")},
        codec=make_codec(bftc.CodecAlgorithm.ANS), compression_mode="both").package


@pytest.mark.parametrize("offset,value,message", [
    (8, 5, "version"),   # Binary schema version.
    (16, 5, "version"),  # Package metadata version.
    (20, 99, "compression_mode"),
])
def test_binary_metadata_rejects_old_versions_and_invalid_mode(both_package, offset, value, message):
    binary = bytearray(bftc.serialize_compression_package_meta_binary(both_package.meta))
    struct.pack_into("<I", binary, offset, value)
    with pytest.raises(ValueError, match=message):
        bftc.deserialize_compression_package_meta_binary(binary)


@pytest.mark.parametrize("corruption", ["sm_sidecar", "exp_sidecar", "storage_kind", "codec_type", "fallback", "sm_range"])
def test_invalid_descriptor_is_rejected_before_codec_launch(both_package, corruption):
    meta = clone_meta(both_package.meta)
    descriptors = list(meta.tensors)
    descriptor = descriptors[0]
    if corruption == "sm_sidecar":
        descriptor.sm_low_level_subchunk_compressed_sizes = []
    elif corruption == "exp_sidecar":
        descriptor.exp_low_level_subchunk_compressed_sizes = [0]
    elif corruption == "storage_kind":
        descriptor.sm_storage_kind = bftc.StoredPartKind.RAW
    elif corruption == "codec_type":
        descriptor.exp_codec_data_type = bftc.DataType.FLOAT16
    elif corruption == "fallback":
        descriptor.direct_byte_fallback = True
    else:
        descriptor.sm_payload_offset = meta.sm_payload_bytes + 8
    meta.tensors = descriptors  # pybind's STL getter may return value copies.
    with pytest.raises(ValueError):
        bftc.serialize_compression_package_meta_binary(meta)
    invalid = bftc.CompressionPackage()
    invalid.meta = meta
    invalid.exp_payload = both_package.exp_payload
    invalid.sm_payload = both_package.sm_payload
    with pytest.raises(ValueError):
        bftc.tensors_decompress_merge(invalid)


def test_binary_metadata_rejects_truncation_and_trailing_bytes(both_package):
    binary = bftc.serialize_compression_package_meta_binary(both_package.meta)
    for damaged in (binary[:0], binary[:7], binary[:-1], binary + b"\x00"):
        with pytest.raises(ValueError):
            bftc.deserialize_compression_package_meta_binary(damaged)
