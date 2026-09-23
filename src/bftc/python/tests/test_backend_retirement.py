import struct
import pytest
import torch
import bftc
from test_scalar_tensors import none_scalar_meta
from bftc.integrations.lmcache.codec import create_bftc_blob_codec


def test_retired_backend_is_not_exported_or_accepted_by_adapter():
    assert not hasattr(bftc.BatchedCodecBackend, "HIGH_LEVEL")
    assert int(bftc.BatchedCodecBackend.LOW_LEVEL.value) == 1
    with pytest.raises(ValueError, match="BatchedCodecBackend"):
        create_bftc_blob_codec({"batched_codec_backend": "high_level"})


def test_retired_backend_metadata_is_rejected():
    meta = none_scalar_meta()
    descs = list(meta.tensors)
    descs[0].exp_codec_backend = bftc.BatchedCodecBackend(0)
    meta.tensors = descs
    with pytest.raises((ValueError, RuntimeError), match="backend"):
        bftc.serialize_compression_package_meta_binary(meta)


@pytest.mark.cuda
def test_retired_backend_request_rejected_before_execution():
    scheduler = bftc.SchedulerOptions()
    scheduler.batched_codec_backend = bftc.BatchedCodecBackend(0)
    with pytest.raises((ValueError, RuntimeError), match="backend"):
        bftc.tensors_split_compress({"x": torch.zeros(4, device="cuda")}, scheduler=scheduler)


def test_retired_backend_binary_reader_rejects_value_zero():
    binary = bytearray(bftc.serialize_compression_package_meta_binary(none_scalar_meta()))
    # Metadata v6: 168-byte fixed prefix, EXP backend at descriptor offset 196.
    offset = 168 + 196
    assert struct.unpack_from("<I", binary, offset)[0] == 1
    struct.pack_into("<I", binary, offset, 0)
    with pytest.raises((ValueError, RuntimeError), match="backend"):
        bftc.deserialize_compression_package_meta_binary(bytes(binary))


@pytest.mark.cuda
@pytest.mark.parametrize("field,value", [
    ("checksum_mode", bftc.ChecksumPolicy.COMPUTE_AND_VERIFY),
    ("bitstream_mode", bftc.BitstreamKind.RAW),
])
def test_unimplemented_codec_features_are_rejected(field, value):
    codec = bftc.CodecOptions()
    setattr(codec, field, value)
    with pytest.raises((ValueError, RuntimeError), match="LOW_LEVEL"):
        bftc.tensors_split_compress({"x": torch.zeros(4, device="cuda")}, codec=codec)
