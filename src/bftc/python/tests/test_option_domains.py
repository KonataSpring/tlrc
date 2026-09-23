"""Option-domain boundaries and stable v6 representation, not performance tests."""
import pytest
import torch

import bftc
from bftc._options import enum_value, normalize_package_load_target
from bftc.integrations.lmcache.options import _make_options


@pytest.mark.parametrize("enum_type", [
    bftc.CompressionMode, bftc.ExecutionMode, bftc.CodecAlgorithm,
    bftc.DataType, bftc.BatchedCodecBackend, bftc.BitcompAlgorithm,
    bftc.DeflateAlgorithm,
])
def test_enum_parser_only_accepts_members(enum_type):
    for name, member in enum_type.__members__.items():
        assert enum_value(enum_type, name.lower()) == member
        assert enum_value(enum_type, member) == member
    for invalid in ("name", "value", "__members__", "unknown", enum_type(999), 0):
        with pytest.raises(ValueError):
            enum_value(enum_type, invalid)


def test_reserved_values_and_adapter_attributes_rejected():
    assert not hasattr(bftc.BatchedCodecBackend, "HIGH_LEVEL")
    assert int(bftc.BatchedCodecBackend.LOW_LEVEL.value) == 1
    assert not hasattr(bftc.ExecutionMode, "SINGLE_STREAM")
    assert not hasattr(bftc.SchedulerOptions(), "max_concurrent_streams")
    with pytest.raises(ValueError):
        enum_value(bftc.ExecutionMode, bftc.ExecutionMode(1))
    with pytest.raises(ValueError):
        enum_value(bftc.BatchedCodecBackend, bftc.BatchedCodecBackend(0))
    with pytest.raises(ValueError):
        _make_options({"gpu": 0, "compression_mode": "name"})
    with pytest.raises(ValueError):
        normalize_package_load_target(bftc.PackageLoadTarget(999))


def test_adapter_uses_native_window_domain():
    windows = bftc.SchedulerOptions.supported_input_staging_window_bytes
    assert windows == tuple(size << 20 for size in (64, 128, 256, 512))
    for window in windows:
        opts = _make_options({"gpu": 0, "input_staging_window_bytes": window})
        assert opts.scheduler.input_staging_window_bytes == window
    for invalid in (0, 96 << 20, True, float(128 << 20)):
        with pytest.raises(ValueError, match="window"):
            _make_options({"gpu": 0, "input_staging_window_bytes": invalid})


def test_discrete_codec_options_are_typed():
    opts = bftc.CodecOptions()
    assert opts.bitcomp_algorithm == bftc.BitcompAlgorithm.DEFAULT
    assert opts.deflate_algorithm == bftc.DeflateAlgorithm.LOW_COMPRESSION
    assert opts.gdeflate_algorithm == bftc.DeflateAlgorithm.LOW_COMPRESSION
    for field in ("bitcomp_algorithm", "deflate_algorithm", "gdeflate_algorithm"):
        with pytest.raises(TypeError):
            setattr(opts, field, 1)
    from bftc.integrations.lmcache.package import _codec_opts_signature
    assert _codec_opts_signature(opts)[7:10] == ("0", "1", "1")


@pytest.mark.parametrize("field,value", [
    ("decompress_backend", "cpu"), ("decompress_backend", "hybrid"),
    ("ans_scheme", bftc.ANSCompressionType(999)),
    ("bitcomp_algorithm", bftc.BitcompAlgorithm(2)),
    ("deflate_algorithm", bftc.DeflateAlgorithm(6)),
    ("gdeflate_algorithm", bftc.DeflateAlgorithm(-1)),
])
def test_invalid_options_rejected_by_metadata_validation(field, value):
    meta = bftc.CompressionPackageMeta()
    opts = meta.codec_opts
    setattr(opts, field, value)
    meta.codec_opts = opts
    with pytest.raises((ValueError, RuntimeError), match=field):
        bftc.serialize_compression_package_meta_binary(meta)


@pytest.mark.parametrize("size", [512, 2048, 8192])
def test_cascaded_internal_chunk_is_not_a_tunable_option(size):
    meta = bftc.CompressionPackageMeta()
    opts = meta.codec_opts
    opts.algorithm = bftc.CodecAlgorithm.CASCADED
    opts.cascaded_internal_chunk_bytes = size
    meta.codec_opts = opts
    with pytest.raises((ValueError, RuntimeError), match="cascaded_internal_chunk_bytes.*4096"):
        bftc.serialize_compression_package_meta_binary(meta)


@pytest.mark.cuda
@pytest.mark.parametrize("algorithm", [bftc.CodecAlgorithm.DEFLATE, bftc.CodecAlgorithm.GDEFLATE,
                                       bftc.CodecAlgorithm.ZSTD])
def test_expanded_chunk_capability_without_large_allocation(algorithm):
    import torch
    from test_utils import assert_selected_equal
    source = {"x": torch.arange(131089, device="cuda", dtype=torch.float32)}
    opts = bftc.CodecOptions()
    opts.algorithm = algorithm
    # Zstd's configured size crosses the former 16 MiB cap; the actual tensor
    # is small. Deflate/Gdeflate exercise multiple chunks larger than 64 KiB.
    opts.chunk_size = 32 << 20 if algorithm == bftc.CodecAlgorithm.ZSTD else 128 << 10
    result = bftc.tensors_split_compress(source, codec=opts, compression_mode="direct")
    assert_selected_equal(source, bftc.tensors_decompress_merge(result.package).entries)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["none", "exp"])
def test_loaded_library_properties_in_reports(mode):
    import torch
    result = bftc.tensors_split_compress({"x": torch.ones(16, device="cuda")},
                                       compression_mode=mode, generate_report=True)
    restored = bftc.tensors_decompress_merge(result.package, generate_report=True)
    for report in (result.report, restored.report):
        info = report.codec_runtime_info
        if mode == "none":
            assert info.nvcomp_version == info.nvcomp_cudart_version == 0
        else:
            assert info.nvcomp_version == 5300
            assert info.nvcomp_cudart_version >= 13000


@pytest.mark.cuda
@pytest.mark.parametrize("algorithm,field,value", [
    (bftc.CodecAlgorithm.BITCOMP, "bitcomp_algorithm", bftc.BitcompAlgorithm.SPARSE),
    (bftc.CodecAlgorithm.DEFLATE, "deflate_algorithm", bftc.DeflateAlgorithm.LOW_COMPRESSION),
    (bftc.CodecAlgorithm.GDEFLATE, "gdeflate_algorithm", bftc.DeflateAlgorithm.LOW_COMPRESSION),
])
def test_typed_codec_option_bit_exact_roundtrip(algorithm, field, value):
    from test_utils import assert_selected_equal, make_mixed_bit_tensors, rebuild_package_with_binary_meta
    source = make_mixed_bit_tensors("cuda")
    opts = bftc.CodecOptions()
    opts.algorithm = algorithm
    setattr(opts, field, value)
    compressed = bftc.tensors_split_compress(source, codec=opts, compression_mode="both")
    package = rebuild_package_with_binary_meta(compressed.package)
    restored = bftc.tensors_decompress_merge(package)
    assert_selected_equal(source, restored.entries)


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


@pytest.mark.cuda
@pytest.mark.parametrize("field,value", [
    ("batched_codec_backend", bftc.BatchedCodecBackend(0)),
    ("execution_mode", bftc.ExecutionMode(1)),
])
def test_reserved_scheduler_values_rejected_before_execution(field, value):
    scheduler = bftc.SchedulerOptions()
    setattr(scheduler, field, value)
    with pytest.raises((ValueError, RuntimeError), match="backend|execution_mode"):
        bftc.tensors_split_compress({"x": torch.zeros(4, device="cuda")}, scheduler=scheduler)
