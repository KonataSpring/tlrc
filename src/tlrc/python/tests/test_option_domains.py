"""Option-domain boundaries and stable v6 representation, not performance tests."""
import pytest
import torch

import tlrc
from tlrc._options import enum_value, normalize_package_load_target
from tlrc.integrations.lmcache.options import _make_options


@pytest.mark.parametrize("enum_type", [
    tlrc.CompressionMode, tlrc.ExecutionMode, tlrc.CodecAlgorithm,
    tlrc.DataType, tlrc.BatchedCodecBackend, tlrc.BitcompAlgorithm,
    tlrc.DeflateAlgorithm,
])
def test_enum_parser_only_accepts_members(enum_type):
    for name, member in enum_type.__members__.items():
        assert enum_value(enum_type, name.lower()) == member
        assert enum_value(enum_type, member) == member
    for invalid in ("name", "value", "__members__", "unknown", enum_type(999), 0):
        with pytest.raises(ValueError):
            enum_value(enum_type, invalid)


def test_reserved_values_and_adapter_attributes_rejected():
    assert not hasattr(tlrc.BatchedCodecBackend, "HIGH_LEVEL")
    assert int(tlrc.BatchedCodecBackend.LOW_LEVEL.value) == 1
    assert not hasattr(tlrc.ExecutionMode, "SINGLE_STREAM")
    assert not hasattr(tlrc.SchedulerOptions(), "max_concurrent_streams")
    with pytest.raises(ValueError):
        enum_value(tlrc.ExecutionMode, tlrc.ExecutionMode(1))
    with pytest.raises(ValueError):
        enum_value(tlrc.BatchedCodecBackend, tlrc.BatchedCodecBackend(0))
    with pytest.raises(ValueError):
        _make_options({"gpu": 0, "compression_mode": "name"})
    with pytest.raises(ValueError):
        normalize_package_load_target(tlrc.PackageLoadTarget(999))


def test_adapter_uses_native_window_domain():
    windows = tlrc.SchedulerOptions.supported_input_staging_window_bytes
    assert windows == tuple(size << 20 for size in (64, 128, 256, 512))
    for window in windows:
        opts = _make_options({"gpu": 0, "input_staging_window_bytes": window})
        assert opts.scheduler.input_staging_window_bytes == window
    for invalid in (0, 96 << 20, True, float(128 << 20)):
        with pytest.raises(ValueError, match="window"):
            _make_options({"gpu": 0, "input_staging_window_bytes": invalid})


def test_discrete_codec_options_are_typed():
    opts = tlrc.CodecOptions()
    assert opts.bitcomp_algorithm == tlrc.BitcompAlgorithm.DEFAULT
    assert opts.deflate_algorithm == tlrc.DeflateAlgorithm.LOW_COMPRESSION
    assert opts.gdeflate_algorithm == tlrc.DeflateAlgorithm.LOW_COMPRESSION
    for field in ("bitcomp_algorithm", "deflate_algorithm", "gdeflate_algorithm"):
        with pytest.raises(TypeError):
            setattr(opts, field, 1)
    from tlrc.integrations.lmcache.package import _codec_opts_signature
    assert _codec_opts_signature(opts)[7:10] == ("0", "1", "1")


@pytest.mark.parametrize("field,value", [
    ("decompress_backend", "cpu"), ("decompress_backend", "hybrid"),
    ("ans_scheme", tlrc.ANSCompressionType(999)),
    ("bitcomp_algorithm", tlrc.BitcompAlgorithm(2)),
    ("deflate_algorithm", tlrc.DeflateAlgorithm(6)),
    ("gdeflate_algorithm", tlrc.DeflateAlgorithm(-1)),
])
def test_invalid_options_rejected_by_metadata_validation(field, value):
    meta = tlrc.TlrPackageMeta()
    opts = meta.codec_opts
    setattr(opts, field, value)
    meta.codec_opts = opts
    with pytest.raises((ValueError, RuntimeError), match=field):
        tlrc.serialize_tlr_package_meta_binary(meta)


@pytest.mark.parametrize("size", [512, 2048, 8192])
def test_cascaded_internal_chunk_is_not_a_tunable_option(size):
    meta = tlrc.TlrPackageMeta()
    opts = meta.codec_opts
    opts.algorithm = tlrc.CodecAlgorithm.CASCADED
    opts.cascaded_internal_chunk_bytes = size
    meta.codec_opts = opts
    with pytest.raises((ValueError, RuntimeError), match="cascaded_internal_chunk_bytes.*4096"):
        tlrc.serialize_tlr_package_meta_binary(meta)


@pytest.mark.cuda
@pytest.mark.parametrize("algorithm", [tlrc.CodecAlgorithm.DEFLATE, tlrc.CodecAlgorithm.GDEFLATE,
                                       tlrc.CodecAlgorithm.ZSTD])
def test_expanded_chunk_capability_without_large_allocation(algorithm):
    import torch
    from test_utils import assert_selected_equal
    source = {"x": torch.arange(131089, device="cuda", dtype=torch.float32)}
    opts = tlrc.CodecOptions()
    opts.algorithm = algorithm
    # Zstd's configured size crosses the former 16 MiB cap; the actual tensor
    # is small. Deflate/Gdeflate exercise multiple chunks larger than 64 KiB.
    opts.chunk_size = 32 << 20 if algorithm == tlrc.CodecAlgorithm.ZSTD else 128 << 10
    result = tlrc.encode(source, codec=opts, compression_mode="direct")
    assert_selected_equal(source, tlrc.decode(result.package).entries)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["none", "exp"])
def test_loaded_library_properties_in_reports(mode):
    import torch
    result = tlrc.encode({"x": torch.ones(16, device="cuda")},
                                       compression_mode=mode, generate_report=True)
    restored = tlrc.decode(result.package, generate_report=True)
    for report in (result.report, restored.report):
        info = report.codec_runtime_info
        if mode == "none":
            assert info.nvcomp_version == info.nvcomp_cudart_version == 0
        else:
            assert info.nvcomp_version == 5300
            assert info.nvcomp_cudart_version >= 13000


@pytest.mark.cuda
@pytest.mark.parametrize("algorithm,field,value", [
    (tlrc.CodecAlgorithm.BITCOMP, "bitcomp_algorithm", tlrc.BitcompAlgorithm.SPARSE),
    (tlrc.CodecAlgorithm.DEFLATE, "deflate_algorithm", tlrc.DeflateAlgorithm.LOW_COMPRESSION),
    (tlrc.CodecAlgorithm.GDEFLATE, "gdeflate_algorithm", tlrc.DeflateAlgorithm.LOW_COMPRESSION),
])
def test_typed_codec_option_bit_exact_roundtrip(algorithm, field, value):
    from test_utils import assert_selected_equal, make_mixed_bit_tensors, rebuild_package_with_binary_meta
    source = make_mixed_bit_tensors("cuda")
    opts = tlrc.CodecOptions()
    opts.algorithm = algorithm
    setattr(opts, field, value)
    compressed = tlrc.encode(source, codec=opts, compression_mode="both")
    package = rebuild_package_with_binary_meta(compressed.package)
    restored = tlrc.decode(package)
    assert_selected_equal(source, restored.entries)


@pytest.mark.cuda
@pytest.mark.parametrize("field,value", [
    ("checksum_mode", tlrc.ChecksumPolicy.COMPUTE_AND_VERIFY),
    ("bitstream_mode", tlrc.BitstreamKind.RAW),
])
def test_unimplemented_codec_features_are_rejected(field, value):
    codec = tlrc.CodecOptions()
    setattr(codec, field, value)
    with pytest.raises((ValueError, RuntimeError), match="LOW_LEVEL"):
        tlrc.encode({"x": torch.zeros(4, device="cuda")}, codec=codec)


@pytest.mark.cuda
@pytest.mark.parametrize("field,value", [
    ("batched_codec_backend", tlrc.BatchedCodecBackend(0)),
    ("execution_mode", tlrc.ExecutionMode(1)),
])
def test_reserved_scheduler_values_rejected_before_execution(field, value):
    scheduler = tlrc.SchedulerOptions()
    setattr(scheduler, field, value)
    with pytest.raises((ValueError, RuntimeError), match="backend|execution_mode"):
        tlrc.encode({"x": torch.zeros(4, device="cuda")}, scheduler=scheduler)
