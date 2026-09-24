"""CLI IDs are converted to typed library options without changing result IDs."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import tlrc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_common as cm


@pytest.mark.parametrize("algorithm,field,value,enum_type", [
    (tlrc.CodecAlgorithm.BITCOMP, "bitcomp_algorithm", 1, tlrc.BitcompAlgorithm),
    (tlrc.CodecAlgorithm.DEFLATE, "deflate_algorithm", 3, tlrc.DeflateAlgorithm),
    (tlrc.CodecAlgorithm.GDEFLATE, "gdeflate_algorithm", 5, tlrc.DeflateAlgorithm),
])
def test_cli_option_conversion_preserves_serialized_ids(algorithm, field, value, enum_type):
    args = SimpleNamespace(**dict.fromkeys([
        "chunk_size", "checksum_mode", "bitstream_mode", "ans_scheme",
        "bitcomp_algorithm", "deflate_algorithm", "gdeflate_algorithm",
        "cascaded_internal_chunk_bytes", "cascaded_rles", "cascaded_deltas",
        "cascaded_use_bp", "decompress_backend", "sort_before_hw_decompress",
    ]))
    setattr(args, field, value)
    opts = cm.codec_for_algorithm(algorithm, args)
    assert isinstance(getattr(opts, field), enum_type)
    assert cm.codec_options_to_dict(opts)[field] == value
    stem = cm.file_stem_for_codec(opts, tlrc.SchedulerOptions())
    assert f"{algorithm.name.lower()}-{value}" in stem


@pytest.mark.parametrize("parser,enum_type", [
    (cm.bitcomp_algorithm_int, tlrc.BitcompAlgorithm),
    (cm.deflate_algorithm_int, tlrc.DeflateAlgorithm),
    (cm.gdeflate_algorithm_int, tlrc.DeflateAlgorithm),
])
def test_cli_id_whitelist_matches_core(parser, enum_type):
    for member in enum_type.__members__.values():
        assert parser(str(int(member))) == int(member)
    for invalid in ("-1", "99"):
        with pytest.raises(argparse.ArgumentTypeError):
            parser(invalid)


def test_cli_does_not_advertise_unimplemented_backends():
    assert "cpu" not in cm.DECOMPRESS_BACKEND_CHOICES
    assert "hybrid" not in cm.DECOMPRESS_BACKEND_CHOICES


def test_cascaded_cli_only_accepts_effective_fixed_size():
    assert cm.cascaded_internal_chunk_bytes_int("4096") == 4096
    with pytest.raises(argparse.ArgumentTypeError, match="4096"):
        cm.cascaded_internal_chunk_bytes_int("2048")


def test_runtime_report_uses_current_fields():
    info = tlrc.CodecRuntimeInfo()
    info.nvcomp_version = 5300
    info.nvcomp_cudart_version = 13030
    result = cm.codec_runtime_info_to_dict(info)
    assert result["nvcomp_version"] == 5300
    assert result["nvcomp_cudart_version"] == 13030
    assert "used_fallback" not in result
