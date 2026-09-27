"""Codec options only; LMCache owns batching, storage and host transfers."""
from dataclasses import dataclass
from typing import Any

import tlrc
from tlrc._options import enum_value


@dataclass(frozen=True)
class CodecConfig:
    compression_mode: Any
    codec: Any


def parse_options(options: dict[str, object]) -> CodecConfig:
    allowed = {"compression_mode", "algorithm", "codec_chunk_size"}
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"Unsupported TLRC codec options: {sorted(unknown)}")
    mode = enum_value(tlrc.CompressionMode, options.get("compression_mode", "exp"))
    if mode == tlrc.CompressionMode.NONE:
        raise ValueError("NONE uses LMCache's native raw path; disable tlrc_mode")
    codec = tlrc.CodecOptions()
    codec.algorithm = enum_value(tlrc.CodecAlgorithm, options.get("algorithm", "ans"))
    if "codec_chunk_size" in options:
        size = options["codec_chunk_size"]
        if type(size) is not int or size <= 0:
            raise ValueError("codec_chunk_size must be a positive integer")
        codec.chunk_size = size
    return CodecConfig(mode, codec)
