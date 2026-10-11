#!/usr/bin/env python3
"""Codec and execution-mode ablation on existing real-data slices; no inference."""
from __future__ import annotations

import argparse

from benchmark_codec_common import (
    CodecCase, add_run_arguments, run_codec_cases, validate_run_arguments,
)
from benchmark_snapshots import read_snapshot

ALGORITHMS = ("ans", "bitcomp", "cascaded", "gdeflate", "deflate", "lz4", "snappy", "zstd")


def build_cases(modes: list[str], algorithms: list[str], chunk_sizes: list[int]) -> list[CodecCase]:
    configs = [CodecCase(mode, "ans", 65536) for mode in modes]
    configs += [CodecCase("exp", algorithm, 65536) for algorithm in algorithms]
    configs += [CodecCase("exp", "ans", chunk) for chunk in chunk_sizes]
    # Execution is one independent comparison, not another Cartesian sweep axis.
    configs += [CodecCase("exp", "ans", 65536, execution_mode)
                for execution_mode in ("multi_stream", "sequential")]
    return list(dict.fromkeys(configs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", nargs="+", required=True,
                        help="Existing safetensors files; never runs inference")
    parser.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--max-tensors", type=int, default=8,
                        help="Maximum original tensor groups sharing the snapshot byte limit")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[16384, 32768, 65536])
    add_run_arguments(parser, iters=5, warmup=1)
    args = parser.parse_args()
    validate_run_arguments(parser, args)
    if args.max_bytes < 1 or args.max_tensors < 1 or any(size < 1 for size in args.chunk_sizes):
        parser.error("Byte limit, tensor count and codec chunk sizes must be positive")

    def build_corpora():
        tensors, description = read_snapshot(
            args.snapshots, args.max_bytes, max_tensors=args.max_tensors)
        return [("native", tensors)], description

    return run_codec_cases(
        args, build_corpora=build_corpora,
        configs=build_cases(args.modes, args.algorithms, args.chunk_sizes),
        scope="codec-only sampled snapshot", performance_representative=True)


if __name__ == "__main__":
    raise SystemExit(main())
