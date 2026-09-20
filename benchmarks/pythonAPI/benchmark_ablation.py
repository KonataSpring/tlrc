#!/usr/bin/env python3
"""Codec ablation on existing real-data slices; never generates KV or runs inference."""
from __future__ import annotations

import argparse

from benchmark_codec_common import (
    add_run_arguments, run_codec_cases, validate_run_arguments,
)
from benchmark_snapshots import read_snapshot

ALGORITHMS = ("ans", "bitcomp", "cascaded", "gdeflate", "deflate", "lz4", "snappy", "zstd")




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", nargs="+", required=True,
                        help="Existing safetensors files; never runs inference")
    parser.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[16384, 32768, 65536])
    add_run_arguments(parser, iters=5, warmup=1)
    args = parser.parse_args()
    validate_run_arguments(parser, args)
    if args.max_bytes < 1 or any(size < 1 for size in args.chunk_sizes):
        parser.error("Byte limit and codec chunk sizes must be positive")

    def build_corpora():
        tensors, description = read_snapshot(args.snapshots, args.max_bytes)
        return [("native", tensors)], description

    configs = [(mode, "ans", 65536) for mode in args.modes]
    configs += [("exp", algorithm, 65536) for algorithm in args.algorithms]
    configs += [("exp", "ans", chunk) for chunk in args.chunk_sizes]
    return run_codec_cases(
        args, build_corpora=build_corpora, configs=configs,
        scope="codec-only sampled snapshot", performance_representative=True)


if __name__ == "__main__":
    raise SystemExit(main())
