#!/usr/bin/env python3
"""Bit-exact dtype support checks; no model loading or inference."""
from __future__ import annotations

import argparse

import torch

from benchmark_codec_common import add_run_arguments, run_codec_cases, validate_run_arguments

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
          "e4m3fn": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def bit_pattern_inputs(dtype: torch.dtype, seed: int) -> dict[str, torch.Tensor]:
    # Exhaust all 8/16-bit encodings, including NaNs and signed zero. FP32 adds
    # selected IEEE edge encodings to a reproducible bit-pattern sample.
    width = torch.empty((), dtype=dtype).element_size()
    generator = torch.Generator().manual_seed(seed)
    if width == 1:
        raw = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    elif width == 2:
        raw = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.uint8)
    else:
        edges = torch.tensor([0, -2147483648, 1, 0x007fffff, 0x00800000,
                              0x7f7fffff, 0x7f800000, -8388608, 0x7fc00001], dtype=torch.int32)
        raw = torch.cat((edges, torch.randint(-2147483648, 2147483647, (65536,),
                                             generator=generator, dtype=torch.int32))).view(torch.uint8)
    values = raw.view(dtype)
    # Tail cases exercise cluster padding; they are not throughput workloads.
    return {"all_patterns": values, **{f"tail_{n}": values[:n].clone() for n in (1, 2, 7, 8, 9, 31)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    add_run_arguments(parser, iters=1, warmup=0)
    args = parser.parse_args()
    validate_run_arguments(parser, args)

    def build_corpora():
        return [(name, bit_pattern_inputs(DTYPES[name], args.seed))
                for name in dict.fromkeys(args.dtypes)], {}

    return run_codec_cases(
        args, build_corpora=build_corpora,
        configs=[(mode, "ans", 65536) for mode in args.modes],
        scope="dtype correctness", performance_representative=False)


if __name__ == "__main__":
    raise SystemExit(main())
