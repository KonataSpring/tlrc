#!/usr/bin/env python3
from __future__ import annotations

import argparse

import benchmark_lmcache_bftc_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark vLLM + LMCacheMPConnector baseline against "
            "vLLM + LMCacheMPConnector + BFTC compressed-at-rest mode."
        )
    )
    common.add_common_args(parser)
    parser.add_argument(
        "--scenarios",
        choices=["baseline", "bftc"],
        nargs="+",
        default=["baseline", "bftc"],
        help="Scenarios to run. Baseline disables BFTC; bftc enables LMCache --bftc-mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return common.run_benchmark(args, engine="vllm", scenarios=args.scenarios)


if __name__ == "__main__":
    raise SystemExit(main())
