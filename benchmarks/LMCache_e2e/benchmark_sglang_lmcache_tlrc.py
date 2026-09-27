#!/usr/bin/env python3
from __future__ import annotations

import argparse

import benchmark_lmcache_tlrc_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark SGLang + LMCache baseline against SGLang + LMCache MP "
            "TLRC compressed-at-rest mode."
        )
    )
    common.add_common_args(parser, engine="sglang")
    parser.add_argument(
        "--scenarios",
        choices=["baseline", "tlrc"],
        nargs="+",
        default=["baseline", "tlrc"],
        help="Scenarios to run. Baseline disables TLRC; tlrc enables LMCache MP --tlrc-mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return common.run_benchmark(args, engine="sglang", scenarios=args.scenarios)


if __name__ == "__main__":
    raise SystemExit(main())
