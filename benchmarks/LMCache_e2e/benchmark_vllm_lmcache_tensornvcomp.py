#!/usr/bin/env python3
from __future__ import annotations

import argparse

import benchmark_lmcache_tensornvcomp_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark vLLM + LMCacheMPConnector baseline against "
            "vLLM + LMCacheMPConnector + tensor_nvcomp compressed-at-rest mode."
        )
    )
    common.add_common_args(parser)
    parser.add_argument(
        "--scenarios",
        choices=["baseline", "tensor_nvcomp"],
        nargs="+",
        default=["baseline", "tensor_nvcomp"],
        help="Scenarios to run. Baseline disables tensor_nvcomp; tensor_nvcomp enables LMCache --tensor-nvcomp-mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return common.run_benchmark(args, engine="vllm", scenarios=args.scenarios)


if __name__ == "__main__":
    raise SystemExit(main())

