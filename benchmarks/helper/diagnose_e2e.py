#!/usr/bin/env python3
"""Run E2E endpoint conditions, optionally starting at a configured model."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))
from common.experiment_utils import ROOT, workspace_path, write_json
from common.run_matrix import expand
from LMCache_e2e.lookup_metrics import DEFAULT_LOOKUP_METRICS_TIMEOUT_S, lookup_metrics_timeout


def diagnostic_config(config: dict, *, engine: str | None, gpu: int) -> dict:
    """Take one existing repeat, one chat schedule and both L1 capacity ends."""
    models = config["models"]
    if len(models) != 4 or len({model["id"] for model in models}) != 4:
        raise ValueError("The diagnostic requires four distinct configured models")
    e2e = config["e2e"]
    capacities = e2e["capacity_gib"]
    if not capacities or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or value <= 0 or not float(value).is_integer()
        for value in capacities
    ):
        raise ValueError("capacity_gib must contain positive integer GiB capacities")
    low, high = min(capacities), max(capacities)
    if low == high:
        raise ValueError("The diagnostic requires two distinct L1 capacity endpoints")
    if "round_robin" not in e2e["schedules"]:
        raise ValueError("The diagnostic selects the matrix's round_robin chat schedule")
    if engine is not None:
        e2e["engine"] = engine
    config["gpu"] = gpu
    e2e["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    e2e["capacity_gib"] = [low, high]
    e2e["run_repeats"] = 1
    e2e["schedules"] = ["round_robin"]
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default="benchmarks/configs/matrix_config.json")
    parser.add_argument("--engine", choices=("vllm", "sglang"))
    parser.add_argument("--lookup-metrics-timeout-s", type=lookup_metrics_timeout,
                        help="LMCache metrics stabilization budget; defaults to 60 seconds")
    parser.add_argument(
        "--start-model",
        help="Run this model and subsequent models in configuration order",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print all selected cases without files, GPU access or services")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.resume and not args.run_id:
        parser.error("--resume requires the original --run-id")
    run_id = args.run_id or datetime.now().strftime("e2e_diagnostic_%Y%m%d-%H%M%S")
    if (Path(run_id).name != run_id or run_id in (".", "..")
            or any(char in run_id for char in "\\/:")):
        parser.error("--run-id must be a directory name, not a path")
    try:
        config = diagnostic_config(
            json.loads(workspace_path(args.config).read_text(encoding="utf-8")),
            engine=args.engine, gpu=args.gpu)
        if args.lookup_metrics_timeout_s is not None:
            config["e2e"]["lookup_metrics_timeout_s"] = args.lookup_metrics_timeout_s
        metrics_timeout = lookup_metrics_timeout(
            config["e2e"].get("lookup_metrics_timeout_s", DEFAULT_LOOKUP_METRICS_TIMEOUT_S))
        cases = expand(config, ["e2e"], None)
    except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    conditions = Counter(
        (case["model"], case["source"], case["workload"], case["l1_size_gib"])
        for case in cases)
    if (len(cases) != 80 or len(conditions) != 40
            or any(count != 2 for count in conditions.values())
            or Counter(case["scenario"] for case in cases) != {"baseline": 40, "tlrc": 40}):
        parser.error("The E2E matrix must provide 40 conditions, each with raw and TLRC")
    selected_models = [model["id"] for model in config["models"]]
    if args.start_model is not None:
        if args.start_model not in selected_models:
            parser.error("--start-model must name a model in the configured matrix")
        selected_models = selected_models[selected_models.index(args.start_model):]
        cases = [case for case in cases if case["model"] in selected_models]
        conditions = Counter(
            (case["model"], case["source"], case["workload"], case["l1_size_gib"])
            for case in cases
        )
    summary = {
        "conditions": len(conditions), "e2e_cases": len(cases),
        "models": selected_models, "start_model": args.start_model,
        "lookup_metrics_timeout_s": metrics_timeout,
        "engine": config["e2e"]["engine"],
        "pressure": {"high_l1_gib": config["e2e"]["capacity_gib"][0],
                     "low_l1_gib": config["e2e"]["capacity_gib"][1]},
        "chat_schedule": "round_robin", "independent_repeats": 1,
        "request_concurrency_by_workload": {
            case["workload"]: case["concurrency"] for case in cases
        },
        "passes_per_case": config["e2e"]["passes"], "run_id": run_id,
    }
    if args.dry_run:
        print(json.dumps({**summary, "cases": cases}, ensure_ascii=False, indent=2))
        return 0

    # Keep input snapshots beside the ordinary result directory. The matrix
    # runner owns creating that directory, resume checks and case lifecycle.
    result_dir = ROOT / "BM_results" / run_id
    if result_dir.exists() and not args.resume:
        parser.error("Run directory exists; select a new --run-id or use --resume")
    if args.resume and not (result_dir / "manifest.json").is_file():
        parser.error("No matrix manifest exists for the requested --resume")
    config_path = ROOT / "BM_results" / f"{run_id}.diagnostic.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            parser.error("Diagnostic settings differ from the saved snapshot; use a new --run-id")
    else:
        write_json(config_path, config)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    command = [sys.executable, str(BENCHMARKS / "common/run_matrix.py"),
               "--config", str(config_path), "--groups", "e2e",
               "--gpu", str(args.gpu), "--python", args.python, "--run-id", run_id]
    if args.start_model is not None:
        command.extend(["--models", *selected_models])
    if args.resume:
        command.append("--resume")
    if args.continue_on_error:
        command.append("--continue-on-error")
    os.chdir(ROOT)
    # Hand lifecycle, signal handling, monitoring and failure checks to the
    # existing runner instead of maintaining another serving implementation.
    os.execv(sys.executable, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
