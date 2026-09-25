#!/usr/bin/env python3
"""Summarize completed cases without averaging run-level percentiles."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import validate_matrix_manifest, workspace_path, write_csv, write_json


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (index - lo) * (values[hi] - values[lo])


def json_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    validate_matrix_manifest(manifest)
    summaries = []
    for case in manifest["cases"]:
        directory = root / "cases" / case["case_id"]
        state = directory / "status.json"
        if not state.exists() or json.loads(state.read_text())["status"] != "complete":
            continue
        if case["kind"] == "e2e":
            records = json_lines(directory / "requests.jsonl")
            with (directory / "runs.csv").open(newline="", encoding="utf-8") as handle:
                windows = list(csv.DictReader(handle))
            phases = defaultdict(list)
            for row in records:
                phases[row["phase"]].append(row)
            for phase, rows in phases.items():
                result = {"case_id": case["case_id"], "kind": "e2e", "phase": phase,
                          "request_count": len(rows), "failed_requests": sum(not row["ok"] for row in rows)}
                for metric in ("ttft_ms", "visible_ttft_ms", "tpot_ms", "latency_ms"):
                    values = [row[metric] for row in rows if row["ok"] and row.get(metric) is not None]
                    result[metric + "_n"] = len(values)
                    for q in (50, 95, 99):
                        result[f"{metric}_p{q}"] = quantile(values, q / 100) if q != 99 or len(values) >= 1000 else None
                committed = [row for row in windows if row["phase"] == phase
                             and row.get("storage_metric_scope") != "continuous_progress"]
                for metric in ("gpu_prefix_queried_tokens_delta", "gpu_prefix_hit_tokens_delta",
                               "connector_prefix_queried_tokens_delta", "connector_prefix_hit_tokens_delta",
                               "lookup_requested_tokens_delta", "lookup_l1_hit_tokens_delta", "lookup_l2_hit_tokens_delta"):
                    values = [row.get(metric) for row in committed]
                    result[metric] = sum(float(value) for value in values) if values and all(value not in (None, "") for value in values) else None
                for prefix in ("gpu_prefix", "connector_prefix"):
                    queries, hits = result[f"{prefix}_queried_tokens_delta"], result[f"{prefix}_hit_tokens_delta"]
                    result[f"{prefix}_hit_rate"] = hits / queries if queries and hits is not None else None
                summaries.append(result)
        else:
            rows = json_lines(directory / "runs.jsonl")
            result = {"case_id": case["case_id"], "kind": case["kind"], "rows": len(rows)}
            for metric in ("online_restore_total_ms", "store_total_ms", "split_compress_api_ms",
                           "compress_api_ms", "package_bytes", "package_total_bytes"):
                values = [row[metric] for row in rows if isinstance(row.get(metric), (int, float))]
                result[metric + "_mean"] = statistics.mean(values) if values else None
            summaries.append(result)
    (root / "summary").mkdir(exist_ok=True)
    write_csv(root / "summary" / "cases.csv", summaries)
    write_json(root / "summary" / "method.json", {
        "scope": "completed cases only; no cross-repeat/session independence assumption",
        "percentiles": "individual successful requests grouped by case and phase; never means of percentiles",
        "p99_minimum_samples": 1000,
        "inference": "descriptive statistics only; no confidence interval or significance claim",
        "cache_counters": "sum committed window deltas; continuous chat uses its final whole-window delta once. GPU, connector and LMCache lookup counters have separate denominators",
        "pairing": "use config.json; same model/input/seed/context/tier/repeat with only representation or policy changed"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    summarize(workspace_path(parser.parse_args().run_directory))
