#!/usr/bin/env python3
"""Summarize cases and audit paired E2E inputs, capacity and generated work."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import (
    case_id, validate_completion_receipt, validate_matrix_manifest, workspace_path, write_csv, write_json,
)
from LMCache_e2e.validity import normalize_kv_capacity
from LMCache_e2e.recovery_coverage import summarize_recovery_coverage


_REQUEST_ID_FIELDS = ("token_pair_label", "phase", "iteration", "request_index", "prompt_id")
_INPUT_FIELDS = ("input_tokens", "input_trace_sha256", "request_sha256",
                 "server_token_sha256", "request_body_sha256")


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def scenario_artifacts(directory: Path, scenario: str, records: list[dict], filename: str) -> dict:
    labels = {row["token_pair_label"] for row in records}
    if not labels:
        labels = {path.parent.parent.name for path in directory.glob(f"*/{scenario}/{filename}")}
    return {label: read_json(directory / label / scenario / filename) for label in sorted(labels)}


def measurement_validity(reports: dict) -> dict:
    """Completion receipts cannot certify background/runtime health."""
    invalid = any(report and (report.get("valid") is False
                              or report.get("measurement_runtime_error_count", 0) > 0)
                  for report in reports.values())
    verified = bool(reports) and all(report and report.get("schema_version") == 1
                                    and report.get("valid") is True
                                    and report.get("measurement_runtime_error_count") == 0
                                    for report in reports.values())
    return {"status": "invalid" if invalid else "valid" if verified else "unverified",
            "measurement_runtime_error_count": sum(
                report.get("measurement_runtime_error_count", 0)
                for report in reports.values() if report),
            "reports": reports}


def output_integrity(directory: Path, case: dict, identity: dict, status: str) -> dict:
    if status != "complete" or not (directory / "completion.json").is_file():
        return {"status": "unverified", "artifacts_present": False, "reason": "No sealed complete output receipt"}
    try:
        validate_completion_receipt(directory, case, identity)
    except OSError as error:
        return {"status": "invalid", "artifacts_present": False, "reason": str(error)}
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "artifacts_present": True, "reason": str(error)}
    return {"status": "valid", "artifacts_present": True}


def observed_committed_wall_ms(windows: list[dict] | None) -> float | None:
    """Count each committed window once, not every cumulative progress row."""
    if not windows or any(row.get("storage_metric_scope") not in (
            "quiescent_pass", "continuous_progress", "continuous_final") for row in windows):
        return None
    committed = [row for row in windows if row["storage_metric_scope"] != "continuous_progress"]
    if not committed:
        return None
    try:
        values = [float(row["committed_wall_ms"]) for row in committed]
    except (KeyError, TypeError, ValueError):
        return None
    return sum(values) if all(math.isfinite(value) and value >= 0 for value in values) else None


def indexed_requests(rows: list[dict]) -> tuple[dict[tuple, dict], list[list]]:
    indexed = {}
    duplicates = []
    for row in rows:
        identity = tuple(row.get(key) for key in _REQUEST_ID_FIELDS)
        if identity in indexed:
            duplicates.append(list(identity))
        indexed[identity] = row
    return indexed, duplicates


def pair_e2e_cases(cases: list[dict]) -> list[dict]:
    """Match all configured conditions; differences stay visible, not averaged away."""
    groups = defaultdict(list)
    for item in cases:
        config = {key: value for key, value in item["config"].items()
                  if key not in ("case_id", "groups", "scenario")}
        groups[json.dumps(config, sort_keys=True)].append(item)
    pairs = []
    for encoded, members in groups.items():
        config = json.loads(encoded)
        by_scenario = {name: [item for item in members if item["config"]["scenario"] == name]
                       for name in ("baseline", "tlrc")}
        result = {"pair_id": case_id(config), "config": config,
                  "baseline_case_ids": [item["config"]["case_id"] for item in by_scenario["baseline"]],
                  "tlrc_case_ids": [item["config"]["case_id"] for item in by_scenario["tlrc"]],
                  "status": "incomplete", "reasons": []}
        pairs.append(result)
        if any(len(items) != 1 for items in by_scenario.values()):
            result["reasons"].append("Exactly one baseline and one TLRC case are required")
            if any(len(items) > 1 for items in by_scenario.values()):
                result["status"] = "invalid"
            continue
        baseline, tlrc = (by_scenario[name][0] for name in ("baseline", "tlrc"))
        result["case_status"] = {name: item["status"] for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        result["validity"] = {name: item["validity"] for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        result["output_integrity"] = {name: item["output_integrity"]
                                      for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        result["recovery_coverage"] = {
            name: item.get("recovery_coverage", summarize_recovery_coverage({}))
            for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        result["request_store_completion"] = {
            name: item.get("store_completion", {})
            for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        observed = {name: observed_committed_wall_ms(item.get("windows"))
                    if item["output_integrity"].get("artifacts_present", True) else None
                    for name, item in (("baseline", baseline), ("tlrc", tlrc))}
        result["observed_committed_wall_ms"] = observed
        result["observed_wall_speedup"] = (observed["baseline"] / observed["tlrc"]
                                          if observed["baseline"] is not None and observed["tlrc"] else None)
        left, left_duplicates = indexed_requests(baseline["records"])
        right, right_duplicates = indexed_requests(tlrc["records"])
        matched = left.keys() & right.keys()
        missing_requests = {"baseline_only": [list(key) for key in sorted(left.keys() - right.keys(), key=str)],
                            "tlrc_only": [list(key) for key in sorted(right.keys() - left.keys(), key=str)]}
        invalid_identities = [list(key) for key in left.keys() | right.keys() if None in key]
        result["requests"] = {"baseline_count": len(baseline["records"]), "tlrc_count": len(tlrc["records"]),
                              "matched_count": len(matched), "missing": missing_requests,
                              "invalid_identities": invalid_identities,
                              "duplicate_identities": {"baseline": left_duplicates, "tlrc": right_duplicates}}
        input_differences = []
        input_missing = []
        output_differences = []
        output_missing = []
        for key in sorted(matched, key=lambda value: json.dumps(value)):
            for field in _INPUT_FIELDS:
                first, second = left[key].get(field), right[key].get(field)
                if first in (None, "") or second in (None, ""):
                    input_missing.append({"request": list(key), "field": field})
                elif first != second:
                    input_differences.append({"request": list(key), "field": field,
                                              "baseline": first, "tlrc": second})
            for field in ("output_tokens", "finish_reason"):
                first, second = left[key].get(field), right[key].get(field)
                if first is None or second is None:
                    output_missing.append({"request": list(key), "field": field})
                elif first != second:
                    output_differences.append({"request": list(key), "field": field,
                                               "baseline": first, "tlrc": second})
        result["inputs"] = {"differences": input_differences, "missing_fields": input_missing,
                            "status": "different" if input_differences else "unverified"
                                      if input_missing or not matched or any(missing_requests.values()) else "matching"}
        output = {"differences": output_differences, "missing_fields": output_missing}
        for name, item in (("baseline", baseline), ("tlrc", tlrc)):
            rows = item["records"]
            complete_counts = all(type(row.get("output_tokens")) is int and row["output_tokens"] >= 0 for row in rows)
            output[name] = {"output_tokens_total": sum(row["output_tokens"] for row in rows) if complete_counts else None,
                            "missing_or_invalid_output_counts": sum(
                                type(row.get("output_tokens")) is not int or row["output_tokens"] < 0 for row in rows),
                            "finish_reasons": dict(Counter(row.get("finish_reason") or "unavailable" for row in rows)),
                            "completion_tokens_sources": dict(Counter(
                                row.get("completion_tokens_source") or "unavailable" for row in rows))}
        result["generated_work"] = output
        labels = baseline["capacity"].keys() | tlrc["capacity"].keys()
        capacities = {}
        for label in sorted(labels):
            capacity = {"baseline": baseline["capacity"].get(label), "tlrc": tlrc["capacity"].get(label)}
            try:
                first = normalize_kv_capacity(capacity["baseline"] or {})
                second = normalize_kv_capacity(capacity["tlrc"] or {})
                capacity["status"] = ("unverified" if first is None or second is None else
                                      "matching" if first == second else "different")
            except ValueError as error:
                capacity.update(status="invalid", error=str(error))
            capacities[label] = capacity
        result["gpu_kv_capacity"] = capacities
        invalid = (any(item["validity"]["status"] == "invalid" for item in (baseline, tlrc))
                   or any(item["output_integrity"]["status"] == "invalid" for item in (baseline, tlrc))
                   or left_duplicates or right_duplicates or invalid_identities or input_differences
                   or any(row["status"] == "invalid" for row in capacities.values())
                   or any(not row.get("ok") for item in (baseline, tlrc) for row in item["records"]))
        incomplete = (any(item["status"] != "complete" for item in (baseline, tlrc))
                      or not left or not right or any(missing_requests.values()))
        capacity_difference = any(row["status"] == "different" for row in capacities.values())
        unverified = (input_missing or output_missing or not capacities
                      or any(row.get("completion_tokens_source") != "engine_usage"
                             for item in (baseline, tlrc) for row in item["records"])
                      or any(output[name]["output_tokens_total"] is None for name in ("baseline", "tlrc"))
                      or any(row["status"] == "unverified" for row in capacities.values())
                      or any(item["output_integrity"]["status"] == "unverified" for item in (baseline, tlrc))
                      or any(item["validity"]["status"] == "unverified" for item in (baseline, tlrc)))
        result["status"] = ("invalid" if invalid else "incomplete" if incomplete else
                            "confounded" if output_differences or capacity_difference else
                            "unverified" if unverified else "comparable")
        if invalid:
            result["reasons"].append("Failed requests, invalid runtime/output evidence, duplicate requests or input mismatch")
        if incomplete:
            result["reasons"].append("Both complete cases with identical request identities are required")
        if capacity_difference:
            result["reasons"].append("Actual GPU KV capacity differs; cache hit or latency differences cannot isolate the representation")
        if output_differences:
            result["reasons"].append("Generated token counts or finish reasons differ; natural EOS is legal, but total latency includes different decode work")
        if unverified:
            result["reasons"].append("Missing runtime, input, output or capacity evidence prevents complete paired verification")
        result["interpretation"] = "Descriptive system comparison only; no isolated codec/cache speedup or bitwise-output-correctness claim"
    return pairs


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
    e2e_cases = []
    for case in manifest["cases"]:
        directory = root / "cases" / case["case_id"]
        state = read_json(directory / "status.json") or {"status": "not_started"}
        validity = None
        integrity = output_integrity(directory, case, manifest["execution_identity"], state["status"])
        if case["kind"] == "e2e":
            records, capacity, windows = [], {}, None
            coverage = summarize_recovery_coverage({})
            store_completion = {}
            try:
                records = json_lines(directory / "requests.jsonl")
                if any(not isinstance(row, dict) for row in records):
                    raise ValueError("Request records must be JSON objects")
                validity = measurement_validity(scenario_artifacts(directory, case["scenario"], records, "validity.json"))
                capacity = scenario_artifacts(directory, case["scenario"], records, "engine_kv_capacity.json")
            except (OSError, ValueError, KeyError, TypeError) as error:
                integrity.update(status="invalid", reason=str(error))
                records = []
                validity = measurement_validity({})
            try:
                coverage = summarize_recovery_coverage(scenario_artifacts(
                    directory, case["scenario"], records, "recovery_coverage.json"))
                store_completion = scenario_artifacts(
                    directory, case["scenario"], records, "store_completion.json")
            except (OSError, ValueError, KeyError, TypeError) as error:
                coverage["error"] = str(error)
            if (directory / "runs.csv").is_file():
                try:
                    with (directory / "runs.csv").open(newline="", encoding="utf-8") as handle:
                        windows = list(csv.DictReader(handle))
                except (OSError, csv.Error) as error:
                    integrity.update(status="invalid", artifacts_present=False, reason=str(error))
            elif state["status"] == "complete":
                integrity.update(status="invalid", artifacts_present=False, reason="Completed case has no runs.csv")
            e2e_cases.append({"config": case, "status": state["status"], "records": records,
                              "validity": validity, "output_integrity": integrity, "capacity": capacity,
                              "windows": windows, "recovery_coverage": coverage,
                              "store_completion": store_completion})
        if state["status"] != "complete":
            continue
        if case["kind"] == "e2e":
            phases = defaultdict(list)
            for row in records:
                phases[row["phase"]].append(row)
            for phase, rows in phases.items():
                result = {"case_id": case["case_id"], "kind": "e2e", "phase": phase,
                          "request_count": len(rows), "failed_requests": sum(not row["ok"] for row in rows),
                          "policy_optimizations": case.get("policy_optimizations"),
                          "recovery_evidence_status": coverage["status"],
                          "recovery_coverage_targets_status": coverage["coverage_targets_status"],
                          "measurement_validity": validity["status"],
                          "output_integrity": integrity["status"],
                          "measurement_runtime_error_count": validity["measurement_runtime_error_count"],
                          "output_tokens_total": sum(row["output_tokens"] for row in rows
                                                     if isinstance(row.get("output_tokens"), int)),
                          "missing_output_counts": sum(not isinstance(row.get("output_tokens"), int) for row in rows),
                          "finish_reasons": json.dumps(dict(Counter(
                              row.get("finish_reason") or "unavailable" for row in rows)), sort_keys=True)}
                for metric in ("ttft_ms", "visible_ttft_ms", "tpot_ms", "latency_ms"):
                    values = [row[metric] for row in rows if row["ok"] and row.get(metric) is not None]
                    result[metric + "_n"] = len(values)
                    for q in (50, 95, 99):
                        result[f"{metric}_p{q}"] = quantile(values, q / 100) if q != 99 or len(values) >= 1000 else None
                committed = [row for row in windows or [] if row["phase"] == phase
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
            try:
                if not (directory / "runs.jsonl").is_file():
                    raise FileNotFoundError(f"Completed case has no runs.jsonl: {directory}")
                rows = json_lines(directory / "runs.jsonl")
                if any(not isinstance(row, dict) for row in rows):
                    raise ValueError("Weight benchmark records must be JSON objects")
            except (OSError, ValueError, TypeError) as error:
                integrity.update(status="invalid", reason=str(error))
                rows = []
            result = {"case_id": case["case_id"], "kind": case["kind"], "rows": len(rows),
                      "output_integrity": integrity["status"], "output_integrity_reason": integrity.get("reason", ""),
                      "observations_available": bool(rows)}
            for metric in ("online_restore_total_ms", "store_total_ms", "split_compress_api_ms",
                           "compress_api_ms", "package_bytes", "package_total_bytes"):
                values = [row[metric] for row in rows if isinstance(row.get(metric), (int, float))]
                result[metric + "_mean"] = statistics.mean(values) if values else None
            summaries.append(result)
    (root / "summary").mkdir(exist_ok=True)
    write_csv(root / "summary" / "cases.csv", summaries)
    if not summaries:
        (root / "summary" / "cases.csv").write_text("", encoding="utf-8")
    pairs = pair_e2e_cases(e2e_cases)
    write_json(root / "summary" / "e2e_pairs.json", {"schema_version": 1, "pairs": pairs})
    pair_rows = []
    for pair in pairs:
        generated = pair.get("generated_work", {})
        row = {"pair_id": pair["pair_id"], "model": pair["config"].get("model"),
                          "source": pair["config"].get("source"), "workload": pair["config"].get("workload"),
                          "l1_size_gib": pair["config"].get("l1_size_gib"), "repeat": pair["config"].get("repeat"),
                          "policy_optimizations": pair["config"].get("policy_optimizations"),
                          "baseline_case_ids": ";".join(pair["baseline_case_ids"]),
                          "tlrc_case_ids": ";".join(pair["tlrc_case_ids"]),
                          "status": pair["status"], "reasons": "; ".join(pair["reasons"]),
                          "baseline_observed_committed_wall_ms": pair.get("observed_committed_wall_ms", {}).get("baseline"),
                          "tlrc_observed_committed_wall_ms": pair.get("observed_committed_wall_ms", {}).get("tlrc"),
                          "observed_wall_speedup": pair.get("observed_wall_speedup"),
                          "input_status": pair.get("inputs", {}).get("status"),
                          "baseline_output_tokens": generated.get("baseline", {}).get("output_tokens_total"),
                          "tlrc_output_tokens": generated.get("tlrc", {}).get("output_tokens_total"),
                          "output_length_differing_requests": sum(row["field"] == "output_tokens"
                                                                 for row in generated.get("differences", [])),
                          "finish_reason_differing_requests": sum(row["field"] == "finish_reason"
                                                                 for row in generated.get("differences", [])),
                          "gpu_kv_capacity_status": json.dumps({label: value["status"] for label, value in
                                                                 pair.get("gpu_kv_capacity", {}).items()}, sort_keys=True)}
        for scenario in ("baseline", "tlrc"):
            coverage = pair.get("recovery_coverage", {}).get(scenario, {})
            row[f"{scenario}_recovery_evidence_status"] = coverage.get("status")
            for field in ("completed_restore_objects_lower_bound", "tlrc_decode_successes",
                          "connector_reported_hit_input_ratio", "coverage_targets_status"):
                row[f"{scenario}_{field}"] = coverage.get(field)
        pair_rows.append(row)
    write_csv(root / "summary" / "e2e_pairs.csv", pair_rows)
    if not pair_rows:
        (root / "summary" / "e2e_pairs.csv").write_text("", encoding="utf-8")
    write_json(root / "summary" / "method.json", {
        "scope": "case statistics retain completed receipts and label measurement validity; E2E pairing also lists missing/failed cases",
        "percentiles": "individual successful requests grouped by case and phase; never means of percentiles",
        "p99_minimum_samples": 1000,
        "inference": "descriptive statistics only; no confidence interval or significance claim",
        "cache_counters": "sum committed window deltas; continuous chat uses its final whole-window delta once. GPU, connector and LMCache lookup counters have separate denominators",
        "recovery_coverage": "recovery_coverage.json reports QA reuse or continuous chat separately from measurement validity. Stream-completed object counts establish path use; connector hits do not. Object/group/worker counts cannot certify unique restored-token or request-fraction targets. Missing evidence stays unverified and never changes paired validity or removes observations",
        "pairing": "complete manifest case config, excluding only scenario/case_id/groups; pair checks include actual request fingerprints and physical GPU KV geometry",
        "validity": "missing validity.json is unverified; known runtime errors invalidate comparisons even when status.json says complete",
        "output_integrity": "all completed case types verify their sealed output receipt. Missing receipt is unverified; invalid readable data retain descriptive observations with an invalid label. Missing/unreadable micro records have no observations; an invalid case does not drop other cases",
        "generated_work": "natural EOS is legal; differing per-request output length or finish reason confounds total-latency attribution and does not prove codec corruption",
        "attribution": "matching inputs and capacity do not isolate pure cache/codec speedup; TTFT also includes queueing, and total request time includes generated work",
        "observed_wall_speedup": "baseline/TLRC committed wall time, including storage settlement: sum quiescent_pass windows or count continuous_final once; continuous_progress is excluded. Descriptive values remain visible for confounded/invalid pairs when source files exist, never an isolated codec causal speedup",
        "details": "e2e_pairs.json preserves per-request differences, capacity records, validation evidence and complete pair configuration"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    summarize(workspace_path(parser.parse_args().run_directory))
