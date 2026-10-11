"""Describe recovery-path evidence without changing workload or cache policy.

Coverage is independent of measurement validity. In particular, lookup and
connector hits are not proof of a completed GPU restore. This module consumes
the already captured, drained metric snapshots and never polls a running server.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any


_LOADED_OBJECTS = "lmcache_mp_num_chunks_loaded_total"
_FINISHED_TRANSFERS = "lmcache_mp_num_finished_retrieves_total"


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _total(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = [_number(row.get(field)) for row in rows]
    return sum(values) if values and all(value is not None for value in values) else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def _snapshot_counters(path: Path) -> dict[str, float]:
    """Read two exact OTel counter names, preserving absent counters as absent."""
    totals: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for name in (_LOADED_OBJECTS, _FINISHED_TRANSFERS):
            if not (line.startswith(name + " ") or line.startswith(name + "{")):
                continue
            suffix = line[len(name):]
            if suffix.startswith("{"):
                # OTel labels may contain spaces and escaped quotes. The sample
                # value follows the final label brace, not the first space.
                _, separator, suffix = suffix.rpartition("}")
                if not separator:
                    raise ValueError(f"Malformed metric labels for {name}")
            parts = suffix.split()
            value = _number(parts[0]) if parts else None
            if value is None or not value.is_integer():
                raise ValueError(f"Invalid object/transfer counter for {name}")
            totals[name] = totals.get(name, 0.0) + value
    return totals


def _restore_evidence(
    scenario_dir: Path, scenario: str, windows: Sequence[Mapping[str, Any]],
    eligible_phase: str,
) -> dict[str, Any]:
    path = scenario_dir / "lookup_metrics.jsonl"
    result: dict[str, Any] = {
        "source": "lookup_metrics.jsonl and its saved Prometheus snapshots",
        "status": "unverified", "windows": [], "errors": [],
        "completed_restore_objects": None,
        "completed_restore_objects_lower_bound": 0,
        "finished_transfer_operations": None,
        "units": "object/group/worker counts; not unique requests or tokens",
    }
    ready: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            context = record.get("context") or {}
            if context.get("scenario") != scenario or record.get("outcome") != "ready":
                continue
            key = (context["phase"], int(context["iteration"]))
            if key in ready:
                raise ValueError(f"Repeated ready snapshot boundary: {key}")
            filename = record.get("last_response_file")
            if not isinstance(filename, str) or not filename:
                continue
            # Results may move from Linux to Windows. Only the recorded basename
            # identifies a snapshot inside this scenario's evidence directory.
            basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
            if basename in ("", ".", ".."):
                raise ValueError("Invalid snapshot basename")
            ready[key] = {
                "file": basename,
                "counters": _snapshot_counters(scenario_dir / basename),
                "drained": record.get("queue_depth") == 0
                and (record.get("last_counters") or {}).get("dropped") == 0,
            }
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["errors"].append(str(error))
        return result

    previous_key = ("warmup", 0)
    for window in windows:
        if window.get("storage_metric_scope") == "continuous_progress":
            continue
        current_key = (str(window["phase"]), int(window["iteration"]))
        if current_key[0] == eligible_phase:
            previous, current = ready.get(previous_key), ready.get(current_key)
            evidence = {"phase": current_key[0], "iteration": current_key[1],
                        "start_snapshot": previous.get("file") if previous else None,
                        "end_snapshot": current.get("file") if current else None,
                        "completed_restore_objects": None,
                        "finished_transfer_operations": None}
            if previous and current and previous["drained"] and current["drained"]:
                for name, field in ((_LOADED_OBJECTS, "completed_restore_objects"),
                                    (_FINISHED_TRANSFERS, "finished_transfer_operations")):
                    before = previous["counters"].get(name)
                    after = current["counters"].get(name)
                    # Only the verified fresh-server warmup boundary establishes
                    # a zero for an untouched, lazily exported OTel counter.
                    if before is None and previous_key == ("warmup", 0):
                        before = 0.0
                    if before is not None and after is not None and after >= before:
                        evidence[field] = int(after - before)
            result["windows"].append(evidence)
        previous_key = current_key

    observed = result["windows"]
    for field in ("completed_restore_objects", "finished_transfer_operations"):
        values = [row[field] for row in observed]
        result[field] = sum(values) if values and all(value is not None for value in values) else None
    result["completed_restore_objects_lower_bound"] = sum(
        row["completed_restore_objects"] or 0 for row in observed)
    result["status"] = (
        "observed" if result["completed_restore_objects_lower_bound"] > 0 else
        "not_observed" if result["completed_restore_objects"] == 0 else "unverified")
    return result


def build_recovery_coverage(
    *, scenario: str, workload: str, requests: Sequence[Mapping[str, Any]],
    windows: Sequence[Mapping[str, Any]], scenario_dir: Path,
) -> dict[str, Any]:
    """Report measured reuse coverage separately from correctness and success.

    QA excludes fill; continuous chat includes its full window once. Completed
    restore objects come from stream-published MP_RETRIEVE_END counters, not the
    submission-side ``Retrieved N tokens`` INFO log. Missing evidence is never a
    failed request and never causes adaptive workload changes or retries.
    """
    phase = "reuse" if workload == "long-doc-qa" else "continuous"
    measured_requests = [row for row in requests if row.get("phase") == phase]
    committed = [row for row in windows if row.get("phase") == phase
                 and row.get("storage_metric_scope") in ("quiescent_pass", "continuous_final")]
    input_tokens = _total(measured_requests, "input_tokens")
    cache: dict[str, Any] = {}
    for prefix in ("gpu_prefix", "connector_prefix"):
        queried = _total(committed, f"{prefix}_queried_tokens_delta")
        hit = _total(committed, f"{prefix}_hit_tokens_delta")
        cache[prefix] = {"queried_tokens": queried, "hit_tokens": hit,
                         "hit_rate": _ratio(hit, queried),
                         "hit_tokens_per_measured_input_token": _ratio(hit, input_tokens)}
    restores = _restore_evidence(scenario_dir, scenario, windows, phase)
    decodes = _total(committed, "lmcache_tlrc_decode_successes_delta")
    return {
        "schema_version": 1, "scenario": scenario, "workload": workload,
        "scope": "QA reuse passes only" if phase == "reuse" else "complete continuous chat window",
        "measurement_phase": phase,
        "request_count": len(measured_requests),
        "successful_requests": sum(bool(row.get("ok")) for row in measured_requests),
        "input_tokens": input_tokens, "committed_window_count": len(committed),
        "cache_counters": cache,
        "gpu_cooperation": (
            "observed" if (cache["gpu_prefix"]["hit_tokens"] or 0) > 0 else
            "not_observed" if cache["gpu_prefix"]["hit_tokens"] == 0 else "unverified"),
        "restore_evidence": restores,
        "tlrc_decode_successes": decodes if scenario == "tlrc" else None,
        "tlrc_decode_raw_bytes": (
            _total(committed, "lmcache_tlrc_decode_raw_bytes_delta") if scenario == "tlrc" else None),
        "codec_path": ("not_applicable" if scenario != "tlrc" else
                       "observed" if decodes is not None and decodes > 0 else
                       "not_observed" if decodes == 0 else "unverified"),
        "coverage_targets": {
            "status": "unverified",
            "restored_input_token_fraction_target": 0.10,
            "requests_with_restore_fraction_target": 0.20,
            "restored_input_token_fraction": None,
            "requests_with_restore_fraction": None,
            "reason": "Aggregate object and transfer counts do not identify unique restored tokens or requests across hybrid cache groups and workers",
        },
        "interpretation": (
            "Lookup and connector hits are reported decisions, not completed restores. "
            "Completed object counts establish path use only; finished operations may include misses. "
            "Codec success does not independently prove final GPU placement. Coverage is descriptive, "
            "separate from validity, and never gates cases or changes the workload."),
    }


def summarize_recovery_coverage(reports: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten scenario reports for paired summaries without certifying targets."""
    available = [report for report in reports.values()
                 if isinstance(report, dict) and report.get("schema_version") == 1]
    states = [(report.get("restore_evidence") or {}).get("status") for report in available]
    complete = bool(reports) and len(available) == len(reports)
    status = ("observed" if complete and all(state == "observed" for state in states) else
              "not_observed" if complete and all(state == "not_observed" for state in states) else
              "partial" if "observed" in states else "unverified")
    input_tokens = _total(available, "input_tokens")
    connector_hits = _total([
        (report.get("cache_counters") or {}).get("connector_prefix") or {}
        for report in available], "hit_tokens")
    return {
        "status": status, "report_count": len(available),
        "completed_restore_objects_lower_bound": sum(
            (report.get("restore_evidence") or {}).get("completed_restore_objects_lower_bound", 0)
            for report in available),
        "tlrc_decode_successes": _total(available, "tlrc_decode_successes"),
        "connector_reported_hit_input_ratio": _ratio(connector_hits, input_tokens),
        "coverage_targets_status": "unverified",
        "reports": dict(reports),
    }
