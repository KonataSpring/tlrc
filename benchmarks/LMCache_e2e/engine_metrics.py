"""Engine token-cache counters, independent of LMCache lookup event counters."""
from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from typing import Any


_COUNTERS = {
    "vllm:prefix_cache_queries_total": "gpu_queried_tokens",
    "vllm:prefix_cache_hits_total": "gpu_hit_tokens",
    "vllm:external_prefix_cache_queries_total": "connector_queried_tokens",
    "vllm:external_prefix_cache_hits_total": "connector_hit_tokens",
    "vllm:request_success_total": "completed_requests",
}


def parse_cache_counters(body: str) -> dict[str, float]:
    from prometheus_client.parser import text_string_to_metric_families
    result: dict[str, float] = {}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            key = _COUNTERS.get(sample.name)
            if key is not None:
                if not math.isfinite(sample.value) or sample.value < 0:
                    raise ValueError(f"Invalid counter {sample.name}: {sample.value}")
                total = result.get(key, 0.0) + sample.value
                if not math.isfinite(total):
                    raise ValueError(f"Counter sum overflow: {sample.name}")
                result[key] = total
    return result


def read_cache_counters(args: Any, engine: str,
                        expected_requests: float | None = None, *,
                        process: Any | None = None,
                        diagnostics_path: Path | None = None,
                        context: dict[str, Any] | None = None,
                        minimum_counters: dict[str, float] | None = None,
                        ) -> dict[str, float] | None:
    """Collect a complete, fresh, stable snapshot outside the measured window.

    Failures remain unavailable counters; diagnostics distinguish why. Only
    consecutive valid observations count toward stability. A missing snapshot
    must not lower the caller's absolute completed-request target.
    """
    if engine != "vllm":
        return None
    budget = float(args.request_timeout_s)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("request_timeout_s must be finite and positive")
    if expected_requests is not None and (
        not math.isfinite(expected_requests) or expected_requests < 0
    ):
        raise ValueError("expected_requests must be finite and nonnegative")
    started = time.monotonic()
    deadline = started + budget
    capture_id = time.time_ns()
    url = f"http://{args.host}:{args.port}/metrics"
    previous = None
    last_counters = None
    last_body: bytes | None = None
    response_time_ns = None
    counters_time_ns = None
    poll_count = 0
    last_reason = "not_polled"
    diagnostic_warning = False

    def record(outcome: str, *, terminal: bool = False, **details: Any) -> None:
        nonlocal diagnostic_warning
        if diagnostics_path is None:
            return
        entry = {
            "capture_id": capture_id, "recorded_at_unix_ns": time.time_ns(),
            "context": context, "url": url, "outcome": outcome,
            "expected_requests": expected_requests, "poll_count": poll_count,
            "elapsed_ms": (time.monotonic() - started) * 1000,
            "last_counters": last_counters, "response_time_unix_ns": response_time_ns,
            "counters_time_unix_ns": counters_time_ns,
            **details,
        }
        try:
            if terminal and last_body is not None:
                raw_path = diagnostics_path.with_name(
                    f"{diagnostics_path.stem}-{capture_id}.prom")
                raw_path.write_bytes(last_body)
                entry["last_response_file"] = raw_path.name
            with diagnostics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as error:
            if not diagnostic_warning:
                print(f"Could not persist engine metric diagnostics: {error}", file=sys.stderr)
                diagnostic_warning = True

    while True:
        if process is not None and (returncode := process.poll()) is not None:
            record("service_exited", terminal=True, returncode=returncode)
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record("deadline_exceeded", terminal=True, last_reason=last_reason)
            return None
        poll_count += 1
        try:
            with urllib.request.urlopen(url, timeout=min(5.0, remaining)) as response:
                last_body = response.read()
            response_time_ns = time.time_ns()
        except urllib.error.HTTPError as error:
            retry = error.code in (408, 429) or 500 <= error.code < 600
            last_reason = "http_error"
            record(last_reason, terminal=not retry, http_status=error.code,
                   error_type=type(error).__name__, error=str(error), retry=retry)
            error.close()
            if not retry:
                return None
            previous = None
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            last_reason = "transport_error"
            record(last_reason, error_type=type(error).__name__, error=repr(error))
            previous = None
        else:
            try:
                counters = parse_cache_counters(last_body.decode("utf-8"))
            except ImportError as error:
                record("missing_dependency", terminal=True, error=repr(error))
                return None
            except ValueError as error:
                last_reason = "invalid_response"
                record(last_reason, error_type=type(error).__name__, error=repr(error),
                       response_excerpt=last_body[:4096].decode("utf-8", errors="replace"),
                       response_bytes=len(last_body))
                previous = None
            else:
                last_counters = counters
                counters_time_ns = response_time_ns
                missing = sorted(set(_COUNTERS.values()) - counters.keys())
                if missing:
                    last_reason = "missing_counters"
                    record(last_reason, missing=missing)
                    previous = None
                elif minimum_counters is not None and any(
                    counters[key] < value for key, value in minimum_counters.items()
                    if key in counters
                ):
                    record("counter_reset", terminal=True, minimum_counters=minimum_counters)
                    return None
                elif (expected_requests is not None
                      and counters["completed_requests"] < expected_requests):
                    last_reason = "stale_counters"
                    record(last_reason)
                    previous = None
                elif counters == previous:
                    if time.monotonic() <= deadline:
                        record("ready", terminal=True)
                        return counters
                    last_reason = "deadline_after_response"
                else:
                    last_reason = "awaiting_stable_snapshot"
                    record(last_reason)
                    previous = counters
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def cache_counter_delta(current: dict | None, previous: dict | None) -> dict[str, float] | None:
    if (current is None or previous is None or current.keys() != previous.keys()
            or not set(_COUNTERS.values()) <= current.keys()):
        return None
    delta = {key: current[key] - previous[key] for key in current}
    return delta if all(math.isfinite(value) and value >= 0 for value in delta.values()) else None
