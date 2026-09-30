"""Collect stable LMCache lookup counters outside benchmark timing windows."""
from __future__ import annotations

import argparse
import http.client
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request


DEFAULT_LOOKUP_METRICS_TIMEOUT_S = 60.0
_COUNTERS = {
    "requested": "lmcache_mp_lookup_requested",
    "l1": "lmcache_mp_lookup_hit_l1",
    "l2": "lmcache_mp_lookup_hit_l2",
    "dropped": "lmcache_mp_event_bus_dropped_events",
}


def lookup_metrics_timeout(value: Any) -> float:
    """Validate the shared CLI/config budget without loading serving packages."""
    try:
        seconds = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("Lookup metrics timeout must be positive and finite") from error
    if isinstance(value, bool) or not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Lookup metrics timeout must be positive and finite")
    return seconds


def read_lookup_counters(
    args: argparse.Namespace, *, fresh_server: bool = False,
    diagnostics_path: Path | None = None, context: dict[str, Any] | None = None,
    process: Any | None = None, minimum_counters: dict[str, float] | None = None,
    diagnostic_summary: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Return two stable, drained snapshots or persist why none was accepted."""
    budget = lookup_metrics_timeout(args.lookup_metrics_timeout_s)
    started = time.monotonic()
    deadline = started + budget
    capture_id = time.time_ns()
    url = f"http://{args.lmcache_http_host}:{args.lmcache_http_port}/metrics"
    previous = None
    observed = None
    last_counters = None
    last_body: bytes | None = None
    response_time_ns = None
    queue_depth = None
    poll_count = 0
    attempt_ms = None
    last_reason = "not_polled"
    warned = False

    def record(outcome: str, *, terminal: bool = False, **details: Any) -> None:
        nonlocal warned
        entry = {
            "capture_id": capture_id, "recorded_at_unix_ns": time.time_ns(),
            "context": context, "url": url, "outcome": outcome,
            "poll_count": poll_count, "elapsed_ms": (time.monotonic() - started) * 1000,
            "attempt_ms": attempt_ms, "timeout_s": budget, "queue_depth": queue_depth,
            "last_counters": last_counters, "response_time_unix_ns": response_time_ns,
            **details,
        }
        if diagnostics_path is not None:
            try:
                if terminal and last_body is not None:
                    raw_path = diagnostics_path.with_name(f"{diagnostics_path.stem}-{capture_id}.prom")
                    raw_path.write_bytes(last_body)
                    entry["last_response_file"] = raw_path.name
                with diagnostics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            except OSError as error:
                if not warned:
                    print(f"Could not persist lookup metric diagnostics: {error}", file=sys.stderr)
                    warned = True
        if terminal:
            if diagnostic_summary is not None:
                diagnostic_summary.update(entry)
            if outcome not in ("ready", "disabled"):
                print(f"Lookup metrics unavailable: context={context} outcome={outcome} "
                      f"reason={details.get('last_reason', outcome)} polls={poll_count} "
                      f"diagnostics={diagnostics_path}", file=sys.stderr)

    if args.disable_lmcache_prometheus_observability:
        record("disabled", terminal=True)
        return None
    try:
        from prometheus_client.parser import text_string_to_metric_families
    except ImportError as error:
        record("missing_dependency", terminal=True, error=str(error))
        return None

    while True:
        if process is not None and (returncode := process.poll()) is not None:
            record("service_exited", terminal=True, returncode=returncode)
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record("deadline_exceeded", terminal=True, last_reason=last_reason)
            return None
        poll_count += 1
        attempt_started = time.monotonic()
        queue_depth = None
        try:
            with urllib.request.urlopen(url, timeout=min(10.0, remaining)) as response:
                last_body = response.read()
            response_time_ns = time.time_ns()
        except urllib.error.HTTPError as error:
            if time.monotonic() < deadline:
                try:
                    last_body = error.read()
                    response_time_ns = time.time_ns()
                except (OSError, http.client.HTTPException):
                    pass  # The HTTP status remains diagnostic even without a body.
            attempt_ms = (time.monotonic() - attempt_started) * 1000
            retry = error.code in (408, 429) or 500 <= error.code < 600
            last_reason = "http_error"
            record(last_reason, terminal=not retry, http_status=error.code,
                   error=str(error), retry=retry)
            error.close()
            if not retry:
                return None
            previous = None
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            attempt_ms = (time.monotonic() - attempt_started) * 1000
            last_reason = "transport_error"
            record(last_reason, error_type=type(error).__name__, error=repr(error))
            previous = None
        else:
            try:
                counters: dict[str, float] = {}
                for family in text_string_to_metric_families(last_body.decode("utf-8")):
                    for sample in family.samples:
                        counter = next((key for key, prefix in _COUNTERS.items()
                                        if sample.name.startswith(prefix)
                                        and sample.name.endswith("_total")), None)
                        queue = sample.name.startswith("lmcache_mp_event_bus_queue_depth")
                        if counter is None and not queue:
                            continue
                        if not math.isfinite(sample.value) or sample.value < 0:
                            raise ValueError(f"Invalid value for {sample.name}: {sample.value}")
                        if queue:
                            queue_depth = (queue_depth or 0.0) + sample.value
                        if counter is not None:
                            counters[counter] = counters.get(counter, 0.0) + sample.value
                if any(not math.isfinite(v) for v in counters.values()):
                    raise ValueError("Lookup counter sum overflow")
                if queue_depth is not None and not math.isfinite(queue_depth):
                    raise ValueError("Event queue depth sum overflow")
            except (ValueError, TypeError) as error:
                attempt_ms = (time.monotonic() - attempt_started) * 1000
                # Do not serialize non-finite values into diagnostic JSON.
                queue_depth = None
                last_reason = "invalid_response"
                record(last_reason, error_type=type(error).__name__, error=repr(error))
                previous = None
            else:
                attempt_ms = (time.monotonic() - attempt_started) * 1000
                if fresh_server and queue_depth == 0 and counters.get("dropped") == 0:
                    # OTel lazily exports untouched counters. Only the caller's
                    # verified fresh, empty server may establish this zero baseline.
                    for key in ("requested", "l1", "l2"):
                        counters.setdefault(key, 0.0)
                last_counters = counters
                missing = sorted(_COUNTERS.keys() - counters.keys())
                if missing:
                    last_reason = "missing_counters"
                    record(last_reason, missing=missing)
                    previous = None
                elif (minimum_counters is not None and any(
                    counters[key] < value for key, value in minimum_counters.items()
                )) or (observed is not None and any(counters[k] < observed[k] for k in _COUNTERS)):
                    record("counter_reset", terminal=True)
                    return None
                elif counters["dropped"] != (minimum_counters or {}).get("dropped", 0.0):
                    record("events_dropped", terminal=True)
                    return None
                elif counters["l1"] + counters["l2"] > counters["requested"]:
                    last_reason = "inconsistent_token_counts"
                    record(last_reason)
                    previous = None
                elif queue_depth != 0:
                    last_reason = "missing_queue_depth" if queue_depth is None else "queue_not_empty"
                    record(last_reason)
                    previous = None
                elif counters == previous and time.monotonic() <= deadline:
                    record("ready", terminal=True)
                    return counters
                else:
                    last_reason = ("deadline_after_response" if time.monotonic() > deadline
                                   else "awaiting_stable_snapshot")
                    record(last_reason)
                    previous = counters
                if not missing:
                    observed = counters
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
