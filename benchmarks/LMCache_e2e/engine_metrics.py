"""Engine token-cache counters, independent of LMCache lookup event counters."""
from __future__ import annotations

import math
import time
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
            if key is not None and math.isfinite(sample.value) and sample.value >= 0:
                result[key] = result.get(key, 0.0) + sample.value
    return result


def read_cache_counters(args: Any, engine: str,
                        expected_requests: float | None = None) -> dict[str, float] | None:
    if engine != "vllm":
        return None
    deadline = time.monotonic() + 5
    previous = None
    try:
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://{args.host}:{args.port}/metrics", timeout=5) as response:
                counters = parse_cache_counters(response.read().decode("utf-8"))
            if (len(counters) == len(_COUNTERS) and counters == previous and
                    (expected_requests is None or counters["completed_requests"] >= expected_requests)):
                return counters
            previous = counters
            time.sleep(0.05)
    except (OSError, ValueError, ImportError):
        pass
    return None


def cache_counter_delta(current: dict | None, previous: dict | None) -> dict[str, float] | None:
    if (current is None or previous is None or current.keys() != previous.keys()
            or not set(_COUNTERS.values()) <= current.keys()):
        return None
    delta = {key: current[key] - previous[key] for key in current}
    return delta if all(math.isfinite(value) and value >= 0 for value in delta.values()) else None
