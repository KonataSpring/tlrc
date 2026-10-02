"""Benchmark-owned checks for comparable resources and captured runtime errors."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any


class BenchmarkValidityError(RuntimeError):
    """A completed request is insufficient evidence for a valid measurement."""


def normalize_kv_capacity(capacity: dict[str, Any]) -> dict[str, Any] | None:
    """Compare exposed engine geometry; never infer bytes for hybrid layouts."""
    if capacity.get("engine") != "vllm" or not capacity.get("records"):
        return None
    records = []
    seen = set()
    for entry in capacity["records"]:
        index = entry.get("engine_index")
        if index is None or not entry.get("cache_dtype"):
            return None
        index = str(index)
        if index in seen:
            raise ValueError("Duplicate engine index in GPU KV capacity records")
        seen.add(index)
        record = {"engine_index": index, "cache_dtype": str(entry["cache_dtype"])}
        for key in ("num_gpu_blocks", "block_size"):
            value = entry.get(key)
            if value is None:
                return None
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid GPU KV capacity {key}: {value!r}")
            record[key] = value
        tokens = entry.get("kv_cache_size_tokens")
        if tokens is not None:
            if type(tokens) is not int or tokens <= 0:
                raise ValueError("Invalid engine KV token capacity")
            record["kv_cache_size_tokens"] = tokens
        records.append(record)
    return {"engine": "vllm", "records": sorted(records, key=lambda r: r["engine_index"])}


_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_RECORD = re.compile(r"\b(?P<level>INFO|WARNING|DEBUG|ERROR|CRITICAL|FATAL)(?:\s+\d{2}-\d{2}\s|:)")
_TRACEBACK = re.compile(r"^(?:\([^)]*\)\s*)?Traceback \(most recent call last\):")


class RuntimeLogAudit:
    """Incremental scans at existing stage boundaries, not per-request barriers.

    Only logs from the active ready startup attempt participate. Earlier chunk
    negotiation failures and shutdown diagnostics have separate lifetimes.
    This detects captured error records; it does not claim to detect unlogged faults.
    """

    def __init__(self, logs: dict[str, Path]):
        self.logs = logs
        self.positions = {name: 0 for name in logs}
        self.line_numbers = {name: 0 for name in logs}
        self.fragments = {name: b"" for name in logs}
        self.active: dict[str, dict | None] = {name: None for name in logs}
        self.errors: list[dict[str, Any]] = []

    def scan(self, stage: str, *, final: bool = False) -> list[dict[str, Any]]:
        found = []
        for name, path in self.logs.items():
            if not path.is_file():
                raise BenchmarkValidityError(f"Active service log missing: {path}")
            with path.open("rb") as handle:
                if path.stat().st_size < self.positions[name]:
                    raise BenchmarkValidityError(f"Active service log was truncated: {path}")
                handle.seek(self.positions[name])
                raw = self.fragments[name] + handle.read()
                self.positions[name] = handle.tell()
            parts = raw.split(b"\n")
            self.fragments[name] = b"" if final else parts.pop()
            for part in parts:
                if not part and final:
                    continue
                self.line_numbers[name] += 1
                line = _ANSI.sub("", part.decode("utf-8", errors="replace")).rstrip("\r")
                active = self.active[name]
                if active is not None and active["stage"] != stage:
                    active = self.active[name] = None
                record = _RECORD.search(line)
                # Respect the record's first severity: an INFO/WARNING payload
                # mentioning ERROR or a traceback is not an error record.
                is_error = (record.group("level") in {"ERROR", "CRITICAL", "FATAL"}
                            if record else bool(_TRACEBACK.match(line.lstrip())))
                if is_error:
                    # Adjacent traceback lines can each carry the logger's ERROR
                    # prefix. Retain one record with bounded context for that block.
                    if active is None:
                        active = {"stage": stage, "source": name, "path": str(path),
                                  "line": self.line_numbers[name], "message": line[:2048],
                                  "context": []}
                        self.errors.append(active)
                        found.append(active)
                        self.active[name] = active
                    elif len(active["context"]) < 30:
                        active["context"].append(line[:2048])
                elif record:
                    self.active[name] = None
                elif active is not None and len(active["context"]) < 30:
                    active["context"].append(line[:2048])
        return found

    def check(self, stage: str) -> None:
        self.scan(stage)
        failures = [e for e in self.errors if e["stage"] == stage]
        if failures:
            first = failures[0]
            raise BenchmarkValidityError(
                f"Captured {stage} service error at {first['path']}:{first['line']}: "
                f"{first['message']}"
            )


def validate_runtime_health(status: Any) -> None:
    """Use existing health fields; zero queues alone do not establish health."""
    if not isinstance(status, dict):
        return
    manager = status.get("storage_manager", status)
    if not isinstance(manager, dict):
        return
    sections = [("status", status), ("storage_manager", manager)]
    for key in ("l1_manager", "store_controller", "prefetch_controller",
                "l1_eviction_controller", "l2_eviction_controller"):
        value = manager.get(key)
        if isinstance(value, dict):
            sections.append((key, value))
    for i, adapter in enumerate(manager.get("l2_adapters", [])):
        if isinstance(adapter, dict):
            sections.append((f"l2_adapters[{i}]", adapter))
    for name, value in sections:
        for flag in ("is_healthy", "thread_alive", "event_loop_alive"):
            if flag in value and value[flag] is not True:
                raise BenchmarkValidityError(f"Unhealthy runtime component: {name}.{flag}={value[flag]!r}")
