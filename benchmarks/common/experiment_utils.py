"""Standard-library-only experiment records and process-boundary safety."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
REPRESENTATION_CHOICES = ("raw", "tlr")


def runtime_info() -> dict:
    versions = {}
    for package in ("torch", "transformers", "tlrc", "lmcache", "vllm", "sglang"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        gpu_inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu_inventory = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_inventory_index_name_driver_memory_mib": gpu_inventory}


def workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def case_id(config: dict) -> str:
    # Identity only, not repeated payload-integrity hashing.
    semantic = {key: value for key, value in config.items() if key not in ("groups", "case_id")}
    return hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()[:16]


def snapshot_is_complete(path: Path, spec: dict) -> bool:
    """Validate the small export's completion receipt, without reading its payload."""
    try:
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        stat = path.stat()
        return (isinstance(receipt, dict) and receipt.get("status") == "complete" and receipt.get("export_spec") == spec
                and receipt.get("schema_version") == 1
                and 0 < receipt.get("payload_bytes", 0) <= spec["max_bytes"]
                and receipt.get("file_bytes") == stat.st_size
                and stat.st_size >= receipt["payload_bytes"]
                and receipt.get("file_mtime_ns") == stat.st_mtime_ns)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fatal_gpu_error(error: str) -> bool:
    return any(value in error.lower() for value in (
        "illegal memory access", "device-side assert", "cuda error: unknown", "driver shutting down",
        "unspecified launch failure", "segmentation fault", "core dumped"))


def cool_gpu(gpu: int, seconds: float) -> dict:
    """Bounded idle check; record temperature, never infer hardware health from it."""
    time.sleep(seconds)
    deadline = time.monotonic() + 120
    samples = []
    visible = [value.strip() for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    physical = visible[gpu] if visible != [""] and gpu < len(visible) else str(gpu)
    while True:
        result = subprocess.run(["nvidia-smi", "-i", physical,
                                 "--query-gpu=utilization.gpu,temperature.gpu,memory.used",
                                 "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True)
        values = [int(value.strip()) for value in result.stdout.strip().split(",")]
        samples.append({"utilization_percent": values[0], "temperature_c": values[1], "memory_mib": values[2]})
        if len(samples) >= 2 and all(row["utilization_percent"] <= 5 for row in samples[-2:]):
            return {"cooldown_seconds": seconds, "idle_observed": True, "samples": samples}
        if time.monotonic() >= deadline:
            raise RuntimeError("GPU did not become idle at the experiment boundary")
        time.sleep(2)


@contextmanager
def device_monitor(gpu: int, path: Path):
    """Sample whole-device memory without CUDA synchronization; never call it an exact peak."""
    visible = [value.strip() for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    physical = visible[gpu] if visible != [""] and gpu < len(visible) else str(gpu)
    with path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(["nvidia-smi", "-i", physical,
            "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=200"], stdout=output,
            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        try:
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    samples = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.reader(handle):
            try:
                if len(row) == 4:
                    samples.append(int(row[1].strip()) * 2**20)
            except ValueError:
                continue
    write_json(path.with_suffix(".json"), {"scope": "whole device, including worker startup and other processes",
        "sampling_interval_ms": 200, "sample_count": len(samples),
        "sampled_device_used_peak_bytes": max(samples) if samples else None,
        "exact_peak": False})

MATRIX_MANIFEST_SCHEMA_VERSION = 2
_MATRIX_MANIFEST_FIELDS = frozenset({
    "schema_version", "config", "cases", "python", "input_file_metadata",
    "snapshot_export",
})


def validate_matrix_manifest(manifest: dict) -> None:
    """Accept only the current matrix schema and its declared fields."""
    if (not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != MATRIX_MANIFEST_SCHEMA_VERSION):
        raise ValueError("Matrix manifest requires schema_version=2")
    unknown_fields = manifest.keys() - _MATRIX_MANIFEST_FIELDS
    if unknown_fields:
        raise ValueError(f"Unsupported matrix manifest fields: {sorted(unknown_fields)}")
