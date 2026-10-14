"""Standard-library-only experiment records and process-boundary safety."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import hashlib
import json
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import time
from urllib.parse import urlparse
from urllib.request import url2pathname

ROOT = Path(__file__).resolve().parents[2]
REPRESENTATION_CHOICES = ("raw", "tlr")
_SOURCE_DIRECTORIES = ("benchmarks", "src", "docker")
_SOURCE_SUFFIXES = frozenset({
    ".py", ".pyi", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp",
    ".cmake", ".toml", ".json", ".yaml", ".yml", ".txt", ".sh", ".in",
    ".md", ".rst", ".cfg", ".ini", ".lock",
})
_GENERATED_DIRECTORIES = frozenset({
    ".git", ".tmp", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "build", "dist", "_skbuild", "CMakeFiles",
})


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _content_fingerprint(files: list[tuple[str, Path]]) -> dict:
    digest = hashlib.sha256()
    for name, path in sorted(files):
        # Framed JSON includes each relative path and its actual current bytes;
        # a same-size edit or staged/unstaged change cannot retain this identity.
        row = [name, _file_sha256(path) if path.is_file() else None]
        digest.update(json.dumps(row, ensure_ascii=True).encode("utf-8") + b"\n")
    return {"sha256": digest.hexdigest(), "file_count": len(files)}


def source_identity(root: Path = ROOT) -> dict:
    """Bind results to production source, including local edits, not private data."""
    git_error = None
    revision = None
    dirty = None
    try:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others",
             "--exclude-standard", "-z", "--", *_SOURCE_DIRECTORIES],
            check=True, capture_output=True, timeout=15,
        ).stdout.decode("utf-8", errors="surrogateescape")
        names = sorted(set(filter(None, listed.split("\0"))))
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all",
             "--", *_SOURCE_DIRECTORIES],
            check=True, capture_output=True, timeout=15,
        ).stdout
        dirty = bool(status)
        discovery = "git_tracked_and_unignored_sources"
    except (OSError, subprocess.SubprocessError) as error:
        # A Docker build context need not contain .git. A content snapshot is
        # still enforceable, but never pretend it supplies a commit identity.
        git_error = type(error).__name__
        revision = None
        names = []
        for directory in _SOURCE_DIRECTORIES:
            for current, children, filenames in os.walk(root / directory):
                children[:] = [name for name in children
                               if name not in _GENERATED_DIRECTORIES
                               and not name.endswith((".egg-info", ".dist-info"))]
                for filename in filenames:
                    path = Path(current) / filename
                    if (path.suffix in _SOURCE_SUFFIXES or filename.startswith("Dockerfile")
                            or filename in ("Makefile", "CMakeLists.txt")):
                        names.append(path.relative_to(root).as_posix())
        discovery = "filesystem_source_snapshot"
    if not names:
        raise RuntimeError("Cannot identify benchmark/production sources; refusing an unauditable run")
    return {"schema_version": 1, "scope": list(_SOURCE_DIRECTORIES),
            "discovery": discovery, "git_revision": revision,
            "git_status_dirty": dirty, "git_unavailable_reason": git_error,
            "content": _content_fingerprint([(name, root / name) for name in names])}


def worker_runtime_identity() -> dict:
    """Read the selected interpreter's artifacts without importing GPU packages."""
    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        normalized = name.lower().replace("_", "-")
        record = distribution.read_text("RECORD")
        direct_url = distribution.read_text("direct_url.json")
        entry = {"version": distribution.version,
                 "record_sha256": None if record is None else hashlib.sha256(record.encode()).hexdigest(),
                 "direct_url": None if direct_url is None else json.loads(direct_url)}
        if normalized in ("tlrc", "lmcache"):
            # Locally rebuilt packages keep their version number. Their RECORD
            # alone also misses later edits, so verify their actual code/binary
            # files. No tensor payloads or model weights are read here.
            owned = [(str(path), Path(distribution.locate_file(path)))
                     for path in distribution.files or ()
                     if path.suffix in (".py", ".pyi", ".so", ".pyd", ".dll", ".dylib")
                     and ".dist-info" not in str(path)]
            editable = bool(entry["direct_url"] and
                            entry["direct_url"].get("dir_info", {}).get("editable"))
            source_files = _package_code_files(distribution, normalized, entry["direct_url"] or {})
            unique = {path.resolve(): (label, path) for label, path in owned}
            for label, path in source_files:
                unique.setdefault(path.resolve(), (label, path))
            owned = list(unique.values())
            entry["installed_code"] = _content_fingerprint(owned) if owned and (not editable or source_files) else None
            entry["code_identity_unavailable"] = (
                "unresolved_editable_source" if editable and not source_files
                else "no_installed_code_files" if not owned else None)
        if normalized in packages:
            # apt and pip can legitimately expose metadata for the same name.
            # Preserve the metadata search-path winner and record every other
            # observed installation; unrelated duplicates must not block runs.
            packages[normalized].setdefault("additional_distributions", []).append(entry)
            packages[normalized]["metadata_selection"] = "first_on_metadata_search_path"
        else:
            packages[normalized] = entry
    for entry in packages.values():
        if "additional_distributions" in entry:
            entry["additional_distributions"].sort(key=lambda item: json.dumps(item, sort_keys=True))
    cuda_version = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "version.json"
    return {"schema_version": 1, "executable": str(Path(sys.executable).absolute()),
            "executable_sha256": _file_sha256(Path(sys.executable)),
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "abi": sysconfig.get_config_var("SOABI"), "platform": platform.platform(),
            "packages": dict(sorted(packages.items())),
            "cuda_toolkit_version": json.loads(cuda_version.read_text()) if cuda_version.is_file() else None,
            "library_environment": {key: os.environ.get(key) for key in (
                "LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_HOME", "CUDA_PATH", "PYTHONPATH")},
            "image_digest": None,
            "identity_scope": "interpreter, installed distribution records, live TLRC/LMCache code, CUDA toolkit metadata; image digest and all system libraries are unavailable"}


def _package_code_files(distribution: importlib.metadata.Distribution, name: str,
                        direct_url: dict) -> list[tuple[str, Path]]:
    """Locate one top-level package without executing its __init__ or GPU imports."""
    roots: set[Path] = set()
    spec = importlib.util.find_spec(name)
    if spec is not None:
        roots.update(Path(path).resolve() for path in spec.submodule_search_locations or ())
    parsed = urlparse(direct_url.get("url", ""))
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
        source = Path(url2pathname(parsed.path))
        roots.update(path.resolve() for path in (source / name, source / "src" / name,
                     source / "python" / "src" / name) if path.is_dir())
    # Plain path .pth files are common for setuptools develop installations.
    # Python has already processed them; never eval an executable .pth line.
    for item in distribution.files or ():
        if item.suffix != ".pth":
            continue
        pth = Path(distribution.locate_file(item))
        for line in pth.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith(("#", "import ", "import\t")):
                continue
            root = (pth.parent / line.strip() / name).resolve()
            if root.is_dir():
                roots.add(root)
    files = []
    for root in sorted(roots):
        for current, children, filenames in os.walk(root):
            children[:] = [child for child in children if child not in _GENERATED_DIRECTORIES]
            for filename in filenames:
                path = Path(current) / filename
                if path.suffix in (".py", ".pyi", ".so", ".pyd", ".dll", ".dylib"):
                    files.append((f"source:{root.as_posix()}/{path.relative_to(root).as_posix()}", path))
    return files


def probe_worker_runtime(python: str, required: tuple[str, ...]) -> dict:
    """Probe through the exact executable later passed to Popen, without inference."""
    program = (
        "import json, runpy, sys; "
        "namespace = runpy.run_path(sys.argv[1]); "
        "print(json.dumps(namespace['worker_runtime_identity'](), sort_keys=True))"
    )
    try:
        result = subprocess.run(
            [python, "-B", "-c", program, str(Path(__file__).resolve())],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=180,
        )
    except subprocess.CalledProcessError as error:
        diagnostic = (error.stderr or "").strip()[-2000:] or "no stderr captured"
        raise RuntimeError(
            f"Worker metadata probe failed in {python} (exit {error.returncode}): {diagnostic}"
        ) from error
    identity = json.loads(result.stdout)
    packages = identity["packages"]
    missing = [name for name in required if name not in packages]
    if missing:
        raise RuntimeError(f"Worker interpreter {python} lacks required distributions: {missing}")
    unverifiable = [name for name in ("tlrc", "lmcache") if name in required
                    and not any(entry.get("installed_code") is not None
                                for entry in [packages[name], *packages[name].get("additional_distributions", [])])]
    if unverifiable:
        raise RuntimeError(f"Cannot verify installed source/build identity for {unverifiable} in {python}; resolve the installed source paths before running")
    return identity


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

MATRIX_MANIFEST_SCHEMA_VERSION = 4
_MATRIX_MANIFEST_FIELDS = frozenset({
    "schema_version", "config", "cases", "python", "input_file_metadata",
    "execution_identity",
})


def validate_matrix_manifest(manifest: dict) -> None:
    """Accept only the current matrix schema and its declared fields."""
    if (not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != MATRIX_MANIFEST_SCHEMA_VERSION):
        raise ValueError(f"Matrix manifest requires schema_version={MATRIX_MANIFEST_SCHEMA_VERSION}; use a new run-id")
    unknown_fields = manifest.keys() - _MATRIX_MANIFEST_FIELDS
    if unknown_fields:
        raise ValueError(f"Unsupported matrix manifest fields: {sorted(unknown_fields)}")
    cases = manifest.get("cases")
    if (not isinstance(cases, list) or not cases
            or any(not isinstance(case, dict) or case.get("kind") not in ("weight", "e2e")
                   for case in cases)):
        raise ValueError("Matrix manifest requires weight or e2e cases")
    if any(case["kind"] == "e2e" and type(case.get("policy_optimizations")) is not bool
           for case in cases):
        raise ValueError("Each E2E case requires a boolean policy_optimizations")
    identity = manifest.get("execution_identity")
    if (not isinstance(identity, dict) or set(identity) != {"source", "workers"}
            or not isinstance(identity["source"], dict)
            or not isinstance(identity["workers"], dict) or not identity["workers"]):
        raise ValueError("Matrix manifest requires source and worker execution identity")


def execution_identity_sha256(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _require_readable_outputs(directory: Path, names: list[str]) -> None:
    # Check the complete inventory before content comparison so a missing
    # artifact cannot be hidden by an earlier hash/validity mismatch.
    for name in names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Required completed output is missing: {path}")
        with path.open("rb") as handle:
            handle.read(1)


def _completion_output_names(directory: Path, case: dict) -> list[str]:
    if case.get("kind") not in ("weight", "e2e"):
        raise ValueError("Completion receipts require a weight or e2e case")
    names = ["status.json", "runs.csv", "worker_identity.json"]
    if case["kind"] == "weight":
        names.append("runs.jsonl")
    _require_readable_outputs(directory, names)
    if case["kind"] == "weight":
        return names
    policy_optimizations = case.get("policy_optimizations")
    if type(policy_optimizations) is not bool:
        raise ValueError("E2E completion requires a boolean policy_optimizations")
    labels: set[str] = set()
    with (directory / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (not isinstance(row, dict) or row.get("ok") != 1
                    or row.get("scenario") != case["scenario"]
                    or row.get("engine") != case["engine"]
                    or row.get("policy_optimizations") is not policy_optimizations):
                raise ValueError(f"Invalid completed request in {directory}")
            label = row.get("token_pair_label")
            if not isinstance(label, str) or re.fullmatch(r"in[0-9]+_out[0-9]+", label) is None:
                raise ValueError(f"Invalid completed request token-pair label: {label!r}")
            labels.add(label)
    if not labels:
        raise ValueError(f"Completed E2E case has no request records: {directory}")
    with (directory / "runs.csv").open(newline="", encoding="utf-8") as handle:
        if any(row.get("policy_optimizations") != str(policy_optimizations)
               for row in csv.DictReader(handle)):
            raise ValueError(f"Iteration policy_optimizations differs from its E2E case: {directory}")
    scenario = case["scenario"]
    if (not isinstance(scenario, str) or Path(scenario).name != scenario
            or scenario in (".", "..") or any(char in scenario for char in "\\/:")):
        raise ValueError("Invalid completed case scenario directory")
    names.append("requests.jsonl")
    for label in sorted(labels):
        prefix = f"{label}/{scenario}"
        names.extend((f"{prefix}/validity.json", f"{prefix}/engine_kv_capacity.json"))
        if "workset_min_tokens" in case:
            names.extend((f"{prefix}/workset.json", f"{prefix}/recovery_coverage.json"))
        if "request_store_completion" in case:
            names.append(f"{prefix}/store_completion.json")
    _require_readable_outputs(directory, names)
    for label in sorted(labels):
        prefix = f"{label}/{scenario}"
        validity = json.loads((directory / prefix / "validity.json").read_text(encoding="utf-8"))
        if (not isinstance(validity, dict) or type(validity.get("schema_version")) is not int
                or validity["schema_version"] != 1 or validity.get("valid") is not True
                or validity.get("measurement_complete") is not True
                or validity.get("cleanup_complete") is not True
                or validity.get("errors") != []
                or type(validity.get("measurement_runtime_error_count")) is not int
                or validity["measurement_runtime_error_count"] != 0):
            raise ValueError(f"Cannot seal invalid or incomplete E2E measurement: {prefix}")
        capacity = json.loads((directory / prefix / "engine_kv_capacity.json").read_text(encoding="utf-8"))
        if not isinstance(capacity, dict) or capacity.get("engine") != case["engine"]:
            raise ValueError(f"Missing or mismatched engine capacity evidence: {prefix}")
        if case.get("request_store_completion") == "native_telemetry":
            stores = json.loads((directory / prefix / "store_completion.json").read_text(encoding="utf-8"))
            if (stores.get("status") != "ready" or stores.get("error") is not None
                    or stores.get("missing") != {} or stores.get("expected_requests", 0) <= 0
                    or stores.get("completed_requests") != stores.get("expected_requests")
                    or stores.get("received_receipts") != stores.get("expected_receipts")):
                raise ValueError(f"Request-store completion receipts are not confirmed: {prefix}")
    return names


def write_completion_receipt(directory: Path, case: dict, identity: dict) -> None:
    """Seal successful output files so a resume cannot skip partial/truncated data."""
    names = _completion_output_names(directory, case)
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if not isinstance(status, dict) or status.get("status") != "complete":
        raise ValueError(f"Cannot seal an incomplete case: {directory}")
    with (directory / "runs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(None in row for row in rows):
        raise ValueError(f"Missing or malformed completed rows in {directory}")
    if case["kind"] == "weight":
        expected = case["iters"]
        if len(rows) != expected or any(row.get("case_id") != case["case_id"] for row in rows):
            raise ValueError(f"Incomplete weight benchmark rows in {directory}")
        with (directory / "runs.jsonl").open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle]
        if (len(records) != expected or any(
                not isinstance(row, dict) or row.get("case_id") != case["case_id"]
                or row.get("status", "ok") != "ok" for row in records)):
            raise ValueError(f"Incomplete or invalid weight benchmark JSON rows in {directory}")
    write_json(directory / "completion.json", {
        "schema_version": 1, "case_id": case["case_id"],
        "execution_identity_sha256": execution_identity_sha256(identity),
        "outputs": {name: _file_sha256(directory / name) for name in names},
    })


def validate_completion_receipt(directory: Path, case: dict, identity: dict) -> None:
    receipt = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
    names = set(_completion_output_names(directory, case))
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
            or receipt.get("case_id") != case["case_id"]
            or receipt.get("execution_identity_sha256") != execution_identity_sha256(identity)
            or not isinstance(receipt.get("outputs"), dict)
            or set(receipt["outputs"]) != names):
        raise ValueError(f"Invalid completion identity for {case['case_id']}; use a new run-id")
    for name in names:
        if receipt["outputs"][name] != _file_sha256(directory / name):
            raise ValueError(f"Completed case {case['case_id']} has changed output {name}; restore the original result or use a new run-id")
