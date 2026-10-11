#!/usr/bin/env python3
"""Expand auditable experiment cases; dry-run requires only the standard library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import (
    MATRIX_MANIFEST_SCHEMA_VERSION, ROOT, append_jsonl, case_id, cool_gpu,
    device_monitor, fatal_gpu_error, probe_worker_runtime, runtime_info,
    snapshot_is_complete, source_identity, validate_completion_receipt,
    validate_matrix_manifest, workspace_path, write_completion_receipt, write_json,
)
from common.experiment_utils import REPRESENTATION_CHOICES
from LMCache_e2e.engine_configuration import (
    chunk_size_argument, engine_option_arguments, matrix_engine_options, select_engine_devices,
    workload_request_concurrency,
)
from LMCache_e2e.lookup_metrics import DEFAULT_LOOKUP_METRICS_TIMEOUT_S, lookup_metrics_timeout
from LMCache_e2e.request_tokens import read_input_reference

GROUPS = ("weight", "kv", "kv-context", "kv-chunk", "e2e",
          "e2e-retention")


def worker_key(case: dict) -> str:
    return case["engine"] if case["kind"] == "e2e" else "python_api"


def execution_identity(cases: list[dict], python: str) -> dict:
    """Resolve and probe each selected interpreter once, before GPU preparation."""
    selected = {}
    requirements: dict[str, set[str]] = {}
    for case in cases:
        key = worker_key(case)
        interpreter = os.environ.get(f"{key.upper()}_PYTHON", python) if case["kind"] == "e2e" else python
        selected[key] = interpreter
        required = requirements.setdefault(interpreter, {"torch", "transformers", "tlrc"})
        if case["kind"] == "e2e":
            required.update(("lmcache", case["engine"]))
    probed = {interpreter: probe_worker_runtime(interpreter, tuple(sorted(required)))
              for interpreter, required in requirements.items()}
    return {"source": source_identity(), "workers": {
        key: {"requested_interpreter": interpreter, "runtime": probed[interpreter]}
        for key, interpreter in sorted(selected.items())}}


def snapshot_source_case(case: dict, spec: dict) -> bool:
    return (case["kind"] == "kv" and case["model"] == spec["model"]
            and case["context_tokens"] == spec["context_tokens"]
            and case["chunk_tokens"] == spec["chunk_tokens"])


def input_inventory(cases: list[dict]) -> list[dict]:
    roots = {ROOT / "model" / case["model"] for case in cases}
    datasets = {"scbench": "microsoft/SCBench", "longbench": "THUDM/LongBench-v2",
                "sharegpt": "anon8231489123/ShareGPT_Vicuna_unfiltered"}
    for case in cases:
        source = "longbench" if case["kind"] == "kv" else case.get("source")
        if source in datasets:
            roots.add(ROOT / "dataset" / datasets[source])
    missing = [str(path) for path in roots if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Prepare input directories before running: " + ", ".join(sorted(missing)))
    files = []
    for root in sorted(roots):
        for path in sorted(root.rglob("*")):
            if path.is_file() and not any(part.startswith(".") for part in path.relative_to(root).parts):
                if path.name.startswith("cache-") and path.suffix == ".arrow":
                    continue
                stat = path.stat()
                files.append({"path": path.relative_to(ROOT).as_posix(), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    for name in sorted({case["source_manifest"] for case in cases if case.get("source_manifest")}):
        path = workspace_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing fixed source selection: {path}; run benchmarks/helper/prepare_e2e_samples.py first")
        stat = path.stat()
        files.append({"path": name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return files


def matrix_workset_profile(config: dict, model_name: str) -> dict[str, int]:
    """Resolve fixed workload sizing independently of engine memory settings."""
    profiles = config.get("workset_profiles")
    if not isinstance(profiles, dict) or model_name not in profiles:
        raise ValueError(f"Missing e2e.workset_profiles entry for {model_name}")
    profile = profiles[model_name]
    required = {"sample_limit", "workset_min_tokens", "hot_source_count"}
    if not isinstance(profile, dict) or set(profile) != required:
        raise ValueError(f"Workset profile for {model_name} must contain {sorted(required)}")
    resolved = {**profile,
                "workset_max_sources": config.get("workset_max_sources", 4096),
                "cold_requests_per_hot": config.get("cold_requests_per_hot", 3)}
    for key, value in resolved.items():
        minimum = 0 if key in ("workset_min_tokens", "hot_source_count") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"Workset {key} for {model_name} must be an integer >= {minimum}")
    if resolved["sample_limit"] > resolved["workset_max_sources"]:
        raise ValueError(f"Workset sample_limit exceeds workset_max_sources for {model_name}")
    if resolved["hot_source_count"] >= resolved["sample_limit"]:
        raise ValueError(f"Workset hot sources must leave at least one cold source for {model_name}")
    return resolved


def expand(config: dict, groups: list[str], models: list[str] | None,
           engine_overrides: dict | None = None, *,
           policy_ablation: bool = False) -> list[dict]:
    cases: dict[str, dict] = {}
    micro, e2e = config["micro"], config["e2e"]
    policy_optimizations = e2e.get("policy_optimizations", False)
    if type(policy_optimizations) is not bool:
        raise ValueError("e2e.policy_optimizations must be a boolean")
    if not micro["representations"] or any(
        value not in REPRESENTATION_CHOICES for value in micro["representations"]
    ):
        raise ValueError("micro.representations must contain only raw or tlr")
    known = {model["id"] for model in config["models"]}
    if models and not set(models) <= known:
        raise ValueError(f"Unknown model(s): {set(models) - known}")

    def add(group: str, case: dict) -> None:
        case.update(gpu=config["gpu"], seed=config["seed"], cooldown_seconds=config["cooldown_seconds"])
        identity = case_id(case)
        if identity in cases:
            cases[identity]["groups"].append(group)
        else:
            cases[identity] = {**case, "case_id": identity, "groups": [group]}

    for model in config["models"]:
        name = model["id"]
        if models and name not in models:
            continue
        for group in groups:
            if group not in ("weight", "kv", "e2e") and not model["sensitivity"]:
                continue
            if group in ("weight", "kv", "kv-context", "kv-chunk"):
                contexts = micro["contexts"] if group == "kv-context" else [micro["context_tokens"]]
                chunks = micro["logical_chunks"] if group == "kv-chunk" else [micro["chunk_tokens"]]
                for context in contexts:
                    for chunk in chunks:
                        tiers = ["ssd"] if group == "weight" else micro["tiers"]
                        for tier in tiers:
                            for representation in micro["representations"]:
                                case = {"kind": "weight" if group == "weight" else "kv", "model": name,
                                        "tier": tier, "representation": representation, "iters": micro["iters"],
                                        "warmup": micro["warmup"], "verify": micro["verify"],
                                        "generate_report": micro["generate_report"], "page_cache_state": "uncontrolled"}
                                if group != "weight":
                                    case.update(context_tokens=context, chunk_tokens=chunk, sample_limit=micro["sample_limit"],
                                                selection_context_tokens=max(micro["contexts"]),
                                                prefill_chunk_tokens=micro["prefill_chunk_tokens"])
                                if representation == "tlr":
                                    case.update(compression_mode=micro["compression_mode"], algorithm=micro["algorithm"],
                                                codec_chunk_size=micro["codec_chunk_size"], backend="low_level",
                                                execution_mode="multi_stream", workspace_reuse=micro["workspace_reuse"])
                                add(group, case)
                continue
            workset = matrix_workset_profile(e2e, name)
            engine_options = matrix_engine_options(e2e, model, e2e["engine"])
            engine_options.update(engine_overrides or {})
            engine_option_arguments(engine_options, e2e["engine"])
            gpu_policy = ("explicit_kv_bytes" if engine_options.get("kv_cache_memory_bytes") is not None
                          else "explicit_utilization" if engine_options.get("gpu_memory_utilization") is not None
                          else "explicit_static_fraction" if engine_options.get("mem_fraction_static") is not None
                          else "engine_default_auto")
            budgets = e2e["capacity_gib"]
            if not budgets:
                raise ValueError("E2E requires a nonempty CPU L1 capacity_gib list")
            workloads = [("synthetic", "long-doc-qa"), ("synthetic", "multi-round-chat"),
                         ("scbench", "long-doc-qa"), ("longbench", "long-doc-qa"),
                         ("sharegpt", "multi-round-chat")]
            if group == "e2e-retention":
                workloads = [("synthetic", "long-doc-qa")]
            for repeat in range(e2e["run_repeats"]):
                for context_limit in [e2e["context_window_limit"]]:
                    for budget in budgets:
                        for source, workload in workloads:
                            concurrency = workload_request_concurrency(workload, e2e["concurrency"])
                            context = (e2e["synthetic_input_tokens"] if source == "synthetic" else
                                       context_limit - e2e["output_tokens"] - 16)
                            schedules = e2e["schedules"] if workload == "multi-round-chat" else [None]
                            for schedule in schedules:
                                for retain in ([False, True] if group == "e2e-retention" else [False]):
                                    variants = ["baseline", "tlrc"]
                                    if repeat % 2:
                                        variants.reverse()
                                    for enabled in ([False, True] if policy_ablation else [policy_optimizations]):
                                        for variant in variants:
                                            add(group, {"kind": "e2e", "model": name, "engine": e2e["engine"],
                                                "source": source, "workload": workload, "scenario": variant,
                                                "retain": retain, "policy_optimizations": enabled,
                                                "context_tokens": context, "output_tokens": e2e["output_tokens"],
                                                "concurrency": concurrency, "l1_size_gib": budget, "repeat": repeat + 1,
                                                "context_window_limit": context_limit,
                                                "gpu_kv_budget_policy": gpu_policy,
                                                "engine_cache_policy": "native_cooperation",
                                                "tlrc_transport": "lmcache",
                                                "engine_options": engine_options,
                                                "passes": e2e["passes"],
                                                "sample_limit": (len(e2e["scbench_tasks"]) * e2e["scbench_samples_per_config"]
                                                                 if source == "scbench" else workset["sample_limit"]),
                                                "workset_min_tokens": workset["workset_min_tokens"],
                                                "workset_max_sources": workset["workset_max_sources"],
                                                "hot_source_count": (workset["hot_source_count"]
                                                                     if workload == "long-doc-qa" else 0),
                                                "cold_requests_per_hot": workset["cold_requests_per_hot"],
                                                "source_manifest": (str(Path(e2e["source_manifest_root"]) / name / f"{source}.json").replace("\\", "/")
                                                                    if source != "synthetic" else None),
                                                "min_input_tokens": e2e["synthetic_min_input_tokens"] if source == "synthetic" else 0,
                                                "document_target_tokens": e2e["longbench_target_tokens"] if source == "longbench" else None,
                                                "scbench_tasks": e2e["scbench_tasks"] if source == "scbench" else None,
                                                "scbench_samples_per_config": e2e["scbench_samples_per_config"] if source == "scbench" else None,
                                                "scbench_source_ids": e2e["scbench_source_ids"] if source == "scbench" else None,
                                                "scbench_overflow_body_tokens": e2e["scbench_overflow_body_tokens"] if source == "scbench" else None,
                                                "queries_per_document": e2e["queries_per_document"],
                                                "max_queries_per_document": e2e["max_queries_per_document"],
                                                "mrc_rounds": e2e["mrc_rounds"],
                                                "schedule": schedule})
    return list(cases.values())


def e2e_input_reference(root: Path, case: dict) -> Path:
    # Cache/storage settings and independent repetitions cannot select another
    # request trace. Certify the same frozen inputs across the whole comparison.
    paired = {k: v for k, v in case.items()
              if k not in ("scenario", "case_id", "groups", "l1_size_gib",
                           "repeat", "retain", "policy_optimizations", "cooldown_seconds")}
    return root / "input_tokenization" / f"{case_id(paired)}.json"


def e2e_command(case: dict, directory: Path, python: str, *,
                lookup_metrics_timeout_s: float = DEFAULT_LOOKUP_METRICS_TIMEOUT_S) -> list[str]:
    command = [python, str(ROOT / f"benchmarks/LMCache_e2e/benchmark_{case['engine']}_lmcache_tlrc.py"),
               "--model-name", case["model"], "--data-source", case["source"], "--workload", case["workload"],
               "--scenarios", case["scenario"], "--token-pairs", f"({case['context_tokens']},{case['output_tokens']})",
               "--request-concurrency", str(case["concurrency"]), "--sample-limit", str(case["sample_limit"]),
               "--iters", str(case["passes"]), "--l1-size-gb", str(case["l1_size_gib"]),
               "--seed", str(case["seed"]), "--output-dir", str(directory), "--run-id", case["case_id"],
               "--l2-prefetch-policy", "retain" if case["retain"] else "default"]
    command += ["--policy-optimizations" if case["policy_optimizations"] else "--no-policy-optimizations"]
    command += ["--workset-min-tokens", str(case["workset_min_tokens"]),
                "--workset-max-sources", str(case["workset_max_sources"]),
                "--hot-source-count", str(case["hot_source_count"]),
                "--cold-requests-per-hot", str(case["cold_requests_per_hot"])]
    command += ["--codec-chunk-size", "65536"]
    command += ["--lookup-metrics-timeout-s", str(lookup_metrics_timeout_s)]
    reference = e2e_input_reference(directory.parent.parent, case)
    command += ["--input-tokenization-reference", str(reference)]
    command += ["--min-input-tokens", str(case["min_input_tokens"])]
    command += ["--context-window-limit", str(case["context_window_limit"])]
    if case["document_target_tokens"] is not None:
        command += ["--longbench-target-tokens", str(case["document_target_tokens"])]
    if case["source_manifest"]:
        command += ["--source-manifest", case["source_manifest"]]
    if case["source"] == "scbench":
        command += ["--scbench-task-filter", *case["scbench_tasks"],
                    "--scbench-samples-per-config", str(case["scbench_samples_per_config"])]
        command += ["--scbench-source-ids", *map(str, case["scbench_source_ids"])]
        command += ["--scbench-overflow-body-tokens", str(case["scbench_overflow_body_tokens"])]
    if case["source"] == "synthetic" and case["workload"] == "long-doc-qa":
        command += ["--ldqa-document-length", str(case["context_tokens"])]
    if case["schedule"]:
        command += ["--mrc-schedule-policy", case["schedule"], "--mrc-rounds", str(case["mrc_rounds"])]
    command += ["--ldqa-query-per-document", str(case["queries_per_document"]),
                "--ldqa-max-queries-per-document", str(case["max_queries_per_document"])]
    command += engine_option_arguments(case["engine_options"], case["engine"])
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmarks/configs/matrix_config.json")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--sources", nargs="+", choices=("scbench", "sharegpt", "synthetic", "longbench"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--export-kv-snapshot", action="store_true", help="Keep one bounded attention-KV sample for ablation")
    parser.add_argument("--snapshot-model", help="Snapshot source model; defaults to the first selected KV model")
    parser.add_argument("--snapshot-max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--run-repeats", type=int)
    parser.add_argument("--l1-budgets-gib", nargs="+", type=float,
                        help="CPU L1 capacities for every selected E2E group; one value runs one capacity")
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--engine", choices=("vllm", "sglang"))
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--policy-ablation", action="store_true",
                        help="Run both native and optimized policies for each E2E condition")
    policy.add_argument("--policy-optimizations", action=argparse.BooleanOptionalAction,
                        default=None, help="Override the E2E project-policy ablation switch")
    parser.add_argument("--lookup-metrics-timeout-s", type=lookup_metrics_timeout,
                        help="LMCache metrics stabilization budget; defaults to 60 seconds")
    parser.allow_abbrev = False
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--tp-size", type=int)
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--l1-read-ttl-seconds", type=int)
    parser.add_argument("--l1-write-ttl-seconds", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--kv-cache-memory-bytes", type=int)
    parser.add_argument("--chunk-size", type=chunk_size_argument)
    args = parser.parse_args()
    config = json.loads(workspace_path(args.config).read_text(encoding="utf-8"))
    if args.lookup_metrics_timeout_s is not None:
        config["e2e"]["lookup_metrics_timeout_s"] = args.lookup_metrics_timeout_s
    try:
        metrics_timeout = lookup_metrics_timeout(
            config["e2e"].get("lookup_metrics_timeout_s", DEFAULT_LOOKUP_METRICS_TIMEOUT_S))
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    config["gpu"] = args.gpu
    if args.engine:
        config["e2e"]["engine"] = args.engine
    if any(group.startswith("e2e") for group in args.groups):
        config["e2e"]["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.iters is not None:
        config["micro"]["iters"] = args.iters
    if args.run_repeats is not None:
        config["e2e"]["run_repeats"] = args.run_repeats
    if args.l1_budgets_gib:
        config["e2e"]["capacity_gib"] = args.l1_budgets_gib
    if args.policy_optimizations is not None:
        config["e2e"]["policy_optimizations"] = args.policy_optimizations
    if config["micro"]["iters"] < 1 or config["e2e"]["run_repeats"] < 1 or args.gpu < 0:
        parser.error("Iterations, repeats and GPU index are invalid")
    if not config["e2e"]["capacity_gib"] or any(
        isinstance(value, bool) or not math.isfinite(value) or value <= 0 or not float(value).is_integer()
        for value in config["e2e"]["capacity_gib"]
    ):
        parser.error("L1 budgets must be a nonempty list of positive integer GiB values")
    e2e = config["e2e"]
    if not 0 <= e2e["synthetic_min_input_tokens"] <= e2e["synthetic_input_tokens"]:
        parser.error("synthetic_min_input_tokens must be within the synthetic input cap")
    if e2e["synthetic_input_tokens"] + e2e["output_tokens"] + 16 > e2e["context_window_limit"]:
        parser.error("Synthetic input plus output and safety margin exceeds context_window_limit")
    engine_overrides = {name: getattr(args, name) for name in (
        "tensor_parallel_size", "tp_size", "gpu_memory_utilization", "kv_cache_memory_bytes", "chunk_size",
        "mem_fraction_static", "page_size", "l1_read_ttl_seconds", "l1_write_ttl_seconds")
        if getattr(args, name) is not None}
    cases = expand(config, list(dict.fromkeys(args.groups)), args.models, engine_overrides,
                   policy_ablation=args.policy_ablation)
    if args.sources:
        cases = [case for case in cases if case.get("source") in args.sources]
    if not cases:
        parser.error("No cases match the selected groups/models/sources")
    snapshot_spec = None
    if args.export_kv_snapshot:
        kv_cases = [case for case in cases if case["kind"] == "kv"]
        if not kv_cases or args.snapshot_max_bytes < 1:
            parser.error("Snapshot export requires KV cases and a positive byte limit")
        snapshot_spec = {"model": args.snapshot_model or kv_cases[0]["model"],
            "context_tokens": config["micro"]["context_tokens"],
            "chunk_tokens": config["micro"]["chunk_tokens"], "max_bytes": args.snapshot_max_bytes}
        if not any(snapshot_source_case(case, snapshot_spec) for case in kv_cases):
            parser.error("Selected cases do not include the snapshot model's base context and logical chunk")
    elif args.snapshot_model:
        parser.error("snapshot-model requires --export-kv-snapshot")
    preview = {"unique_cases": len(cases), "by_kind": dict(Counter(c["kind"] for c in cases))}
    if args.dry_run:
        preview["cases"] = cases
        preview["snapshot_export"] = snapshot_spec
    print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return 0
    run_id = args.run_id or datetime.now().strftime("matrix_%Y%m%d-%H%M%S")
    if Path(run_id).name != run_id or run_id in (".", "..") or any(c in run_id for c in "\\/:"):
        parser.error("run-id must be a directory name, not a path")
    result_base = (ROOT / "BM_results").resolve()
    root = (result_base / run_id).resolve()
    if root == result_base or root.parent != result_base:
        parser.error("run-id must resolve to a direct child of BM_results")
    try:
        identity = execution_identity(cases, args.python)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(f"Cannot establish benchmark execution identity: {error}")
    manifest = {"schema_version": MATRIX_MANIFEST_SCHEMA_VERSION, "config": config, "cases": cases, "python": args.python,
                "input_file_metadata": input_inventory(cases),
                "snapshot_export": snapshot_spec, "execution_identity": identity}
    if root.exists():
        if not args.resume or not (root / "manifest.json").exists():
            parser.error("Run directory already exists; choose a new run-id or --resume")
        previous_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        try:
            validate_matrix_manifest(previous_manifest)
        except ValueError as exc:
            parser.error(str(exc))
        if previous_manifest != manifest:
            parser.error("Resume requires the same settings, input files, source content and selected worker runtime; use a new run-id after changing code or environment")
    else:
        write_json(root / "manifest.json", manifest)
    pending = []
    for case in cases:
        directory = root / "cases" / case["case_id"]
        status = directory / "status.json"
        if args.resume and status.exists() and json.loads(status.read_text())["status"] == "complete":
            try:
                validate_completion_receipt(directory, case, identity)
            except (OSError, ValueError, TypeError) as error:
                parser.error(f"Cannot safely skip completed case: {error}")
            if case["kind"] == "e2e":
                reference = e2e_input_reference(root, case)
                try:
                    if read_input_reference(reference) is None:
                        raise ValueError("Completed E2E case lacks a prepared-input reference")
                except (ValueError, RuntimeError) as error:
                    parser.error(f"{error}; use a new run-id instead of mixing preparation versions")
            continue
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "config.json", case)
        pending.append(case)
    snapshot_path = root / "snapshots" / "kv.safetensors"
    if (snapshot_spec and not snapshot_is_complete(snapshot_path, snapshot_spec)
            and not any(snapshot_source_case(case, snapshot_spec) for case in pending)):
        raise RuntimeError("KV snapshot is missing/invalid but its source cases are already complete. "
                           "Restore the original snapshot and receipt, or use a new run; no hidden prefill is performed.")
    bundles: dict[tuple, list] = defaultdict(list)
    for case in pending:
        # A model stays resident in one KV worker; each context is generated once.
        key = (case["kind"], case["model"]) if case["kind"] != "e2e" else ("e2e", case["case_id"])
        bundles[key].append(case)
    failures = 0
    for index, bundle in enumerate(bundles.values()):
        first = bundle[0]
        device_count = 1
        if first["kind"] == "e2e":
            tp_key = "tensor_parallel_size" if first["engine"] == "vllm" else "tp_size"
            device_count = first["engine_options"].get(tp_key) or 1
        selected_devices = (select_engine_devices(args.gpu, device_count, os.environ.get("CUDA_VISIBLE_DEVICES"))
                            if first["kind"] == "e2e" else None)
        device_telemetry = [
            {"logical_gpu": args.gpu + rank,
             "device_id": None if selected_devices is None else selected_devices[rank],
             **cool_gpu(args.gpu + rank, config["cooldown_seconds"] if rank == 0 else 0)}
            for rank in range(device_count)]
        telemetry = {**device_telemetry[0], "devices": device_telemetry}
        attempt = f"{first['case_id']}_{time.time_ns()}"
        log = root / "logs" / f"worker_{attempt}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        for case in bundle:
            write_json(root / "cases" / case["case_id"] / "logs" / "worker.json",
                       {"log": str(log), "device_samples": str(log.with_suffix(".gpu.csv"))})
            write_json(root / "cases" / case["case_id"] / "worker_identity.json",
                       identity["workers"][worker_key(case)])
        if first["kind"] == "e2e":
            interpreter = identity["workers"][worker_key(first)]["requested_interpreter"]
            command = e2e_command(first, root / "cases" / first["case_id"], interpreter,
                                  lookup_metrics_timeout_s=metrics_timeout)
            write_json(root / "cases" / first["case_id"] / "engine_launch.json",
                       {"command": command, "cuda_visible_devices": selected_devices})
        else:
            bundle_path = root / "logs" / f"worker_{attempt}.json"
            write_json(bundle_path, {"root": str(root), "cases": bundle, "continue_on_error": args.continue_on_error,
                                    "snapshot_export": snapshot_spec if first["kind"] == "kv" else None})
            command = [args.python, str(ROOT / "benchmarks/pythonAPI/benchmark_suite.py"), str(bundle_path)]
        print(f"[worker] {first['kind']} model={first['model']} cases={len(bundle)} log={log}", flush=True)
        with ExitStack() as monitors, log.open("w", encoding="utf-8") as stream:
            for rank in range(device_count):
                sample_path = log.with_suffix(".gpu.csv" if rank == 0 else f".gpu-rank{rank}.csv")
                monitors.enter_context(device_monitor(args.gpu + rank, sample_path))
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if first["kind"] == "e2e":
                env["CUDA_VISIBLE_DEVICES"] = ",".join(selected_devices)
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                # Allow Python's finally blocks to reap serving children.
                import signal
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                process.wait()
                raise
        if first["kind"] == "e2e":
            directory = root / "cases" / first["case_id"]
            write_json(directory / "boundary_telemetry.json", telemetry)
            write_json(directory / "launcher_runtime.json", runtime_info())
            write_json(directory / "status.json", {"status": "complete" if code == 0 else "failed", "returncode": code})
        for case in bundle:
            directory = root / "cases" / case["case_id"]
            status_path = directory / "status.json"
            if status_path.exists() and json.loads(status_path.read_text())["status"] == "complete":
                try:
                    write_completion_receipt(directory, case, identity)
                except (OSError, ValueError, TypeError) as error:
                    write_json(status_path, {"status": "failed", "error": str(error)})
                    print(f"[failed] invalid completion for {case['case_id']}: {error}", file=sys.stderr, flush=True)
                    code = code or 1
        if code:
            print(f"[failed] worker returncode={code}; log={log}", file=sys.stderr, flush=True)
            failures += 1
            for case in bundle:
                status_path = root / "cases" / case["case_id"] / "status.json"
                if not status_path.exists() or json.loads(status_path.read_text())["status"] == "running":
                    write_json(status_path, {"status": "failed", "returncode": code, "log": str(log)})
            append_jsonl(root / "failures.jsonl", {"cases": [c["case_id"] for c in bundle], "returncode": code, "log": str(log)})
            text = log.read_text(encoding="utf-8", errors="replace")
            if first["kind"] == "e2e":
                for server_log in directory.rglob("*.log"):
                    text += server_log.read_text(encoding="utf-8", errors="replace")
            if (code in (70, -11, 139, -6, 134) or fatal_gpu_error(text)
                    or "[cleanup-failed]" in text or not args.continue_on_error):
                break
    from common.summarize_results import summarize
    summarize(root)
    if snapshot_spec and not snapshot_is_complete(snapshot_path, snapshot_spec):
        append_jsonl(root / "failures.jsonl", {"error": "Required KV snapshot was not completed"})
        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
