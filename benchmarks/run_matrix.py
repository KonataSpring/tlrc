#!/usr/bin/env python3
"""Expand auditable experiment cases; dry-run requires only the standard library."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment_utils import ROOT, append_jsonl, case_id, cool_gpu, device_monitor, fatal_gpu_error, runtime_info, snapshot_is_complete, workspace_path, write_json

GROUPS = ("weight", "kv", "kv-context", "kv-chunk", "e2e", "e2e-context", "e2e-concurrency",
          "e2e-retention", "e2e-prefix", "e2e-tier")


def benchmark_source_digest() -> str:
    digest = hashlib.sha256()
    for source in sorted((ROOT / "benchmarks").rglob("*.py")):
        digest.update(source.relative_to(ROOT).as_posix().encode())
        digest.update(source.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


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
    return files


def expand(config: dict, groups: list[str], models: list[str] | None) -> list[dict]:
    cases: dict[str, dict] = {}
    micro, e2e = config["micro"], config["e2e"]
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
                                                selection_context_tokens=max(micro["contexts"]))
                                if representation == "bftc":
                                    case.update(compression_mode=micro["compression_mode"], algorithm=micro["algorithm"],
                                                codec_chunk_size=micro["codec_chunk_size"], backend="low_level",
                                                execution_mode="single_stream", workspace_reuse=micro["workspace_reuse"])
                                add(group, case)
                continue
            contexts = e2e["contexts"] if group == "e2e-context" else [e2e["context_tokens"]]
            concurrencies = e2e["concurrencies"] if group == "e2e-concurrency" else [e2e["concurrency"]]
            budgets = e2e["capacity_gib"] if group == "e2e-retention" else [e2e["l1_size_gib"]]
            if not budgets:
                raise ValueError("e2e-retention requires explicit --l1-budgets-gib from workload calibration")
            workloads = [("scbench", "long-doc-qa"), ("longbench", "long-doc-qa"),
                         ("sharegpt", "multi-round-chat")]
            if group in ("e2e-prefix", "e2e-tier", "e2e-retention"):
                workloads = [("synthetic", "long-doc-qa")]
            fractions = e2e["prefix_fractions"] if group == "e2e-prefix" else [None]
            cache_states = ["cold", "l1", "l2"] if group == "e2e-tier" else ["natural"]
            for repeat in range(e2e["run_repeats"]):
                for context in contexts:
                    for concurrency in concurrencies:
                        for budget in budgets:
                            for source, workload in workloads:
                                schedules = e2e["schedules"] if workload == "multi-round-chat" else [None]
                                for schedule in schedules:
                                    for fraction in fractions:
                                        for state in cache_states:
                                            for retain in ([False, True] if group == "e2e-retention" else [False]):
                                                variants = ["baseline", "bftc"]
                                                if repeat % 2:
                                                    variants.reverse()
                                                for variant in variants:
                                                    add(group, {"kind": "e2e", "model": name, "engine": e2e["engine"],
                                                        "source": source, "workload": workload, "scenario": variant,
                                                        "retain": retain, "context_tokens": context, "output_tokens": e2e["output_tokens"],
                                                        "concurrency": concurrency, "l1_size_gib": budget, "repeat": repeat + 1,
                                                        "passes": (1 if state == "cold" else 2 if state != "natural" or fraction is not None else e2e["passes"]),
                                                        "gpu_kv_cache_gib": e2e["gpu_kv_cache_gib"] if e2e["engine"] == "vllm" else None,
                                                        "sample_limit": e2e["sample_limit"],
                                                        "queries_per_document": 1 if state != "natural" or fraction is not None else e2e["queries_per_document"],
                                                        "max_queries_per_document": 1 if state != "natural" or fraction is not None else e2e["max_queries_per_document"],
                                                        "mrc_rounds": e2e["mrc_rounds"],
                                                        "schedule": schedule, "prefix_fraction": fraction, "cache_state": state})
    return list(cases.values())


def e2e_command(case: dict, directory: Path, python: str) -> list[str]:
    command = [python, str(ROOT / f"benchmarks/LMCache_e2e/benchmark_{case['engine']}_lmcache_bftc.py"),
               "--model-name", case["model"], "--data-source", case["source"], "--workload", case["workload"],
               "--scenarios", case["scenario"], "--token-pairs", f"({case['context_tokens']},{case['output_tokens']})",
               "--request-concurrency", str(case["concurrency"]), "--sample-limit", str(case["sample_limit"]),
               "--iters", str(case["passes"]), "--lmcache-l1-size-gb", str(case["l1_size_gib"]),
               "--seed", str(case["seed"]), "--output-dir", str(directory), "--run-id", case["case_id"],
               "--prefetch-policy", "retain" if case["retain"] else "default",
               "--cache-state", case["cache_state"]]
    command += ["--codec-chunk-size", "65536"]
    if case["engine"] == "vllm":
        command += ["--kv-cache-memory-bytes", str(int(case["gpu_kv_cache_gib"] * 2**30))]
    if case["source"] == "synthetic":
        command += ["--ldqa-document-length", str(case["context_tokens"])]
    if case["schedule"]:
        command += ["--mrc-schedule-policy", case["schedule"], "--mrc-rounds", str(case["mrc_rounds"])]
    if case["prefix_fraction"] is not None:
        command += ["--synthetic-prefix-fraction", str(case["prefix_fraction"])]
    command += ["--ldqa-query-per-document", str(case["queries_per_document"]),
                "--ldqa-max-queries-per-document", str(case["max_queries_per_document"])]
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmarks/matrix_config.json")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--sources", nargs="+", choices=("scbench", "sharegpt", "synthetic", "longbench"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", help="Explicit matrix directory inside BM_results (for suite orchestration)")
    parser.add_argument("--export-kv-snapshot", action="store_true", help="Keep one bounded attention-KV sample for ablation")
    parser.add_argument("--snapshot-model", help="Snapshot source model; defaults to the first selected KV model")
    parser.add_argument("--snapshot-max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--run-repeats", type=int)
    parser.add_argument("--l1-budgets-gib", nargs="+", type=float)
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--engine", choices=("vllm", "sglang"))
    parser.add_argument("--l1-size-gib", type=float)
    args = parser.parse_args()
    config = json.loads(workspace_path(args.config).read_text(encoding="utf-8"))
    config["gpu"] = args.gpu
    if args.engine:
        config["e2e"]["engine"] = args.engine
    if args.l1_size_gib is not None:
        if args.l1_size_gib <= 0:
            parser.error("l1-size-gib must be positive")
        config["e2e"]["l1_size_gib"] = args.l1_size_gib
    if args.iters is not None:
        config["micro"]["iters"] = args.iters
    if args.run_repeats is not None:
        config["e2e"]["run_repeats"] = args.run_repeats
    if args.l1_budgets_gib:
        config["e2e"]["capacity_gib"] = args.l1_budgets_gib
    if config["micro"]["iters"] < 1 or config["e2e"]["run_repeats"] < 1 or args.gpu < 0:
        parser.error("Iterations, repeats and GPU index are invalid")
    if any(value <= 0 for value in config["e2e"]["capacity_gib"]):
        parser.error("L1 budgets must be positive")
    cases = expand(config, list(dict.fromkeys(args.groups)), args.models)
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
    if any(case.get("engine") == "sglang" and case.get("cache_state") != "natural" for case in cases):
        parser.error("Controlled tier experiments are vLLM-only; SGLang model/connector support is a separate validation")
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
    if args.output_dir and args.run_id:
        parser.error("Use either --output-dir or --run-id")
    root = workspace_path(args.output_dir) if args.output_dir else (result_base / run_id).resolve()
    if root == result_base or not root.is_relative_to(result_base):
        parser.error("Output must be a subdirectory of BM_results")
    if not args.output_dir and root.parent != result_base:
        parser.error("run-id must resolve to a direct child of BM_results")
    manifest = {"config": config, "cases": cases, "python": args.python,
                "benchmark_source_digest": benchmark_source_digest(), "input_file_metadata": input_inventory(cases),
                "snapshot_export": snapshot_spec}
    if root.exists():
        if not args.resume or not (root / "manifest.json").exists():
            parser.error("Run directory already exists; choose a new run-id or --resume")
        if json.loads((root / "manifest.json").read_text(encoding="utf-8")) != manifest:
            parser.error("Resume requires the same complete manifest; use a new run-id after changing settings")
    else:
        write_json(root / "manifest.json", manifest)
    pending = []
    for case in cases:
        directory = root / "cases" / case["case_id"]
        status = directory / "status.json"
        if (args.resume and status.exists() and json.loads(status.read_text())["status"] == "complete"
                and (directory / "runs.csv").exists()
                and (case["kind"] != "e2e" or (directory / "requests.jsonl").exists())):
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
        telemetry = cool_gpu(args.gpu, config["cooldown_seconds"])
        attempt = f"{first['case_id']}_{time.time_ns()}"
        log = root / "logs" / f"worker_{attempt}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        for case in bundle:
            write_json(root / "cases" / case["case_id"] / "logs" / "worker.json",
                       {"log": str(log), "device_samples": str(log.with_suffix(".gpu.csv"))})
        if first["kind"] == "e2e":
            interpreter = os.environ.get(f"{first['engine'].upper()}_PYTHON", args.python)
            command = e2e_command(first, root / "cases" / first["case_id"], interpreter)
        else:
            bundle_path = root / "logs" / f"worker_{attempt}.json"
            write_json(bundle_path, {"root": str(root), "cases": bundle, "continue_on_error": args.continue_on_error,
                                    "snapshot_export": snapshot_spec if first["kind"] == "kv" else None})
            command = [args.python, str(ROOT / "benchmarks/pythonAPI/benchmark_suite.py"), str(bundle_path)]
        print(f"[worker] {first['kind']} model={first['model']} cases={len(bundle)} log={log}", flush=True)
        with device_monitor(args.gpu, log.with_suffix(".gpu.csv")), log.open("w", encoding="utf-8") as stream:
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if first["kind"] == "e2e":
                visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
                if visible != [""] and args.gpu >= len(visible):
                    raise ValueError("GPU index is outside CUDA_VISIBLE_DEVICES")
                env["CUDA_VISIBLE_DEVICES"] = visible[args.gpu] if visible != [""] else str(args.gpu)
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
            if code in (70, -11, 139, -6, 134) or fatal_gpu_error(text) or not args.continue_on_error:
                break
    from summarize_results import summarize
    summarize(root)
    if snapshot_spec and not snapshot_is_complete(snapshot_path, snapshot_spec):
        append_jsonl(root / "failures.jsonl", {"error": "Required KV snapshot was not completed"})
        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
