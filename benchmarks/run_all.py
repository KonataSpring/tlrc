#!/usr/bin/env python3
"""Five experiment groups in dependency order, with no inference inside ablation."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiment_utils import ROOT, snapshot_is_complete, workspace_path, write_json
from run_matrix import GROUPS, benchmark_source_digest, expand, input_inventory


def checkpoint_files(model: str) -> list[str]:
    directory = (ROOT / "model" / model).resolve()
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = [(directory / name).resolve() for name in sorted(set(mapping.values()))]
    else:
        files = sorted(directory.glob("*.safetensors"))
    if not files or any(not file.is_relative_to(directory) or not file.is_file() for file in files):
        raise FileNotFoundError(f"Incomplete safetensors checkpoint: {directory}")
    return [str(file) for file in files]


def run_process(command: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Matrix children relay this to workers and wait for server cleanup.
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            process.wait()
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmarks/matrix_config.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--ablation-model", help="One selected model supplying both ablation corpora")
    parser.add_argument("--snapshot-max-mib", type=int, default=64)
    parser.add_argument("--e2e-groups", nargs="+", choices=[g for g in GROUPS if g.startswith("e2e")], default=["e2e"])
    parser.add_argument("--l1-budgets-gib", nargs="+", type=float)
    parser.add_argument("--iters", type=int, help="Performance iterations; dtype checks remain one iteration")
    parser.add_argument("--run-repeats", type=int, help="Independent E2E restarts")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.run_id:
        parser.error("--resume requires the original --run-id")
    if args.gpu < 0 or args.snapshot_max_mib < 1:
        parser.error("GPU index and snapshot size are invalid")
    if "e2e" not in args.e2e_groups:
        parser.error("The suite always includes e2e: SCBench, LongBench-v2 and ShareGPT")
    config = json.loads(workspace_path(args.config).read_text(encoding="utf-8"))
    config["gpu"] = args.gpu
    if args.iters is not None:
        config["micro"]["iters"] = args.iters
    if args.run_repeats is not None:
        config["e2e"]["run_repeats"] = args.run_repeats
    if args.l1_budgets_gib:
        config["e2e"]["capacity_gib"] = args.l1_budgets_gib
    if config["micro"]["iters"] < 1 or config["micro"]["warmup"] < 0 or config["e2e"]["run_repeats"] < 1:
        parser.error("Invalid iteration/warmup/repeat count")
    if any(value <= 0 for value in config["e2e"]["capacity_gib"]):
        parser.error("L1 budgets must be positive")
    groups = {"weight": ["weight"], "kv": ["kv", "kv-context", "kv-chunk"],
              "e2e": list(dict.fromkeys(args.e2e_groups))}
    expanded = {name: expand(config, selected, args.models) for name, selected in groups.items()}
    if any(case.get("engine") == "sglang" and case.get("cache_state") != "natural" for case in expanded["e2e"]):
        parser.error("Controlled cache-tier experiments require vLLM")
    if not all(expanded.values()):
        parser.error("The selected models must produce cases for each system group")
    models = list(dict.fromkeys(case["model"] for case in expanded["weight"]))
    ablation_model = args.ablation_model or models[0]
    if ablation_model not in models:
        parser.error("ablation-model must be one of the selected main-experiment models")
    max_bytes = args.snapshot_max_mib * 2**20
    spec = {"model": ablation_model, "context_tokens": config["micro"]["context_tokens"],
            "chunk_tokens": config["micro"]["chunk_tokens"], "max_bytes": max_bytes}
    preview = {"order": ["dtype", "weight", "kv + snapshot export", "ablation (weights, KV)", "e2e"],
        "cases": {"dtype": 25, **{name: len(cases) for name, cases in expanded.items()},
                  "ablation_weights": 14, "ablation_kv": 14},
        "snapshot_export": spec, "extra_ablation_prefills": 0}
    print(json.dumps(preview, indent=2), flush=True)
    if args.dry_run:
        return 0
    run_id = args.run_id or datetime.now().strftime("suite_%Y%m%d-%H%M%S")
    base = (ROOT / "BM_results").resolve()
    root = (base / run_id).resolve()
    if root.parent != base or root == base or any(c in run_id for c in "\\/:"):
        parser.error("run-id must be a directory name inside BM_results")
    cases = [case for group in expanded.values() for case in group]
    inputs = input_inventory(cases)
    shard_lists = {model: checkpoint_files(model) for model in models}
    manifest = {"schema_version": 1, "config": config, "models": models, "e2e_groups": groups["e2e"],
        "python": args.python, "snapshot_export": spec, "input_file_metadata": inputs,
        "benchmark_source_digest": benchmark_source_digest(), "preview": preview}
    manifest_path = root / "suite_manifest.json"
    if root.exists():
        if not args.resume or not manifest_path.is_file():
            parser.error("Suite already exists: use a new run-id or --resume")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("Suite source, inputs or configuration changed; use a new run-id")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest)
    write_json(root / "config.json", config)
    matrix = [args.python, str(ROOT / "benchmarks/run_matrix.py"), "--config", str(root / "config.json"),
              "--gpu", str(args.gpu), "--python", args.python, "--models", *models]
    steps = [
        ("dtype", False, root / "dtype", [args.python, str(ROOT / "benchmarks/pythonAPI/benchmark_dtype.py")]),
        ("weight", True, root / "weight", matrix + ["--groups", *groups["weight"]]),
        ("kv", True, root / "kv", matrix + ["--groups", *groups["kv"], "--export-kv-snapshot",
            "--snapshot-model", ablation_model, "--snapshot-max-bytes", str(max_bytes)]),
        ("ablation_weights", False, root / "ablation/weights", [args.python,
            str(ROOT / "benchmarks/pythonAPI/benchmark_ablation.py"), "--snapshots", *shard_lists[ablation_model],
            "--max-bytes", str(max_bytes)]),
        ("ablation_kv", False, root / "ablation/kv", [args.python,
            str(ROOT / "benchmarks/pythonAPI/benchmark_ablation.py"), "--snapshots",
            str(root / "kv/snapshots/kv.safetensors"), "--max-bytes", str(max_bytes)]),
        ("e2e", True, root / "e2e", matrix + ["--groups", *groups["e2e"]]),
    ]
    write_json(root / "status.json", {"status": "running"})
    for name, is_matrix, destination, command in steps:
        if benchmark_source_digest() != manifest["benchmark_source_digest"] or input_inventory(cases) != inputs:
            write_json(root / "status.json", {"status": "failed", "stage": name, "error": "Source/input drift"})
            raise RuntimeError("Benchmark source or input files changed while the suite was running")
        receipt_path = root / "stages" / f"{name}.json"
        # Matrix stages always revalidate their manifests and per-case receipts.
        # Small experiments use new attempt directories after a failure, never overwrite evidence.
        if not is_matrix and args.resume and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            previous = (root / receipt["result_dir"]).resolve()
            if not previous.is_relative_to(root):
                raise ValueError("Stage receipt escapes the suite directory")
            status = previous / "status.json"
            if (receipt.get("status") == "complete" and status.is_file() and (previous / "runs.csv").is_file()
                    and json.loads(status.read_text(encoding="utf-8")).get("status") == "complete"):
                print(f"[skip] {name}", flush=True)
                continue
        if name.startswith("ablation") and not snapshot_is_complete(root / "kv/snapshots/kv.safetensors", spec):
            write_json(root / "status.json", {"status": "failed", "stage": name, "error": "Invalid KV snapshot"})
            raise RuntimeError("The KV stage did not provide a valid ablation snapshot")
        if is_matrix:
            command = command + ["--output-dir", str(destination)]
            if args.resume:
                command += ["--resume"]
        else:
            attempt = 1
            while (destination / f"attempt_{attempt:04d}").exists():
                attempt += 1
            destination = destination / f"attempt_{attempt:04d}"
            command = command + ["--results-dir", str(destination), "--gpu", str(args.gpu),
                                  "--seed", str(config["seed"])]
            if name.startswith("ablation"):
                command += ["--iters", str(config["micro"]["iters"]), "--warmup", str(config["micro"]["warmup"])]
        log = root / "logs" / f"{name}_{time.time_ns()}.log"
        receipt = {"status": "running", "result_dir": destination.relative_to(root).as_posix(),
                   "command": command, "log": log.relative_to(root).as_posix()}
        write_json(receipt_path, receipt)
        print(f"[start] {name}; log={log}", flush=True)
        try:
            code = run_process(command, log)
        except BaseException as error:
            write_json(receipt_path, {**receipt, "status": "interrupted", "error": repr(error)})
            write_json(root / "status.json", {"status": "interrupted", "stage": name})
            raise
        if name == "kv" and code == 0 and not snapshot_is_complete(root / "kv/snapshots/kv.safetensors", spec):
            code = 1
        write_json(receipt_path, {**receipt, "status": "complete" if code == 0 else "failed", "returncode": code})
        if code:
            write_json(root / "status.json", {"status": "failed", "stage": name, "returncode": code})
            print(f"[stop] {name} failed; inspect {log}", file=sys.stderr)
            return 1
    write_json(root / "status.json", {"status": "complete", "groups": 5})
    print(f"[complete] results={root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
