#!/usr/bin/env python3
"""GPU worker for expanded microbenchmark cases; invoked by common/run_matrix.py."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import append_jsonl, cool_gpu, fatal_gpu_error, runtime_info, write_csv, write_json
from common.experiment_utils import REPRESENTATION_CHOICES
from benchmark_snapshots import export_kv_snapshot
import benchmark_common as cm
import benchmark_weight as weight
import benchmark_kvcache as kv

torch = cm.torch
TIERS = {"gpu": "l1_gpu", "cpu": "l2_cpu", "ssd": "l4_ssd"}


def options(case: dict, temp_root: Path):
    base = ["--model-name", case["model"], "--gpu", str(case["gpu"]),
            "--verify", str(case["verify"]), "--generate-report", str(case["generate_report"]),
            "--algorithms", case.get("algorithm", "ans"), "--chunk-size", str(case.get("codec_chunk_size", 65536)),
            "--compression-mode", case.get("compression_mode", "exp"), "--workspace-reuse", str(case.get("workspace_reuse", 1))]
    if case["kind"] == "weight":
        args = weight.parse_args(base + ["--scope", "full_model", "--temp-root", str(temp_root)])
    else:
        args = kv.parse_args(base + ["--context-tokens", str(case["context_tokens"]),
                                    "--chunk-tokens", str(case["chunk_tokens"]),
                                    "--sample-limit", str(case["sample_limit"]),
                                    "--prefill-chunk-tokens", str(case["prefill_chunk_tokens"])])
        args.selection_context_tokens = case["selection_context_tokens"]
    return args


def rechunk(sample, chunk_tokens: int, directory: Path):
    tensors = kv.load_raw_kv_tensors_from_file(sample.raw_kv_path)
    selected = OrderedDict()
    for name, source in tensors.items():
        if ".key.chunk_" in name or ".value.chunk_" in name:
            base = name.rsplit(".chunk_", 1)[0]
            if name.rsplit(".chunk_", 1)[1] != "0000":
                raise ValueError("Expected a full per-layer source snapshot before rechunking")
            for part, begin in enumerate(range(0, source.shape[2], chunk_tokens)):
                selected[f"{base}.chunk_{part:04d}"] = source[:, :, begin:begin + chunk_tokens, :].contiguous()
        else:
            selected[name] = source
    target = directory / f"{sample.raw_kv_path.stem}_chunk{chunk_tokens}.safetensors"
    kv.safe_save_file(dict(selected), str(target))
    return replace(sample, raw_kv_path=target, kv_chunk_tokens=chunk_tokens, tensor_count=len(selected),
                   full_chunk_count=(sample.prompt_tokens + chunk_tokens - 1) // chunk_tokens)


def main() -> int:
    bundle = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root, cases = Path(bundle["root"]), bundle["cases"]
    if any(case["representation"] not in REPRESENTATION_CHOICES for case in cases):
        raise ValueError("microbenchmark representations must be raw or tlr")
    first = cases[0]
    torch.cuda.set_device(first["gpu"])
    device = torch.device("cuda", first["gpu"])
    results = {case["case_id"]: [] for case in cases}
    failed = set()
    for case in cases:
        directory = root / "cases" / case["case_id"]
        write_json(directory / "status.json", {"status": "running"})
        write_json(directory / "runtime.json", {**runtime_info(), "torch_cuda": torch.version.cuda,
                   "gpu_name": torch.cuda.get_device_name(device),
                   "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory})
        # A failed worker can be retried, but old partial rows must not be counted twice.
        (directory / "runs.jsonl").write_text("", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="snapshots-", dir=root) as temporary:
        temp_root = Path(temporary)
        args = options(first, temp_root)
        model_dir = cm.resolve_model_dir(cm.DEFAULT_MODEL_DIR, first["model"])
        tensors = layers = selection = None
        loaded_ms = raw_bytes = 0
        samples_by_context = {}
        model = None
        if first["kind"] == "weight":
            start = time.perf_counter()
            tensors = cm.load_model_tensors(model_dir)
            loaded_ms = (time.perf_counter() - start) * 1000
            layers = cm.build_layer_names(tensors)
            selection = weight.resolve_window_selections_from_inputs(args, tensors, layers)[0]
            raw_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
            for case in cases:
                write_json(root / "cases" / case["case_id"] / "snapshot.json", {
                    "source": str(model_dir), "scope": "complete supported checkpoint tensors",
                    "model_resident": False, "raw_bytes": raw_bytes,
                    "tensors": [{"name": name, "dtype": str(t.dtype), "shape": list(t.shape),
                                 "bytes": t.numel() * t.element_size()} for name, t in tensors.items()]})
            groups = {0: cases}
        else:
            model, tokenizer, config = kv.load_model_and_tokenizer(
                model_dir=model_dir, dtype_name_value=args.dtype, device=device, trust_remote_code=args.trust_remote_code)
            groups = defaultdict(list)
            for case in cases:
                groups[case["context_tokens"]].append(case)
            kv.validate_context_lengths_against_config(list(groups), config)
            dataset_dir = kv.resolve_dataset_dir(kv.DEFAULT_DATASET_ROOT, kv.DEFAULT_DATASET_REPO)
            dataset = kv.load_local_dataset(dataset_dir=dataset_dir, dataset_config=None, split=args.split)
        for context, context_cases in groups.items():
            if first["kind"] != "weight":
                generate_args = options(context_cases[0], temp_root)
                # Generate a full per-layer snapshot once, then slice it on CPU.
                generate_args.chunk_tokens = context
                generated = kv.materialize_samples(args=generate_args, model=model, tokenizer=tokenizer,
                    config=config, dataset=dataset, dataset_repo=kv.DEFAULT_DATASET_REPO,
                    raw_kv_root=temp_root, device=device)
                for chunk in {case["chunk_tokens"] for case in context_cases}:
                    samples_by_context[(context, chunk)] = [rechunk(sample, chunk, temp_root) for sample in generated]
                export_spec = bundle.get("snapshot_export")
                if (export_spec and first["model"] == export_spec["model"] and context == export_spec["context_tokens"]
                        and (context, export_spec["chunk_tokens"]) in samples_by_context):
                    sample = samples_by_context[(context, export_spec["chunk_tokens"])][0]
                    snapshot_target = (root / "snapshots" / "kv.safetensors").resolve()
                    if not snapshot_target.is_relative_to(root.resolve()):
                        raise ValueError("Snapshot export escapes the run directory")
                    export_kv_snapshot(sample.raw_kv_path, snapshot_target,
                        spec=export_spec, provenance={"model": first["model"], "seed": first["seed"],
                            "sample_id": sample.sample_id, "dataset_repo": sample.dataset_repo,
                            "dataset_split": sample.dataset_split, "dataset_row_index": sample.dataset_row_index,
                            "prompt_tokens": sample.prompt_tokens, "dtype": sample.dtype,
                            "kv_chunk_tokens": sample.kv_chunk_tokens, "source_run": str(root)})
                for case in context_cases:
                    write_json(root / "cases" / case["case_id"] / "snapshot.json", {
                        "source": "LongBench-v2 text prefill", "model_resident": True,
                        "generation_dtype": args.dtype,
                        "samples": [{**asdict(sample), "raw_kv_path": "temporary; removed on worker exit"}
                                    for sample in samples_by_context[(context, case["chunk_tokens"])]]})
            iterations = max(c["iters"] for c in context_cases)
            warmup = max(c["warmup"] for c in context_cases)
            for iteration in range(-warmup, iterations):
                order = list(context_cases)
                random.Random(first["seed"] + iteration).shuffle(order)
                for case in order:
                    identity = case["case_id"]
                    if identity in failed or iteration >= case["iters"] or iteration < -case["warmup"]:
                        continue
                    directory = root / "cases" / identity
                    args = options(case, temp_root)
                    telemetry = cool_gpu(case["gpu"], case["cooldown_seconds"])
                    append_jsonl(directory / "boundaries.jsonl", {"iteration": iteration + 1, **telemetry})
                    try:
                        window_start_ns = time.time_ns()
                        torch.cuda.reset_peak_memory_stats(device)
                        if case["kind"] == "weight":
                            common = dict(args=args, model_name=case["model"], tensors=tensors, layer_names=layers,
                                selection=selection, original_storage_bytes=raw_bytes,
                                model_tensor_load_ms=loaded_ms, iteration=iteration + 1)
                            if case["representation"] == "raw":
                                rows = [weight.run_one_raw_flow(model_dir=model_dir, **common)]
                            else:
                                rows = weight.run_one_tlrc_flow(**common, algorithm_name=case["algorithm"],
                                    chunk_size_override=case["codec_chunk_size"], execution_mode="multi_stream",
                                    batched_codec_backend="low_level", package_loader="cpp_mmap")
                        else:
                            rows = []
                            for sample in samples_by_context[(context, case["chunk_tokens"])]:
                                common = dict(args=args, sample=sample, tier=TIERS[case["tier"]],
                                    iteration=iteration + 1, device=device, temp_root=temp_root)
                                if case["representation"] == "raw":
                                    rows.append(kv.run_one_raw_flow(**common))
                                else:
                                    rows.append(kv.run_one_compressed_flow(**common,
                                        algorithm_name=case["algorithm"], chunk_size=case["codec_chunk_size"],
                                        backend="low_level", execution_mode="multi_stream", package_loader="cpp_mmap"))
                        window_end_ns = time.time_ns()
                        for result in rows:
                            row = {**asdict(result), "case_id": identity, "physical_tier": case["tier"],
                                   "matrix_result_schema_version": 1,
                                   "case_iteration_start_unix_ns": window_start_ns,
                                   "case_iteration_end_unix_ns": window_end_ns,
                                   "compression_mode": case.get("compression_mode", "raw"),
                                   "page_cache_state": "uncontrolled", "warmup": iteration < 0}
                            row["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                            row["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                            if row.get("status", "ok") != "ok":
                                raise RuntimeError(str(row.get("error", row)))
                            if iteration >= 0:
                                results[identity].append(row)
                                append_jsonl(directory / "runs.jsonl", row)
                                write_csv(directory / "runs.csv", results[identity])
                        if iteration == case["iters"] - 1:
                            expected = case["iters"] * (case["sample_limit"] if case["kind"] == "kv" else 1)
                            if len(results[identity]) != expected:
                                raise RuntimeError(f"Incomplete case: {len(results[identity])} rows, expected {expected}")
                            write_json(directory / "status.json", {"status": "complete", "rows": expected})
                    except Exception as error:
                        traceback.print_exc()
                        failed.add(identity)
                        write_json(directory / "status.json", {"status": "failed", "error": repr(error)})
                        append_jsonl(root / "failures.jsonl", {"case_id": identity, "error": repr(error)})
                        if fatal_gpu_error(str(error)):
                            return 70
                        if not bundle.get("continue_on_error", False):
                            return 1
            if first["kind"] != "weight":
                # Delete each context's snapshots as soon as every dependent case finishes.
                for sample in generated:
                    sample.raw_kv_path.unlink(missing_ok=True)
                    sample.raw_kv_path.with_suffix(".json").unlink(missing_ok=True)
                for key in [key for key in samples_by_context if key[0] == context]:
                    for sample in samples_by_context.pop(key):
                        sample.raw_kv_path.unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
