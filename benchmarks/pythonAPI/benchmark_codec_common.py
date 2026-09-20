"""Shared codec measurement internals for the independent dtype and ablation CLIs."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Mapping

import torch
import bftc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import append_jsonl, cool_gpu, runtime_info, workspace_path, write_csv, write_json

MODES = ("none", "direct", "exp", "sm", "both")
Corpus = tuple[str, Mapping[str, torch.Tensor]]


def add_run_arguments(parser: argparse.ArgumentParser, *, iters: int, warmup: int) -> None:
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--iters", type=int, default=iters)
    parser.add_argument("--warmup", type=int, default=warmup)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cooldown-seconds", type=float, default=1)
    parser.add_argument("--results-dir", required=True)


def validate_run_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.iters < 1 or args.warmup < 0 or args.gpu < 0 or args.cooldown_seconds < 0:
        parser.error("Invalid iteration, warmup, GPU index or cooldown value")
    output = workspace_path(args.results_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("results-dir must be new or empty; previous results are never overwritten")


def run_codec_cases(
    args: argparse.Namespace, *,
    build_corpora: Callable[[], tuple[Iterable[Corpus], dict[str, Any]]],
    configs: Iterable[tuple[str, str, int]], scope: str, performance_representative: bool,
) -> int:
    output = workspace_path(args.results_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output is not empty; use a new results-dir")
    output.mkdir(parents=True, exist_ok=True)
    try:
        corpora, description = build_corpora()
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
        scheduler = bftc.SchedulerOptions()
        scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
        scheduler.batched_codec_backend = bftc.BatchedCodecBackend.LOW_LEVEL
        scheduler.workspace_reuse = 1
        configs = list(dict.fromkeys(configs))
        manifest = {"args": vars(args), "runtime": runtime_info(), "inference": False,
                    "shuffle_ablation": False, "scope": scope, "configs": configs,
                    "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
                    **description}
        write_json(output / "manifest.json", manifest)
        return _measure(args, output, corpora, configs, device, scheduler, performance_representative)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": repr(error)})
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _measure(args, output, corpora, configs, device, scheduler, performance_representative) -> int:
    rows = []
    for dtype_name, cpu in corpora:
        gpu = {name: tensor.to(device) for name, tensor in cpu.items()}
        outputs = {name: torch.empty_like(tensor) for name, tensor in gpu.items()}
        raw_bytes = sum(t.numel() * t.element_size() for t in gpu.values())
        for iteration in range(-args.warmup, args.iters):
            ordered = list(configs)
            random.Random(args.seed + iteration).shuffle(ordered)
            for mode, algorithm, chunk in ordered:
                boundary = cool_gpu(args.gpu, args.cooldown_seconds)
                append_jsonl(output / "boundaries.jsonl", {"dtype": dtype_name, "mode": mode,
                    "algorithm": algorithm, "chunk": chunk, "iteration": iteration + 1, **boundary})
                codec = bftc.CodecOptions()
                codec.algorithm = getattr(bftc.CodecAlgorithm, algorithm.upper())
                codec.chunk_size = chunk
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                baseline = torch.cuda.memory_allocated(device)
                start = time.perf_counter()
                compressed = bftc.tensors_split_compress(
                    gpu, codec=codec, scheduler=scheduler, compression_mode=mode,
                    output_location="cuda", generate_report=False)
                torch.cuda.synchronize(device)
                encode_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                restored = bftc.tensors_decompress_merge(compressed.package, outputs=outputs,
                                                        scheduler=scheduler, generate_report=False)
                torch.cuda.synchronize(device)
                decode_ms = (time.perf_counter() - start) * 1000
                # Byte comparison is intentional: NaN payloads and signed zero matter.
                valid = all(torch.equal(outputs[name].contiguous().view(torch.uint8),
                                        source.contiguous().view(torch.uint8)) for name, source in gpu.items())
                prefix = bftc.serialize_compression_package_container_prefix(compressed.package.meta)
                # The prefix contains header + metadata, not backing payload storage.
                package_bytes = (len(prefix) + int(compressed.package.meta.exp_payload_bytes)
                                 + int(compressed.package.meta.sm_payload_bytes))
                if iteration >= 0:
                    rows.append({"dtype": dtype_name, "mode": mode, "algorithm": algorithm if mode != "none" else "none",
                                 "chunk_size": chunk if mode != "none" else 0, "iteration": iteration + 1,
                                 "raw_bytes": raw_bytes, "container_bytes": package_bytes,
                                 "ratio": raw_bytes / package_bytes, "encode_ms": encode_ms, "decode_ms": decode_ms,
                                 "encode_GBs": raw_bytes / encode_ms / 1e6, "decode_GBs": raw_bytes / decode_ms / 1e6,
                                 "torch_peak_increment_bytes": torch.cuda.max_memory_allocated(device) - baseline,
                                 "codec_data_types": ",".join(sorted({str(t.exp_codec_data_type) for t in compressed.package.meta.tensors})),
                                 "direct_byte_fallback_tensors": sum(int(t.direct_byte_fallback) for t in compressed.package.meta.tensors),
                                 "bitwise_equal": valid, "performance_representative": performance_representative})
                    append_jsonl(output / "runs.jsonl", rows[-1])
                    write_csv(output / "runs.csv", rows)
                del restored, compressed
                if not valid:
                    raise RuntimeError(f"Bitwise mismatch: {dtype_name}/{mode}/{algorithm}/{chunk}")
        del gpu, outputs
    write_json(output / "status.json", {"status": "complete", "rows": len(rows)})
    return 0
