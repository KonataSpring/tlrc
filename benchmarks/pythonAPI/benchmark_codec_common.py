"""Codec ablation measurement, bitwise verification and result recording."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Mapping

import torch
import tlrc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.tensor_bytes import assert_tensor_bitwise_equal
from common.experiment_utils import append_jsonl, cool_gpu, runtime_info, workspace_path, write_csv, write_json

MODES = ("none", "direct", "exp", "sm", "both")
Corpus = tuple[str, Mapping[str, torch.Tensor]]


@dataclass(frozen=True)
class CodecCase:
    mode: str
    algorithm: str
    chunk_size: int
    execution_mode: str = "multi_stream"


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
    configs: Iterable[CodecCase], scope: str, performance_representative: bool,
) -> int:
    output = workspace_path(args.results_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output is not empty; use a new results-dir")
    output.mkdir(parents=True, exist_ok=True)
    try:
        corpora, description = build_corpora()
        corpora = list(corpora)
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
        configs = list(dict.fromkeys(configs))
        schedulers = {}
        for execution_mode in dict.fromkeys(case.execution_mode for case in configs):
            scheduler = tlrc.SchedulerOptions()
            scheduler.execution_mode = tlrc.ExecutionMode.__members__[execution_mode.upper()]
            scheduler.batched_codec_backend = tlrc.BatchedCodecBackend.LOW_LEVEL
            scheduler.workspace_reuse = 1
            schedulers[execution_mode] = scheduler
        manifest = {"args": vars(args), "runtime": runtime_info(), "inference": False,
                    "scope": scope,
                    "configs": [asdict(case) for case in configs],
                    "corpora": [{"dtype": dtype_name, "tensor_count": len(tensors)}
                                for dtype_name, tensors in corpora],
                    "execution_scope": {
                        "input_location": "cuda", "output_location": "cuda",
                        "host_transfer_overlap_measured": False,
                        "grouping_note": "A single sampled tensor supplies one group; "
                                         "it cannot demonstrate cross-group batching benefits.",
                    },
                    "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
                    **description}
        write_json(output / "manifest.json", manifest)
        return _measure(args, output, corpora, configs, device, schedulers, performance_representative)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": repr(error)})
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _measure(
    args: argparse.Namespace, output: Path, corpora: list[Corpus],
    configs: list[CodecCase], device: torch.device, schedulers: Mapping[str, Any],
    performance_representative: bool,
) -> int:
    rows = []
    for dtype_name, cpu in corpora:
        gpu = {name: tensor.to(device) for name, tensor in cpu.items()}
        outputs = {name: torch.empty_like(tensor) for name, tensor in gpu.items()}
        raw_bytes = sum(t.numel() * t.element_size() for t in gpu.values())
        for iteration in range(-args.warmup, args.iters):
            ordered = list(configs)
            random.Random(args.seed + iteration).shuffle(ordered)
            for case in ordered:
                mode, algorithm, chunk = case.mode, case.algorithm, case.chunk_size
                scheduler = schedulers[case.execution_mode]
                boundary = cool_gpu(args.gpu, args.cooldown_seconds)
                append_jsonl(output / "boundaries.jsonl", {"dtype": dtype_name, "mode": mode,
                    "algorithm": algorithm, "chunk": chunk, "execution_mode": case.execution_mode,
                    "tensor_count": len(gpu), "iteration": iteration + 1, **boundary})
                codec = tlrc.CodecOptions()
                codec.algorithm = tlrc.CodecAlgorithm.__members__[algorithm.upper()]
                codec.chunk_size = chunk
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                baseline = torch.cuda.memory_allocated(device)
                start = time.perf_counter()
                compressed = tlrc.encode(
                    gpu, codec=codec, scheduler=scheduler, compression_mode=mode,
                    output_location="cuda", generate_report=False)
                torch.cuda.synchronize(device)
                encode_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                restored = tlrc.decode(compressed.package, outputs=outputs,
                                                        scheduler=scheduler, generate_report=False)
                torch.cuda.synchronize(device)
                decode_ms = (time.perf_counter() - start) * 1000
                # Byte comparison is intentional: NaN payloads and signed zero matter.
                for name, source in gpu.items():
                    assert_tensor_bitwise_equal(outputs[name], source, name=name)
                prefix = tlrc.serialize_tlr_package_container_prefix(compressed.package.meta)
                # The prefix contains header + metadata, not backing payload storage.
                package_bytes = (len(prefix) + int(compressed.package.meta.exp_payload_bytes)
                                 + int(compressed.package.meta.sm_payload_bytes))
                if iteration >= 0:
                    rows.append({"dtype": dtype_name, "mode": mode, "algorithm": algorithm if mode != "none" else "none",
                                 "chunk_size": chunk if mode != "none" else 0, "iteration": iteration + 1,
                                 "execution_mode": case.execution_mode, "tensor_count": len(gpu),
                                 "raw_bytes": raw_bytes, "container_bytes": package_bytes,
                                 "ratio": raw_bytes / package_bytes, "encode_ms": encode_ms, "decode_ms": decode_ms,
                                 "encode_GBs": raw_bytes / encode_ms / 1e6, "decode_GBs": raw_bytes / decode_ms / 1e6,
                                 "torch_peak_increment_bytes": torch.cuda.max_memory_allocated(device) - baseline,
                                 "codec_data_types": ",".join(sorted({str(t.exp_codec_data_type) for t in compressed.package.meta.tensors})),
                                 "direct_byte_fallback_tensors": sum(int(t.direct_byte_fallback) for t in compressed.package.meta.tensors),
                                 "bitwise_equal": True, "performance_representative": performance_representative})
                    append_jsonl(output / "runs.jsonl", rows[-1])
                    write_csv(output / "runs.csv", rows)
                del restored, compressed
        del gpu, outputs
    write_json(output / "status.json", {"status": "complete", "rows": len(rows)})
    return 0
