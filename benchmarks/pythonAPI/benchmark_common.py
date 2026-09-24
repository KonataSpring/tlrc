#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import benchmark_paths as layout

try:
    import torch
    from safetensors import safe_open
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing Python dependencies. Install at least: pip install torch safetensors"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.tensor_bytes import assert_tensor_bitwise_equal, logical_tensor_bytes
from common.experiment_utils import REPRESENTATION_CHOICES

try:
    import tlrc
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Failed to import tlrc. Install it first from the sibling repository, for example:\n"
        "  cd ../../src/tlrc/python\n"
        "  pip install --no-build-isolation --no-deps ."
    ) from exc


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"

SUPPORTED_DTYPES = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float8_e5m2: "fp8_e5m2",
    torch.float8_e4m3fn: "fp8_e4m3fn",
}

ALL_ALGORITHMS = [
    tlrc.CodecAlgorithm.ANS,
    tlrc.CodecAlgorithm.BITCOMP,
    tlrc.CodecAlgorithm.CASCADED,
    tlrc.CodecAlgorithm.GDEFLATE,
    tlrc.CodecAlgorithm.DEFLATE,
    tlrc.CodecAlgorithm.LZ4,
    tlrc.CodecAlgorithm.SNAPPY,
    tlrc.CodecAlgorithm.ZSTD,
]

ALGORITHM_BY_NAME = {str(algo.name).lower(): algo for algo in ALL_ALGORITHMS}

CHECKSUM_POLICY_BY_NAME = {
    "no_checksum": tlrc.ChecksumPolicy.NO_CHECKSUM,
    "compute_and_verify": tlrc.ChecksumPolicy.COMPUTE_AND_VERIFY,
}

BITSTREAM_KIND_BY_NAME = {
    "nvcomp_native": tlrc.BitstreamKind.NVCOMP_NATIVE,
    "raw": tlrc.BitstreamKind.RAW,
}

ANS_SCHEME_BY_NAME = {
    "auto": tlrc.ANSCompressionType.AUTO,
    "rans": tlrc.ANSCompressionType.RANS,
}

DECOMPRESS_BACKEND_CHOICES = [
    "default",
    "cuda",
    "gpu",
    "hardware",
    "hw",
    "de",
]

EXECUTION_MODE_BY_NAME = {
    "sequential": tlrc.ExecutionMode.SEQUENTIAL,
    "multi_stream": tlrc.ExecutionMode.MULTI_STREAM,
}

DEFAULT_EXECUTION_MODE = "multi_stream"
DEFAULT_BATCH_MEMORY_FRACTION = 0.90

ALGORITHM_SPECIFIC_CODEC_ARGUMENTS = {
    "ans": ["ans_scheme"],
    "bitcomp": ["bitcomp_algorithm"],
    "cascaded": [
        "cascaded_internal_chunk_bytes",
        "cascaded_rles",
        "cascaded_deltas",
        "cascaded_use_bp",
    ],
    "deflate": ["deflate_algorithm"],
    "gdeflate": ["gdeflate_algorithm"],
}

LAYER_NAME_PATTERNS = [
    re.compile(r"^(.+?\.layers\.\d+)(?:\.|$)"),
    re.compile(r"^(model\.layers\.\d+)(?:\.|$)"),
    re.compile(r"^(layers\.\d+)(?:\.|$)"),
    re.compile(r"^(transformer\.h\.\d+)(?:\.|$)"),
    re.compile(r"^(decoder\.layers\.\d+)(?:\.|$)"),
    re.compile(r"^(encoder\.layers\.\d+)(?:\.|$)"),
    re.compile(r"^(backbone\.layers\.\d+)(?:\.|$)"),
    re.compile(r"^(blocks\.\d+)(?:\.|$)"),
]


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def path_for_record(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def enum_name(value: Any) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name
    text = str(value)
    return text.split(".")[-1]


def lower_token(value: str) -> str:
    return str(value).strip().lower()


def positive_int(value: str) -> int:
    out = int(value)
    if out <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return out


def non_negative_int(value: str) -> int:
    out = int(value)
    if out < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return out


def zero_or_one_int(value: str) -> int:
    out = int(value)
    if out not in {0, 1}:
        raise argparse.ArgumentTypeError("value must be 0 or 1")
    return out


def batch_memory_fraction_float(value: str) -> float:
    out = float(value)
    if not (0.0 < out <= 1.0):
        raise argparse.ArgumentTypeError("value must be in (0, 1]")
    return out


def int_in_closed_range(value: str, minimum: int, maximum: int) -> int:
    out = int(value)
    if out < minimum or out > maximum:
        raise argparse.ArgumentTypeError(f"value must be in [{minimum}, {maximum}]")
    return out


def _enum_id(value: str, enum_type: Any) -> int:
    out = int(value)
    allowed = {int(member) for member in enum_type.__members__.values()}
    if out not in allowed:
        raise argparse.ArgumentTypeError(f"value must be one of {sorted(allowed)}")
    return out


def bitcomp_algorithm_int(value: str) -> int:
    return _enum_id(value, tlrc.BitcompAlgorithm)


def deflate_algorithm_int(value: str) -> int:
    return _enum_id(value, tlrc.DeflateAlgorithm)


def gdeflate_algorithm_int(value: str) -> int:
    return int_in_closed_range(value, 0, 5)


def cascaded_internal_chunk_bytes_int(value: str) -> int:
    out = int(value)
    fixed = tlrc.CodecOptions().cascaded_internal_chunk_bytes
    if out != fixed:
        raise argparse.ArgumentTypeError(f"nvCOMP 5.3 fixes cascaded internal chunk bytes at {fixed}")
    return out


def provided_algorithm_specific_argument_map(args: argparse.Namespace) -> dict[str, list[str]]:
    provided: dict[str, list[str]] = {}
    for algorithm_name, option_names in ALGORITHM_SPECIFIC_CODEC_ARGUMENTS.items():
        used = [name for name in option_names if getattr(args, name) is not None]
        if used:
            provided[algorithm_name] = used
    return provided


def validate_codec_argument_compatibility(args: argparse.Namespace) -> None:
    selected_algorithms = {str(name).lower() for name in args.algorithms}
    provided = provided_algorithm_specific_argument_map(args)
    invalid_messages: list[str] = []
    for algorithm_name, option_names in provided.items():
        if algorithm_name in selected_algorithms:
            continue
        formatted = ", ".join("--" + name.replace("_", "-") for name in option_names)
        invalid_messages.append(
            f"{formatted} can only be used when --algorithms includes {algorithm_name}"
        )
    if invalid_messages:
        raise SystemExit("Invalid codec argument combination:\n- " + "\n- ".join(invalid_messages))


def chunk_size_overrides_from_args(args: argparse.Namespace) -> list[int | None]:
    values = getattr(args, "chunk_size", None)
    if values is None:
        return [None]
    if isinstance(values, int):
        return [int(values)]

    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        chunk_size = int(value)
        if chunk_size in seen:
            continue
        seen.add(chunk_size)
        out.append(chunk_size)
    return out or [None]


def infer_layer_name(tensor_name: str) -> str:
    for pattern in LAYER_NAME_PATTERNS:
        match = pattern.match(tensor_name)
        if match:
            return match.group(1)
    return ""


def build_layer_names(tensors: OrderedDict[str, torch.Tensor]) -> dict[str, str]:
    layer_names: dict[str, str] = {}
    for name in tensors.keys():
        layer_name = infer_layer_name(name)
        if layer_name:
            layer_names[name] = layer_name
    return layer_names


def scheduler_options_to_dict(scheduler: Any) -> dict[str, Any]:
    return {
        "execution_mode": enum_name(scheduler.execution_mode),
        "enable_input_prefetch": int(scheduler.enable_input_prefetch),
        "pinned_memory_fraction": float(scheduler.pinned_memory_fraction),
        "input_staging_window_bytes": int(scheduler.input_staging_window_bytes),
        "batch_memory_fraction": float(scheduler.batch_memory_fraction),
        "batched_codec_backend": enum_name(scheduler.batched_codec_backend),
        "workspace_reuse": int(scheduler.workspace_reuse),
        "pinned_host_outputs": int(scheduler.pinned_host_outputs),
        "use_default_stream": int(scheduler.use_default_stream),
    }


def float_token(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def file_stem_for_codec(codec: Any, scheduler: Any) -> str:
    parts = [
        f"chunk{codec.chunk_size}",
        f"bitstream-{layout.sanitize_token(enum_name(codec.bitstream_mode).lower())}",
        f"checksum-{layout.sanitize_token(enum_name(codec.checksum_mode).lower())}",
    ]

    algorithm_name = enum_name(codec.algorithm)
    if algorithm_name == "ANS":
        parts.append(f"ans-{layout.sanitize_token(enum_name(codec.ans_scheme).lower())}")
    elif algorithm_name == "BITCOMP":
        parts.append(f"bitcomp-{int(codec.bitcomp_algorithm)}")
    elif algorithm_name == "CASCADED":
        parts.extend(
            [
                f"cchunk-{codec.cascaded_internal_chunk_bytes}",
                f"rles-{codec.cascaded_rles}",
                f"deltas-{codec.cascaded_deltas}",
                f"bp-{codec.cascaded_use_bp}",
            ]
        )
    elif algorithm_name == "GDEFLATE":
        parts.append(f"gdeflate-{int(codec.gdeflate_algorithm)}")
    elif algorithm_name == "DEFLATE":
        parts.append(f"deflate-{int(codec.deflate_algorithm)}")

    backend = str(codec.decompress_backend).strip().lower()
    if backend:
        parts.append(f"backend-{layout.sanitize_token(backend)}")
        if backend in {"hardware", "hw", "de"}:
            parts.append(f"sorthw-{int(codec.sort_before_hw_decompress)}")

    execution_mode = enum_name(scheduler.execution_mode).lower()
    if execution_mode != DEFAULT_EXECUTION_MODE:
        parts.append(f"exec-{layout.sanitize_token(execution_mode)}")
    if abs(float(scheduler.batch_memory_fraction) - DEFAULT_BATCH_MEMORY_FRACTION) > 1e-12:
        parts.append(f"memfrac-{float_token(float(scheduler.batch_memory_fraction))}")
    if int(scheduler.workspace_reuse) != 0:
        parts.append(f"reuse-{int(scheduler.workspace_reuse)}")

    return "_".join(parts)


def tensor_layout_to_dict(layout: Any) -> dict[str, Any]:
    rank = int(layout.rank)
    return {
        "rank": rank,
        "sizes": [int(layout.sizes[i]) for i in range(rank)],
        "strides": [int(layout.strides[i]) for i in range(rank)],
        "storage_offset": int(layout.storage_offset),
        "is_contiguous": bool(layout.is_contiguous),
    }


def codec_options_to_dict(codec: Any) -> dict[str, Any]:
    return {
        "algorithm": enum_name(codec.algorithm),
        "data_type": enum_name(codec.data_type),
        "chunk_size": int(codec.chunk_size),
        "cascaded_internal_chunk_bytes": int(codec.cascaded_internal_chunk_bytes),
        "cascaded_rles": int(codec.cascaded_rles),
        "cascaded_deltas": int(codec.cascaded_deltas),
        "cascaded_use_bp": int(codec.cascaded_use_bp),
        "bitcomp_algorithm": int(codec.bitcomp_algorithm),
        "deflate_algorithm": int(codec.deflate_algorithm),
        "gdeflate_algorithm": int(codec.gdeflate_algorithm),
        "ans_scheme": enum_name(codec.ans_scheme),
        "checksum_mode": enum_name(codec.checksum_mode),
        "bitstream_mode": enum_name(codec.bitstream_mode),
        "decompress_backend": str(codec.decompress_backend),
        "sort_before_hw_decompress": int(codec.sort_before_hw_decompress),
    }


def tensor_part_descriptor_to_dict(desc: Any) -> dict[str, Any]:
    return {
        "tensor_index": int(desc.tensor_index),
        "name": str(desc.name),
        "layer_name": str(desc.layer_name),
        "precision": enum_name(desc.precision),
        "layout": tensor_layout_to_dict(desc.layout),
        "source_storage_byte_offset": int(desc.source_storage_byte_offset),
        "source_storage_byte_size": int(desc.source_storage_byte_size),
        "exp_storage_kind": enum_name(desc.exp_storage_kind),
        "exp_codec_backend": enum_name(desc.exp_codec_backend),
        "exp_codec_data_type": enum_name(desc.exp_codec_data_type),
        "direct_byte_fallback": bool(desc.direct_byte_fallback),
        "exp_logical_bytes": int(desc.exp_logical_bytes),
        "exp_stored_bytes": int(desc.exp_stored_bytes),
        "exp_payload_offset": int(desc.exp_payload_offset),
        "exp_low_level_subchunk_count": len(
            desc.exp_low_level_subchunk_compressed_sizes
        ),
        "sm_storage_kind": enum_name(desc.sm_storage_kind),
        "sm_codec_backend": enum_name(desc.sm_codec_backend),
        "sm_low_level_subchunk_count": len(desc.sm_low_level_subchunk_compressed_sizes),
        "sm_logical_bytes": int(desc.sm_logical_bytes),
        "sm_stored_bytes": int(desc.sm_stored_bytes),
        "sm_payload_offset": int(desc.sm_payload_offset),
    }


def tlr_package_meta_to_dict(meta: Any) -> dict[str, Any]:
    payload_holes_size = max(
        0,
        int(meta.exp_payload_bytes) + int(meta.sm_payload_bytes)
        - sum(int(desc.exp_stored_bytes) + int(desc.sm_stored_bytes) for desc in meta.tensors),
    )
    return {
        "version": int(meta.version),
        "compression_mode": enum_name(meta.compression_mode),
        "codec_opts": codec_options_to_dict(meta.codec_opts),
        "original_packed_storage_bytes": int(meta.original_packed_storage_bytes),
        "tensor_count": int(meta.tensor_count),
        "exp_payload_bytes": int(meta.exp_payload_bytes),
        "sm_payload_bytes": int(meta.sm_payload_bytes),
        "payload_holes": bool(meta.payload_holes),
        "payload_alignment": int(meta.payload_alignment),
        "payload_holes_size": payload_holes_size,
        "tensors": [tensor_part_descriptor_to_dict(desc) for desc in meta.tensors],
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def payload_component_stats(meta_dict: dict[str, Any]) -> dict[str, Any]:
    tensors = list(meta_dict["tensors"])
    original_bytes = int(meta_dict["original_packed_storage_bytes"])
    if str(meta_dict.get("compression_mode", "exp")).lower() in {"none", "direct"}:
        original_bytes = sum(int(desc["exp_logical_bytes"]) for desc in tensors)

    exp_logical_bytes = sum(int(desc["exp_logical_bytes"]) for desc in tensors)
    exp_stored_bytes = sum(int(desc["exp_stored_bytes"]) for desc in tensors)
    exp_payload_bytes = int(meta_dict["exp_payload_bytes"])

    sm_logical_bytes = sum(int(desc["sm_logical_bytes"]) for desc in tensors)
    sm_stored_bytes = sum(int(desc["sm_stored_bytes"]) for desc in tensors)
    sm_payload_bytes = int(meta_dict["sm_payload_bytes"])

    payload_holes_size = max(0, exp_payload_bytes - exp_stored_bytes)
    sm_padding_bytes = max(0, sm_payload_bytes - sm_stored_bytes)

    return {
        "original_packed_storage_bytes": original_bytes,
        "payload_holes": bool(meta_dict["payload_holes"]),
        "payload_alignment": int(meta_dict["payload_alignment"]),
        "payload_holes_size": payload_holes_size,
        "exp_logical_bytes": exp_logical_bytes,
        "exp_stored_bytes": exp_stored_bytes,
        "exp_payload_bytes": exp_payload_bytes,
        "exp_padding_bytes": payload_holes_size,
        "exp_ratio_vs_stored": safe_ratio(exp_logical_bytes, exp_stored_bytes),
        "exp_ratio_vs_payload": safe_ratio(exp_logical_bytes, exp_payload_bytes),
        "exp_share_of_original": safe_ratio(exp_logical_bytes, original_bytes),
        "sm_logical_bytes": sm_logical_bytes,
        "sm_stored_bytes": sm_stored_bytes,
        "sm_payload_bytes": sm_payload_bytes,
        "sm_padding_bytes": sm_padding_bytes,
        "sm_ratio_vs_stored": safe_ratio(sm_logical_bytes, sm_stored_bytes),
        "sm_ratio_vs_payload": safe_ratio(sm_logical_bytes, sm_payload_bytes),
        "sm_share_of_original": safe_ratio(sm_logical_bytes, original_bytes),
    }


def run_metrics_to_dict(metrics: Any) -> dict[str, Any]:
    return {
        "split_ms": float(metrics.split_ms),
        "compress_ms": float(metrics.compress_ms),
        "decompress_ms": float(metrics.decompress_ms),
        "merge_ms": float(metrics.merge_ms),
        "validation_ms": float(metrics.validation_ms),
        "selection_ms": float(metrics.selection_ms),
        "plan_ms": float(metrics.plan_ms),
        "host_to_device_stage_ms": float(metrics.host_to_device_stage_ms),
        "device_to_host_stage_ms": float(metrics.device_to_host_stage_ms),
        "output_alloc_ms": float(metrics.output_alloc_ms),
        "python_marshal_ms": float(metrics.python_marshal_ms),
        "write_ms": float(metrics.write_ms),
        "read_ms": float(metrics.read_ms),
        "package_assembly_ms": float(getattr(metrics, "package_assembly_ms", 0.0)),
        "codec_finalize_sync_ms": float(getattr(metrics, "codec_finalize_sync_ms", 0.0)),
        "total_ms": float(metrics.total_ms),
        "compression_ratio": float(metrics.compression_ratio),
        "compression_throughput_gbs": float(metrics.compression_throughput_gbs),
        "decompression_throughput_gbs": float(metrics.decompression_throughput_gbs),
        "uncompressed_size_bytes": int(metrics.uncompressed_size_bytes),
        "compressed_size_bytes": int(metrics.compressed_size_bytes),
        "compression_ratio_vs_original": float(metrics.compression_ratio_vs_original),
        "compression_throughput_gbs_vs_original": float(
            metrics.compression_throughput_gbs_vs_original
        ),
        "decompression_throughput_gbs_vs_original": float(
            metrics.decompression_throughput_gbs_vs_original
        ),
        "original_storage_bytes": int(metrics.original_storage_bytes),
        "verify_status": enum_name(metrics.verify_status),
    }


def tensor_task_metrics_to_dict(metrics: Any) -> dict[str, Any]:
    return {
        "tensor_index": int(metrics.tensor_index),
        "name": str(metrics.name),
        "source_storage_bytes": int(metrics.source_storage_bytes),
        "exp_logical_bytes": int(metrics.exp_logical_bytes),
        "exp_stored_bytes": int(metrics.exp_stored_bytes),
        "sm_bytes": int(metrics.sm_bytes),
        "split_ms": float(metrics.split_ms),
        "compress_ms": float(metrics.compress_ms),
        "decompress_ms": float(metrics.decompress_ms),
        "merge_ms": float(metrics.merge_ms),
        "total_ms": float(metrics.total_ms),
        "compression_ratio_exp": float(metrics.compression_ratio_exp),
    }


def codec_runtime_info_to_dict(info: Any) -> dict[str, Any]:
    return {
        "algorithm": enum_name(info.algorithm),
        "execution_kind": enum_name(info.execution_kind),
        "requested_batched_backend": enum_name(info.requested_batched_backend),
        "effective_batched_backend": enum_name(info.effective_batched_backend),
        "bitstream_mode": enum_name(info.bitstream_mode),
        "decompress_backend": str(info.decompress_backend),
        "used_batched_codec": bool(info.used_batched_codec),
        "nvcomp_version": int(info.nvcomp_version),
        "nvcomp_cudart_version": int(info.nvcomp_cudart_version),
        "note": str(info.note),
    }


def batch_planner_batch_report_to_dict(batch: Any) -> dict[str, Any]:
    return {
        "round_index": int(batch.round_index),
        "stream_index": int(batch.stream_index),
        "batch_index": int(batch.batch_index),
        "begin": int(batch.begin),
        "end": int(batch.end),
        "tensor_count": int(batch.tensor_count),
        "estimated_variable_bytes": int(batch.estimated_variable_bytes),
        "estimated_non_workspace_variable_bytes": int(
            getattr(batch, "estimated_non_workspace_variable_bytes", 0)
        ),
        "estimated_total_bytes": int(batch.estimated_total_bytes),
        "byte_budget": int(batch.byte_budget),
        "estimated_exp_tmp_bytes": int(batch.estimated_exp_tmp_bytes),
        "estimated_sm_tmp_bytes": int(batch.estimated_sm_tmp_bytes),
        "estimated_exp_stored_bytes": int(batch.estimated_exp_stored_bytes),
        "estimated_compressed_output_bound_bytes": int(
            batch.estimated_compressed_output_bound_bytes
        ),
        "estimated_aux_bytes": int(batch.estimated_aux_bytes),
        "estimated_retained_output_bytes": int(batch.estimated_retained_output_bytes),
        "estimated_retained_workspace_bytes": int(
            getattr(batch, "estimated_retained_workspace_bytes", 0)
        ),
        "estimated_pack_phase_bytes": int(
            getattr(batch, "estimated_pack_phase_bytes", 0)
        ),
        "estimated_compact_phase_bytes": int(
            getattr(batch, "estimated_compact_phase_bytes", 0)
        ),
        "estimated_split_phase_bytes": int(batch.estimated_split_phase_bytes),
        "estimated_codec_phase_bytes": int(batch.estimated_codec_phase_bytes),
        "estimated_bound_source": str(batch.estimated_bound_source),
        "actual_scratch_peak_bytes": int(
            getattr(batch, "actual_scratch_peak_bytes", 0)
        ),
        "actual_scratch_total_allocated_bytes": int(
            getattr(batch, "actual_scratch_total_allocated_bytes", 0)
        ),
        "actual_scratch_allocation_count": int(
            getattr(batch, "actual_scratch_allocation_count", 0)
        ),
        "actual_scratch_free_count": int(
            getattr(batch, "actual_scratch_free_count", 0)
        ),
        "actual_scratch_max_single_allocation_bytes": int(
            getattr(batch, "actual_scratch_max_single_allocation_bytes", 0)
        ),
        "input_storage_bytes": int(batch.input_storage_bytes),
        "exp_logical_bytes": int(batch.exp_logical_bytes),
        "sm_logical_bytes": int(batch.sm_logical_bytes),
        "exp_stored_bytes": int(batch.exp_stored_bytes),
        "split_ms": float(batch.split_ms),
        "compress_ms": float(batch.compress_ms),
        "decompress_ms": float(batch.decompress_ms),
        "merge_ms": float(batch.merge_ms),
        "total_ms": float(batch.total_ms),
        "from_oom_retry": int(batch.from_oom_retry),
        "retry_depth": int(batch.retry_depth),
        "task_indices": [int(x) for x in batch.task_indices],
        "tensor_indices": [int(x) for x in batch.tensor_indices],
        "tensor_names": [str(x) for x in batch.tensor_names],
        "layer_names": [str(x) for x in batch.layer_names],
    }


def batch_planner_report_to_dict(planner: Any) -> dict[str, Any]:
    return {
        "enabled": int(planner.enabled),
        "execution_mode": enum_name(planner.execution_mode),
        "task_count": int(planner.task_count),
        "stream_count": int(planner.stream_count),
        "max_rounds": int(planner.max_rounds),
        "resolved_byte_budget": int(planner.resolved_byte_budget),
        "fixed_cost_bytes": int(planner.fixed_cost_bytes),
        "budget_source": str(planner.budget_source),
        "cuda_free_mem_bytes": int(planner.cuda_free_mem_bytes),
        "cuda_total_mem_bytes": int(planner.cuda_total_mem_bytes),
        "batch_memory_fraction": float(planner.batch_memory_fraction),
        "batch_memory_fraction_scaled_bytes": int(
            planner.batch_memory_fraction_scaled_bytes
        ),
        "usable_memory_bytes": int(planner.usable_memory_bytes),
        "planned_batch_count": int(planner.planned_batch_count),
        "executed_batch_count": int(planner.executed_batch_count),
        "max_estimated_batch_bytes": int(planner.max_estimated_batch_bytes),
        "estimated_final_exp_payload_bytes": int(
            getattr(planner, "estimated_final_exp_payload_bytes", 0)
        ),
        "estimated_final_sm_payload_bytes": int(
            getattr(planner, "estimated_final_sm_payload_bytes", 0)
        ),
        "estimated_retained_exp_output_bytes": int(
            getattr(planner, "estimated_retained_exp_output_bytes", 0)
        ),
        "estimated_package_assembly_peak_bytes": int(
            getattr(planner, "estimated_package_assembly_peak_bytes", 0)
        ),
        "max_estimated_round_global_bytes": int(
            getattr(planner, "max_estimated_round_global_bytes", 0)
        ),
        "max_estimated_global_memory_bytes": int(
            getattr(planner, "max_estimated_global_memory_bytes", 0)
        ),
        "estimated_global_peak_exceeds_budget": int(
            getattr(planner, "estimated_global_peak_exceeds_budget", 0)
        ),
        "max_actual_scratch_peak_bytes": int(
            getattr(planner, "max_actual_scratch_peak_bytes", 0)
        ),
        "total_actual_scratch_allocated_bytes": int(
            getattr(planner, "total_actual_scratch_allocated_bytes", 0)
        ),
        "total_actual_scratch_allocation_count": int(
            getattr(planner, "total_actual_scratch_allocation_count", 0)
        ),
        "stream_planned_batch_counts": [
            int(x) for x in planner.stream_planned_batch_counts
        ],
        "stream_planned_tensor_counts": [
            int(x) for x in planner.stream_planned_tensor_counts
        ],
        "stream_planned_variable_bytes": [
            int(x) for x in planner.stream_planned_variable_bytes
        ],
        "stream_planned_total_bytes": [
            int(x) for x in planner.stream_planned_total_bytes
        ],
        "round_planned_active_stream_counts": [
            int(x) for x in planner.round_planned_active_stream_counts
        ],
        "round_planned_variable_bytes": [
            int(x) for x in planner.round_planned_variable_bytes
        ],
        "round_planned_total_bytes": [
            int(x) for x in planner.round_planned_total_bytes
        ],
        "round_planned_retained_output_before_bytes": [
            int(x)
            for x in getattr(
                planner,
                "round_planned_retained_output_before_bytes",
                [],
            )
        ],
        "round_planned_retained_output_after_bytes": [
            int(x)
            for x in getattr(
                planner,
                "round_planned_retained_output_after_bytes",
                [],
            )
        ],
        "round_planned_retained_workspace_before_bytes": [
            int(x)
            for x in getattr(
                planner,
                "round_planned_retained_workspace_before_bytes",
                [],
            )
        ],
        "round_planned_retained_workspace_after_bytes": [
            int(x)
            for x in getattr(
                planner,
                "round_planned_retained_workspace_after_bytes",
                [],
            )
        ],
        "round_planned_global_bytes": [
            int(x) for x in getattr(planner, "round_planned_global_bytes", [])
        ],
        "oom_retry_count": int(planner.oom_retry_count),
        "oom_retry_split_count": int(planner.oom_retry_split_count),
        "oom_retry_max_depth": int(planner.oom_retry_max_depth),
        "split_merge_oom_retry_count": int(planner.split_merge_oom_retry_count),
        "split_merge_oom_retry_split_count": int(
            planner.split_merge_oom_retry_split_count
        ),
        "split_merge_oom_retry_max_depth": int(
            planner.split_merge_oom_retry_max_depth
        ),
        "planned_batches": [
            batch_planner_batch_report_to_dict(x) for x in planner.planned_batches
        ],
        "executed_batches": [
            batch_planner_batch_report_to_dict(x) for x in planner.executed_batches
        ],
    }


def library_run_report_to_dict(report: Any | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "compression_mode": enum_name(report.compression_mode),
        "codec_data_types": [enum_name(value) for value in report.codec_data_types],
        "direct_byte_fallbacks": list(report.direct_byte_fallbacks),
        "summary": run_metrics_to_dict(report.summary),
        "per_tensor": [tensor_task_metrics_to_dict(x) for x in report.per_tensor],
        "batch_planner": batch_planner_report_to_dict(report.batch_planner),
        "codec_runtime_info": codec_runtime_info_to_dict(report.codec_runtime_info),
    }


def save_tensor_bytes(tensor: torch.Tensor, out_path: Path) -> None:
    raw = logical_tensor_bytes(tensor, name=str(out_path))
    out_path.write_bytes(raw.numpy().tobytes(order="C"))


def resolve_model_dir(model_root: Path, model_name: str) -> Path:
    model_dir = (model_root / Path(model_name)).resolve()
    if model_dir.exists():
        return model_dir
    local_dir = (model_root / Path(model_name)).as_posix()
    raise FileNotFoundError(
        f"Model directory not found: {model_dir}\n"
        f"Download it first with hf, for example:\n"
        f"  hf download {model_name} --local-dir {local_dir}\n"
        f"If Hugging Face is unreachable, use:\n"
        f"  HF_ENDPOINT=https://hf-mirror.com hf download {model_name} --local-dir {local_dir}"
    )


def checkpoint_shards(model_dir: Path) -> list[Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Empty or invalid checkpoint index: {index}")
        shards = [(model_dir / name).resolve() for name in sorted(set(mapping.values()))]
        if any(not path.is_relative_to(model_dir.resolve()) for path in shards):
            raise ValueError("Checkpoint shard escapes model directory")
    else:
        shards = sorted(model_dir.glob("*.safetensors"))
    if not shards or any(not shard.is_file() for shard in shards):
        raise FileNotFoundError(f"Incomplete safetensors checkpoint: {model_dir}")
    return shards


def load_model_tensors(model_dir: Path) -> OrderedDict[str, torch.Tensor]:
    tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
    skipped: list[tuple[str, str]] = []

    shards = checkpoint_shards(model_dir)
    if not shards:
        raise FileNotFoundError(f"No *.safetensors shards found under {model_dir}")

    for shard in shards:
        eprint(f"Loading tensors from {shard.name} ...")
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in tensors:
                    raise ValueError(f"Duplicate checkpoint tensor in multiple shards: {name}")
                tensor = handle.get_tensor(name)
                if tensor.dtype not in SUPPORTED_DTYPES:
                    skipped.append((name, str(tensor.dtype)))
                    continue
                tensors[name] = tensor.detach().contiguous().cpu()

    if not tensors:
        raise RuntimeError("No supported FP32/FP16/BF16/FP8 E5M2/E4M3FN tensors were found in the model.")

    total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
    eprint(
        f"Loaded {len(tensors)} tensors from {model_dir.name}, total bytes={total_bytes:,}."
    )
    if skipped:
        raise TypeError(
            "Full checkpoint coverage is required; unsupported tensors cannot be silently omitted: "
            + repr(skipped)
        )
    return tensors


def codec_for_algorithm(
    algorithm: Any,
    args: argparse.Namespace | None = None,
    chunk_size_override: int | None = None,
) -> Any:
    codec = tlrc.CodecOptions()
    codec.algorithm = algorithm
    if args is None:
        return codec
    if chunk_size_override is not None:
        codec.chunk_size = int(chunk_size_override)
    elif args.chunk_size is not None:
        values = args.chunk_size
        codec.chunk_size = int(values[0] if isinstance(values, list) else values)
    if args.checksum_mode is not None:
        codec.checksum_mode = CHECKSUM_POLICY_BY_NAME[args.checksum_mode]
    if args.bitstream_mode is not None:
        codec.bitstream_mode = BITSTREAM_KIND_BY_NAME[args.bitstream_mode]
    if args.ans_scheme is not None:
        codec.ans_scheme = ANS_SCHEME_BY_NAME[args.ans_scheme]
    if args.bitcomp_algorithm is not None:
        codec.bitcomp_algorithm = tlrc.BitcompAlgorithm(args.bitcomp_algorithm)
    if args.deflate_algorithm is not None:
        codec.deflate_algorithm = tlrc.DeflateAlgorithm(args.deflate_algorithm)
    if args.gdeflate_algorithm is not None:
        codec.gdeflate_algorithm = tlrc.DeflateAlgorithm(args.gdeflate_algorithm)
    if args.cascaded_internal_chunk_bytes is not None:
        codec.cascaded_internal_chunk_bytes = int(args.cascaded_internal_chunk_bytes)
    if args.cascaded_rles is not None:
        codec.cascaded_rles = int(args.cascaded_rles)
    if args.cascaded_deltas is not None:
        codec.cascaded_deltas = int(args.cascaded_deltas)
    if args.cascaded_use_bp is not None:
        codec.cascaded_use_bp = int(args.cascaded_use_bp)
    if args.decompress_backend is not None:
        codec.decompress_backend = str(args.decompress_backend).strip()
    if args.sort_before_hw_decompress is not None:
        codec.sort_before_hw_decompress = int(args.sort_before_hw_decompress)
    return codec


def scheduler_for_algorithm(
    algorithm: Any,
    args: argparse.Namespace | None = None,
) -> Any:
    scheduler = tlrc.SchedulerOptions()
    if args is None or args.execution_mode is None:
        scheduler.execution_mode = tlrc.ExecutionMode.MULTI_STREAM
    else:
        scheduler.execution_mode = EXECUTION_MODE_BY_NAME[args.execution_mode]
    if args is not None and args.batch_memory_fraction is not None:
        scheduler.batch_memory_fraction = float(args.batch_memory_fraction)
    if args is not None and args.workspace_reuse is not None:
        scheduler.workspace_reuse = int(args.workspace_reuse)
    return scheduler
