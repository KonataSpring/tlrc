#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import benchmark_common as cm
import benchmark_paths as layout

try:
    import torch
    from safetensors import safe_open
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing Python dependencies. Install at least: pip install torch safetensors"
    ) from exc

try:
    import bftc
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Failed to import bftc. Install it first from the sibling repository, for example:\n"
        "  cd ../../src/bftc/python\n"
        "  pip install --no-build-isolation --no-deps ."
    ) from exc


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_LAYER_NAME = "model.layers.0"
DEFAULT_LAYER_PREFIX = "model.layers."

SCOPE_CHOICES = ("full_model", "single_layer", "layer_window", "all_layers", "tensor_names")
PACKAGE_LOADER_CHOICES = ("cpp_device", "cpp_device_pageable", "cpp_mmap")
REPRESENTATION_CHOICES = ("raw", "bftc")

PLANNER_SUMMARY_FIELDS = (
    "resolved_byte_budget",
    "planned_batch_count",
    "executed_batch_count",
    "max_estimated_batch_bytes",
    "max_estimated_split_phase_bytes",
    "max_estimated_codec_phase_bytes",
    "max_actual_scratch_peak_bytes",
    "total_actual_scratch_allocated_bytes",
    "total_actual_scratch_allocation_count",
    "oom_retry_count",
    "oom_retry_split_count",
    "split_merge_oom_retry_count",
    "split_merge_oom_retry_split_count",
)

BATCHED_CODEC_BACKEND_BY_NAME = {
    "high_level": bftc.BatchedCodecBackend.HIGH_LEVEL,
    "low_level": bftc.BatchedCodecBackend.LOW_LEVEL,
}


@dataclass
class WindowSelection:
    window_index: int
    layer_names: list[str]
    tensor_names: list[str]
    decompress_all: bool
    label: str
    primary_layer_name: str

    @property
    def joined_layer_names(self) -> str:
        return "|".join(self.layer_names) if self.layer_names else "*"

    @property
    def joined_tensor_names(self) -> str:
        return "|".join(self.tensor_names) if self.tensor_names else ""


@dataclass
class WeightFlowRun:
    status: str
    error: str
    model_name: str
    algorithm: str
    chunk_size: int
    batched_codec_backend: str
    execution_mode: str
    package_loader: str
    iteration: int
    restore_scope: str
    restore_label: str
    window_index: int
    window_layers: str
    layer_count: int
    tensor_count: int
    original_storage_bytes: int
    ready_storage_bytes: int | None
    ready_exp_logical_bytes: int | None
    ready_sm_logical_bytes: int | None
    exp_payload_bytes: int | None
    sm_payload_bytes: int | None
    meta_bytes: int | None
    package_bytes: int | None
    compression_ratio_vs_original: float | None
    compression_ratio_vs_ready: float | None
    model_tensor_load_ms: float
    split_compress_api_ms: float | None
    # Library attribution timings are reported only when generate_report=1.
    split_compress_call_ms: float | None
    split_compress_post_sync_ms: float | None
    split_compress_report_gap_ms: float | None
    library_split_ms: float | None
    library_compress_ms: float | None
    library_package_assembly_ms: float | None
    library_compress_total_ms: float | None
    library_compress_validation_ms: float | None
    library_compress_python_marshal_ms: float | None
    library_compress_host_to_device_stage_ms: float | None
    library_compress_device_to_host_stage_ms: float | None
    library_compress_read_ms: float | None
    library_compress_write_ms: float | None
    package_write_ms: float | None
    package_write_exp_ms: float | None
    package_write_sm_ms: float | None
    package_write_meta_ms: float | None
    package_load_wall_ms: float | None
    loader_meta_read_ms: float | None
    loader_payload_read_ms: float | None
    loader_host_to_device_ms: float | None
    decompress_merge_api_ms: float | None
    # Library attribution timings are reported only when generate_report=1.
    decompress_merge_call_ms: float | None
    decompress_merge_post_sync_ms: float | None
    decompress_merge_report_gap_ms: float | None
    library_decompress_ms: float | None
    library_merge_ms: float | None
    library_selection_ms: float | None
    library_plan_ms: float | None
    library_output_alloc_ms: float | None
    library_decompress_total_ms: float | None
    library_decompress_validation_ms: float | None
    library_decompress_python_marshal_ms: float | None
    library_decompress_host_to_device_stage_ms: float | None
    library_decompress_device_to_host_stage_ms: float | None
    library_decompress_read_ms: float | None
    library_decompress_write_ms: float | None
    verify_ms: float | None
    cleanup_ms: float | None
    end_to_end_flow_ms: float | None
    compress_throughput_gbs: float | None
    restore_throughput_gbs: float | None
    end_to_end_throughput_gbs: float | None
    compress_planner_resolved_byte_budget: int | None
    compress_planner_planned_batch_count: int | None
    compress_planner_executed_batch_count: int | None
    compress_planner_max_estimated_batch_bytes: int | None
    compress_planner_max_estimated_split_phase_bytes: int | None
    compress_planner_max_estimated_codec_phase_bytes: int | None
    compress_planner_max_actual_scratch_peak_bytes: int | None
    compress_planner_total_actual_scratch_allocated_bytes: int | None
    compress_planner_total_actual_scratch_allocation_count: int | None
    compress_planner_oom_retry_count: int | None
    compress_planner_oom_retry_split_count: int | None
    compress_planner_split_merge_oom_retry_count: int | None
    compress_planner_split_merge_oom_retry_split_count: int | None
    decompress_planner_resolved_byte_budget: int | None
    decompress_planner_planned_batch_count: int | None
    decompress_planner_executed_batch_count: int | None
    decompress_planner_max_estimated_batch_bytes: int | None
    decompress_planner_max_estimated_split_phase_bytes: int | None
    decompress_planner_max_estimated_codec_phase_bytes: int | None
    decompress_planner_max_actual_scratch_peak_bytes: int | None
    decompress_planner_total_actual_scratch_allocated_bytes: int | None
    decompress_planner_total_actual_scratch_allocation_count: int | None
    decompress_planner_oom_retry_count: int | None
    decompress_planner_oom_retry_split_count: int | None
    decompress_planner_split_merge_oom_retry_count: int | None
    decompress_planner_split_merge_oom_retry_split_count: int | None
    temporary_artifacts_removed: int
    generate_report: int
    notes: str
    # Cross-representation online restore fields. These are intentionally kept
    # separate from the BFTC-only diagnostic timings above.
    representation: str = "bftc"
    source_format: str = "bftc"
    stored_payload_bytes: int | None = None
    source_backing_file_bytes: int | None = None
    source_read_ms: float | None = None
    source_fetch_wall_ms: float | None = None
    source_h2d_ms: float | None = None
    restore_compute_ms: float | None = None
    online_restore_total_ms: float | None = None
    target_layout: str = ""
    compression_mode: str = "exp"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def zero_or_one_int(value: str) -> int:
    out = int(value)
    if out not in {0, 1}:
        raise argparse.ArgumentTypeError("value must be 0 or 1")
    return out


def run_metric_value(summary: Any | None, field: str) -> float | None:
    if summary is None:
        return None
    value = getattr(summary, field, None)
    if value is None:
        return None
    return float(value)


def positive_int(value: str) -> int:
    out = int(value)
    if out <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return out


def bytes_per_second_to_gbs(num_bytes: int | None, elapsed_ms: float | None) -> float | None:
    if num_bytes is None or elapsed_ms is None or elapsed_ms <= 0.0:
        return None
    return float(num_bytes) / (elapsed_ms / 1000.0) / 1.0e9


def safe_ratio(numerator: int | None, denominator: int | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def format_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def mean_optional(values: Iterable[float | int | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return statistics.mean(filtered)


def median_optional(values: Iterable[float | int | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return statistics.median(filtered)


def min_optional(values: Iterable[float | int | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return min(filtered)


def max_optional(values: Iterable[float | int | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return max(filtered)


def enum_name(value: Any) -> str:
    return cm.enum_name(value)


def path_for_record(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_recorded_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_workspace_path(value: str | Path) -> Path:
    return resolve_recorded_path(value)


def resolve_model_dir(model_root: Path, model_name: str) -> Path:
    return cm.resolve_model_dir(model_root, model_name)


def default_weight_results_dir_for_model(model_name: str, scope: str) -> Path:
    return layout.weight_result_dir(SCRIPT_DIR, model_name) / layout.sanitize_token(scope)


def apply_run_id_to_results_dir(results_dir: Path, run_id: str | None) -> Path:
    return layout.apply_run_id(results_dir, run_id)


def empty_planner_summary(prefix: str = "planner_") -> dict[str, int | None]:
    return {f"{prefix}{field}": None for field in PLANNER_SUMMARY_FIELDS}


def planner_summary_from_report(report: Any | None, prefix: str = "planner_") -> dict[str, int | None]:
    out = empty_planner_summary(prefix)
    planner = None if report is None else getattr(report, "batch_planner", None)
    if planner is None or int(getattr(planner, "enabled", 0)) == 0:
        return out

    batches = list(getattr(planner, "executed_batches", []))

    def max_batch_field(field: str) -> int:
        values = [int(getattr(batch, field, 0)) for batch in batches]
        return max(values) if values else 0

    out.update(
        {
            f"{prefix}resolved_byte_budget": int(getattr(planner, "resolved_byte_budget", 0)),
            f"{prefix}planned_batch_count": int(getattr(planner, "planned_batch_count", 0)),
            f"{prefix}executed_batch_count": int(getattr(planner, "executed_batch_count", 0)),
            f"{prefix}max_estimated_batch_bytes": int(getattr(planner, "max_estimated_batch_bytes", 0)),
            f"{prefix}max_estimated_split_phase_bytes": max_batch_field("estimated_split_phase_bytes"),
            f"{prefix}max_estimated_codec_phase_bytes": max_batch_field("estimated_codec_phase_bytes"),
            f"{prefix}max_actual_scratch_peak_bytes": int(
                getattr(planner, "max_actual_scratch_peak_bytes", 0)
            ),
            f"{prefix}total_actual_scratch_allocated_bytes": int(
                getattr(planner, "total_actual_scratch_allocated_bytes", 0)
            ),
            f"{prefix}total_actual_scratch_allocation_count": int(
                getattr(planner, "total_actual_scratch_allocation_count", 0)
            ),
            f"{prefix}oom_retry_count": int(getattr(planner, "oom_retry_count", 0)),
            f"{prefix}oom_retry_split_count": int(getattr(planner, "oom_retry_split_count", 0)),
            f"{prefix}split_merge_oom_retry_count": int(
                getattr(planner, "split_merge_oom_retry_count", 0)
            ),
            f"{prefix}split_merge_oom_retry_split_count": int(
                getattr(planner, "split_merge_oom_retry_split_count", 0)
            ),
        }
    )
    return out


def load_compressed_package_to_gpu(
    package_path: Path,
    gpu: int,
    python_timing: bool,
    package_loader: str,
    collect_io_metrics: bool,
) -> tuple[
    Any,
    dict[str, Any],
    int,
    int,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    torch.cuda.set_device(torch.device(f"cuda:{gpu}"))

    package_loader = package_loader.strip().lower()
    if package_loader not in set(PACKAGE_LOADER_CHOICES):
        raise ValueError(f"package_loader must be one of: {', '.join(PACKAGE_LOADER_CHOICES)}")
    target = "host_mmap" if package_loader == "cpp_mmap" else "device_staged"
    staging_memory = "pageable" if package_loader == "cpp_device_pageable" else "pinned"
    if not package_path.is_file():
        raise ValueError(f"package_loader={package_loader!r} requires package file: {package_path}")

    load_t0 = time.perf_counter() if python_timing else None
    result = bftc.load_compression_package_from_file(
        package_path,
        target=target,
        gpu=gpu,
        staging_memory=staging_memory,
        collect_io_metrics=collect_io_metrics,
        return_result=True,
    )
    package_load_wall_ms = None if load_t0 is None else (time.perf_counter() - load_t0) * 1000.0
    package = result.package
    meta_payload = cm.compression_package_meta_to_dict(package.meta)
    exp_bytes = int(result.exp_bytes)
    sm_bytes = int(result.sm_bytes)
    input_h2d_bytes = exp_bytes + sm_bytes if target == "device_staged" else 0
    input_h2d_ms = (float(result.host_to_device_ms) if collect_io_metrics else None) if target == "device_staged" else 0.0
    return (
        package,
        meta_payload,
        exp_bytes + sm_bytes,
        input_h2d_bytes,
        float(result.meta_read_ms) + float(result.payload_read_ms) if collect_io_metrics else None,
        input_h2d_ms,
        float(result.meta_read_ms) if collect_io_metrics else None,
        float(result.payload_read_ms) if collect_io_metrics else None,
        float(result.host_to_device_ms) if collect_io_metrics else None,
        package_load_wall_ms,
    )


def all_descriptors(meta_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(meta_payload["tensors"], key=lambda desc: int(desc["tensor_index"]))


def parse_layer_range(spec: str, prefix: str) -> list[str]:
    parts = spec.split(":")
    if len(parts) not in {2, 3}:
        raise argparse.ArgumentTypeError("--layer-range must look like START:END or START:END:STEP")
    start = int(parts[0]) if parts[0] else 0
    end = int(parts[1])
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    if step <= 0:
        raise argparse.ArgumentTypeError("--layer-range step must be > 0")
    if end < start:
        raise argparse.ArgumentTypeError("--layer-range END must be >= START")
    return [f"{prefix}{idx}" for idx in range(start, end, step)]


def build_layer_windows(
    layers: Sequence[str],
    window_size: int,
    stride: int,
    include_partial: bool,
    max_windows: int | None,
) -> list[list[str]]:
    windows: list[list[str]] = []
    start = 0
    while start < len(layers):
        window = list(layers[start : start + window_size])
        if len(window) < window_size and not include_partial:
            break
        if window:
            windows.append(window)
        if max_windows is not None and len(windows) >= max_windows:
            break
        start += stride
    return windows


def layer_names_in_inputs(
    tensors: Mapping[str, torch.Tensor],
    layer_names: Mapping[str, str],
) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in tensors:
        layer_name = str(layer_names.get(name, ""))
        if layer_name and layer_name not in seen:
            seen.add(layer_name)
            ordered.append(layer_name)
    return ordered


def resolve_window_selections_from_inputs(
    args: argparse.Namespace,
    tensors: Mapping[str, torch.Tensor],
    layer_names: Mapping[str, str],
) -> list[WindowSelection]:
    """Resolve restore scopes before compression so raw and BFTC use one scope."""
    scope = str(args.scope).strip().lower()
    available_layers = layer_names_in_inputs(tensors, layer_names)
    available_tensors = set(tensors)

    if scope == "full_model":
        return [
            WindowSelection(
                window_index=0,
                layer_names=[],
                tensor_names=[],
                decompress_all=True,
                label="full_model",
                primary_layer_name="",
            )
        ]
    if scope == "single_layer":
        layer_name = str(args.layer_name)
        if layer_name not in set(available_layers):
            raise KeyError(f"Layer not found in model tensors: {layer_name}")
        return [
            WindowSelection(
                window_index=0,
                layer_names=[layer_name],
                tensor_names=[],
                decompress_all=False,
                label=layer_name,
                primary_layer_name=layer_name,
            )
        ]
    if scope == "all_layers":
        if not available_layers:
            raise KeyError("Model tensors contain no recognized transformer-layer names.")
        return [
            WindowSelection(
                window_index=0,
                layer_names=available_layers,
                tensor_names=[],
                decompress_all=False,
                label="all_layers",
                primary_layer_name=available_layers[0],
            )
        ]
    if scope == "tensor_names":
        if not args.tensor_names:
            raise ValueError("--scope tensor_names requires --tensor-names")
        requested = [str(name) for name in args.tensor_names]
        missing = [name for name in requested if name not in available_tensors]
        if missing:
            raise KeyError(f"Tensor(s) not found in model tensors: {', '.join(missing)}")
        label = requested[0] if len(requested) == 1 else f"tensor_names:{len(requested)}"
        return [
            WindowSelection(
                window_index=0,
                layer_names=[],
                tensor_names=requested,
                decompress_all=False,
                label=label,
                primary_layer_name="",
            )
        ]
    if scope != "layer_window":
        raise ValueError(f"Unknown scope: {scope}")

    if args.layer_names:
        requested_layers = [str(item) for item in args.layer_names]
    elif args.layer_range:
        requested_layers = parse_layer_range(str(args.layer_range), str(args.layer_prefix))
    elif args.all_layers:
        requested_layers = available_layers
    else:
        requested_layers = [str(args.layer_name)]
    missing = [name for name in requested_layers if name not in set(available_layers)]
    if missing:
        raise KeyError(f"Layer(s) not found in model tensors: {', '.join(missing)}")
    windows = build_layer_windows(
        requested_layers,
        int(args.layer_window_size),
        int(args.layer_window_stride),
        bool(int(args.include_partial_window)),
        None if args.max_windows is None else int(args.max_windows),
    )
    if not windows:
        raise ValueError("Layer-window selection produced no windows.")
    return [
        WindowSelection(
            window_index=index,
            layer_names=window,
            tensor_names=[],
            decompress_all=False,
            label=f"window{index:04d}:{'|'.join(window)}",
            primary_layer_name=window[0],
        )
        for index, window in enumerate(windows)
    ]


def select_scope_tensors(
    tensors: Mapping[str, torch.Tensor],
    layer_names: Mapping[str, str],
    selection: WindowSelection,
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, str]]:
    if selection.decompress_all:
        selected_names = list(tensors)
    elif selection.tensor_names:
        selected_names = list(selection.tensor_names)
    else:
        selected_layers = set(selection.layer_names)
        selected_names = [
            name for name in tensors if str(layer_names.get(name, "")) in selected_layers
        ]
    if not selected_names:
        raise ValueError(f"Selection {selection.label!r} contains no model tensors.")
    selected = OrderedDict((name, tensors[name]) for name in selected_names)
    selected_layer_names = {
        name: str(layer_names[name]) for name in selected if name in layer_names
    }
    return selected, selected_layer_names


def required_storage_elements(tensor: torch.Tensor) -> int:
    if tensor.dim() == 0:
        return int(tensor.storage_offset() + 1)
    if any(int(size) == 0 for size in tensor.size()):
        return 0
    max_offset = int(tensor.storage_offset())
    for size, stride in zip(tensor.size(), tensor.stride()):
        max_offset += (int(size) - 1) * int(stride)
    return max_offset + 1


def allocate_output_like(template: torch.Tensor, device: torch.device) -> torch.Tensor:
    storage = torch.empty(
        (required_storage_elements(template),),
        dtype=template.dtype,
        device=device,
    )
    return storage.as_strided(
        tuple(template.size()),
        tuple(template.stride()),
        int(template.storage_offset()),
    )


def make_preallocated_outputs(
    tensors: Mapping[str, torch.Tensor],
    layer_names: Mapping[str, str],
    device: torch.device,
) -> list[Any]:
    return [
        bftc.TensorEntry(
            name=name,
            tensor=allocate_output_like(tensor, device),
            layer_name=str(layer_names.get(name, "")),
            tensor_index=index,
        )
        for index, (name, tensor) in enumerate(tensors.items())
    ]


def assert_entries_use_preallocated_outputs(
    entries: Iterable[Any],
    outputs: Sequence[Any],
) -> None:
    expected = {str(entry.name): entry.tensor for entry in outputs}
    seen: set[str] = set()
    for entry in entries:
        name = str(entry.name)
        target = expected.get(name)
        if target is None:
            raise AssertionError(f"Unexpected restored tensor: {name}")
        if int(entry.tensor.data_ptr()) != int(target.data_ptr()):
            raise AssertionError(f"{name}: restore did not use the supplied GPU output layout")
        if tuple(entry.tensor.size()) != tuple(target.size()):
            raise AssertionError(f"{name}: restored output shape differs from supplied layout")
        if tuple(entry.tensor.stride()) != tuple(target.stride()):
            raise AssertionError(f"{name}: restored output stride differs from supplied layout")
        if int(entry.tensor.storage_offset()) != int(target.storage_offset()):
            raise AssertionError(f"{name}: restored output storage offset differs from supplied layout")
        seen.add(name)
    missing = sorted(set(expected) - seen)
    if missing:
        raise AssertionError(f"Restore omitted supplied outputs: {', '.join(missing)}")


def load_named_model_tensors_from_safetensors(
    model_dir: Path,
    tensor_names: Sequence[str],
) -> tuple[OrderedDict[str, torch.Tensor], float, int]:
    """Materialize selected raw tensors from their safetensors backing shards."""
    target = set(tensor_names)
    loaded: dict[str, torch.Tensor] = {}
    backing_shards: list[Path] = []
    read_t0 = time.perf_counter()

    for shard in cm.checkpoint_shards(model_dir):
        if target == set(loaded):
            break
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            selected_from_shard = False
            for name in handle.keys():
                if name not in target or name in loaded:
                    continue
                tensor = handle.get_tensor(name)
                if tensor.dtype not in cm.SUPPORTED_DTYPES:
                    continue
                # clone forces the selected payload to be read and owns its CPU storage.
                loaded[name] = tensor.detach().clone(memory_format=torch.preserve_format)
                selected_from_shard = True
            if selected_from_shard:
                backing_shards.append(shard)
    missing = sorted(target - set(loaded))
    if missing:
        raise KeyError(f"Could not load selected tensors from raw model: {', '.join(missing)}")
    ordered = OrderedDict((name, loaded[name]) for name in tensor_names)
    elapsed_ms = (time.perf_counter() - read_t0) * 1000.0
    backing_file_bytes = sum(int(path.stat().st_size) for path in backing_shards)
    return ordered, elapsed_ms, backing_file_bytes


def copy_raw_tensors_to_preallocated_outputs(
    source_tensors: Mapping[str, torch.Tensor],
    outputs: Sequence[Any],
    device: torch.device,
) -> float:
    output_by_name = {str(entry.name): entry.tensor for entry in outputs}
    torch.cuda.synchronize(device)
    copy_t0 = time.perf_counter()
    for name, source in source_tensors.items():
        target = output_by_name.get(name)
        if target is None:
            raise KeyError(f"Raw restore output missing tensor: {name}")
        target.copy_(source, non_blocking=False)
    torch.cuda.synchronize(device)
    return (time.perf_counter() - copy_t0) * 1000.0


def compare_selected_tensors(
    expected: dict[str, torch.Tensor],
    result_entries: Iterable[Any],
) -> None:
    seen: set[str] = set()
    for entry in result_entries:
        name = str(entry.name)
        if name not in expected:
            raise AssertionError(f"Unexpected decompressed tensor: {name}")
        seen.add(name)
        tensor = entry.tensor
        reference = expected[name]
        if tensor.dtype != reference.dtype:
            raise AssertionError(f"{name}: dtype mismatch {tensor.dtype} != {reference.dtype}")
        if tuple(tensor.size()) != tuple(reference.size()):
            raise AssertionError(f"{name}: shape mismatch {tuple(tensor.size())} != {tuple(reference.size())}")
        if tuple(tensor.stride()) != tuple(reference.stride()):
            raise AssertionError(
                f"{name}: stride mismatch {tuple(tensor.stride())} != {tuple(reference.stride())}"
            )
        if not torch.equal(
            tensor.detach().cpu().contiguous().view(torch.uint8),
            reference.detach().cpu().contiguous().view(torch.uint8),
        ):
            raise AssertionError(f"{name}: tensor values differ")
    missing = sorted(set(expected) - seen)
    if missing:
        raise AssertionError(f"Missing decompressed tensor(s): {', '.join(missing)}")


def make_scheduler(
    *,
    execution_mode: str,
    batched_codec_backend: str,
    args: argparse.Namespace,
) -> Any:
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = cm.EXECUTION_MODE_BY_NAME[execution_mode]
    scheduler.batched_codec_backend = BATCHED_CODEC_BACKEND_BY_NAME[batched_codec_backend]
    if args.max_concurrent_streams is not None:
        scheduler.max_concurrent_streams = int(args.max_concurrent_streams)
    if args.batch_memory_fraction is not None:
        scheduler.batch_memory_fraction = float(args.batch_memory_fraction)
    scheduler.workspace_reuse = int(args.workspace_reuse)
    return scheduler


def make_decompress_scheduler(
    *,
    execution_mode: str,
    batched_codec_backend: str,
    args: argparse.Namespace,
) -> Any:
    scheduler = bftc.SchedulerOptions()
    scheduler.execution_mode = cm.EXECUTION_MODE_BY_NAME[execution_mode]
    scheduler.batched_codec_backend = BATCHED_CODEC_BACKEND_BY_NAME[batched_codec_backend]
    if args.max_concurrent_streams is not None:
        scheduler.max_concurrent_streams = int(args.max_concurrent_streams)
    if args.batch_memory_fraction is not None:
        scheduler.batch_memory_fraction = float(args.batch_memory_fraction)
    scheduler.workspace_reuse = int(args.workspace_reuse)
    return scheduler


def package_path(temp_root: Path, algorithm: str, stem: str) -> Path:
    payload_dir = layout.payload_dir(temp_root)
    payload_dir.mkdir(parents=True, exist_ok=True)
    return payload_dir / f"{algorithm}_{stem}.bftc"


def write_package_to_file(
    package: Any,
    path: Path,
    *,
    collect_io_metrics: bool,
) -> dict[str, float | int]:
    start = time.perf_counter()
    result = bftc.save_compression_package_to_file(
        package,
        path,
        collect_io_metrics=collect_io_metrics,
        return_result=True,
    )
    return {
        "package_write_ms": (time.perf_counter() - start) * 1000.0,
        "package_write_exp_ms": float(result.payload_write_ms),
        "package_write_sm_ms": 0.0,
        "package_write_meta_ms": float(result.meta_write_ms),
        "package_write_d2h_ms": float(result.device_to_host_ms),
        "meta_bytes": int(result.meta_bytes),
        "package_file_bytes": int(result.file_bytes),
        "package_write_payload_chunk_count": int(result.payload_chunk_count),
    }


def clean_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_bftc_flow(
    *,
    args: argparse.Namespace,
    model_name: str,
    tensors: dict[str, torch.Tensor],
    layer_names: dict[str, str],
    selection: WindowSelection,
    original_storage_bytes: int,
    model_tensor_load_ms: float,
    algorithm_name: str,
    chunk_size_override: int | None,
    execution_mode: str,
    batched_codec_backend: str,
    package_loader: str,
    iteration: int,
) -> list[WeightFlowRun]:
    algorithm = cm.ALGORITHM_BY_NAME[algorithm_name]
    codec = cm.codec_for_algorithm(algorithm, args, chunk_size_override)
    scheduler = make_scheduler(
        execution_mode=execution_mode,
        batched_codec_backend=batched_codec_backend,
        args=args,
    )
    algorithm_key = str(enum_name(codec.algorithm)).lower()
    stem = cm.file_stem_for_codec(codec, scheduler)
    device = torch.device(f"cuda:{int(args.gpu)}")
    generate_report = bool(int(args.generate_report))
    scope_storage_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
    scope_layer_count = len({name for name in layer_names.values() if name})
    run_rows: list[WeightFlowRun] = []
    temp_removed = 0
    cleanup_ms: float | None = None

    temp_dir_arg = None if args.temp_root is None else str(args.temp_root)
    with tempfile.TemporaryDirectory(prefix="bftc-weight-", dir=temp_dir_arg) as temp_name:
        temp_root = Path(temp_name).resolve()
        package_file = package_path(temp_root, algorithm_key, stem)
        package = None
        loaded_package = None
        decompression = None
        output_entries: list[Any] | None = None
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(device)
                torch.cuda.synchronize(device)
            compress_t0 = time.perf_counter()
            compress_call_t0 = time.perf_counter()
            compress_result = bftc.tensors_split_compress(
                tensors,
                layer_names=layer_names,
                codec=codec,
                scheduler=scheduler,
                output_location="cpu",
                generate_report=generate_report,
                compression_mode=getattr(args, "compression_mode", "exp"),
            )
            split_compress_call_ms = (time.perf_counter() - compress_call_t0) * 1000.0
            split_compress_post_sync_ms = 0.0
            if torch.cuda.is_available():
                post_sync_t0 = time.perf_counter()
                torch.cuda.synchronize(device)
                split_compress_post_sync_ms = (time.perf_counter() - post_sync_t0) * 1000.0
            split_compress_api_ms = (time.perf_counter() - compress_t0) * 1000.0
            package = compress_result.package
            meta_payload = cm.compression_package_meta_to_dict(package.meta)
            component_stats = cm.payload_component_stats(meta_payload)
            exp_payload_bytes = int(package.exp_payload.numel()) * int(package.exp_payload.element_size())
            sm_payload_bytes = int(package.sm_payload.numel()) * int(package.sm_payload.element_size())
            write_stats = write_package_to_file(
                package,
                package_file,
                collect_io_metrics=generate_report,
            )
            meta_bytes = int(write_stats["meta_bytes"])
            package_bytes = exp_payload_bytes + sm_payload_bytes + meta_bytes
            compress_report = compress_result.report
            compress_summary = None if compress_report is None else compress_report.summary
            compress_planner = planner_summary_from_report(compress_report, "compress_planner_")
            # Each measured package contains exactly one requested restore scope.
            # This keeps its storage and source payload directly comparable with raw.
            selections = [selection]

            del package
            del compress_result
            package = None
            clean_cuda()

            for selection in selections:
                (
                    loaded_package,
                    loaded_meta_payload,
                    input_disk_bytes,
                    input_h2d_bytes,
                    input_disk_read_ms,
                    input_h2d_ms,
                    loader_meta_read_ms,
                    loader_payload_read_ms,
                    loader_host_to_device_ms,
                    package_load_wall_ms,
                ) = load_compressed_package_to_gpu(
                    package_file,
                    int(args.gpu),
                    True,
                    package_loader,
                    generate_report,
                )
                descriptors = all_descriptors(loaded_meta_payload)
                decompress_scheduler = make_decompress_scheduler(
                    execution_mode=execution_mode,
                    batched_codec_backend=batched_codec_backend,
                    args=args,
                )
                output_entries = make_preallocated_outputs(tensors, layer_names, device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                api_t0 = time.perf_counter()
                decomp_call_t0 = time.perf_counter()
                decompression = bftc.tensors_decompress_merge(
                    loaded_package,
                    outputs=output_entries,
                    scheduler=decompress_scheduler,
                    generate_report=generate_report,
                )
                decompress_merge_call_ms = (time.perf_counter() - decomp_call_t0) * 1000.0
                decompress_merge_post_sync_ms = 0.0
                if torch.cuda.is_available():
                    post_sync_t0 = time.perf_counter()
                    torch.cuda.synchronize(device)
                    decompress_merge_post_sync_ms = (time.perf_counter() - post_sync_t0) * 1000.0
                decompress_merge_api_ms = (time.perf_counter() - api_t0) * 1000.0
                assert_entries_use_preallocated_outputs(decompression.entries, output_entries)
                package_write_ms = float(write_stats["package_write_ms"])
                end_to_end_flow_ms = (
                    split_compress_api_ms
                    + package_write_ms
                    + (package_load_wall_ms or 0.0)
                    + decompress_merge_api_ms
                )

                verify_ms = None
                if bool(int(args.verify)):
                    verify_t0 = time.perf_counter()
                    compare_selected_tensors(tensors, decompression.entries)
                    verify_ms = (time.perf_counter() - verify_t0) * 1000.0

                decomp_report = decompression.report
                decomp_summary = None if decomp_report is None else decomp_report.summary
                ready_storage_bytes = sum(int(desc["source_storage_byte_size"]) for desc in descriptors)
                ready_exp_logical_bytes = sum(int(desc["exp_logical_bytes"]) for desc in descriptors)
                ready_sm_logical_bytes = sum(int(desc["sm_logical_bytes"]) for desc in descriptors)
                if ready_storage_bytes != scope_storage_bytes:
                    raise AssertionError(
                        "Scoped BFTC package bytes do not match the paired raw tensor scope: "
                        f"{ready_storage_bytes} != {scope_storage_bytes}"
                    )

                row = WeightFlowRun(
                    status="ok",
                    error="",
                    model_name=model_name,
                    algorithm=algorithm_key,
                    chunk_size=int(codec.chunk_size),
                    batched_codec_backend=batched_codec_backend,
                    execution_mode=execution_mode,
                    package_loader=package_loader,
                    iteration=iteration,
                    restore_scope=str(args.scope),
                    restore_label=selection.label,
                    window_index=int(selection.window_index),
                    window_layers=(
                        selection.joined_layer_names
                        if not selection.tensor_names
                        else selection.joined_tensor_names
                    ),
                    layer_count=scope_layer_count,
                    tensor_count=len(descriptors),
                    original_storage_bytes=original_storage_bytes,
                    ready_storage_bytes=scope_storage_bytes,
                    ready_exp_logical_bytes=ready_exp_logical_bytes,
                    ready_sm_logical_bytes=ready_sm_logical_bytes,
                    exp_payload_bytes=exp_payload_bytes,
                    sm_payload_bytes=sm_payload_bytes,
                    meta_bytes=meta_bytes,
                    package_bytes=package_bytes,
                    compression_ratio_vs_original=(
                        safe_ratio(original_storage_bytes, package_bytes)
                        if selection.decompress_all
                        else None
                    ),
                    compression_ratio_vs_ready=safe_ratio(ready_storage_bytes, package_bytes),
                    model_tensor_load_ms=model_tensor_load_ms,
                    split_compress_api_ms=split_compress_api_ms,
                    split_compress_call_ms=split_compress_call_ms,
                    split_compress_post_sync_ms=split_compress_post_sync_ms,
                    split_compress_report_gap_ms=None
                    if compress_summary is None
                    else split_compress_api_ms - float(compress_summary.total_ms),
                    library_split_ms=None if compress_summary is None else float(compress_summary.split_ms),
                    library_compress_ms=None if compress_summary is None else float(compress_summary.compress_ms),
                    library_package_assembly_ms=None
                    if compress_summary is None
                    else float(getattr(compress_summary, "package_assembly_ms", 0.0)),
                    library_compress_total_ms=None if compress_summary is None else float(compress_summary.total_ms),
                    library_compress_validation_ms=run_metric_value(compress_summary, "validation_ms"),
                    library_compress_python_marshal_ms=run_metric_value(
                        compress_summary, "python_marshal_ms"
                    ),
                    library_compress_host_to_device_stage_ms=run_metric_value(
                        compress_summary, "host_to_device_stage_ms"
                    ),
                    library_compress_device_to_host_stage_ms=run_metric_value(
                        compress_summary, "device_to_host_stage_ms"
                    ),
                    library_compress_read_ms=run_metric_value(compress_summary, "read_ms"),
                    library_compress_write_ms=run_metric_value(compress_summary, "write_ms"),
                    package_write_ms=package_write_ms,
                    package_write_exp_ms=float(write_stats["package_write_exp_ms"]) if generate_report else None,
                    package_write_sm_ms=float(write_stats["package_write_sm_ms"]) if generate_report else None,
                    package_write_meta_ms=float(write_stats["package_write_meta_ms"]) if generate_report else None,
                    package_load_wall_ms=package_load_wall_ms,
                    loader_meta_read_ms=loader_meta_read_ms,
                    loader_payload_read_ms=loader_payload_read_ms,
                    loader_host_to_device_ms=loader_host_to_device_ms,
                    decompress_merge_api_ms=decompress_merge_api_ms,
                    decompress_merge_call_ms=decompress_merge_call_ms,
                    decompress_merge_post_sync_ms=decompress_merge_post_sync_ms,
                    decompress_merge_report_gap_ms=None
                    if decomp_summary is None
                    else decompress_merge_api_ms - float(decomp_summary.total_ms),
                    library_decompress_ms=None if decomp_summary is None else float(decomp_summary.decompress_ms),
                    library_merge_ms=None if decomp_summary is None else float(decomp_summary.merge_ms),
                    library_selection_ms=None if decomp_summary is None else float(decomp_summary.selection_ms),
                    library_plan_ms=None if decomp_summary is None else float(decomp_summary.plan_ms),
                    library_output_alloc_ms=None if decomp_summary is None else float(decomp_summary.output_alloc_ms),
                    library_decompress_total_ms=None if decomp_summary is None else float(decomp_summary.total_ms),
                    library_decompress_validation_ms=run_metric_value(decomp_summary, "validation_ms"),
                    library_decompress_python_marshal_ms=run_metric_value(
                        decomp_summary, "python_marshal_ms"
                    ),
                    library_decompress_host_to_device_stage_ms=run_metric_value(
                        decomp_summary, "host_to_device_stage_ms"
                    ),
                    library_decompress_device_to_host_stage_ms=run_metric_value(
                        decomp_summary, "device_to_host_stage_ms"
                    ),
                    library_decompress_read_ms=run_metric_value(decomp_summary, "read_ms"),
                    library_decompress_write_ms=run_metric_value(decomp_summary, "write_ms"),
                    verify_ms=verify_ms,
                    cleanup_ms=None,
                    end_to_end_flow_ms=end_to_end_flow_ms,
                    compress_throughput_gbs=bytes_per_second_to_gbs(
                        scope_storage_bytes, split_compress_api_ms
                    ),
                    restore_throughput_gbs=bytes_per_second_to_gbs(
                        ready_storage_bytes, decompress_merge_api_ms
                    ),
                    end_to_end_throughput_gbs=bytes_per_second_to_gbs(
                        ready_storage_bytes, end_to_end_flow_ms
                    ),
                    **compress_planner,
                    **planner_summary_from_report(decomp_report, "decompress_planner_"),
                    temporary_artifacts_removed=0,
                    generate_report=int(generate_report),
                    notes=(
                        f"temporary_package={path_for_record(temp_root)}; "
                        f"input_disk_bytes={input_disk_bytes}; input_h2d_bytes={input_h2d_bytes}; "
                        "package_scope=requested_restore_scope; "
                        f"exp_ratio_vs_payload={component_stats.get('exp_ratio_vs_payload')}; "
                        f"sm_ratio_vs_payload={component_stats.get('sm_ratio_vs_payload')}"
                    ),
                    representation="bftc",
                    source_format="bftc",
                    stored_payload_bytes=package_bytes,
                    source_backing_file_bytes=int(write_stats["package_file_bytes"]),
                    source_read_ms=input_disk_read_ms if generate_report else None,
                    source_fetch_wall_ms=package_load_wall_ms,
                    source_h2d_ms=loader_host_to_device_ms if generate_report else None,
                    restore_compute_ms=decompress_merge_api_ms,
                    online_restore_total_ms=(package_load_wall_ms or 0.0) + decompress_merge_api_ms,
                    target_layout="preallocated_from_source_layout",
                )
                run_rows.append(row)
                eprint(
                    f"[ok] iter={iteration} {algorithm_key} chunk={int(codec.chunk_size)} "
                    f"backend={batched_codec_backend} exec={execution_mode} "
                    f"scope={selection.label} compress={format_ms(split_compress_api_ms)}ms "
                    f"write={format_ms(float(write_stats['package_write_ms']))}ms "
                    f"load={format_ms(package_load_wall_ms)}ms "
                    f"restore={format_ms(decompress_merge_api_ms)}ms"
                )
                del loaded_package
                del decompression
                del output_entries
                loaded_package = None
                decompression = None
                output_entries = None
                clean_cuda()
        except Exception as exc:
            row = failed_run_row(
                args=args,
                model_name=model_name,
                algorithm_name=algorithm_key,
                chunk_size=int(codec.chunk_size),
                batched_codec_backend=batched_codec_backend,
                execution_mode=execution_mode,
                package_loader=package_loader,
                iteration=iteration,
                original_storage_bytes=original_storage_bytes,
                model_tensor_load_ms=model_tensor_load_ms,
                error=str(exc),
            )
            row.restore_label = selection.label
            row.window_index = int(selection.window_index)
            row.window_layers = (
                selection.joined_layer_names
                if not selection.tensor_names
                else selection.joined_tensor_names
            )
            row.layer_count = scope_layer_count
            row.tensor_count = len(tensors)
            row.ready_storage_bytes = scope_storage_bytes
            row.representation = "bftc"
            row.source_format = "bftc"
            row.target_layout = "preallocated_from_source_layout"
            run_rows.append(row)
            eprint(
                f"[fail] iter={iteration} {algorithm_key} chunk={int(codec.chunk_size)} "
                f"backend={batched_codec_backend} exec={execution_mode}: {exc}"
            )
        finally:
            cleanup_t0 = time.perf_counter()
            loaded_package = None
            package = None
            decompression = None
            output_entries = None
            clean_cuda()
            cleanup_ms = (time.perf_counter() - cleanup_t0) * 1000.0

    temp_removed = 1
    for row in run_rows:
        row.temporary_artifacts_removed = temp_removed
        row.cleanup_ms = cleanup_ms
    return run_rows


def blank_weight_row_fields() -> dict[str, Any]:
    """Return an explicit empty schema for a representation-specific row."""
    return {name: None for name in WeightFlowRun.__dataclass_fields__}


def run_one_raw_flow(
    *,
    args: argparse.Namespace,
    model_dir: Path,
    model_name: str,
    tensors: Mapping[str, torch.Tensor],
    layer_names: Mapping[str, str],
    selection: WindowSelection,
    original_storage_bytes: int,
    model_tensor_load_ms: float,
    iteration: int,
) -> WeightFlowRun:
    """Restore a selected safetensors scope into the same preallocated GPU layout."""
    device = torch.device(f"cuda:{int(args.gpu)}")
    scope_storage_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
    scope_layer_count = len({name for name in layer_names.values() if name})
    source_tensors: OrderedDict[str, torch.Tensor] | None = None
    output_entries: list[Any] | None = None
    result_row: WeightFlowRun | None = None

    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
            torch.cuda.synchronize(device)
        source_tensors, source_read_ms, backing_file_bytes = load_named_model_tensors_from_safetensors(
            model_dir,
            list(tensors),
        )
        output_entries = make_preallocated_outputs(tensors, layer_names, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        source_h2d_ms = copy_raw_tensors_to_preallocated_outputs(source_tensors, output_entries, device)

        verify_ms = None
        if bool(int(args.verify)):
            verify_t0 = time.perf_counter()
            compare_selected_tensors(dict(tensors), output_entries)
            verify_ms = (time.perf_counter() - verify_t0) * 1000.0

        online_restore_total_ms = source_read_ms + source_h2d_ms
        fields = blank_weight_row_fields()
        fields.update(
            {
                "status": "ok",
                "error": "",
                "model_name": model_name,
                "algorithm": "raw",
                "chunk_size": 0,
                "batched_codec_backend": "raw_copy",
                "execution_mode": "raw_copy",
                "package_loader": "safetensors",
                "iteration": iteration,
                "restore_scope": str(args.scope),
                "restore_label": selection.label,
                "window_index": int(selection.window_index),
                "window_layers": (
                    selection.joined_layer_names
                    if not selection.tensor_names
                    else selection.joined_tensor_names
                ),
                "layer_count": scope_layer_count,
                "tensor_count": len(tensors),
                "original_storage_bytes": original_storage_bytes,
                "ready_storage_bytes": scope_storage_bytes,
                "package_bytes": scope_storage_bytes,
                "compression_ratio_vs_original": (
                    safe_ratio(original_storage_bytes, scope_storage_bytes)
                    if selection.decompress_all
                    else None
                ),
                "compression_ratio_vs_ready": 1.0,
                "model_tensor_load_ms": model_tensor_load_ms,
                "verify_ms": verify_ms,
                "cleanup_ms": None,
                "end_to_end_flow_ms": online_restore_total_ms,
                "restore_throughput_gbs": bytes_per_second_to_gbs(
                    scope_storage_bytes, source_h2d_ms
                ),
                "end_to_end_throughput_gbs": bytes_per_second_to_gbs(
                    scope_storage_bytes, online_restore_total_ms
                ),
                "temporary_artifacts_removed": 1,
                "generate_report": int(bool(int(args.generate_report))),
                "notes": (
                    "raw source uses selected safetensors payload; "
                    "GPU target allocation is outside online timing"
                ),
                "representation": "raw",
                "source_format": "safetensors",
                "stored_payload_bytes": scope_storage_bytes,
                "source_backing_file_bytes": backing_file_bytes,
                "source_read_ms": source_read_ms,
                "source_fetch_wall_ms": source_read_ms,
                "source_h2d_ms": source_h2d_ms,
                "restore_compute_ms": 0.0,
                "online_restore_total_ms": online_restore_total_ms,
                "target_layout": "preallocated_from_source_layout",
            }
        )
        result_row = WeightFlowRun(**fields)
    except Exception as exc:
        result_row = failed_run_row(
            args=args,
            model_name=model_name,
            algorithm_name="raw",
            chunk_size=0,
            batched_codec_backend="raw_copy",
            execution_mode="raw_copy",
            package_loader="safetensors",
            iteration=iteration,
            original_storage_bytes=original_storage_bytes,
            model_tensor_load_ms=model_tensor_load_ms,
            error=str(exc),
        )
        result_row.representation = "raw"
        result_row.source_format = "safetensors"
        result_row.target_layout = "preallocated_from_source_layout"
        result_row.notes = "failed during raw safetensors restore"
    finally:
        cleanup_t0 = time.perf_counter()
        source_tensors = None
        output_entries = None
        clean_cuda()
        if result_row is not None:
            result_row.cleanup_ms = (time.perf_counter() - cleanup_t0) * 1000.0

    if result_row is None:  # pragma: no cover - defensive, all paths set a row.
        raise RuntimeError("raw weight flow completed without a result row")
    return result_row


def failed_run_row(
    *,
    args: argparse.Namespace,
    model_name: str,
    algorithm_name: str,
    chunk_size: int,
    batched_codec_backend: str,
    execution_mode: str,
    package_loader: str,
    iteration: int,
    original_storage_bytes: int,
    model_tensor_load_ms: float,
    error: str,
) -> WeightFlowRun:
    return WeightFlowRun(
        status="failed",
        error=error,
        model_name=model_name,
        algorithm=algorithm_name,
        chunk_size=chunk_size,
        batched_codec_backend=batched_codec_backend,
        execution_mode=execution_mode,
        package_loader=package_loader,
        iteration=iteration,
        restore_scope=str(args.scope),
        restore_label="",
        window_index=0,
        window_layers="",
        layer_count=0,
        tensor_count=0,
        original_storage_bytes=original_storage_bytes,
        ready_storage_bytes=None,
        ready_exp_logical_bytes=None,
        ready_sm_logical_bytes=None,
        exp_payload_bytes=None,
        sm_payload_bytes=None,
        meta_bytes=None,
        package_bytes=None,
        compression_ratio_vs_original=None,
        compression_ratio_vs_ready=None,
        model_tensor_load_ms=model_tensor_load_ms,
        split_compress_api_ms=None,
        split_compress_call_ms=None,
        split_compress_post_sync_ms=None,
        split_compress_report_gap_ms=None,
        library_split_ms=None,
        library_compress_ms=None,
        library_package_assembly_ms=None,
        library_compress_total_ms=None,
        library_compress_validation_ms=None,
        library_compress_python_marshal_ms=None,
        library_compress_host_to_device_stage_ms=None,
        library_compress_device_to_host_stage_ms=None,
        library_compress_read_ms=None,
        library_compress_write_ms=None,
        package_write_ms=None,
        package_write_exp_ms=None,
        package_write_sm_ms=None,
        package_write_meta_ms=None,
        package_load_wall_ms=None,
        loader_meta_read_ms=None,
        loader_payload_read_ms=None,
        loader_host_to_device_ms=None,
        decompress_merge_api_ms=None,
        decompress_merge_call_ms=None,
        decompress_merge_post_sync_ms=None,
        decompress_merge_report_gap_ms=None,
        library_decompress_ms=None,
        library_merge_ms=None,
        library_selection_ms=None,
        library_plan_ms=None,
        library_output_alloc_ms=None,
        library_decompress_total_ms=None,
        library_decompress_validation_ms=None,
        library_decompress_python_marshal_ms=None,
        library_decompress_host_to_device_stage_ms=None,
        library_decompress_device_to_host_stage_ms=None,
        library_decompress_read_ms=None,
        library_decompress_write_ms=None,
        verify_ms=None,
        cleanup_ms=None,
        end_to_end_flow_ms=None,
        compress_throughput_gbs=None,
        restore_throughput_gbs=None,
        end_to_end_throughput_gbs=None,
        **empty_planner_summary("compress_planner_"),
        **empty_planner_summary("decompress_planner_"),
        temporary_artifacts_removed=0,
        generate_report=int(bool(int(args.generate_report))),
        notes="failed before temporary package flow completed",
    )


def summarize_runs(runs: Sequence[WeightFlowRun]) -> dict[str, Any]:
    raw_online_ms_by_iteration_scope = {
        (int(run.iteration), run.restore_scope, run.restore_label): float(run.online_restore_total_ms)
        for run in runs
        if (
            run.status == "ok"
            and run.representation == "raw"
            and run.online_restore_total_ms is not None
            and run.online_restore_total_ms > 0.0
        )
    }
    grouped: dict[tuple[str, str, str, int, str, str, str, str, str], list[WeightFlowRun]] = {}
    for run in runs:
        key = (
            run.status,
            run.representation,
            run.algorithm,
            int(run.chunk_size),
            run.batched_codec_backend,
            run.execution_mode,
            run.package_loader,
            run.restore_scope,
            run.restore_label,
        )
        grouped.setdefault(key, []).append(run)

    summary: dict[str, Any] = {}
    for key, items in grouped.items():
        (
            status,
            representation,
            algorithm,
            chunk_size,
            backend,
            execution_mode,
            package_loader,
            restore_scope,
            restore_label,
        ) = key
        summary_key = (
            f"{status}:{representation}:{algorithm}:chunk{chunk_size}:{backend}:{execution_mode}:"
            f"{package_loader}:{restore_scope}:{layout.sanitize_token(restore_label)}"
        )
        summary[summary_key] = {
            "status": status,
            "representation": representation,
            "source_format": next((item.source_format for item in items if item.source_format), ""),
            "target_layout": next((item.target_layout for item in items if item.target_layout), ""),
            "algorithm": algorithm,
            "chunk_size": chunk_size,
            "batched_codec_backend": backend,
            "execution_mode": execution_mode,
            "package_loader": package_loader,
            "restore_scope": restore_scope,
            "restore_label": restore_label,
            "count": len(items),
            "success_count": sum(1 for item in items if item.status == "ok"),
            "failure_count": sum(1 for item in items if item.status != "ok"),
            "mean_split_compress_api_ms": mean_optional(item.split_compress_api_ms for item in items),
            "median_split_compress_api_ms": median_optional(item.split_compress_api_ms for item in items),
            "mean_split_compress_call_ms": mean_optional(item.split_compress_call_ms for item in items),
            "mean_split_compress_post_sync_ms": mean_optional(
                item.split_compress_post_sync_ms for item in items
            ),
            "mean_split_compress_report_gap_ms": mean_optional(
                item.split_compress_report_gap_ms for item in items
            ),
            "mean_library_compress_host_to_device_stage_ms": mean_optional(
                item.library_compress_host_to_device_stage_ms for item in items
            ),
            "mean_library_compress_device_to_host_stage_ms": mean_optional(
                item.library_compress_device_to_host_stage_ms for item in items
            ),
            "mean_library_compress_write_ms": mean_optional(
                item.library_compress_write_ms for item in items
            ),
            "mean_library_compress_total_ms": mean_optional(
                item.library_compress_total_ms for item in items
            ),
            "mean_package_write_ms": mean_optional(item.package_write_ms for item in items),
            "mean_package_load_wall_ms": mean_optional(item.package_load_wall_ms for item in items),
            "mean_decompress_merge_api_ms": mean_optional(item.decompress_merge_api_ms for item in items),
            "mean_decompress_merge_call_ms": mean_optional(
                item.decompress_merge_call_ms for item in items
            ),
            "mean_decompress_merge_post_sync_ms": mean_optional(
                item.decompress_merge_post_sync_ms for item in items
            ),
            "mean_decompress_merge_report_gap_ms": mean_optional(
                item.decompress_merge_report_gap_ms for item in items
            ),
            "mean_library_decompress_total_ms": mean_optional(
                item.library_decompress_total_ms for item in items
            ),
            "mean_source_read_ms": mean_optional(item.source_read_ms for item in items),
            "mean_source_fetch_wall_ms": mean_optional(
                item.source_fetch_wall_ms for item in items
            ),
            "mean_source_h2d_ms": mean_optional(item.source_h2d_ms for item in items),
            "mean_restore_compute_ms": mean_optional(
                item.restore_compute_ms for item in items
            ),
            "mean_online_restore_total_ms": mean_optional(
                item.online_restore_total_ms for item in items
            ),
            "mean_end_to_end_flow_ms": mean_optional(item.end_to_end_flow_ms for item in items),
            "min_end_to_end_flow_ms": min_optional(item.end_to_end_flow_ms for item in items),
            "max_end_to_end_flow_ms": max_optional(item.end_to_end_flow_ms for item in items),
            "mean_compression_ratio_vs_original": mean_optional(
                item.compression_ratio_vs_original for item in items
            ),
            "mean_compression_ratio_vs_ready": mean_optional(
                item.compression_ratio_vs_ready for item in items
            ),
            "mean_compress_throughput_gbs": mean_optional(
                item.compress_throughput_gbs for item in items
            ),
            "mean_restore_throughput_gbs": mean_optional(
                item.restore_throughput_gbs for item in items
            ),
            "package_bytes": next((item.package_bytes for item in items if item.package_bytes is not None), None),
            "stored_payload_bytes": next(
                (item.stored_payload_bytes for item in items if item.stored_payload_bytes is not None),
                None,
            ),
            "source_backing_file_bytes": next(
                (
                    item.source_backing_file_bytes
                    for item in items
                    if item.source_backing_file_bytes is not None
                ),
                None,
            ),
            "ready_storage_bytes": next(
                (item.ready_storage_bytes for item in items if item.ready_storage_bytes is not None),
                None,
            ),
        }
        if representation == "bftc":
            paired_speedups = [
                raw_online_ms_by_iteration_scope[
                    (int(item.iteration), item.restore_scope, item.restore_label)
                ]
                / float(item.online_restore_total_ms)
                for item in items
                if (
                    item.status == "ok"
                    and item.online_restore_total_ms is not None
                    and item.online_restore_total_ms > 0.0
                    and (
                        int(item.iteration),
                        item.restore_scope,
                        item.restore_label,
                    )
                    in raw_online_ms_by_iteration_scope
                )
            ]
            summary[summary_key]["paired_online_speedup_count"] = len(paired_speedups)
            summary[summary_key]["mean_paired_raw_over_bftc_online_speedup"] = (
                statistics.mean(paired_speedups) if paired_speedups else None
            )
            summary[summary_key]["median_paired_raw_over_bftc_online_speedup"] = (
                statistics.median(paired_speedups) if paired_speedups else None
            )
        for prefix in ("compress_planner_", "decompress_planner_"):
            for field in PLANNER_SUMMARY_FIELDS:
                key_name = f"{prefix}{field}"
                summary[summary_key][f"mean_{key_name}"] = mean_optional(
                    getattr(item, key_name) for item in items
                )
    return summary


def write_outputs(results_dir: Path, runs: Sequence[WeightFlowRun], meta: dict[str, Any]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "bftc_weight_runs.csv"
    summary_path = results_dir / "bftc_weight_summary.json"
    meta_path = results_dir / "bftc_weight_meta.json"

    rows = [run.to_dict() for run in runs]
    fieldnames = list(WeightFlowRun.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary_path.write_text(json.dumps({"summary": summarize_runs(runs)}, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    eprint(f"Wrote CSV: {csv_path}")
    eprint(f"Wrote JSON: {summary_path}")
    eprint(f"Wrote JSON: {meta_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run paired raw/BFTC weight restore flows for one requested model scope. "
            "BFTC compression and package writing are offline preparation; the "
            "online comparison is raw safetensors read plus H2D copy versus package load "
            "plus decompress-merge into the same preallocated GPU layout."
        )
    )
    parser.add_argument("--model-dir", default=path_for_record(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--iters", type=positive_int, default=1)
    parser.add_argument("--compression-mode", choices=("none", "direct", "exp", "sm", "both"), default="exp")
    parser.add_argument(
        "--representations",
        type=cm.lower_token,
        nargs="+",
        default=["raw", "bftc"],
        choices=list(REPRESENTATION_CHOICES),
        help=(
            "Storage representations to measure. raw is selected safetensors; "
            "bftc is a temporary .bftc package created offline per scope."
        ),
    )
    parser.add_argument(
        "--algorithms",
        type=cm.lower_token,
        nargs="+",
        default=["ans", "bitcomp", "zstd"],
        choices=sorted(cm.ALGORITHM_BY_NAME),
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        nargs="+",
        default=[65536],
        metavar="BYTES",
        help="One or more CodecOptions.chunk_size values.",
    )
    parser.add_argument(
        "--batched-codec-backends",
        type=cm.lower_token,
        nargs="+",
        default=["low_level"],
        choices=sorted(BATCHED_CODEC_BACKEND_BY_NAME),
        help="Codec API/backend dimension.",
    )
    parser.add_argument(
        "--execution-modes",
        type=cm.lower_token,
        nargs="+",
        default=["single_stream"],
        choices=sorted(cm.EXECUTION_MODE_BY_NAME),
        help="Scheduler execution-mode dimension.",
    )
    parser.add_argument("--workspace-reuse", type=zero_or_one_int, default=1)
    parser.add_argument("--max-concurrent-streams", type=cm.non_negative_int, default=None)
    parser.add_argument("--batch-memory-fraction", type=cm.batch_memory_fraction_float, default=None)
    parser.add_argument(
        "--package-loader",
        type=cm.lower_token,
        nargs="+",
        default=["cpp_mmap"],
        choices=list(PACKAGE_LOADER_CHOICES),
    )
    parser.add_argument("--scope", choices=SCOPE_CHOICES, default="full_model")
    parser.add_argument("--layer-name", default=DEFAULT_LAYER_NAME)
    parser.add_argument("--layer-names", nargs="*", default=None)
    parser.add_argument(
        "--tensor-names",
        nargs="+",
        default=None,
        help="Tensor names to restore when --scope tensor_names is selected.",
    )
    parser.add_argument("--layer-range", default=None)
    parser.add_argument("--layer-prefix", default=DEFAULT_LAYER_PREFIX)
    parser.add_argument("--all-layers", action="store_true")
    parser.add_argument("--layer-window-size", type=positive_int, default=1)
    parser.add_argument("--layer-window-stride", type=positive_int, default=1)
    parser.add_argument("--include-partial-window", type=zero_or_one_int, default=1)
    parser.add_argument("--max-windows", type=positive_int, default=None)
    parser.add_argument("--verify", type=zero_or_one_int, default=0)
    parser.add_argument(
        "--generate-report",
        type=zero_or_one_int,
        default=0,
        help="Enable bftc library report collection. Default 0 to avoid timing overhead.",
    )
    parser.add_argument(
        "--temp-root",
        default=None,
        help="Optional temporary package root. Defaults to the system temp directory.",
    )
    parser.add_argument("--checksum-mode", type=cm.lower_token, choices=sorted(cm.CHECKSUM_POLICY_BY_NAME), default=None)
    parser.add_argument("--bitstream-mode", type=cm.lower_token, choices=sorted(cm.BITSTREAM_KIND_BY_NAME), default=None)
    parser.add_argument("--ans-scheme", type=cm.lower_token, choices=sorted(cm.ANS_SCHEME_BY_NAME), default=None)
    parser.add_argument("--bitcomp-algorithm", type=cm.bitcomp_algorithm_int, default=None)
    parser.add_argument("--deflate-algorithm", type=cm.deflate_algorithm_int, default=None)
    parser.add_argument("--gdeflate-algorithm", type=cm.gdeflate_algorithm_int, default=None)
    parser.add_argument("--cascaded-internal-chunk-bytes", type=cm.cascaded_internal_chunk_bytes_int, default=None)
    parser.add_argument("--cascaded-rles", type=cm.non_negative_int, default=None)
    parser.add_argument("--cascaded-deltas", type=cm.non_negative_int, default=None)
    parser.add_argument("--cascaded-use-bp", type=zero_or_one_int, default=None)
    parser.add_argument("--decompress-backend", type=cm.lower_token, choices=cm.DECOMPRESS_BACKEND_CHOICES, default=None)
    parser.add_argument("--sort-before-hw-decompress", type=zero_or_one_int, default=None)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    cm.validate_codec_argument_compatibility(args)

    model_root = resolve_workspace_path(args.model_dir)
    model_name = str(args.model_name).strip()
    model_dir = resolve_model_dir(model_root, model_name)
    results_dir = (
        resolve_workspace_path(args.results_dir)
        if args.results_dir is not None
        else default_weight_results_dir_for_model(model_name, str(args.scope))
    )
    results_dir = apply_run_id_to_results_dir(results_dir, args.run_id)
    temp_root = None if args.temp_root is None else resolve_workspace_path(args.temp_root)
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)
    args.temp_root = temp_root

    eprint(f"Loading tensors from model: {model_dir}")
    load_t0 = time.perf_counter()
    tensors = cm.load_model_tensors(model_dir)
    model_tensor_load_ms = (time.perf_counter() - load_t0) * 1000.0
    layer_names = cm.build_layer_names(tensors)
    original_storage_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
    selections = resolve_window_selections_from_inputs(args, tensors, layer_names)
    scoped_inputs: list[tuple[WindowSelection, OrderedDict[str, torch.Tensor], dict[str, str]]] = []
    for selection in selections:
        scoped_tensors, scoped_layer_names = select_scope_tensors(tensors, layer_names, selection)
        scoped_inputs.append((selection, scoped_tensors, scoped_layer_names))

    chunk_size_overrides = cm.chunk_size_overrides_from_args(args)
    runs: list[WeightFlowRun] = []
    raw_flow_count = len(scoped_inputs) * int(args.iters) if "raw" in args.representations else 0
    bftc_flow_count = (
        len(scoped_inputs)
        * len(args.algorithms)
        * len(chunk_size_overrides)
        * len(args.batched_codec_backends)
        * len(args.execution_modes)
        * len(args.package_loader)
        * int(args.iters)
        if "bftc" in args.representations
        else 0
    )
    total = raw_flow_count + bftc_flow_count
    step = 0
    for iteration in range(1, int(args.iters) + 1):
        if "raw" in args.representations:
            for selection, scoped_tensors, scoped_layer_names in scoped_inputs:
                step += 1
                eprint(
                    f"[flow {step}/{total}] iter={iteration} model={model_name} "
                    f"representation=raw scope={selection.label}"
                )
                runs.append(
                    run_one_raw_flow(
                        args=args,
                        model_dir=model_dir,
                        model_name=model_name,
                        tensors=scoped_tensors,
                        layer_names=scoped_layer_names,
                        selection=selection,
                        original_storage_bytes=original_storage_bytes,
                        model_tensor_load_ms=model_tensor_load_ms,
                        iteration=iteration,
                    )
                )
        if "bftc" in args.representations:
            for chunk_size_override in chunk_size_overrides:
                for algorithm_name in args.algorithms:
                    for batched_codec_backend in args.batched_codec_backends:
                        for execution_mode in args.execution_modes:
                            for package_loader in args.package_loader:
                                for selection, scoped_tensors, scoped_layer_names in scoped_inputs:
                                    step += 1
                                    eprint(
                                        f"[flow {step}/{total}] iter={iteration} model={model_name} "
                                        f"representation=bftc scope={selection.label} "
                                        f"algo={algorithm_name} chunk={chunk_size_override} "
                                        f"backend={batched_codec_backend} exec={execution_mode} "
                                        f"loader={package_loader}"
                                    )
                                    rows = run_one_bftc_flow(
                                        args=args,
                                        model_name=model_name,
                                        tensors=scoped_tensors,
                                        layer_names=scoped_layer_names,
                                        selection=selection,
                                        original_storage_bytes=original_storage_bytes,
                                        model_tensor_load_ms=model_tensor_load_ms,
                                        algorithm_name=str(algorithm_name),
                                        chunk_size_override=chunk_size_override,
                                        execution_mode=str(execution_mode),
                                        batched_codec_backend=str(batched_codec_backend),
                                        package_loader=str(package_loader),
                                        iteration=iteration,
                                    )
                                    runs.extend(rows)

    for run in runs:
        run.compression_mode = args.compression_mode if run.representation == "bftc" else "raw"
    meta = {
        "result_schema_version": 3,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": path_for_record(SCRIPT_PATH),
        "model_dir": path_for_record(model_dir),
        "model_root": path_for_record(model_root),
        "model_name": model_name,
        "results_dir": path_for_record(results_dir),
        "run_id": None if args.run_id is None else str(args.run_id),
        "gpu": int(args.gpu),
        "iters": int(args.iters),
        "representations": list(args.representations),
        "compression_mode": args.compression_mode,
        "algorithms": list(args.algorithms),
        "chunk_size": [int(x) for x in chunk_size_overrides if x is not None],
        "batched_codec_backends": list(args.batched_codec_backends),
        "execution_modes": list(args.execution_modes),
        "package_loaders": list(args.package_loader),
        "workspace_reuse": int(args.workspace_reuse),
        "batch_memory_fraction": None if args.batch_memory_fraction is None else float(args.batch_memory_fraction),
        "scope": str(args.scope),
        "tensor_names": None if args.tensor_names is None else [str(name) for name in args.tensor_names],
        "verify": int(args.verify),
        "generate_report": int(args.generate_report),
        "model_tensor_load_ms": model_tensor_load_ms,
        "original_storage_bytes": original_storage_bytes,
        "tensor_count": len(tensors),
        "layer_name_entries": len(layer_names),
        "comparison_semantics": {
            "scope": "each raw/BFTC comparison uses one identical requested tensor scope",
            "target_layout": "both paths restore into a preallocated GPU tensor layout derived from source size, stride, and storage offset",
            "online_metric": "online_restore_total_ms excludes BFTC offline split-compress and temporary package write",
            "raw_source": "selected tensors are materialized from the original safetensors shards per measured raw flow",
        },
        "temporary_package_policy": "one temporary BFTC package directory per scope-and-codec flow; deleted immediately after that flow",
        "output_schema": {
            "csv": "bftc_weight_runs.csv",
            "summary": "bftc_weight_summary.json",
            "meta": "bftc_weight_meta.json",
        },
    }
    write_outputs(results_dir, runs, meta)

    failures = sum(1 for run in runs if run.status != "ok")
    if failures:
        eprint(f"Completed with {failures} failed row(s).")
        return 1
    eprint("Completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
