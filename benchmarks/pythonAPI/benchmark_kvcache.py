#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import mmap
import statistics
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import benchmark_common as cm
import benchmark_paths as layout
import benchmark_weight as ready

torch = ready.torch
bftc = ready.bftc

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing Python dependency: safetensors. Install it first, for example: pip install safetensors"
    ) from exc

try:
    from datasets import load_dataset
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing Python dependency: datasets. Install it first, for example: pip install datasets"
    ) from exc

try:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing Python dependency: transformers. Install it first, for example: pip install transformers"
    ) from exc

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BENCHMARKS_DIR.parent


DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset"
DEFAULT_DATASET_SOURCE = "longbench_v2"
DEFAULT_DATASET_REPO = "THUDM/LongBench-v2"
DEFAULT_CONTEXT_TOKENS = 32768
DEFAULT_CHUNK_TOKENS = 256
DEFAULT_CHUNK_SIZE = 65536

DATASET_METADATA_FILENAMES = {
    "dataset_infos.json",
    "dataset_info.json",
    "state.json",
}
DTYPE_BY_NAME = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
CONFIG_DTYPE_TO_NAME = {
    "float32": "fp32",
    "torch.float32": "fp32",
    "fp32": "fp32",
    "float16": "fp16",
    "torch.float16": "fp16",
    "fp16": "fp16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "bf16": "bf16",
}

TIER_CHOICES = ("l1_gpu", "l2_cpu", "l4_ssd")
PACKAGE_LOADER_CHOICES = ("cpp_device", "cpp_device_pageable", "cpp_mmap")
REPRESENTATION_CHOICES = ("raw", "bftc")
RAW_CONTAINER_MAGIC = b"BFTCRW01"
RAW_CONTAINER_HEADER = struct.Struct("!8sQQ")

RAW_DTYPE_BY_NAME = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float8_e5m2": torch.float8_e5m2,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float64": torch.float64,
}


@dataclass
class GeneratedKvcacheSample:
    sample_id: str
    raw_kv_path: Path
    dataset_row_index: int
    dataset_source: str
    dataset_repo: str
    dataset_config: str
    dataset_split: str
    context_tokens: int
    prompt_tokens: int
    forward_ms: float
    layers: int
    batch_size: int
    kv_heads: int
    head_dim: int
    kv_chunk_tokens: int
    full_chunk_count: int
    tensor_count: int
    original_kv_bytes: int
    dtype: str


@dataclass(frozen=True)
class RawTensorDescriptor:
    name: str
    dtype_name: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class RawContainerLayout:
    metadata: bytes
    descriptors: tuple[RawTensorDescriptor, ...]
    payload_bytes: int


@dataclass
class RawRestoredEntry:
    name: str
    tensor: torch.Tensor


@dataclass
class KvcacheFlowRun:
    dataset_source: str
    dataset_repo: str
    dataset_config: str
    dataset_split: str
    model_name: str
    representation: str
    logical_level: str
    tier: str
    package_loader: str
    algorithm: str
    batched_codec_backend: str
    execution_mode: str
    iteration: int
    kv_sample_id: str
    dataset_row_index: int
    context_tokens: int
    prompt_tokens: int
    materialize_forward_ms: float
    layers: int
    batch_size: int
    kv_heads: int
    head_dim: int
    kv_chunk_tokens: int
    full_chunk_count: int
    tensor_count: int
    dtype: str
    raw_bytes: int
    stored_payload_bytes: int
    target_layout: str
    codec_chunk_size: int
    package_exp_bytes: int
    package_sm_bytes: int
    package_total_bytes: int
    compression_ratio_vs_raw: float | None
    offline_encode_ms: float | None
    tier_publish_ms: float | None
    store_total_ms: float
    compress_api_ms: float | None
    # Library attribution timings are reported only when generate_report=1.
    compress_call_ms: float | None
    compress_post_sync_ms: float | None
    compress_report_gap_ms: float | None
    package_h2d_ms: float | None
    package_write_ms: float | None
    package_write_exp_ms: float | None
    package_write_sm_ms: float | None
    package_write_meta_ms: float | None
    raw_container_meta_bytes: int | None
    raw_container_load_ms: float | None
    raw_restore_copy_ms: float | None
    package_load_wall_ms: float | None
    loader_meta_read_ms: float | None
    loader_payload_read_ms: float | None
    loader_host_to_device_ms: float | None
    loader_total_wall_ms: float | None
    decompress_merge_api_ms: float | None
    # Library attribution timings are reported only when generate_report=1.
    decompress_merge_call_ms: float | None
    decompress_merge_post_sync_ms: float | None
    decompress_merge_report_gap_ms: float | None
    online_restore_total_ms: float
    fetch_ready_ms: float
    library_split_ms: float | None
    library_compress_ms: float | None
    library_compress_package_assembly_ms: float | None
    library_compress_codec_finalize_sync_ms: float | None
    library_compress_total_ms: float | None
    library_compress_validation_ms: float | None
    library_compress_python_marshal_ms: float | None
    library_compress_host_to_device_stage_ms: float | None
    library_compress_device_to_host_stage_ms: float | None
    library_compress_read_ms: float | None
    library_compress_write_ms: float | None
    library_decompress_ms: float | None
    library_merge_ms: float | None
    library_decompress_total_ms: float | None
    library_decompress_validation_ms: float | None
    library_decompress_python_marshal_ms: float | None
    library_decompress_host_to_device_stage_ms: float | None
    library_decompress_device_to_host_stage_ms: float | None
    library_decompress_read_ms: float | None
    library_decompress_write_ms: float | None
    library_output_alloc_ms: float | None
    library_plan_ms: float | None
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
    effective_store_gbs: float | None
    effective_fetch_gbs: float | None
    verify_passed: int
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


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


def positive_float(value: str) -> float:
    out = float(value)
    if out <= 0.0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return out


def lower_token(value: str) -> str:
    return str(value).strip().lower()


def mean_optional(values: Iterable[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return statistics.mean(filtered)


def bytes_for_tensor(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def bytes_for_tensors(tensors: Mapping[str, torch.Tensor]) -> int:
    return sum(bytes_for_tensor(tensor) for tensor in tensors.values())


def layer_names_for_kvcache(tensors: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in tensors:
        parts = str(name).split(".")
        if parts:
            out[str(name)] = parts[0]
    return out


def package_bytes(package: Any) -> tuple[int, int, int]:
    exp_bytes = bytes_for_tensor(package.exp_payload)
    sm_bytes = bytes_for_tensor(package.sm_payload)
    return exp_bytes, sm_bytes, exp_bytes + sm_bytes


def logical_level_for_representation(representation: str, tier: str) -> str:
    if representation == "raw" and tier == "l1_gpu":
        return "l0_gpu"
    return tier


def raw_dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype).removeprefix("torch.")
    if name not in RAW_DTYPE_BY_NAME:
        raise TypeError(f"Raw container does not support dtype {dtype}")
    return name


def raw_dtype_from_name(name: str) -> torch.dtype:
    try:
        return RAW_DTYPE_BY_NAME[str(name)]
    except KeyError as exc:
        raise TypeError(f"Raw container has unsupported dtype {name!r}") from exc


def raw_tensor_byte_view(tensor: torch.Tensor) -> memoryview:
    byte_tensor = tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    return memoryview(byte_tensor.numpy()).cast("B")


def build_raw_container_layout(tensors: Mapping[str, torch.Tensor]) -> RawContainerLayout:
    descriptors: list[RawTensorDescriptor] = []
    offset = 0
    for name, tensor in tensors.items():
        nbytes = bytes_for_tensor(tensor)
        descriptors.append(
            RawTensorDescriptor(
                name=str(name),
                dtype_name=raw_dtype_name(tensor.dtype),
                shape=tuple(int(value) for value in tensor.shape),
                offset=offset,
                nbytes=nbytes,
            )
        )
        offset += nbytes
    metadata = json.dumps(
        {
            "version": 1,
            "tensors": [
                {
                    "name": descriptor.name,
                    "dtype": descriptor.dtype_name,
                    "shape": list(descriptor.shape),
                    "offset": descriptor.offset,
                    "nbytes": descriptor.nbytes,
                }
                for descriptor in descriptors
            ],
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return RawContainerLayout(
        metadata=metadata,
        descriptors=tuple(descriptors),
        payload_bytes=offset,
    )


def write_raw_container_to_file(
    tensors: Mapping[str, torch.Tensor],
    layout: RawContainerLayout,
    path: Path,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with path.open("wb") as handle:
        handle.write(
            RAW_CONTAINER_HEADER.pack(
                RAW_CONTAINER_MAGIC,
                len(layout.metadata),
                layout.payload_bytes,
            )
        )
        handle.write(layout.metadata)
        for descriptor in layout.descriptors:
            source = raw_tensor_byte_view(tensors[descriptor.name])
            if len(source) != descriptor.nbytes:
                raise ValueError(f"Raw tensor byte size changed for {descriptor.name}")
            handle.write(source)
    return {
        "path": path,
        "total_wall_ms": (time.perf_counter() - t0) * 1000.0,
        "meta_bytes": len(layout.metadata),
        "file_bytes": path.stat().st_size,
    }


def parse_raw_container_view(
    container_view: memoryview,
) -> tuple[RawContainerLayout, memoryview]:
    if len(container_view) < RAW_CONTAINER_HEADER.size:
        raise ValueError("raw container is shorter than its header")
    magic, meta_len, payload_len = RAW_CONTAINER_HEADER.unpack(
        container_view[: RAW_CONTAINER_HEADER.size]
    )
    if magic != RAW_CONTAINER_MAGIC:
        raise ValueError("raw container has invalid magic")
    metadata_start = RAW_CONTAINER_HEADER.size
    payload_start = metadata_start + int(meta_len)
    payload_end = payload_start + int(payload_len)
    if payload_end != len(container_view):
        raise ValueError("raw container length does not match its header")
    try:
        metadata_payload = json.loads(container_view[metadata_start:payload_start].tobytes())
        metadata_tensors = metadata_payload["tensors"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("raw container metadata is invalid") from exc

    descriptors: list[RawTensorDescriptor] = []
    seen_names: set[str] = set()
    next_offset = 0
    for item in metadata_tensors:
        try:
            descriptor = RawTensorDescriptor(
                name=str(item["name"]),
                dtype_name=str(item["dtype"]),
                shape=tuple(int(value) for value in item["shape"]),
                offset=int(item["offset"]),
                nbytes=int(item["nbytes"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("raw container tensor descriptor is invalid") from exc
        dtype = raw_dtype_from_name(descriptor.dtype_name)
        expected_nbytes = math.prod(descriptor.shape) * int(torch.empty((), dtype=dtype).element_size())
        if (
            descriptor.offset < 0
            or descriptor.nbytes < 0
            or descriptor.offset + descriptor.nbytes > int(payload_len)
            or descriptor.nbytes != expected_nbytes
            or descriptor.name in seen_names
            or descriptor.offset != next_offset
        ):
            raise ValueError(f"raw container descriptor is out of bounds for {descriptor.name}")
        descriptors.append(descriptor)
        seen_names.add(descriptor.name)
        next_offset += descriptor.nbytes
    if next_offset != int(payload_len):
        raise ValueError("raw container payload has an uncovered or trailing range")
    layout = RawContainerLayout(
        metadata=container_view[metadata_start:payload_start].tobytes(),
        descriptors=tuple(descriptors),
        payload_bytes=int(payload_len),
    )
    return layout, container_view[payload_start:payload_end]


def tensor_from_payload_view(
    payload_view: memoryview,
    dtype: torch.dtype,
    *,
    count: int,
    byte_offset: int,
) -> torch.Tensor:
    if count < 0 or byte_offset < 0:
        raise ValueError("raw tensor view count and byte offset must be non-negative")
    element_size = int(torch.empty((), dtype=dtype).element_size())
    expected_bytes = count * element_size
    if byte_offset + expected_bytes > len(payload_view):
        raise ValueError("raw tensor view exceeds the mapped payload")
    if count == 0:
        return torch.empty((0,), dtype=dtype)
    try:
        return torch.frombuffer(
            payload_view,
            dtype=dtype,
            count=count,
            offset=byte_offset,
        )
    except (RuntimeError, TypeError):
        byte_tensor: torch.Tensor | None = None
        try:
            byte_tensor = torch.frombuffer(
                payload_view,
                dtype=torch.uint8,
                count=expected_bytes,
                offset=byte_offset,
            )
            return byte_tensor.view(dtype)
        except BaseException:
            byte_tensor = None
            raise


def raw_tensors_from_container_view(
    layout: RawContainerLayout,
    payload_view: memoryview,
) -> OrderedDict[str, torch.Tensor]:
    tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
    tensor: torch.Tensor | None = None
    try:
        for descriptor in layout.descriptors:
            dtype = raw_dtype_from_name(descriptor.dtype_name)
            expected_numel = math.prod(descriptor.shape)
            tensor = tensor_from_payload_view(
                payload_view,
                dtype,
                count=expected_numel,
                byte_offset=descriptor.offset,
            )
            tensors[descriptor.name] = tensor.reshape(descriptor.shape)
            tensor = None
        return tensors
    except BaseException:
        tensor = None
        tensors.clear()
        raise


def restore_raw_tensors_to_gpu(
    tensors: Mapping[str, torch.Tensor],
    device: torch.device,
    outputs: Sequence[Any],
) -> tuple[list[RawRestoredEntry], float]:
    targets = {str(entry.name): entry.tensor for entry in outputs}
    t0 = time.perf_counter()
    entries: list[RawRestoredEntry] = []
    source: torch.Tensor | None = None
    try:
        for name, source in tensors.items():
            target = targets.get(str(name))
            if target is None:
                raise KeyError(f"Raw restore output missing tensor: {name}")
            target.copy_(source, non_blocking=True)
            entries.append(RawRestoredEntry(name=str(name), tensor=target))
        missing = sorted(set(targets) - {entry.name for entry in entries})
        if missing:
            raise AssertionError(f"Raw restore omitted preallocated outputs: {', '.join(missing)}")
        torch.cuda.synchronize(device)
        return entries, (time.perf_counter() - t0) * 1000.0
    finally:
        source = None


def restore_raw_container_from_mmap(
    path: Path,
    device: torch.device,
    outputs: Sequence[Any],
) -> tuple[list[RawRestoredEntry], RawContainerLayout, float, float]:
    load_t0 = time.perf_counter()
    with path.open("rb") as handle:
        # Private copy-on-write mapping gives torch.frombuffer a writable view without
        # changing the on-disk raw artifact or introducing a user-visible copy.
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY)
        container_view = memoryview(mapped)
        payload_view: memoryview | None = None
        source_tensors: OrderedDict[str, torch.Tensor] | None = None
        try:
            layout, payload_view = parse_raw_container_view(container_view)
            source_tensors = raw_tensors_from_container_view(layout, payload_view)
            load_ms = (time.perf_counter() - load_t0) * 1000.0
            entries, copy_ms = restore_raw_tensors_to_gpu(source_tensors, device, outputs)
        finally:
            if source_tensors is not None:
                source_tensors.clear()
            source_tensors = None
            if payload_view is not None:
                payload_view.release()
            container_view.release()
            mapped.close()
    return entries, layout, load_ms, copy_ms


def bytes_per_second_to_gbs(num_bytes: int, elapsed_ms: float | None) -> float | None:
    if elapsed_ms is None or elapsed_ms <= 0.0:
        return None
    return float(num_bytes) / (float(elapsed_ms) / 1000.0) / 1.0e9


def summary_value(report: Any | None, field: str) -> float | None:
    if report is None:
        return None
    summary = getattr(report, "summary", None)
    if summary is None or not hasattr(summary, field):
        return None
    return float(getattr(summary, field))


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


def dataset_repo_path(dataset_root: Path, dataset_repo: str) -> Path:
    parts = [
        layout.sanitize_model_path(part)
        for part in str(dataset_repo).replace("\\", "/").split("/")
        if part
    ]
    if not parts:
        raise ValueError(f"Invalid dataset repo: {dataset_repo!r}")
    return (dataset_root / Path(*parts)).resolve()


def dataset_download_message(dataset_repo: str, dataset_dir: Path) -> str:
    local_dir = dataset_dir.as_posix()
    return (
        f"Dataset directory does not exist: {dataset_dir}\n"
        "Download it first, for example:\n"
        f"  huggingface-cli download {dataset_repo} --repo-type dataset --local-dir {local_dir}\n"
        "If Hugging Face is unreachable, use:\n"
        f"  HF_ENDPOINT=https://hf-mirror.com huggingface-cli download {dataset_repo} "
        f"--repo-type dataset --local-dir {local_dir}"
    )


def resolve_dataset_dir(dataset_root: Path, dataset_repo: str) -> Path:
    dataset_dir = dataset_repo_path(dataset_root, dataset_repo)
    if not dataset_dir.exists():
        raise FileNotFoundError(dataset_download_message(dataset_repo, dataset_dir))
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")
    return dataset_dir


def local_data_files(dataset_dir: Path, split: str) -> tuple[str, list[str]] | None:
    def usable_file(path: Path) -> bool:
        return path.name.lower() not in DATASET_METADATA_FILENAMES

    candidates = [
        ("parquet", sorted(dataset_dir.rglob("*.parquet"))),
        (
            "json",
            [
                path
                for path in sorted(dataset_dir.rglob("*.jsonl")) + sorted(dataset_dir.rglob("*.json"))
                if usable_file(path)
            ],
        ),
        ("csv", [path for path in sorted(dataset_dir.rglob("*.csv")) if usable_file(path)]),
    ]
    for builder, files in candidates:
        if not files:
            continue
        split_lower = split.lower()
        split_files = [
            path
            for path in files
            if split_lower in path.stem.lower() or split_lower in path.parent.name.lower()
        ]
        selected = split_files or files
        return builder, [str(path) for path in selected]
    return None


def load_local_dataset(dataset_dir: Path, dataset_config: str | None, split: str) -> Any:
    try:
        return load_dataset(
            str(dataset_dir),
            name=None if dataset_config is None else str(dataset_config),
            split=str(split),
        )
    except Exception as first_exc:
        data_files = local_data_files(dataset_dir, str(split))
        if data_files is None:
            raise RuntimeError(
                f"Could not load local dataset from {dataset_dir}; no parquet/json/jsonl/csv files were found."
            ) from first_exc
        builder, files = data_files
        try:
            return load_dataset(
                builder,
                data_files={str(split): files},
                split=str(split),
            )
        except Exception as second_exc:
            raise RuntimeError(
                f"Could not load local dataset from {dataset_dir} with datasets.load_dataset()."
            ) from second_exc


def dtype_name(dtype: torch.dtype) -> str:
    for name, candidate in DTYPE_BY_NAME.items():
        if candidate == dtype:
            return name
    return str(dtype).split(".")[-1]


def infer_dtype_name_from_config(config: Mapping[str, Any]) -> str:
    value = str(config.get("torch_dtype", "")).strip().lower()
    return CONFIG_DTYPE_TO_NAME.get(value, "bf16")


def first_int_config_value(config: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = config.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def resolve_model_dir(model_root: Path, model_name: str) -> Path:
    model_dir = (model_root / Path(model_name)).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    return model_dir


def load_model_and_tokenizer(
    *,
    model_dir: Path,
    dtype_name_value: str,
    device: torch.device,
    trust_remote_code: bool,
) -> tuple[Any, Any, dict[str, Any]]:
    config = AutoConfig.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    config_dict = dict(config.to_dict())
    dtype = DTYPE_BY_NAME[
        infer_dtype_name_from_config(config_dict) if dtype_name_value == "auto" else dtype_name_value
    ]
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        config=config,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
        device_map=None,
    )
    model.eval()
    model.to(device=device)
    torch.cuda.synchronize(device)
    return model, tokenizer, config_dict


def validate_context_lengths_against_config(
    context_tokens: Sequence[int],
    config: Mapping[str, Any],
) -> int | None:
    max_position_embeddings = first_int_config_value(config, "max_position_embeddings")
    if max_position_embeddings is None:
        return None
    invalid = [int(value) for value in context_tokens if int(value) > max_position_embeddings]
    if invalid:
        raise ValueError(
            "Requested --context-tokens exceed model max_position_embeddings="
            f"{max_position_embeddings}: " + ", ".join(str(value) for value in invalid)
        )
    return max_position_embeddings


def prompt_from_longbench_row(row: Mapping[str, Any], include_question: bool) -> str:
    context = str(row.get("context", "") or "")
    if not include_question:
        return context

    question = str(row.get("question", "") or row.get("input", "") or "")
    choices: list[str] = []
    for key in ("choice_A", "choice_B", "choice_C", "choice_D"):
        value = row.get(key)
        if value is not None and str(value).strip():
            choices.append(f"{key[-1]}. {value}")

    suffix_parts: list[str] = []
    if question.strip():
        suffix_parts.append("Question:\n" + question.strip())
    if choices:
        suffix_parts.append("Choices:\n" + "\n".join(choices))
    if not suffix_parts:
        return context
    return context.rstrip() + "\n\n" + "\n\n".join(suffix_parts)


def approximate_text_window(
    text: str,
    target_tokens: int,
    truncate_strategy: str,
    chars_per_token: int,
) -> str:
    max_chars = max(target_tokens * chars_per_token * 2, 4096)
    if len(text) <= max_chars:
        return text
    if truncate_strategy == "head":
        return text[:max_chars]
    if truncate_strategy == "tail":
        return text[-max_chars:]
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    return text[:head_chars] + "\n\n...\n\n" + text[-tail_chars:]


def truncate_token_ids(
    token_ids: list[int],
    target_tokens: int,
    truncate_strategy: str,
) -> list[int]:
    if len(token_ids) <= target_tokens:
        return token_ids
    if truncate_strategy == "head":
        return token_ids[:target_tokens]
    if truncate_strategy == "tail":
        return token_ids[-target_tokens:]
    head_tokens = target_tokens // 2
    tail_tokens = target_tokens - head_tokens
    return token_ids[:head_tokens] + token_ids[-tail_tokens:]


def tokenize_to_target(
    tokenizer: Any,
    text: str,
    target_tokens: int,
    truncate_strategy: str,
    add_special_tokens: bool,
    chars_per_token: int,
) -> list[int]:
    window = approximate_text_window(
        text,
        target_tokens,
        truncate_strategy,
        chars_per_token,
    )
    token_ids = tokenizer.encode(window, add_special_tokens=add_special_tokens)
    return truncate_token_ids(list(token_ids), target_tokens, truncate_strategy)


def cache_layers_from_output(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if cache is None:
        raise RuntimeError("Model output did not contain past_key_values")
    to_legacy = getattr(cache, "to_legacy_cache", None)
    if callable(to_legacy):
        cache = to_legacy()
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(list(cache.key_cache), list(cache.value_cache)))
    layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in cache:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            raise RuntimeError(f"Unsupported cache layer item type: {type(item)!r}")
        layers.append((item[0], item[1]))
    return layers


def normalize_kv_tensor(
    tensor: torch.Tensor,
    expected_kv_heads: int | None,
    expected_head_dim: int | None,
) -> torch.Tensor:
    if tensor.ndim != 4:
        raise RuntimeError(f"Expected 4D KV tensor, got shape={tuple(tensor.shape)}")
    out = tensor
    if expected_head_dim is not None and int(out.shape[-1]) != int(expected_head_dim):
        raise RuntimeError(
            f"Unexpected KV head_dim: got {int(out.shape[-1])}, expected {expected_head_dim}"
        )
    if expected_kv_heads is not None:
        if int(out.shape[1]) == int(expected_kv_heads):
            pass
        elif int(out.shape[2]) == int(expected_kv_heads):
            out = out.transpose(1, 2)
        else:
            raise RuntimeError(
                "Could not identify KV heads dimension in shape "
                f"{tuple(out.shape)} with expected heads={expected_kv_heads}"
            )
    return out.contiguous()


def materialize_cache_tensors(
    cache_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    chunk_tokens: int,
    expected_kv_heads: int | None,
    expected_head_dim: int | None,
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
    batch_size: int | None = None
    kv_heads: int | None = None
    head_dim: int | None = None
    sequence_tokens: int | None = None

    for layer_index, (key_tensor, value_tensor) in enumerate(cache_layers):
        for kv_kind, source in (("key", key_tensor), ("value", value_tensor)):
            normalized = normalize_kv_tensor(
                source,
                expected_kv_heads,
                expected_head_dim,
            )
            bsz, heads, seq_len, dim = [int(v) for v in normalized.shape]
            if batch_size is None:
                batch_size = bsz
                kv_heads = heads
                head_dim = dim
                sequence_tokens = seq_len
            elif (batch_size, kv_heads, head_dim, sequence_tokens) != (bsz, heads, dim, seq_len):
                raise RuntimeError(
                    "Inconsistent KV shape across cache layers: "
                    f"got {(bsz, heads, seq_len, dim)}, expected "
                    f"{(batch_size, kv_heads, sequence_tokens, head_dim)}"
                )
            chunk_count = max(1, math.ceil(seq_len / chunk_tokens))
            for chunk_index in range(chunk_count):
                begin = chunk_index * chunk_tokens
                end = min(begin + chunk_tokens, seq_len)
                name = f"layer_{layer_index:02d}.{kv_kind}.chunk_{chunk_index:04d}"
                tensors[name] = normalized[:, :, begin:end, :].detach().cpu().contiguous()

    if not tensors:
        raise RuntimeError("No KV tensors were materialized from cache")
    bytes_total = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
    return tensors, {
        "layers": len(cache_layers),
        "batch_size": int(batch_size or 0),
        "kv_heads": int(kv_heads or 0),
        "head_dim": int(head_dim or 0),
        "sequence_tokens": int(sequence_tokens or 0),
        "chunk_tokens": int(chunk_tokens),
        "chunk_count": max(1, math.ceil(int(sequence_tokens or 0) / chunk_tokens)),
        "tensor_count": len(tensors),
        "original_kv_bytes": int(bytes_total),
        "dtype": dtype_name(next(iter(tensors.values())).dtype),
    }


def sample_identifier(row: Mapping[str, Any], fallback_index: int) -> str:
    for key in ("_id", "id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return str(fallback_index)


def iter_dataset_rows(dataset: Iterable[Mapping[str, Any]], max_rows: int | None) -> Iterable[tuple[int, Mapping[str, Any]]]:
    for index, row in enumerate(dataset):
        if max_rows is not None and index >= max_rows:
            break
        yield index, dict(row)


def clean_cuda(device: torch.device | None = None) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if device is not None:
            torch.cuda.synchronize(device)


def result_dir_for_model(model_name: str, chunk_tokens: int) -> Path:
    return layout.kvcache_result_dir(SCRIPT_DIR, model_name) / f"kvchunk{int(chunk_tokens)}"


def move_tensors_to_gpu(
    tensors: Mapping[str, torch.Tensor],
    device: torch.device,
) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, tensor.to(device=device, non_blocking=True)) for name, tensor in tensors.items()
    )


def make_preallocated_kv_outputs(
    tensors: Mapping[str, torch.Tensor],
    device: torch.device,
) -> list[Any]:
    """Allocate one fresh, source-layout-equivalent KV target per tensor outside timing."""
    return ready.make_preallocated_outputs(
        tensors,
        layer_names_for_kvcache(tensors),
        device,
    )


def verify_entries(
    refs: Mapping[str, torch.Tensor] | None,
    entries: Sequence[Any],
) -> int:
    if refs is None:
        return 0
    for entry in entries:
        name = str(entry.name)
        expected = refs[name]
        got = entry.tensor.detach().cpu()
        if (
            got.dtype != expected.dtype
            or tuple(got.shape) != tuple(expected.shape)
            or tuple(got.stride()) != tuple(expected.stride())
            or int(got.storage_offset()) != int(expected.storage_offset())
        ):
            raise AssertionError(f"metadata mismatch for restored tensor {name}")
        if not torch.equal(
            got.contiguous().view(torch.uint8),
            expected.detach().cpu().contiguous().view(torch.uint8),
        ):
            raise AssertionError(f"value mismatch for restored tensor {name}")
    return 1


def write_package_to_file(
    package: Any,
    temp_dir: Path,
    *,
    collect_io_metrics: bool,
) -> dict[str, Any]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    package_path = temp_dir / "package.bftc"
    result = bftc.save_compression_package_to_file(
        package,
        package_path,
        collect_io_metrics=collect_io_metrics,
        return_result=True,
    )
    return {
        "package_path": package_path,
        "package_write_ms": float(result.total_wall_ms),
        "package_write_exp_ms": float(result.payload_write_ms),
        "package_write_sm_ms": 0.0,
        "package_write_meta_ms": float(result.meta_write_ms),
        "package_write_d2h_ms": float(result.device_to_host_ms),
        "meta_bytes": int(result.meta_bytes),
        "package_file_bytes": int(result.file_bytes),
        "package_write_payload_chunk_count": int(result.payload_chunk_count),
    }


def make_scheduler(args: argparse.Namespace, execution_mode: str, backend: str) -> Any:
    return ready.make_scheduler(
        execution_mode=execution_mode,
        batched_codec_backend=backend,
        args=args,
    )


def materialize_samples(
    *,
    args: argparse.Namespace,
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    dataset: Iterable[Mapping[str, Any]],
    dataset_repo: str,
    raw_kv_root: Path,
    device: torch.device,
) -> list[GeneratedKvcacheSample]:
    samples: list[GeneratedKvcacheSample] = []
    expected_kv_heads = first_int_config_value(
        config,
        "num_key_value_heads",
        "multi_query_group_num",
        "num_attention_heads",
        "n_head",
    )
    expected_head_dim = first_int_config_value(config, "head_dim")

    for row_index, row in iter_dataset_rows(dataset, int(args.max_dataset_rows)):
        if len(samples) >= int(args.sample_limit):
            break
        row_dict = dict(row)
        text = prompt_from_longbench_row(row_dict, bool(args.include_question))
        token_ids = tokenize_to_target(
            tokenizer,
            text,
            int(args.context_tokens),
            str(args.truncate_strategy),
            bool(args.add_special_tokens),
            int(args.chars_per_token),
        )
        min_tokens = max(
            int(args.min_context_tokens),
            int(int(args.context_tokens) * float(args.min_token_fill_ratio)),
        )
        if len(token_ids) < min_tokens:
            continue

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, device=device)
        torch.cuda.synchronize(device)
        forward_t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        torch.cuda.synchronize(device)
        forward_ms = (time.perf_counter() - forward_t0) * 1000.0

        cache_layers = cache_layers_from_output(outputs.past_key_values)
        tensors, tensor_meta = materialize_cache_tensors(
            cache_layers,
            chunk_tokens=int(args.chunk_tokens),
            expected_kv_heads=expected_kv_heads,
            expected_head_dim=expected_head_dim,
        )
        sample_id = (
            f"tokens{int(args.context_tokens)}:"
            f"row{row_index:06d}:"
            f"{sample_identifier(row_dict, row_index)}"
        )
        raw_kv_path = raw_kv_root / (
            f"sample_{len(samples):04d}_tokens{int(args.context_tokens)}_"
            f"row{row_index:06d}.safetensors"
        )
        safe_save_file(dict(tensors), str(raw_kv_path))
        samples.append(
            GeneratedKvcacheSample(
                sample_id=sample_id,
                raw_kv_path=raw_kv_path,
                dataset_row_index=int(row_index),
                dataset_source=DEFAULT_DATASET_SOURCE,
                dataset_repo=dataset_repo,
                dataset_config="",
                dataset_split=str(args.split),
                context_tokens=int(args.context_tokens),
                prompt_tokens=int(len(token_ids)),
                forward_ms=float(forward_ms),
                layers=int(tensor_meta["layers"]),
                batch_size=int(tensor_meta["batch_size"]),
                kv_heads=int(tensor_meta["kv_heads"]),
                head_dim=int(tensor_meta["head_dim"]),
                kv_chunk_tokens=int(tensor_meta["chunk_tokens"]),
                full_chunk_count=int(tensor_meta["chunk_count"]),
                tensor_count=int(tensor_meta["tensor_count"]),
                original_kv_bytes=int(tensor_meta["original_kv_bytes"]),
                dtype=str(tensor_meta["dtype"]),
            )
        )
        eprint(
            f"[kvcache] materialized sample={sample_id} "
            f"prompt_tokens={len(token_ids)} bytes={tensor_meta['original_kv_bytes']} "
            f"path={path_for_record(raw_kv_path)}"
        )
        del outputs
        del input_ids
        del attention_mask
        del tensors
        clean_cuda(device)

    if len(samples) < int(args.sample_limit):
        raise RuntimeError(
            f"Only materialized {len(samples)} sample(s), requested {args.sample_limit}. "
            "Try a smaller --min-token-fill-ratio or larger --max-dataset-rows."
        )
    return samples


def load_raw_kv_tensors_from_file(raw_kv_path: Path) -> OrderedDict[str, torch.Tensor]:
    loaded = safe_load_file(str(raw_kv_path), device="cpu")
    return OrderedDict(
        (name, loaded[name].detach().contiguous())
        for name in sorted(loaded)
    )


def compress_for_tier(
    *,
    args: argparse.Namespace,
    gpu_tensors: Mapping[str, torch.Tensor],
    algorithm_name: str,
    chunk_size: int,
    execution_mode: str,
    backend: str,
    tier: str,
    device: torch.device,
) -> tuple[Any, Any, float, float | None, float, float]:
    codec = cm.codec_for_algorithm(cm.ALGORITHM_BY_NAME[algorithm_name], args, chunk_size)
    scheduler = make_scheduler(args, execution_mode, backend)
    torch.cuda.synchronize(device)
    layer_names = layer_names_for_kvcache(gpu_tensors)
    output_location = "cuda" if tier == "l1_gpu" else "cpu"

    t0 = time.perf_counter()
    call_t0 = time.perf_counter()
    compression = bftc.tensors_split_compress(
        gpu_tensors,
        layer_names=layer_names,
        codec=codec,
        scheduler=scheduler,
        output_location=output_location,
        generate_report=bool(args.generate_report),
    )
    compress_call_ms = (time.perf_counter() - call_t0) * 1000.0
    post_sync_t0 = time.perf_counter()
    torch.cuda.synchronize(device)
    compress_post_sync_ms = (time.perf_counter() - post_sync_t0) * 1000.0
    compress_api_ms = (time.perf_counter() - t0) * 1000.0
    return (
        compression.package,
        compression.report,
        compress_api_ms,
        None,
        compress_call_ms,
        compress_post_sync_ms,
    )


def decompress_package(
    *,
    args: argparse.Namespace,
    package: Any,
    backend: str,
    execution_mode: str,
    device: torch.device,
    outputs: Sequence[Any],
) -> tuple[Any, float, float, float]:
    scheduler = ready.make_decompress_scheduler(
        execution_mode=execution_mode,
        batched_codec_backend=backend,
        args=args,
    )
    t0 = time.perf_counter()
    call_t0 = time.perf_counter()
    decompression = bftc.tensors_decompress_merge(
        package,
        outputs=outputs,
        scheduler=scheduler,
        generate_report=bool(args.generate_report),
    )
    decompress_call_ms = (time.perf_counter() - call_t0) * 1000.0
    post_sync_t0 = time.perf_counter()
    torch.cuda.synchronize(device)
    decompress_post_sync_ms = (time.perf_counter() - post_sync_t0) * 1000.0
    return (
        decompression,
        (time.perf_counter() - t0) * 1000.0,
        decompress_call_ms,
        decompress_post_sync_ms,
    )


def run_one_compressed_flow(
    *,
    args: argparse.Namespace,
    sample: GeneratedKvcacheSample,
    algorithm_name: str,
    chunk_size: int,
    execution_mode: str,
    backend: str,
    tier: str,
    package_loader: str,
    iteration: int,
    device: torch.device,
    temp_root: Path,
) -> KvcacheFlowRun:
    refs: dict[str, torch.Tensor] | None = None
    cpu_tensors = load_raw_kv_tensors_from_file(sample.raw_kv_path)
    if args.verify:
        refs = {name: tensor.detach().cpu().clone() for name, tensor in cpu_tensors.items()}

    gpu_tensors = move_tensors_to_gpu(cpu_tensors, device)
    torch.cuda.synchronize(device)

    store_t0 = time.perf_counter()
    (
        package,
        compress_report,
        compress_api_ms,
        package_h2d_ms,
        compress_call_ms,
        compress_post_sync_ms,
    ) = compress_for_tier(
        args=args,
        gpu_tensors=gpu_tensors,
        algorithm_name=algorithm_name,
        chunk_size=chunk_size,
        execution_mode=execution_mode,
        backend=backend,
        tier=tier,
        device=device,
    )
    del gpu_tensors
    clean_cuda(device)

    exp_bytes, sm_bytes, total_bytes = package_bytes(package)
    package_write_ms = None
    package_write_exp_ms = None
    package_write_sm_ms = None
    package_write_meta_ms = None
    package_load_wall_ms = None
    loader_meta_read_ms = None
    loader_payload_read_ms = None
    loader_host_to_device_ms = None
    loader_total_wall_ms = None
    package_for_fetch = package
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    output_entries: list[Any] | None = None

    try:
        if tier == "l4_ssd":
            temp_dir_obj = tempfile.TemporaryDirectory(
                prefix="kvcache-package-",
                dir=str(temp_root),
            )
            package_dir = Path(temp_dir_obj.name)
            write_result = write_package_to_file(
                package,
                package_dir,
                collect_io_metrics=bool(args.generate_report),
            )
            package_write_ms = float(write_result["package_write_ms"])
            package_write_exp_ms = float(write_result["package_write_exp_ms"])
            package_write_sm_ms = float(write_result["package_write_sm_ms"])
            package_write_meta_ms = float(write_result["package_write_meta_ms"])
            del package
            package = None
            clean_cuda(device)
            store_total_ms = (time.perf_counter() - store_t0) * 1000.0
            output_entries = make_preallocated_kv_outputs(cpu_tensors, device)
            torch.cuda.synchronize(device)
            del cpu_tensors
            cpu_tensors = None
            fetch_t0 = time.perf_counter()
            loader_target = "host_mmap" if package_loader == "cpp_mmap" else "device_staged"
            staging_memory = "pageable" if package_loader == "cpp_device_pageable" else "pinned"
            load_t0 = time.perf_counter()
            load_result = bftc.load_compression_package_from_file(
                write_result["package_path"],
                target=loader_target,
                gpu=int(args.gpu),
                staging_memory=staging_memory,
                collect_io_metrics=bool(args.generate_report),
                return_result=True,
            )
            package_load_wall_ms = (time.perf_counter() - load_t0) * 1000.0
            package_for_fetch = load_result.package
            loader_meta_read_ms = float(load_result.meta_read_ms)
            loader_payload_read_ms = float(load_result.payload_read_ms)
            loader_host_to_device_ms = float(load_result.host_to_device_ms)
            loader_total_wall_ms = float(load_result.total_wall_ms)
        else:
            store_total_ms = (time.perf_counter() - store_t0) * 1000.0
            output_entries = make_preallocated_kv_outputs(cpu_tensors, device)
            torch.cuda.synchronize(device)
            del cpu_tensors
            cpu_tensors = None
            fetch_t0 = time.perf_counter()
        if output_entries is None:
            raise AssertionError("Compressed restore requires preallocated GPU outputs")
        (
            decompression,
            decompress_api_ms,
            decompress_call_ms,
            decompress_post_sync_ms,
        ) = decompress_package(
            args=args,
            package=package_for_fetch,
            backend=backend,
            execution_mode=execution_mode,
            device=device,
            outputs=output_entries,
        )
        ready.assert_entries_use_preallocated_outputs(decompression.entries, output_entries)
        fetch_ready_ms = (time.perf_counter() - fetch_t0) * 1000.0
        verify_passed = verify_entries(refs, decompression.entries)
        decompress_report = decompression.report
        codec_chunk_size = int(package_for_fetch.meta.codec_opts.chunk_size)
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()

    ratio = None if total_bytes == 0 else float(sample.original_kv_bytes) / float(total_bytes)
    tier_publish_ms = max(0.0, store_total_ms - compress_api_ms)
    notes = {
        "l1_gpu": "compressed package resident in GPU memory; fetch path is GPU decompress+merge into a preallocated target",
        "l2_cpu": "compressed package resident in local CPU memory; fetch path stages package through tensors_decompress_merge into a preallocated target",
        "l4_ssd": "compressed package written to temporary files, loaded by bftc package loader, then restored into a preallocated target",
    }[tier]

    del decompression
    output_entries = None
    cpu_tensors = None
    if package_for_fetch is not None:
        del package_for_fetch
        package_for_fetch = None
    if package is not None:
        del package
        package = None
    clean_cuda(device)

    return KvcacheFlowRun(
        dataset_source=sample.dataset_source,
        dataset_repo=sample.dataset_repo,
        dataset_config=sample.dataset_config,
        dataset_split=sample.dataset_split,
        model_name=str(args.model_name),
        representation="bftc",
        logical_level=logical_level_for_representation("bftc", tier),
        tier=tier,
        package_loader=package_loader if tier == "l4_ssd" else "native",
        algorithm=algorithm_name,
        batched_codec_backend=backend,
        execution_mode=execution_mode,
        iteration=iteration,
        kv_sample_id=sample.sample_id,
        dataset_row_index=sample.dataset_row_index,
        context_tokens=sample.context_tokens,
        prompt_tokens=sample.prompt_tokens,
        materialize_forward_ms=sample.forward_ms,
        layers=sample.layers,
        batch_size=sample.batch_size,
        kv_heads=sample.kv_heads,
        head_dim=sample.head_dim,
        kv_chunk_tokens=sample.kv_chunk_tokens,
        full_chunk_count=sample.full_chunk_count,
        tensor_count=sample.tensor_count,
        dtype=sample.dtype,
        raw_bytes=sample.original_kv_bytes,
        stored_payload_bytes=total_bytes,
        target_layout="preallocated_from_source_layout",
        codec_chunk_size=codec_chunk_size,
        package_exp_bytes=exp_bytes,
        package_sm_bytes=sm_bytes,
        package_total_bytes=total_bytes,
        compression_ratio_vs_raw=ratio,
        offline_encode_ms=compress_api_ms,
        tier_publish_ms=tier_publish_ms,
        store_total_ms=store_total_ms,
        compress_api_ms=compress_api_ms,
        compress_call_ms=compress_call_ms,
        compress_post_sync_ms=compress_post_sync_ms,
        compress_report_gap_ms=None
        if compress_report is None
        else compress_api_ms - float(compress_report.summary.total_ms),
        package_h2d_ms=package_h2d_ms,
        package_write_ms=package_write_ms,
        package_write_exp_ms=package_write_exp_ms,
        package_write_sm_ms=package_write_sm_ms,
        package_write_meta_ms=package_write_meta_ms,
        raw_container_meta_bytes=None,
        raw_container_load_ms=None,
        raw_restore_copy_ms=None,
        package_load_wall_ms=package_load_wall_ms,
        loader_meta_read_ms=loader_meta_read_ms,
        loader_payload_read_ms=loader_payload_read_ms,
        loader_host_to_device_ms=loader_host_to_device_ms,
        loader_total_wall_ms=loader_total_wall_ms,
        decompress_merge_api_ms=decompress_api_ms,
        decompress_merge_call_ms=decompress_call_ms,
        decompress_merge_post_sync_ms=decompress_post_sync_ms,
        decompress_merge_report_gap_ms=None
        if decompress_report is None
        else decompress_api_ms - float(decompress_report.summary.total_ms),
        online_restore_total_ms=fetch_ready_ms,
        fetch_ready_ms=fetch_ready_ms,
        library_split_ms=summary_value(compress_report, "split_ms"),
        library_compress_ms=summary_value(compress_report, "compress_ms"),
        library_compress_package_assembly_ms=summary_value(
            compress_report, "package_assembly_ms"
        ),
        library_compress_codec_finalize_sync_ms=summary_value(
            compress_report, "codec_finalize_sync_ms"
        ),
        library_compress_total_ms=summary_value(compress_report, "total_ms"),
        library_compress_validation_ms=summary_value(compress_report, "validation_ms"),
        library_compress_python_marshal_ms=summary_value(compress_report, "python_marshal_ms"),
        library_compress_host_to_device_stage_ms=summary_value(
            compress_report, "host_to_device_stage_ms"
        ),
        library_compress_device_to_host_stage_ms=summary_value(
            compress_report, "device_to_host_stage_ms"
        ),
        library_compress_read_ms=summary_value(compress_report, "read_ms"),
        library_compress_write_ms=summary_value(compress_report, "write_ms"),
        library_decompress_ms=summary_value(decompress_report, "decompress_ms"),
        library_merge_ms=summary_value(decompress_report, "merge_ms"),
        library_decompress_total_ms=summary_value(decompress_report, "total_ms"),
        library_decompress_validation_ms=summary_value(decompress_report, "validation_ms"),
        library_decompress_python_marshal_ms=summary_value(
            decompress_report, "python_marshal_ms"
        ),
        library_decompress_host_to_device_stage_ms=summary_value(
            decompress_report, "host_to_device_stage_ms"
        ),
        library_decompress_device_to_host_stage_ms=summary_value(
            decompress_report, "device_to_host_stage_ms"
        ),
        library_decompress_read_ms=summary_value(decompress_report, "read_ms"),
        library_decompress_write_ms=summary_value(decompress_report, "write_ms"),
        library_output_alloc_ms=summary_value(decompress_report, "output_alloc_ms"),
        library_plan_ms=summary_value(decompress_report, "plan_ms"),
        **ready.planner_summary_from_report(compress_report, "compress_planner_"),
        **ready.planner_summary_from_report(decompress_report, "decompress_planner_"),
        effective_store_gbs=bytes_per_second_to_gbs(sample.original_kv_bytes, store_total_ms),
        effective_fetch_gbs=bytes_per_second_to_gbs(sample.original_kv_bytes, fetch_ready_ms),
        verify_passed=verify_passed,
        notes=notes,
    )


def run_one_raw_flow(
    *,
    args: argparse.Namespace,
    sample: GeneratedKvcacheSample,
    tier: str,
    iteration: int,
    device: torch.device,
    temp_root: Path,
) -> KvcacheFlowRun:
    cpu_tensors: OrderedDict[str, torch.Tensor] | None = load_raw_kv_tensors_from_file(
        sample.raw_kv_path
    )
    refs = (
        {name: tensor.detach().cpu().clone() for name, tensor in cpu_tensors.items()}
        if args.verify
        else None
    )
    raw_layout = build_raw_container_layout(cpu_tensors) if tier == "l4_ssd" else None
    gpu_source: OrderedDict[str, torch.Tensor] | None = None
    restored_entries: list[RawRestoredEntry] = []
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    raw_container_load_ms: float | None = None
    raw_restore_copy_ms: float | None = None
    store_total_ms = 0.0
    output_entries: list[Any] | None = None

    try:
        store_t0 = time.perf_counter()
        if tier == "l1_gpu":
            gpu_source = move_tensors_to_gpu(cpu_tensors, device)
            torch.cuda.synchronize(device)
            store_total_ms = (time.perf_counter() - store_t0) * 1000.0
            output_entries = make_preallocated_kv_outputs(cpu_tensors, device)
            torch.cuda.synchronize(device)
            cpu_tensors = None

            fetch_t0 = time.perf_counter()
            restored_entries, raw_restore_copy_ms = restore_raw_tensors_to_gpu(
                gpu_source,
                device,
                output_entries,
            )
        elif tier == "l2_cpu":
            store_total_ms = (time.perf_counter() - store_t0) * 1000.0
            output_entries = make_preallocated_kv_outputs(cpu_tensors, device)
            torch.cuda.synchronize(device)

            fetch_t0 = time.perf_counter()
            restored_entries, raw_restore_copy_ms = restore_raw_tensors_to_gpu(
                cpu_tensors,
                device,
                output_entries,
            )
        elif tier == "l4_ssd":
            if raw_layout is None:
                raise AssertionError("L4 raw flow requires a raw container layout")
            temp_dir_obj = tempfile.TemporaryDirectory(prefix="kvcache-raw-", dir=str(temp_root))
            raw_path = Path(temp_dir_obj.name) / "raw.bftcraw"
            write_raw_container_to_file(cpu_tensors, raw_layout, raw_path)
            store_total_ms = (time.perf_counter() - store_t0) * 1000.0
            output_entries = make_preallocated_kv_outputs(cpu_tensors, device)
            torch.cuda.synchronize(device)
            cpu_tensors = None

            fetch_t0 = time.perf_counter()
            (
                restored_entries,
                loaded_layout,
                raw_container_load_ms,
                raw_restore_copy_ms,
            ) = restore_raw_container_from_mmap(raw_path, device, output_entries)
            if loaded_layout.descriptors != raw_layout.descriptors:
                raise AssertionError("raw container descriptors changed during the L4 round trip")
        else:
            raise ValueError(f"Unsupported raw tier {tier!r}")

        fetch_ready_ms = (time.perf_counter() - fetch_t0) * 1000.0
        verify_passed = verify_entries(refs, restored_entries)
        notes = {
            "l1_gpu": "raw KV resident in GPU memory; fetch path is a fresh copy into a preallocated GPU layout",
            "l2_cpu": "raw KV resident in local CPU memory; fetch path is direct H2D into a preallocated GPU layout",
            "l4_ssd": "raw KV stored in a matched single-file raw container and restored through mmap into a preallocated GPU layout",
        }[tier]
        result = KvcacheFlowRun(
            dataset_source=sample.dataset_source,
            dataset_repo=sample.dataset_repo,
            dataset_config=sample.dataset_config,
            dataset_split=sample.dataset_split,
            model_name=str(args.model_name),
            representation="raw",
            logical_level=logical_level_for_representation("raw", tier),
            tier=tier,
            package_loader="raw_mmap" if tier == "l4_ssd" else "native",
            algorithm="raw",
            batched_codec_backend="raw_copy",
            execution_mode="raw_copy",
            iteration=iteration,
            kv_sample_id=sample.sample_id,
            dataset_row_index=sample.dataset_row_index,
            context_tokens=sample.context_tokens,
            prompt_tokens=sample.prompt_tokens,
            materialize_forward_ms=sample.forward_ms,
            layers=sample.layers,
            batch_size=sample.batch_size,
            kv_heads=sample.kv_heads,
            head_dim=sample.head_dim,
            kv_chunk_tokens=sample.kv_chunk_tokens,
            full_chunk_count=sample.full_chunk_count,
            tensor_count=sample.tensor_count,
            dtype=sample.dtype,
            raw_bytes=sample.original_kv_bytes,
            stored_payload_bytes=sample.original_kv_bytes,
            target_layout="preallocated_from_source_layout",
            codec_chunk_size=0,
            package_exp_bytes=0,
            package_sm_bytes=0,
            package_total_bytes=sample.original_kv_bytes,
            compression_ratio_vs_raw=1.0,
            offline_encode_ms=0.0,
            tier_publish_ms=store_total_ms,
            store_total_ms=store_total_ms,
            compress_api_ms=None,
            compress_call_ms=None,
            compress_post_sync_ms=None,
            compress_report_gap_ms=None,
            package_h2d_ms=None,
            package_write_ms=None,
            package_write_exp_ms=None,
            package_write_sm_ms=None,
            package_write_meta_ms=None,
            raw_container_meta_bytes=None if raw_layout is None else len(raw_layout.metadata),
            raw_container_load_ms=raw_container_load_ms,
            raw_restore_copy_ms=raw_restore_copy_ms,
            package_load_wall_ms=None,
            loader_meta_read_ms=None,
            loader_payload_read_ms=None,
            loader_host_to_device_ms=None,
            loader_total_wall_ms=None,
            decompress_merge_api_ms=None,
            decompress_merge_call_ms=None,
            decompress_merge_post_sync_ms=None,
            decompress_merge_report_gap_ms=None,
            online_restore_total_ms=fetch_ready_ms,
            fetch_ready_ms=fetch_ready_ms,
            library_split_ms=None,
            library_compress_ms=None,
            library_compress_package_assembly_ms=None,
            library_compress_codec_finalize_sync_ms=None,
            library_compress_total_ms=None,
            library_compress_validation_ms=None,
            library_compress_python_marshal_ms=None,
            library_compress_host_to_device_stage_ms=None,
            library_compress_device_to_host_stage_ms=None,
            library_compress_read_ms=None,
            library_compress_write_ms=None,
            library_decompress_ms=None,
            library_merge_ms=None,
            library_decompress_total_ms=None,
            library_decompress_validation_ms=None,
            library_decompress_python_marshal_ms=None,
            library_decompress_host_to_device_stage_ms=None,
            library_decompress_device_to_host_stage_ms=None,
            library_decompress_read_ms=None,
            library_decompress_write_ms=None,
            library_output_alloc_ms=None,
            library_plan_ms=None,
            **ready.empty_planner_summary("compress_planner_"),
            **ready.empty_planner_summary("decompress_planner_"),
            effective_store_gbs=(
                None
                if tier == "l2_cpu"
                else bytes_per_second_to_gbs(sample.original_kv_bytes, store_total_ms)
            ),
            effective_fetch_gbs=bytes_per_second_to_gbs(sample.original_kv_bytes, fetch_ready_ms),
            verify_passed=verify_passed,
            notes=notes,
        )
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()
        restored_entries.clear()
        output_entries = None
        gpu_source = None
        cpu_tensors = None
        refs = None
        clean_cuda(device)
    return result


def summarize_runs(runs: Sequence[KvcacheFlowRun]) -> dict[str, Any]:
    raw_online_ms_by_sample_iteration_tier = {
        (run.kv_sample_id, int(run.iteration), run.tier): float(run.online_restore_total_ms)
        for run in runs
        if (
            run.representation == "raw"
            and run.online_restore_total_ms is not None
            and run.online_restore_total_ms > 0.0
        )
    }
    grouped: dict[tuple[Any, ...], list[KvcacheFlowRun]] = {}
    for run in runs:
        key = (
            run.dataset_source,
            run.representation,
            run.logical_level,
            run.tier,
            run.package_loader,
            run.algorithm,
            run.batched_codec_backend,
            run.execution_mode,
            run.codec_chunk_size,
            run.kv_chunk_tokens,
            run.context_tokens,
        )
        grouped.setdefault(key, []).append(run)

    summary: dict[str, Any] = {}
    for key, items in grouped.items():
        (
            dataset_source,
            representation,
            logical_level,
            tier,
            package_loader,
            algorithm,
            backend,
            execution_mode,
            codec_chunk_size,
            kv_chunk_tokens,
            context_tokens,
        ) = key
        summary_key = ":".join(
            [
                str(dataset_source),
                str(representation),
                str(logical_level),
                str(tier),
                str(package_loader),
                str(algorithm),
                str(backend),
                str(execution_mode),
                f"chunk{codec_chunk_size}",
                f"kvchunk{kv_chunk_tokens}",
                f"context{context_tokens}",
            ]
        )
        summary[summary_key] = {
            "dataset_source": dataset_source,
            "representation": representation,
            "logical_level": logical_level,
            "tier": tier,
            "package_loader": package_loader,
            "algorithm": algorithm,
            "batched_codec_backend": backend,
            "execution_mode": execution_mode,
            "codec_chunk_size": codec_chunk_size,
            "kv_chunk_tokens": kv_chunk_tokens,
            "context_tokens": context_tokens,
            "count": len(items),
            "mean_raw_bytes": mean_optional(float(item.raw_bytes) for item in items),
            "mean_stored_payload_bytes": mean_optional(
                float(item.stored_payload_bytes) for item in items
            ),
            "mean_package_total_bytes": mean_optional(float(item.package_total_bytes) for item in items),
            "mean_compression_ratio_vs_raw": mean_optional(
                item.compression_ratio_vs_raw for item in items
            ),
            "mean_offline_encode_ms": mean_optional(item.offline_encode_ms for item in items),
            "mean_tier_publish_ms": mean_optional(item.tier_publish_ms for item in items),
            "mean_store_total_ms": mean_optional(item.store_total_ms for item in items),
            "mean_compress_api_ms": mean_optional(item.compress_api_ms for item in items),
            "mean_compress_call_ms": mean_optional(item.compress_call_ms for item in items),
            "mean_compress_post_sync_ms": mean_optional(
                item.compress_post_sync_ms for item in items
            ),
            "mean_compress_report_gap_ms": mean_optional(
                item.compress_report_gap_ms for item in items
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
            "mean_library_compress_package_assembly_ms": mean_optional(
                item.library_compress_package_assembly_ms for item in items
            ),
            "mean_library_compress_codec_finalize_sync_ms": mean_optional(
                item.library_compress_codec_finalize_sync_ms for item in items
            ),
            "mean_library_compress_total_ms": mean_optional(
                item.library_compress_total_ms for item in items
            ),
            "mean_online_restore_total_ms": mean_optional(
                item.online_restore_total_ms for item in items
            ),
            "mean_fetch_ready_ms": mean_optional(item.fetch_ready_ms for item in items),
            "mean_decompress_merge_api_ms": mean_optional(
                item.decompress_merge_api_ms for item in items
            ),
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
            "mean_effective_store_gbs": mean_optional(item.effective_store_gbs for item in items),
            "mean_effective_fetch_gbs": mean_optional(item.effective_fetch_gbs for item in items),
            "mean_raw_restore_copy_ms": mean_optional(
                item.raw_restore_copy_ms for item in items
            ),
            "mean_raw_container_load_ms": mean_optional(
                item.raw_container_load_ms for item in items
            ),
            "mean_raw_container_meta_bytes": mean_optional(
                None
                if item.raw_container_meta_bytes is None
                else float(item.raw_container_meta_bytes)
                for item in items
            ),
            "mean_package_load_wall_ms": mean_optional(item.package_load_wall_ms for item in items),
        }
        for prefix in ("compress_planner_", "decompress_planner_"):
            for field in ready.PLANNER_SUMMARY_FIELDS:
                metric_name = f"{prefix}{field}"
                summary[summary_key][f"mean_{metric_name}"] = mean_optional(
                    getattr(item, metric_name) for item in items
                )
        if representation == "bftc":
            paired_speedups = [
                raw_online_ms_by_sample_iteration_tier[
                    (item.kv_sample_id, int(item.iteration), item.tier)
                ]
                / float(item.online_restore_total_ms)
                for item in items
                if (
                    item.online_restore_total_ms > 0.0
                    and (item.kv_sample_id, int(item.iteration), item.tier)
                    in raw_online_ms_by_sample_iteration_tier
                )
            ]
            summary[summary_key]["paired_online_speedup_count"] = len(paired_speedups)
            summary[summary_key]["mean_paired_raw_over_bftc_online_speedup"] = (
                statistics.mean(paired_speedups) if paired_speedups else None
            )
            summary[summary_key]["median_paired_raw_over_bftc_online_speedup"] = (
                statistics.median(paired_speedups) if paired_speedups else None
            )
    return summary


def write_rows_csv(path: Path, rows: Sequence[KvcacheFlowRun]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(KvcacheFlowRun.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired raw/BFTC KV-cache benchmark: materialize a real KV cache from "
            "a local model and LongBench-v2, place the selected representation in L0/L1/L2/L4 "
            "stand-ins, then restore a fresh GPU target layout."
        )
    )
    parser.add_argument("--model-name", required=True, help="Model path relative to <workspace>/model.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--split", default="train")
    parser.add_argument("--context-tokens", type=positive_int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--sample-limit", type=positive_int, default=1)
    parser.add_argument("--max-dataset-rows", type=positive_int, default=200)
    parser.add_argument("--chunk-tokens", type=positive_int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument("--min-context-tokens", type=non_negative_int, default=0)
    parser.add_argument("--min-token-fill-ratio", type=float, default=0.80)
    parser.add_argument("--truncate-strategy", choices=("head", "tail", "middle"), default="middle")
    parser.add_argument("--chars-per-token", type=positive_int, default=4)
    parser.add_argument("--include-question", type=zero_or_one_int, default=1)
    parser.add_argument("--add-special-tokens", type=zero_or_one_int, default=0)
    parser.add_argument("--dtype", choices=["auto"] + sorted(DTYPE_BY_NAME), default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gpu", type=non_negative_int, default=0)
    parser.add_argument("--iters", type=positive_int, default=1)
    parser.add_argument(
        "--tiers",
        type=lower_token,
        nargs="+",
        choices=TIER_CHOICES,
        default=list(TIER_CHOICES),
    )
    parser.add_argument(
        "--representations",
        type=lower_token,
        nargs="+",
        choices=REPRESENTATION_CHOICES,
        default=list(REPRESENTATION_CHOICES),
        help=(
            "Storage representations to measure. raw uses a matched raw tensor container; "
            "bftc uses the compressed package path."
        ),
    )
    parser.add_argument(
        "--package-loader",
        type=lower_token,
        nargs="+",
        choices=PACKAGE_LOADER_CHOICES,
        default=["cpp_mmap"],
        help="Only used by the L4 SSD tier.",
    )
    parser.add_argument(
        "--algorithms",
        type=lower_token,
        nargs="+",
        default=["ans", "bitcomp", "zstd"],
        choices=sorted(cm.ALGORITHM_BY_NAME),
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        nargs="+",
        default=[DEFAULT_CHUNK_SIZE],
        help="One or more nvCOMP CodecOptions.chunk_size values.",
    )
    parser.add_argument(
        "--batched-codec-backends",
        type=lower_token,
        nargs="+",
        default=["low_level"],
        choices=sorted(ready.BATCHED_CODEC_BACKEND_BY_NAME),
    )
    parser.add_argument(
        "--execution-modes",
        type=lower_token,
        nargs="+",
        default=["single_stream"],
        choices=sorted(cm.EXECUTION_MODE_BY_NAME),
    )
    parser.add_argument("--max-concurrent-streams", type=non_negative_int, default=None)
    parser.add_argument("--batch-memory-fraction", type=positive_float, default=None)
    parser.add_argument("--workspace-reuse", type=zero_or_one_int, default=1)
    parser.add_argument("--generate-report", type=zero_or_one_int, default=0)
    parser.add_argument("--verify", type=zero_or_one_int, default=0)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--results-dir", default=None)

    # Codec-specific pass-through options shared with benchmark_common.py.
    parser.add_argument("--checksum-mode", type=lower_token, choices=sorted(cm.CHECKSUM_POLICY_BY_NAME), default=None)
    parser.add_argument("--bitstream-mode", type=lower_token, choices=sorted(cm.BITSTREAM_KIND_BY_NAME), default=None)
    parser.add_argument("--ans-scheme", type=lower_token, choices=sorted(cm.ANS_SCHEME_BY_NAME), default=None)
    parser.add_argument("--bitcomp-algorithm", type=cm.bitcomp_algorithm_int, default=None)
    parser.add_argument("--deflate-algorithm", type=cm.deflate_algorithm_int, default=None)
    parser.add_argument("--gdeflate-algorithm", type=cm.gdeflate_algorithm_int, default=None)
    parser.add_argument("--cascaded-internal-chunk-bytes", type=cm.cascaded_internal_chunk_bytes_int, default=None)
    parser.add_argument("--cascaded-rles", type=non_negative_int, default=None)
    parser.add_argument("--cascaded-deltas", type=non_negative_int, default=None)
    parser.add_argument("--cascaded-use-bp", type=zero_or_one_int, default=None)
    parser.add_argument("--decompress-backend", type=lower_token, choices=cm.DECOMPRESS_BACKEND_CHOICES, default=None)
    parser.add_argument("--sort-before-hw-decompress", type=zero_or_one_int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cm.validate_codec_argument_compatibility(args)
    model_root = resolve_workspace_path(str(args.model_dir))
    model_name = str(args.model_name).strip()
    model_dir = resolve_model_dir(model_root, model_name)
    dataset_root = resolve_workspace_path(str(args.dataset_root))
    dataset_repo = DEFAULT_DATASET_REPO
    dataset_dir = resolve_dataset_dir(dataset_root, dataset_repo)
    dataset = load_local_dataset(
        dataset_dir=dataset_dir,
        dataset_config=None,
        split=str(args.split),
    )

    base_results_dir = (
        resolve_workspace_path(str(args.results_dir))
        if args.results_dir is not None
        else result_dir_for_model(model_name, int(args.chunk_tokens))
    )
    results_dir = layout.apply_run_id(base_results_dir, args.run_id)
    results_dir.mkdir(parents=True, exist_ok=True)
    temp_root = results_dir / "_tmp"
    temp_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{int(args.gpu)}")
    torch.cuda.set_device(device)
    model, tokenizer, config = load_model_and_tokenizer(
        model_dir=model_dir,
        dtype_name_value=str(args.dtype),
        device=device,
        trust_remote_code=bool(args.trust_remote_code),
    )
    max_position_embeddings = validate_context_lengths_against_config(
        [int(args.context_tokens)],
        config,
    )

    runs: list[KvcacheFlowRun] = []
    with tempfile.TemporaryDirectory(prefix="raw-kv-", dir=str(temp_root)) as raw_kv_dir_name:
        raw_kv_root = Path(raw_kv_dir_name)
        samples = materialize_samples(
            args=args,
            model=model,
            tokenizer=tokenizer,
            config=config,
            dataset=dataset,
            dataset_repo=dataset_repo,
            raw_kv_root=raw_kv_root,
            device=device,
        )

        for sample in samples:
            for iteration in range(1, int(args.iters) + 1):
                if "raw" in args.representations:
                    for tier in args.tiers:
                        eprint(
                            "[run] "
                            f"sample={sample.sample_id} iter={iteration} "
                            f"representation=raw tier={tier}"
                        )
                        runs.append(
                            run_one_raw_flow(
                                args=args,
                                sample=sample,
                                tier=str(tier),
                                iteration=iteration,
                                device=device,
                                temp_root=temp_root,
                            )
                        )

                if "bftc" in args.representations:
                    for algorithm in args.algorithms:
                        for chunk_size in args.chunk_size:
                            for backend in args.batched_codec_backends:
                                for execution_mode in args.execution_modes:
                                    for tier in args.tiers:
                                        loaders = (
                                            args.package_loader if tier == "l4_ssd" else ["native"]
                                        )
                                        for package_loader in loaders:
                                            eprint(
                                                "[run] "
                                                f"sample={sample.sample_id} iter={iteration} "
                                                f"representation=bftc tier={tier} "
                                                f"algo={algorithm} chunk={chunk_size} "
                                                f"backend={backend} mode={execution_mode} "
                                                f"loader={package_loader}"
                                            )
                                            runs.append(
                                                run_one_compressed_flow(
                                                    args=args,
                                                    sample=sample,
                                                    algorithm_name=str(algorithm),
                                                    chunk_size=int(chunk_size),
                                                    execution_mode=str(execution_mode),
                                                    backend=str(backend),
                                                    tier=str(tier),
                                                    package_loader=str(package_loader),
                                                    iteration=iteration,
                                                    device=device,
                                                    temp_root=temp_root,
                                                )
                                            )

    csv_path = results_dir / "bftc_kvcache_runs.csv"
    summary_path = results_dir / "bftc_kvcache_summary.json"
    meta_path = results_dir / "bftc_kvcache_meta.json"
    write_rows_csv(csv_path, runs)
    summary_path.write_text(json.dumps(summarize_runs(runs), indent=2), encoding="utf-8")
    meta = {
        "result_schema_version": 5,
        "script": path_for_record(SCRIPT_PATH),
        "model_name": model_name,
        "model_dir": path_for_record(model_dir),
        "dataset_source": DEFAULT_DATASET_SOURCE,
        "dataset_repo": dataset_repo,
        "dataset_dir": path_for_record(dataset_dir),
        "dataset_config": None,
        "dataset_split": str(args.split),
        "context_tokens": int(args.context_tokens),
        "chunk_tokens": int(args.chunk_tokens),
        "sample_limit": int(args.sample_limit),
        "iters": int(args.iters),
        "max_position_embeddings": max_position_embeddings,
        "representations": list(args.representations),
        "tiers": list(args.tiers),
        "package_loader": list(args.package_loader),
        "generate_report": int(args.generate_report),
        "verify": int(args.verify),
        "online_timing_semantics": (
            "offline_encode_ms is recorded separately; online_restore_total_ms starts after the "
            "raw or compressed artifact is resident in its requested tier and excludes fresh GPU "
            "target allocation, which is performed identically for both representations"
        ),
        "raw_container_format": "BFTCRW01 matched tensor descriptor + raw payload",
        "run_count": len(runs),
        "results": {
            "runs_csv": path_for_record(csv_path),
            "summary_json": path_for_record(summary_path),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    eprint(f"Wrote runs: {csv_path}")
    eprint(f"Wrote summary: {summary_path}")
    eprint(f"Wrote meta: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
