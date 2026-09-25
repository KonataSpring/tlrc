"""Serving configuration boundaries; geometry remains owned by the engine."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any


_FLAGS = {
    "tensor_parallel_size": "--tensor-parallel-size",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "kv_cache_memory_bytes": "--kv-cache-memory-bytes",
    "lmcache_chunk_size": "--lmcache-chunk-size",
    "mem_fraction_static": "--mem-fraction-static",
    "sglang_page_size": "--sglang-page-size",
}
_CHUNK_CONSTRAINT = re.compile(
    r"LMCache chunk size (\d+) must be a multiple of (\d+) "
    r"\(the vLLM block size scaled by decode_context_parallel_size\)"
)
_GEOMETRY = re.compile(
    r"Resolved LMCache MP geometry: group_tokens_per_block=(\[[0-9, ]+\]), "
    r"scheduler_block_size=(\d+)"
)


def chunk_size_argument(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("chunk size must be auto or a positive integer") from error
    if size <= 0:
        raise argparse.ArgumentTypeError("chunk size must be auto or a positive integer")
    return size


def model_profile(model_dir: Path) -> dict[str, Any]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Model config.json must contain an object")
    text = next(scope for scope in (config.get("text_config"), config.get("llm_config"), config)
                if isinstance(scope, dict))
    layers = text.get("layer_types") or []
    if not isinstance(layers, list) or any(not isinstance(layer, str) for layer in layers):
        raise ValueError("Model layer_types must be a list of strings")
    return {
        "architectures": config.get("architectures", []),
        "model_type": config.get("model_type"),
        "text_model_type": text.get("model_type"),
        "dtype": text.get("dtype", text.get("torch_dtype")),
        "layer_types": sorted(set(layers)),
        "has_recurrent_layers": bool(set(layers) & {"linear_attention", "mamba", "mamba2"}),
        "sliding_window": text.get("sliding_window"),
        "num_kv_shared_layers": text.get("num_kv_shared_layers"),
        "max_position_embeddings": text.get("max_position_embeddings"),
    }


def aligned_chunk_from_startup(log: str, current: int) -> int | None:
    """Accept only the installed LMCache connector's explicit alignment constraint.

    This is a bounded startup negotiation, not CUDA-error recovery. Resource,
    import and arbitrary engine errors never select a different configuration.
    """
    matches = [(int(size), int(unit)) for size, unit in _CHUNK_CONSTRAINT.findall(log)]
    if not matches or any(size != current or unit <= 0 for size, unit in matches):
        return None
    multiple = math.lcm(*(unit for _, unit in matches))
    result = ((current + multiple - 1) // multiple) * multiple
    return result if result != current else None


def recorded_geometry(log: str) -> dict[str, Any]:
    records = []
    for groups, scheduler in _GEOMETRY.findall(log):
        record = {"group_tokens_per_block": json.loads(groups),
                  "scheduler_block_size": int(scheduler)}
        if record not in records:
            records.append(record)
    return {"source": "LMCache connector runtime geometry", "records": records}


def matrix_engine_options(config: dict, model: dict, engine: str) -> dict[str, Any]:
    options = {"lmcache_chunk_size": "auto"}
    for profiles in (config.get("engine_options", {}), model.get("e2e", {})):
        if not isinstance(profiles, dict) or set(profiles) - {"vllm", "sglang"}:
            raise ValueError("Engine profiles must be mappings keyed by vllm or sglang")
        selected = profiles.get(engine, {})
        if not isinstance(selected, dict):
            raise ValueError("An engine profile must be an object")
        options.update(selected)
    engine_option_arguments(options, engine)
    return options


def validate_server_extra_args(extra: list[str]) -> None:
    if not isinstance(extra, list) or any(not isinstance(value, str) for value in extra):
        raise ValueError("server_extra_args must be a list of argument strings")
    if any(value.split("=", 1)[0] == "--no-enable-prefix-caching" for value in extra):
        raise ValueError("E2E measures native cache cooperation; prefix caching must remain enabled")
    owned = set(_FLAGS.values()) | {"--tp-size", "--page-size", "--max-model-len", "--context-length"}
    if any(value.split("=", 1)[0] in owned for value in extra):
        raise ValueError("Use the benchmark's typed resource/chunk options instead of overriding them in server_extra_args")


def select_engine_devices(gpu: int, count: int, visible: str | None) -> list[str]:
    """Select TP devices within the caller's existing CUDA visibility order."""
    if gpu < 0 or count <= 0:
        raise ValueError("GPU index must be nonnegative and device count positive")
    if visible is None:
        return [str(index) for index in range(gpu, gpu + count)]
    devices = [value.strip() for value in visible.split(",")]
    if any(not value or value == "-1" for value in devices) or len(set(devices)) != len(devices):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain distinct visible device IDs")
    if gpu + count > len(devices):
        raise ValueError("Tensor-parallel GPU selection exceeds CUDA_VISIBLE_DEVICES")
    return devices[gpu:gpu + count]


def engine_option_arguments(options: dict[str, Any], engine: str) -> list[str]:
    if set(options) - (_FLAGS.keys() | {"server_extra_args"}):
        raise ValueError(f"Unsupported engine options: {sorted(set(options) - (_FLAGS.keys() | {'server_extra_args'}))}")
    unsupported = ({"mem_fraction_static", "sglang_page_size"} if engine == "vllm"
                   else {"gpu_memory_utilization", "kv_cache_memory_bytes"})
    if set(options) & unsupported:
        raise ValueError(f"Unsupported {engine} options: {sorted(set(options) & unsupported)}")
    result = []
    for key, flag in _FLAGS.items():
        if key not in options or options[key] is None:
            continue
        value = options[key]
        if key == "lmcache_chunk_size":
            if isinstance(value, bool):
                raise ValueError("lmcache_chunk_size must be auto or a positive integer")
            value = chunk_size_argument(str(value))
        elif key in {"gpu_memory_utilization", "mem_fraction_static"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{key} must be in (0, 1]")
        elif type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        result.extend([flag, str(value)])
    extra = options.get("server_extra_args", [])
    validate_server_extra_args(extra)
    if extra:
        result.extend(["--server-extra-args", *extra])
    return result
