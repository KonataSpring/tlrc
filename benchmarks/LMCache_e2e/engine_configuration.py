"""Serving configuration boundaries; geometry remains owned by the engine."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any


DEFAULT_LMCACHE_LOCK_TTL_SECONDS = 1200
DEFAULT_VLLM_SHUTDOWN_TIMEOUT_SECONDS = 300
DEFAULT_REQUEST_CONCURRENCY = {"long-doc-qa": 1, "multi-round-chat": 4}


def workload_request_concurrency(
    workload: str, configured: dict[str, int] | None = None,
) -> int:
    """Resolve a fixed request limit for each workload, not a concurrency sweep."""
    values = DEFAULT_REQUEST_CONCURRENCY if configured is None else configured
    if not isinstance(values, dict) or values.keys() != DEFAULT_REQUEST_CONCURRENCY.keys():
        raise ValueError("E2E concurrency must map long-doc-qa and multi-round-chat to limits")
    if any(type(value) is not int or value <= 0 for value in values.values()):
        raise ValueError("E2E workload concurrency limits must be positive integers")
    if workload not in values:
        raise ValueError(f"Unsupported E2E workload: {workload}")
    return values[workload]

_FLAGS = {
    "tensor_parallel_size": "--tensor-parallel-size",
    "tp_size": "--tp-size",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "kv_cache_memory_bytes": "--kv-cache-memory-bytes",
    "chunk_size": "--chunk-size",
    "l1_read_ttl_seconds": "--l1-read-ttl-seconds",
    "l1_write_ttl_seconds": "--l1-write-ttl-seconds",
    "mem_fraction_static": "--mem-fraction-static",
    "page_size": "--page-size",
    "shutdown_timeout": "--shutdown-timeout",
}
_CHUNK_CONSTRAINT = re.compile(
    r"LMCache chunk size (\d+) must be a multiple of (\d+) "
    r"\(the vLLM block size scaled by decode_context_parallel_size\)"
)
_GEOMETRY = re.compile(
    r"Resolved LMCache MP geometry: group_tokens_per_block=(\[[0-9, ]+\]), "
    r"scheduler_block_size=(\d+)"
)


def lmcache_endpoint_arguments(value: str) -> dict[str, Any]:
    """Keep colliding RPC flags in a separate native argv namespace."""
    try:
        argv = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("LMCache endpoint arguments must be a JSON argv list") from error
    if not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv):
        raise argparse.ArgumentTypeError("LMCache endpoint arguments must be a JSON string list")
    result: dict[str, Any] = {"host": "127.0.0.1", "port": 6555}
    seen = set()
    tokens = iter(argv)
    for token in tokens:
        flag, separator, argument = token.partition("=")
        if flag not in {"--host", "--port"} or flag in seen:
            raise argparse.ArgumentTypeError("LMCache endpoint arguments accept --host and --port once each")
        seen.add(flag)
        if not separator:
            argument = next(tokens, "")
        if not argument or argument.startswith("--"):
            raise argparse.ArgumentTypeError(f"{flag} requires a value")
        if flag == "--port":
            try:
                port = int(argument)
            except ValueError as error:
                raise argparse.ArgumentTypeError("--port must be an integer in [1, 65535]") from error
            if not 1 <= port <= 65535:
                raise argparse.ArgumentTypeError("--port must be in [1, 65535]")
            result["port"] = port
        else:
            result["host"] = argument
    return result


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
    options = {
        "chunk_size": "auto",
        "l1_read_ttl_seconds": DEFAULT_LMCACHE_LOCK_TTL_SECONDS,
        "l1_write_ttl_seconds": DEFAULT_LMCACHE_LOCK_TTL_SECONDS,
    }
    if engine == "vllm":
        options["shutdown_timeout"] = DEFAULT_VLLM_SHUTDOWN_TIMEOUT_SECONDS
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
    owned = set(_FLAGS.values()) | {"--tp-size", "--page-size", "--max-model-len", "--context-length", "--kv-transfer-config", "--lmcache-config-file"}
    if any(value.split("=", 1)[0] in owned for value in extra):
        raise ValueError("Use benchmark options for resources, connectors and cache settings instead of server_extra_args")


def validate_store_receipt_topology(extra: list[str]) -> None:
    """The benchmark's native receipt contract supports TP with one pipeline stage."""
    for index, token in enumerate(extra):
        flag, separator, value = token.partition("=")
        if flag == "--pipeline-parallel-size":
            value = value if separator else (extra[index + 1] if index + 1 < len(extra) else "")
            if value != "1":
                raise ValueError("Request-store completion currently requires pipeline-parallel-size=1")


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
    unsupported = ({"mem_fraction_static", "page_size", "tp_size"} if engine == "vllm"
                   else {"gpu_memory_utilization", "kv_cache_memory_bytes", "tensor_parallel_size", "shutdown_timeout"})
    if set(options) & unsupported:
        raise ValueError(f"Unsupported {engine} options: {sorted(set(options) & unsupported)}")
    result = []
    for key, flag in _FLAGS.items():
        if key not in options or options[key] is None:
            continue
        value = options[key]
        if key == "chunk_size":
            if isinstance(value, bool):
                raise ValueError("chunk_size must be auto or a positive integer")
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
