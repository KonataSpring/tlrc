"""Bounded native-tensor sampling for codec ablation; no inference."""
from __future__ import annotations

from pathlib import Path
import sys

from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import workspace_path


def read_snapshot(
    files: list[str], max_bytes: int, *, max_tensors: int = 8,
) -> tuple[dict, dict]:
    if max_bytes < 1 or max_tensors < 1:
        raise ValueError("Snapshot byte limit and tensor count must be positive")
    candidates = []
    largest_row_bytes = 0
    # Choose original tensor groups using metadata before reading payloads. Each
    # selected tensor must fit at least one row in the eventual equal byte quota.
    for filename in files:
        if len(candidates) >= max_tensors:
            break
        source = workspace_path(filename)
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                view = handle.get_slice(name)
                shape = view.get_shape()
                widths = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1}
                width = widths.get(view.get_dtype())
                if width is None or any(size == 0 for size in shape):
                    continue
                row_bytes = width
                for size in shape[1:]:
                    row_bytes *= size
                next_row_bytes = max(largest_row_bytes, row_bytes)
                if next_row_bytes > max_bytes // (len(candidates) + 1):
                    continue
                candidates.append((source, name, shape, row_bytes))
                largest_row_bytes = next_row_bytes
                if len(candidates) >= max_tensors:
                    break
    if not candidates:
        raise ValueError("No supported floating-point tensors fit the snapshot byte limit")

    tensors, selection = {}, []
    per_tensor_bytes = max_bytes // len(candidates)
    for source, name, shape, row_bytes in candidates:
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            if not shape:
                # A scalar occupies one element and is never expanded or split.
                tensor = handle.get_tensor(name)
            else:
                rows = min(shape[0], per_tensor_bytes // row_bytes)
                tensor = handle.get_slice(name)[:rows].contiguous()
        key = f"s{len(selection):04d}.{name}"
        tensors[key] = tensor
        nbytes = tensor.numel() * tensor.element_size()
        selection.append({"name": key, "source": str(source), "source_shape": shape,
                          "sample_shape": list(tensor.shape), "bytes": nbytes,
                          "dtype": str(tensor.dtype)})
    return tensors, {
        "selection": selection, "sampling_max_tensors": max_tensors,
        "per_tensor_byte_limit": per_tensor_bytes,
        "sampling": "deterministic original tensor groups with equal byte quotas, "
                    "leading rows and whole scalars; not whole-model statistics",
    }
