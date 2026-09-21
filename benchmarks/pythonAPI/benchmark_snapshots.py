"""Bounded safetensors sampling and explicit KV-ablation export; no inference."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.experiment_utils import snapshot_is_complete, workspace_path, write_json


def read_snapshot(files: list[str], max_bytes: int, *, attention_only: bool = False) -> tuple[dict, dict]:
    tensors, selection = {}, []
    remaining = max_bytes
    for filename in files:
        if remaining <= 0:
            break
        source = workspace_path(filename)
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                if attention_only and not (".key.chunk_" in name or ".value.chunk_" in name):
                    continue
                view = handle.get_slice(name)
                shape = view.get_shape()
                # Slice before materializing a large embedding/checkpoint tensor.
                widths = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1}
                width = widths.get(view.get_dtype())
                if width is None or any(size == 0 for size in shape):
                    continue
                if not shape:
                    # Scalars have one element, not zero leading rows. Reading
                    # the whole scalar is bounded by its dtype width.
                    if width > remaining:
                        continue
                    tensor = handle.get_tensor(name)
                else:
                    rowsize = width
                    for size in shape[1:]:
                        rowsize *= size
                    rows = min(shape[0], remaining // rowsize)
                    if rows <= 0:
                        continue
                    tensor = view[:rows].contiguous()
                key = f"s{len(selection):04d}.{name}"
                tensors[key] = tensor
                nbytes = tensor.numel() * tensor.element_size()
                selection.append({"name": key, "source": str(source), "source_shape": shape,
                                  "sample_shape": list(tensor.shape), "bytes": nbytes,
                                  "dtype": str(tensor.dtype)})
                remaining -= nbytes
                if remaining <= 0:
                    break
    if not tensors:
        raise ValueError("No supported floating-point tensors fit the snapshot byte limit")
    return tensors, {"selection": selection, "sampling": "deterministic leading rows and whole scalars; not whole-model statistics"}


def export_kv_snapshot(source: Path, target: Path, *, spec: dict, provenance: dict[str, Any]) -> None:
    if snapshot_is_complete(target, spec):
        return
    tensors, description = read_snapshot([str(source)], spec["max_bytes"], attention_only=True)
    # Independent CPU ownership also makes the saved snapshot safe for one-head
    # cache views whose contiguous slices can otherwise share mmap storage.
    tensors = {name: tensor.clone() for name, tensor in tensors.items()}
    payload_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    if not 0 < payload_bytes <= spec["max_bytes"]:
        raise ValueError("Snapshot payload is empty or exceeds the configured cap")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kv-export-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        save_file(tensors, str(staged))
        # Receipt is published last: interrupted pairs are never considered complete.
        staged.replace(target)
        stat = target.stat()
        receipt = {
            "status": "complete", "schema_version": 1, "export_spec": spec,
            "scope": "attention K/V only; recurrent/conv states excluded",
            "provenance": provenance, "payload_bytes": payload_bytes,
            "selected_dtypes": sorted({str(tensor.dtype) for tensor in tensors.values()}),
            "tensor_count": len(tensors), "file_bytes": stat.st_size,
            "file_mtime_ns": stat.st_mtime_ns, **description,
        }
        staged_receipt = Path(temporary) / target.with_suffix(".json").name
        write_json(staged_receipt, receipt)
        staged_receipt.replace(target.with_suffix(".json"))
