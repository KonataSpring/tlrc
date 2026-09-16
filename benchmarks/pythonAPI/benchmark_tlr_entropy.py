#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import benchmark_paths as layout

try:
    import torch
except Exception as exc:  # pragma: no cover
    raise SystemExit("Missing Python dependency: torch") from exc

try:
    from datasets import load_dataset
except Exception as exc:  # pragma: no cover
    raise SystemExit("Missing Python dependency: datasets") from exc

try:
    from safetensors import safe_open
except Exception as exc:  # pragma: no cover
    raise SystemExit("Missing Python dependency: safetensors") from exc

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise SystemExit("Missing Python dependency: transformers") from exc


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "model"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset"
DATASET_REPO = "THUDM/LongBench-v2"
PRECISION_TO_DTYPE = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
DTYPE_TO_PRECISION = {value: key for key, value in PRECISION_TO_DTYPE.items()}
DTYPE_TO_PRECISION.update({
    torch.float8_e5m2: "fp8_e5m2",
    torch.float8_e4m3fn: "fp8_e4m3fn",
})
# FP8 is accepted for native stored tensors, not as a Transformers compute dtype.
SPLIT_FORMATS = {
    "bf16": (16, 8, 7, 1),
    "fp16": (16, 5, 10, 8),
    "fp32": (32, 8, 23, 1),
    "fp8_e5m2": (8, 5, 2, 8),
    "fp8_e4m3fn": (8, 4, 3, 2),
}
CSV_FIELDS = [
    "source",
    "precision",
    "scope",
    "sample_id",
    "tensor_count",
    "element_count",
    "raw_bytes",
    "exp_bytes",
    "sm_bytes",
    "split_bytes_per_raw_byte",
    "raw_entropy_bits_per_byte",
    "exp_entropy_bits_per_byte",
    "sm_entropy_bits_per_byte",
    "sm_minus_exp_entropy_bits_per_byte",
    "sm_lane0_entropy_bits_per_byte",
    "sm_lane1_entropy_bits_per_byte",
    "sm_lane2_entropy_bits_per_byte",
    "roundtrip_verified",
]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_model_dir(model_root: Path, model_name: str) -> Path:
    model_dir = (model_root / Path(model_name)).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    return model_dir


@dataclass(frozen=True)
class CheckpointManifest:
    shards: tuple[Path, ...]
    weight_map: dict[str, str]
    tensor_bytes: int
    source_index_valid: bool
    source_index_issue: str | None


def read_safetensors_shard_header(
    shard: Path,
) -> tuple[list[str], int]:
    file_size = shard.stat().st_size
    with shard.open("rb") as handle:
        header_size_raw = handle.read(8)
        if len(header_size_raw) != 8:
            raise RuntimeError(f"Invalid safetensors header in {shard}")
        header_size = int.from_bytes(header_size_raw, byteorder="little", signed=False)
        if header_size <= 0 or header_size > file_size - 8:
            raise RuntimeError(
                f"Invalid safetensors header length {header_size} in {shard}"
            )
        header = json.loads(handle.read(header_size).decode("utf-8"))
        if not isinstance(header, dict):
            raise RuntimeError(f"Safetensors header is not an object in {shard}")

    data_bytes = file_size - 8 - header_size
    tensor_names: list[str] = []
    tensor_bytes = 0
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(descriptor, dict):
            raise RuntimeError(f"Invalid tensor descriptor {name!r} in {shard}")
        offsets = descriptor.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
        ):
            raise RuntimeError(f"Invalid data_offsets for tensor {name!r} in {shard}")
        begin, end = offsets
        if begin < 0 or end < begin or end > data_bytes:
            raise RuntimeError(f"Out-of-range data_offsets for tensor {name!r} in {shard}")
        tensor_names.append(str(name))
        tensor_bytes += int(end - begin)
    return tensor_names, tensor_bytes


def discover_checkpoint_manifest(model_dir: Path) -> CheckpointManifest:
    single_file = model_dir / "model.safetensors"
    sharded_files = sorted(model_dir.glob("model-*.safetensors"))
    if single_file.is_file() and sharded_files:
        raise RuntimeError(
            f"Ambiguous checkpoint under {model_dir}: both model.safetensors and "
            "model-*.safetensors are present"
        )
    shards = (single_file,) if single_file.is_file() else tuple(sharded_files)
    if not shards:
        raise FileNotFoundError(
            f"No canonical model.safetensors checkpoint found under {model_dir}"
        )

    weight_map: dict[str, str] = {}
    tensor_bytes = 0
    for shard in shards:
        names, shard_tensor_bytes = read_safetensors_shard_header(shard)
        for name in names:
            previous = weight_map.get(name)
            if previous is not None:
                raise RuntimeError(
                    f"Tensor {name!r} occurs in both {previous} and {shard.name}"
                )
            weight_map[name] = shard.name
        tensor_bytes += int(shard_tensor_bytes)

    if len(shards) == 1 and shards[0].name == "model.safetensors":
        return CheckpointManifest(
            shards=shards,
            weight_map=weight_map,
            tensor_bytes=tensor_bytes,
            source_index_valid=True,
            source_index_issue=None,
        )

    index_path = model_dir / "model.safetensors.index.json"
    issue: str | None = None
    try:
        index_document = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(index_document, dict):
            issue = "top-level index document is not an object"
            index_weight_map = None
        else:
            index_weight_map = index_document.get("weight_map")
        if issue is None and not isinstance(index_weight_map, dict):
            issue = "weight_map is missing or invalid"
        elif issue is None and index_weight_map != weight_map:
            referenced = {str(value) for value in index_weight_map.values()}
            missing = sorted(
                name for name in referenced if not (model_dir / name).is_file()
            )
            issue = (
                "index references missing shard(s): " + ", ".join(missing)
                if missing
                else "index tensor-to-shard mapping does not match shard headers"
            )
    except FileNotFoundError:
        issue = "model.safetensors.index.json is missing"
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        issue = f"model.safetensors.index.json is unreadable: {exc}"

    return CheckpointManifest(
        shards=shards,
        weight_map=weight_map,
        tensor_bytes=tensor_bytes,
        source_index_valid=issue is None,
        source_index_issue=issue,
    )


def link_checkpoint_entry(source: Path, target: Path, *, is_shard: bool) -> None:
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
        return
    except OSError:
        pass

    if source.is_file():
        try:
            os.link(source, target)
            return
        except OSError:
            if is_shard:
                raise RuntimeError(
                    f"Could not create a symbolic or hard link for checkpoint shard {source}; "
                    "refusing to copy a multi-gigabyte weight file"
                )
            shutil.copy2(source, target)
            return
    shutil.copytree(source, target)


@contextmanager
def transformers_checkpoint_view(
    model_dir: Path,
    manifest: CheckpointManifest,
) -> Iterator[Path]:
    if manifest.source_index_valid:
        yield model_dir
        return

    print(
        f"[model] {manifest.source_index_issue}; using a temporary verified index "
        f"for {len(manifest.shards)} available shard(s). The model directory is unchanged.",
        flush=True,
    )
    shard_paths = {path.resolve() for path in manifest.shards}
    with tempfile.TemporaryDirectory(prefix="bftc-tlr-model-") as temp_dir:
        view_dir = Path(temp_dir)
        for source in model_dir.iterdir():
            if source.name in {".cache", "model.safetensors.index.json"}:
                continue
            link_checkpoint_entry(
                source,
                view_dir / source.name,
                is_shard=source.resolve() in shard_paths,
            )
        generated_index = {
            "metadata": {"total_size": int(manifest.tensor_bytes)},
            "weight_map": manifest.weight_map,
        }
        (view_dir / "model.safetensors.index.json").write_text(
            json.dumps(generated_index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        yield view_dir


def resolve_dataset_dir(dataset_root: Path) -> Path:
    dataset_dir = (dataset_root / "THUDM" / "LongBench-v2").resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"LongBench-v2 directory does not exist: {dataset_dir}"
        )
    return dataset_dir


def default_results_dir(model_name: str) -> Path:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    return (
        layout.bm_results_root(SCRIPT_DIR)
        / layout.PYTHON_API_DIRNAME
        / "tlr_entropy"
        / "results"
        / layout.sanitize_model_path(model_name)
        / "runs"
        / run_id
    ).resolve()


def empty_histogram() -> torch.Tensor:
    return torch.zeros(256, dtype=torch.int64)


def add_histogram(counts: torch.Tensor, values: torch.Tensor) -> None:
    counts.add_(torch.bincount(values.to(torch.int64), minlength=256))


def entropy_bits_per_byte(counts: torch.Tensor) -> float | None:
    total = int(counts.sum().item())
    if total == 0:
        return None
    nonzero = counts[counts > 0].to(torch.float64)
    probabilities = nonzero / float(total)
    return float(-(probabilities * torch.log2(probabilities)).sum().item())


def pack_fields(values: torch.Tensor, width: int) -> torch.Tensor:
    """Pack unsigned fields in element order, least significant bits first."""
    nbytes = (values.numel() * width + 7) // 8
    offsets = torch.arange(nbytes, dtype=torch.int64) * 8
    first, shift = offsets // width, offsets % width
    extra = (7 + width - 1) // width
    padded = torch.cat((values, values.new_zeros(extra + 1)))
    packed = padded[first] >> shift
    for j in range(1, extra + 1):
        packed |= padded[first + j] << (j * width - shift)
    return packed & 0xFF


def unpack_fields(packed: torch.Tensor, width: int, count: int) -> torch.Tensor:
    offsets = torch.arange(count, dtype=torch.int64) * width
    first, shift = offsets // 8, offsets % 8
    byte_count = (width + 14) // 8
    padded = torch.cat((packed, packed.new_zeros(byte_count)))
    words = padded[first].clone()
    for j in range(1, byte_count):
        words |= padded[first + j] << (8 * j)
    return (words >> shift) & ((1 << width) - 1)


@dataclass
class EntropyAccumulator:
    raw: torch.Tensor = field(default_factory=empty_histogram)
    exp: torch.Tensor = field(default_factory=empty_histogram)
    sm: torch.Tensor = field(default_factory=empty_histogram)
    sm_lanes: list[torch.Tensor] = field(
        default_factory=lambda: [empty_histogram() for _ in range(3)]
    )
    tensor_count: int = 0
    element_count: int = 0

    def merge(self, other: "EntropyAccumulator") -> None:
        self.raw.add_(other.raw)
        self.exp.add_(other.exp)
        self.sm.add_(other.sm)
        for target, source in zip(self.sm_lanes, other.sm_lanes):
            target.add_(source)
        self.tensor_count += int(other.tensor_count)
        self.element_count += int(other.element_count)

    def add_tensor(self, tensor: torch.Tensor, chunk_elements: int) -> str:
        precision = DTYPE_TO_PRECISION.get(tensor.dtype)
        if precision is None:
            raise TypeError(f"Unsupported tensor dtype for entropy analysis: {tensor.dtype}")

        cpu_tensor = tensor.detach()
        if cpu_tensor.device.type != "cpu":
            cpu_tensor = cpu_tensor.to(device="cpu")
        if not cpu_tensor.is_contiguous():
            cpu_tensor = cpu_tensor.contiguous()
        flat = cpu_tensor.reshape(-1)

        self.tensor_count += 1
        self.element_count += int(flat.numel())
        storage_bits, exponent_bits, mantissa_bits, cluster = SPLIT_FORMATS[precision]
        sm_bits = mantissa_bits + 1
        # Chunk boundaries must not insert padding inside a tensor's bitstream.
        step = max(cluster, int(chunk_elements) // cluster * cluster)
        integer_dtype = {8: torch.uint8, 16: torch.int16, 32: torch.int32}[storage_bits]
        for start in range(0, int(flat.numel()), step):
            chunk = flat[start : start + step]
            bits = chunk.view(integer_dtype).to(torch.int64) & ((1 << storage_bits) - 1)
            exponent = (bits >> mantissa_bits) & ((1 << exponent_bits) - 1)
            sm_value = ((bits >> (storage_bits - 1)) << mantissa_bits) | (
                bits & ((1 << mantissa_bits) - 1)
            )
            exp = pack_fields(exponent, exponent_bits)
            sm = pack_fields(sm_value, sm_bits)
            restored_exp = unpack_fields(exp, exponent_bits, bits.numel())
            restored_sm = unpack_fields(sm, sm_bits, bits.numel())
            reconstructed = (
                ((restored_sm >> mantissa_bits) << (storage_bits - 1))
                | (restored_exp << mantissa_bits)
                | (restored_sm & ((1 << mantissa_bits) - 1))
            )
            if not torch.equal(reconstructed, bits):
                raise AssertionError(
                    f"Bit-exact split/merge verification failed for {precision}"
                )
            for byte in range(storage_bits // 8):
                add_histogram(self.raw, (bits >> (8 * byte)) & 0xFF)
            add_histogram(self.exp, exp)
            add_histogram(self.sm, sm)
            # Per-element byte lanes only exist in the BF16 and FP32 layouts.
            if sm_bits % 8 == 0:
                for lane in range(sm_bits // 8):
                    add_histogram(self.sm_lanes[lane], sm[lane::sm_bits // 8])

        return precision

    def to_row(
        self,
        *,
        source: str,
        precision: str,
        scope: str,
        sample_id: str,
    ) -> dict[str, Any]:
        raw_bytes = int(self.raw.sum().item())
        exp_bytes = int(self.exp.sum().item())
        sm_bytes = int(self.sm.sum().item())
        exp_entropy = entropy_bits_per_byte(self.exp)
        sm_entropy = entropy_bits_per_byte(self.sm)
        return {
            "source": source,
            "precision": precision,
            "scope": scope,
            "sample_id": sample_id,
            "tensor_count": int(self.tensor_count),
            "element_count": int(self.element_count),
            "raw_bytes": raw_bytes,
            "exp_bytes": exp_bytes,
            "sm_bytes": sm_bytes,
            "split_bytes_per_raw_byte": (
                float(exp_bytes + sm_bytes) / float(raw_bytes) if raw_bytes else None
            ),
            "raw_entropy_bits_per_byte": entropy_bits_per_byte(self.raw),
            "exp_entropy_bits_per_byte": exp_entropy,
            "sm_entropy_bits_per_byte": sm_entropy,
            "sm_minus_exp_entropy_bits_per_byte": (
                float(sm_entropy - exp_entropy)
                if sm_entropy is not None and exp_entropy is not None
                else None
            ),
            "sm_lane0_entropy_bits_per_byte": entropy_bits_per_byte(self.sm_lanes[0]),
            "sm_lane1_entropy_bits_per_byte": entropy_bits_per_byte(self.sm_lanes[1]),
            "sm_lane2_entropy_bits_per_byte": entropy_bits_per_byte(self.sm_lanes[2]),
            "roundtrip_verified": 1,
        }


def precision_for_tensor(tensor: torch.Tensor) -> str | None:
    return DTYPE_TO_PRECISION.get(tensor.dtype)


def analyze_native_weights(
    manifest: CheckpointManifest,
    chunk_elements: int,
) -> tuple[dict[str, EntropyAccumulator], int]:
    groups: dict[str, EntropyAccumulator] = {}
    skipped = 0
    for shard in manifest.shards:
        print(f"[weights] reading {shard.name}", flush=True)
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                precision = precision_for_tensor(tensor)
                if precision is None:
                    skipped += 1
                    continue
                groups.setdefault(precision, EntropyAccumulator()).add_tensor(
                    tensor,
                    chunk_elements,
                )
                del tensor
    return groups, skipped


def local_dataset_files(dataset_dir: Path, split: str) -> tuple[str, list[str]]:
    candidates = [
        ("parquet", sorted(dataset_dir.rglob("*.parquet"))),
        (
            "json",
            sorted(dataset_dir.rglob("*.jsonl")) + sorted(dataset_dir.rglob("*.json")),
        ),
        ("csv", sorted(dataset_dir.rglob("*.csv"))),
    ]
    for builder, files in candidates:
        if not files:
            continue
        split_files = [
            path
            for path in files
            if split.lower() in path.stem.lower()
            or split.lower() in path.parent.name.lower()
        ]
        return builder, [str(path) for path in (split_files or files)]
    raise RuntimeError(f"No parquet/json/jsonl/csv dataset files found under {dataset_dir}")


def load_longbench(dataset_dir: Path, split: str) -> Any:
    try:
        return load_dataset(str(dataset_dir), split=split)
    except Exception:
        builder, files = local_dataset_files(dataset_dir, split)
        try:
            return load_dataset(
                builder,
                data_files={split: files},
                split=split,
            )
        except Exception as second_exc:
            raise RuntimeError(
                f"Could not load LongBench-v2 from {dataset_dir}"
            ) from second_exc


def prompt_from_longbench_row(row: Mapping[str, Any]) -> str:
    context = str(row.get("context", "") or "")
    question = str(row.get("question", "") or row.get("input", "") or "")
    choices = [
        f"{key[-1]}. {row[key]}"
        for key in ("choice_A", "choice_B", "choice_C", "choice_D")
        if row.get(key) is not None and str(row[key]).strip()
    ]
    suffix: list[str] = []
    if question.strip():
        suffix.append("Question:\n" + question.strip())
    if choices:
        suffix.append("Choices:\n" + "\n".join(choices))
    if not suffix:
        return context
    return context.rstrip() + "\n\n" + "\n\n".join(suffix)


def middle_truncate(values: list[int], target: int) -> list[int]:
    if len(values) <= target:
        return values
    head = target // 2
    return values[:head] + values[-(target - head) :]


def select_tokenized_prompts(
    dataset: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    context_tokens: int,
    sample_limit: int,
    max_dataset_rows: int,
) -> list[tuple[int, list[int]]]:
    selected: list[tuple[int, list[int]]] = []
    min_tokens = max(1, int(context_tokens * 0.80))
    max_chars = max(context_tokens * 8, 4096)
    for row_index, row in enumerate(dataset):
        if row_index >= max_dataset_rows or len(selected) >= sample_limit:
            break
        text = prompt_from_longbench_row(dict(row))
        if len(text) > max_chars:
            half = max_chars // 2
            text = text[:half] + "\n\n...\n\n" + text[-(max_chars - half) :]
        token_ids = list(tokenizer.encode(text, add_special_tokens=False))
        token_ids = middle_truncate(token_ids, context_tokens)
        if len(token_ids) < min_tokens:
            continue
        selected.append((row_index, token_ids))
    if len(selected) != sample_limit:
        raise RuntimeError(
            f"Only found {len(selected)} LongBench-v2 sample(s) with at least "
            f"{min_tokens} tokens; requested {sample_limit}"
        )
    return selected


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
            raise RuntimeError(f"Unsupported cache layer item: {type(item)!r}")
        layers.append((item[0], item[1]))
    return layers


def analyze_kv_precision(
    *,
    model_dir: Path,
    precision: str,
    prompts: list[tuple[int, list[int]]],
    device: torch.device,
    trust_remote_code: bool,
    chunk_elements: int,
) -> tuple[EntropyAccumulator, list[tuple[str, EntropyAccumulator]]]:
    dtype = PRECISION_TO_DTYPE[precision]
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support BF16")

    print(f"[kv] loading model precision={precision}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        low_cpu_mem_usage=False,
        attn_implementation="eager",
    )
    model.eval()
    model.to(device=device)

    aggregate = EntropyAccumulator()
    samples: list[tuple[str, EntropyAccumulator]] = []
    try:
        for row_index, token_ids in prompts:
            sample_id = f"row{row_index:06d}_tokens{len(token_ids)}"
            print(f"[kv] precision={precision} sample={sample_id}", flush=True)
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                    return_dict=True,
                )

            sample_stats = EntropyAccumulator()
            for key, value in cache_layers_from_output(outputs.past_key_values):
                for tensor in (key, value):
                    actual_precision = precision_for_tensor(tensor)
                    if actual_precision != precision:
                        raise RuntimeError(
                            f"Expected {precision} KV tensor, got {actual_precision or tensor.dtype}"
                        )
                    sample_stats.add_tensor(tensor, chunk_elements)
            aggregate.merge(sample_stats)
            samples.append((sample_id, sample_stats))

            del outputs
            del input_ids
            del attention_mask
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return aggregate, samples


def write_outputs(
    *,
    results_dir: Path,
    rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tlr_entropy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = results_dir / "tlr_entropy_summary.json"
    summary_path.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    meta_path = results_dir / "tlr_entropy_meta.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote JSON: {summary_path}")
    print(f"Wrote JSON: {meta_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Small TLR characterization: measure byte-wise Shannon entropy of the raw, "
            "EXP, and SM streams for native model weights and real LongBench-v2 KV cache."
        )
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--split", default="train")
    parser.add_argument("--context-tokens", type=positive_int, default=4096)
    parser.add_argument("--sample-limit", type=positive_int, default=3)
    parser.add_argument("--max-dataset-rows", type=positive_int, default=200)
    parser.add_argument(
        "--kv-precisions",
        nargs="+",
        choices=tuple(PRECISION_TO_DTYPE),
        default=list(PRECISION_TO_DTYPE),
    )
    parser.add_argument("--gpu", type=non_negative_int, default=0)
    parser.add_argument("--chunk-elements", type=positive_int, default=4 * 1024 * 1024)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--skip-kv", action="store_true")
    parser.add_argument("--results-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.skip_weights and args.skip_kv:
        raise ValueError("--skip-weights and --skip-kv cannot both be set")

    model_root = resolve_workspace_path(args.model_root)
    model_dir = resolve_model_dir(model_root, args.model_name)
    checkpoint_manifest = discover_checkpoint_manifest(model_dir)
    results_dir = (
        resolve_workspace_path(args.results_dir)
        if args.results_dir
        else default_results_dir(args.model_name)
    )

    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    skipped_weight_tensors = 0

    if not args.skip_weights:
        weight_groups, skipped_weight_tensors = analyze_native_weights(
            checkpoint_manifest,
            int(args.chunk_elements),
        )
        for precision, stats in sorted(weight_groups.items()):
            row = stats.to_row(
                source="weights",
                precision=precision,
                scope="aggregate",
                sample_id="all_native_weights",
            )
            rows.append(row)
            summary_rows.append(row)
            print(
                f"[summary] weights/{precision}: EXP={row['exp_entropy_bits_per_byte']:.4f} "
                f"SM={row['sm_entropy_bits_per_byte']:.4f}",
                flush=True,
            )

    dataset_dir: Path | None = None
    if not args.skip_kv:
        if not torch.cuda.is_available():
            raise RuntimeError("KV entropy analysis requires a CUDA-capable PyTorch runtime")
        torch.cuda.set_device(int(args.gpu))
        device = torch.device(f"cuda:{int(args.gpu)}")
        dataset_dir = resolve_dataset_dir(resolve_workspace_path(args.dataset_root))
        dataset = load_longbench(dataset_dir, str(args.split))
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=bool(args.trust_remote_code),
        )
        prompts = select_tokenized_prompts(
            dataset,
            tokenizer,
            context_tokens=int(args.context_tokens),
            sample_limit=int(args.sample_limit),
            max_dataset_rows=int(args.max_dataset_rows),
        )
        del dataset

        with transformers_checkpoint_view(
            model_dir,
            checkpoint_manifest,
        ) as transformers_model_dir:
            for precision in args.kv_precisions:
                aggregate, samples = analyze_kv_precision(
                    model_dir=transformers_model_dir,
                    precision=str(precision),
                    prompts=prompts,
                    device=device,
                    trust_remote_code=bool(args.trust_remote_code),
                    chunk_elements=int(args.chunk_elements),
                )
                for sample_id, stats in samples:
                    rows.append(
                        stats.to_row(
                            source="kvcache",
                            precision=str(precision),
                            scope="sample",
                            sample_id=sample_id,
                        )
                    )
                aggregate_row = aggregate.to_row(
                    source="kvcache",
                    precision=str(precision),
                    scope="aggregate",
                    sample_id="all_samples",
                )
                rows.append(aggregate_row)
                summary_rows.append(aggregate_row)
                print(
                    f"[summary] kvcache/{precision}: "
                    f"EXP={aggregate_row['exp_entropy_bits_per_byte']:.4f} "
                    f"SM={aggregate_row['sm_entropy_bits_per_byte']:.4f}",
                    flush=True,
                )

    metadata = {
        "model_name": str(args.model_name),
        "model_dir": str(model_dir),
        "checkpoint_shards": [path.name for path in checkpoint_manifest.shards],
        "checkpoint_tensor_bytes": int(checkpoint_manifest.tensor_bytes),
        "source_checkpoint_index_valid": bool(
            checkpoint_manifest.source_index_valid
        ),
        "source_checkpoint_index_issue": checkpoint_manifest.source_index_issue,
        "dataset_repo": DATASET_REPO if not args.skip_kv else None,
        "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
        "dataset_split": str(args.split) if not args.skip_kv else None,
        "context_tokens": int(args.context_tokens) if not args.skip_kv else None,
        "sample_limit": int(args.sample_limit) if not args.skip_kv else 0,
        "kv_precisions": list(args.kv_precisions) if not args.skip_kv else [],
        "weight_precision_policy": "native_checkpoint_dtype",
        "skipped_nonfloating_weight_tensors": int(skipped_weight_tensors),
        "split_encoding_version": 5,
        "entropy_symbol": "packed byte, including zeroed final-byte padding",
        "split_semantics": {
            "bf16": "EXP 1 byte + SM 1 byte",
            "fp16": "EXP 5 bytes + SM 11 bytes per 8 elements; tight tail",
            "fp8_e5m2": "EXP 5 bytes + SM 3 bytes per 8 elements; tight tail",
            "fp8_e4m3fn": "EXP 1 byte + SM 1 byte per 2 elements; tight tail",
            "fp32": "EXP 1 byte + SM 3 bytes",
        },
        "entropy_definition": "H(X) = -sum_b p(b) * log2(p(b))",
        "roundtrip_verification": "bit-exact for every processed chunk",
    }
    write_outputs(
        results_dir=results_dir,
        rows=rows,
        summary_rows=summary_rows,
        metadata=metadata,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
