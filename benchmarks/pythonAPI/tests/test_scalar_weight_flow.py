"""Synthetic checkpoints only: never fetch model weights or launch model services."""
from collections import OrderedDict
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_common as cm
import benchmark_weight as weight
import benchmark_kvcache as kv

DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]


def checkpoint_tensors():
    result = OrderedDict()
    for i, dtype in enumerate(DTYPES):
        width = torch.empty((), dtype=dtype).element_size()
        raw = torch.tensor([0xFF] * width, dtype=torch.uint8)
        result[f"model.layers.{i}.scale"] = raw.view(dtype)[0]
    result["model.layers.0.weight"] = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    result["model.layers.0.singleton"] = torch.ones(1, dtype=torch.float16)
    result["model.layers.0.empty"] = torch.empty(0, dtype=torch.float32)
    return result


@pytest.mark.parametrize("dtype", DTYPES)
def test_weight_comparator_and_raw_byte_saver(tmp_path, dtype):
    scalar = torch.ones((), dtype=dtype)
    from types import SimpleNamespace
    weight.compare_selected_tensors({"x": scalar}, [SimpleNamespace(name="x", tensor=scalar.clone())])
    path = tmp_path / "bits"
    cm.save_tensor_bytes(scalar, path)
    assert path.read_bytes() == cm.logical_tensor_bytes(scalar).numpy().tobytes()
    with pytest.raises(AssertionError, match="shape mismatch"):
        weight.compare_selected_tensors({"x": scalar}, [SimpleNamespace(name="x", tensor=scalar.reshape(1))])


def test_raw_container_preserves_scalar_and_empty_shapes(tmp_path):
    source = checkpoint_tensors()
    layout = kv.build_raw_container_layout(source)
    path = tmp_path / "raw.container"
    kv.write_raw_container_to_file(source, layout, path)
    parsed, payload = kv.parse_raw_container_view(memoryview(bytearray(path.read_bytes())))
    restored = kv.raw_tensors_from_container_view(parsed, payload)
    assert list(restored) == list(source)
    from types import SimpleNamespace
    assert kv.verify_entries(source, [SimpleNamespace(name=k, tensor=v) for k, v in restored.items()]) == 1
    assert restored["model.layers.0.scale"].shape == torch.Size([])
    assert restored["model.layers.0.empty"].shape == torch.Size([0])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["none", "exp", "sm", "both", "direct"])
def test_synthetic_checkpoint_raw_and_bftc_weight_flows(tmp_path, mode):
    model_dir = tmp_path / "synthetic_model"
    model_dir.mkdir()
    source = checkpoint_tensors()
    save_file(dict(source), str(model_dir / "model.safetensors"))
    tensors = cm.load_model_tensors(model_dir)
    assert len(tensors) == len(source)  # Scalar entries must not be silently filtered.
    args = weight.parse_args([
        "--model-name", "synthetic_model", "--scope", "full_model",
        "--temp-root", str(tmp_path), "--verify", "1", "--generate-report", "0",
        "--compression-mode", mode,
    ])
    layers = cm.build_layer_names(tensors)
    selection = weight.resolve_window_selections_from_inputs(args, tensors, layers)[0]
    common = dict(
        args=args, model_name="synthetic_model", tensors=tensors, layer_names=layers,
        selection=selection, original_storage_bytes=sum(t.numel() * t.element_size() for t in tensors.values()),
        model_tensor_load_ms=0.0, iteration=1,
    )
    raw = weight.run_one_raw_flow(model_dir=model_dir, **common)
    assert raw.status == "ok", raw.error
    encoded = weight.run_one_bftc_flow(
        **common, algorithm_name="ans", chunk_size_override=65536,
        execution_mode="single_stream", batched_codec_backend="low_level", package_loader="cpp_mmap",
    )
    assert len(encoded) == 1
    assert encoded[0].status == "ok", encoded[0].error
    assert raw.tensor_count == encoded[0].tensor_count == len(source)
    assert raw.ready_storage_bytes == encoded[0].ready_storage_bytes
    assert not list(tmp_path.glob("bftc-weight-*"))


def test_snapshot_sampling_includes_scalars_within_byte_cap(tmp_path):
    import benchmark_snapshots as snapshots
    source = tmp_path / "sampling.safetensors"
    scalar = torch.tensor(3., dtype=torch.bfloat16)
    save_file({"a_scalar": scalar, "b_matrix": torch.ones((4, 4), dtype=torch.bfloat16)}, str(source))
    tensors, description = snapshots.read_snapshot([str(source)], max_bytes=2)
    assert len(tensors) == 1
    sampled = next(iter(tensors.values()))
    assert sampled.shape == torch.Size([])
    cm.assert_tensor_bitwise_equal(sampled, scalar)
    assert description["selection"][0]["source_shape"] == []
    assert description["selection"][0]["sample_shape"] == []
    assert description["selection"][0]["bytes"] == 2
    with pytest.raises(ValueError, match="fit"):
        snapshots.read_snapshot([str(source)], max_bytes=1)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_codec_measurement_accepts_scalar_corpus(tmp_path, monkeypatch):
    import benchmark_codec_common as codec_benchmark
    from types import SimpleNamespace
    args = SimpleNamespace(results_dir=str(tmp_path / "codec"), gpu=0, iters=1,
                           warmup=0, seed=7, cooldown_seconds=0)
    # Idle telemetry is not under test. Compression, restoration and bitwise
    # verification below call the real installed native extension.
    monkeypatch.setattr(codec_benchmark, "cool_gpu", lambda *args: {"test_boundary": True})
    assert codec_benchmark.run_codec_cases(
        args, build_corpora=lambda: ([("mixed", checkpoint_tensors())], {}),
        configs=[("none", "ans", 65536), ("both", "ans", 65536)],
        scope="synthetic scalar acceptance", performance_representative=False,
    ) == 0
    import json
    rows = [json.loads(line) for line in (tmp_path / "codec" / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(row["bitwise_equal"] for row in rows)
