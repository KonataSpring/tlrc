from __future__ import annotations

import importlib
from types import SimpleNamespace
import pytest
import torch
import bftc

from bftc.integrations.lmcache.codec import create_bftc_blob_codec
from bftc.integrations.lmcache.package import BftcBlobParts, _clone_descriptor, _blob_merge_signature
from bftc.integrations.lmcache.io import _parse_blob_views, _write_blob_parts_to_flat_tensor


def test_factory_only_in_new_module():
    root = importlib.import_module("bftc.integrations.lmcache")
    assert not hasattr(root, "create_bftc_blob_codec")
    assert not hasattr(root, "BftcBlobCodec")
    assert not hasattr(root, "BftcBlobParts")


@pytest.mark.parametrize("kwargs", [
    {"compression_mode": "none"}, {"unknown": 1}, {"chunk_size": 0},
    {"batched_codec_backend": "high_level"}, {"execution_mode": "single_stream"},
    {"max_concurrent_streams": 4},
    {"batch_memory_fraction": 0}, {"workspace_reuse": 2}, {"gpu": -1},
    {"input_staging_window_bytes": 0}, {"input_staging_window_bytes": 32 * 1024**2},
    {"input_staging_window_bytes": "67108864"},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        create_bftc_blob_codec({"gpu": 0, **kwargs})


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_supported_mode_construction(mode):
    create_bftc_blob_codec({"gpu": 0, "compression_mode": mode})


def test_adapter_preserves_fixed_window_on_external_stream():
    from bftc.integrations.lmcache.options import _make_options, _scheduler_with_external_stream
    assert _make_options({}).scheduler.input_staging_window_bytes == 128 * 1024**2
    options = _make_options({"input_staging_window_bytes": 256 * 1024**2})
    cloned = _scheduler_with_external_stream(options.scheduler, 1234)
    assert cloned.input_staging_window_bytes == 256 * 1024**2


def test_parts_owner_and_exact_capacity():
    parent = torch.arange(24, dtype=torch.uint8)
    parts = BftcBlobParts(b"prefix", parent[4:12], parent[16:20])
    del parent
    out = torch.empty(parts.serialized_size, dtype=torch.uint8)
    assert _write_blob_parts_to_flat_tensor(out, parts) == len(out)
    assert bytes(out[:6].tolist()) == b"prefix"
    assert out[6:14].tolist() == list(range(4, 12))
    with pytest.raises(ValueError, match="destination"):
        _write_blob_parts_to_flat_tensor(out[:-1], parts)


def test_non_tensor_host_object_rejected():
    codec = create_bftc_blob_codec({"gpu": 0})
    with pytest.raises(ValueError, match="tensor-backed"):
        codec.declared_blob_size(SimpleNamespace(tensor=None))


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("reports", [False, True])
def test_group_roundtrip_and_stream_completion(mode, reports):
    codec = create_bftc_blob_codec({"gpu": 0, "compression_mode": mode,
                                  "generate_report": reports})
    stream = torch.cuda.Stream()
    inputs = [[torch.zeros(257, dtype=torch.bfloat16, device="cuda")],
              [torch.ones(515, dtype=torch.float16, device="cuda")]]
    parts = codec.compress_tensor_groups_to_parts_with_report(
        inputs, external_stream=stream.cuda_stream)[0]
    blobs = [SimpleNamespace(tensor=torch.empty(p.serialized_size, dtype=torch.uint8,
                                               pin_memory=True)) for p in parts]
    for part, blob in zip(parts, blobs):
        assert codec.write_blob_parts(part, blob, external_stream=stream.cuda_stream) == part.serialized_size
    codec.synchronize_external_stream(stream.cuda_stream)
    for blob in blobs:
        meta, _, _ = _parse_blob_views(blob.tensor)
        assert meta.compression_mode == getattr(bftc.CompressionMode, mode.upper())
        assert codec.declared_blob_size(blob) == blob.tensor.numel()
        for desc in meta.tensors:
            copy = _clone_descriptor(desc)
            assert list(copy.sm_low_level_subchunk_compressed_sizes) == list(desc.sm_low_level_subchunk_compressed_sizes)
            assert copy.exp_codec_data_type == desc.exp_codec_data_type
            assert copy.direct_byte_fallback == desc.direct_byte_fallback
    del parts
    outputs = [[torch.empty_like(tensor) for tensor in group] for group in inputs]
    codec.decompress_blobs_to_tensor_groups(blobs, outputs, external_stream=stream.cuda_stream)
    for before, after in zip(inputs, outputs):
        for a, b in zip(before, after):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.cuda
def test_mixed_mode_blobs_restore_in_original_order():
    stream = torch.cuda.Stream()
    blobs, inputs, signatures = [], [], set()
    for backend in ("low_level",):
        for mode in ("exp", "sm", "both", "direct"):
            codec = create_bftc_blob_codec({"gpu": 0, "compression_mode": mode,
                                          "batched_codec_backend": backend})
            value = torch.full((259,), len(inputs), dtype=torch.bfloat16, device="cuda")
            parts = codec.compress_tensor_groups_to_parts_with_report(
                [[value]], external_stream=stream.cuda_stream)[0]
            blob = SimpleNamespace(tensor=torch.empty(parts[0].serialized_size,
                dtype=torch.uint8, pin_memory=True))
            codec.write_blob_parts(parts[0], blob, external_stream=stream.cuda_stream)
            codec.synchronize_external_stream(stream.cuda_stream)
            signatures.add(_blob_merge_signature(_parse_blob_views(blob.tensor)[0]))
            blobs.append(blob)
            inputs.append([value])
    assert len(signatures) == 4
    outputs = [[torch.empty_like(group[0])] for group in inputs]
    create_bftc_blob_codec({"gpu": 0}).decompress_blobs_to_tensor_groups(
        blobs, outputs, external_stream=stream.cuda_stream)
    for before, after in zip(inputs, outputs):
        assert torch.equal(before[0].view(torch.uint8), after[0].view(torch.uint8))
