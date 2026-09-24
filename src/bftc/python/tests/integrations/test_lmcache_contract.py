from __future__ import annotations

import importlib
from types import SimpleNamespace
import pytest
import torch
import bftc

from bftc.integrations.lmcache.codec import create_bftc_blob_codec
from bftc.integrations.lmcache.package import BftcBlobLayout, _clone_descriptor, _blob_merge_signature
from bftc.integrations.lmcache.io import _parse_blob_views, prepare_blob_destination


def test_factory_only_in_new_module():
    root = importlib.import_module("bftc.integrations.lmcache")
    assert not hasattr(root, "create_bftc_blob_codec")
    assert not hasattr(root, "BftcBlobCodec")
    assert not hasattr(root, "BftcBlobParts")


@pytest.mark.parametrize("budget", [None, 4096])
def test_codec_exposes_validated_host_staging_budget(budget):
    options = {"gpu": 0}
    if budget is not None:
        options["batch_bytes"] = budget
    codec = create_bftc_blob_codec(options)
    assert codec.batch_bytes == (128 << 20 if budget is None else budget)
    with pytest.raises(AttributeError):
        codec.batch_bytes = 1


@pytest.mark.parametrize("kwargs", [
    {"compression_mode": "none"}, {"unknown": 1}, {"chunk_size": 0},
    {"batched_codec_backend": "high_level"}, {"execution_mode": "single_stream"},
    {"max_concurrent_streams": 4},
    {"batch_memory_fraction": 0}, {"workspace_reuse": 2}, {"gpu": -1},
    {"input_staging_window_bytes": 0}, {"input_staging_window_bytes": 32 * 1024**2},
    {"input_staging_window_bytes": "67108864"}, {"batch_bytes": 0}, {"batch_bytes": True},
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


def test_adapter_report_merge_uses_peak_not_sum():
    from bftc.integrations.lmcache.reports import _merge_report_stats
    merged = _merge_report_stats(
        {"adapter_device_payload_bytes": 100, "adapter_h2d_bytes": 40},
        {"adapter_device_payload_bytes": 80, "adapter_h2d_bytes": 70},
    )
    assert merged["adapter_device_payload_bytes"] == 100
    assert merged["adapter_h2d_bytes"] == 110


@pytest.mark.parametrize("sizes,budget,expected", [
    ([], 10, []), ([4, 4, 4], 8, [(0, 2), (2, 3)]),
    ([12, 1], 8, [(0, 1), (1, 2)]), ([0, 8, 1], 8, [(0, 2), (2, 3)]),
    ([4, 6, 4], 8, [(0, 1), (1, 2), (2, 3)]),
])
def test_whole_key_byte_batches(sizes, budget, expected):
    from bftc.integrations.lmcache.batching import byte_batches
    assert list(byte_batches(sizes, budget)) == expected


def test_destination_owner_and_exact_capacity():
    layout = BftcBlobLayout(b"prefix", 0, 8, 0, 4, (0,))
    out = torch.empty(layout.serialized_size, dtype=torch.uint8)
    fields = prepare_blob_destination(out, layout, (60, 64))
    assert bytes(out[:6].tolist()) == b"prefix"
    assert fields[0].host_registration_offset == 66
    assert fields[1].host_registration_offset == 74
    pointer = out.data_ptr()
    del out
    assert fields[0].buffer.data_ptr() == pointer + 6
    with pytest.raises(ValueError, match="destination"):
        prepare_blob_destination(torch.empty(layout.serialized_size - 1, dtype=torch.uint8), layout, (0, 0))


def test_geometry_cache_has_no_tensor_owners_and_uses_current_offsets():
    import weakref
    from bftc.integrations.lmcache.batching import GeometryCache
    cache = GeometryCache()
    first = torch.empty(10)
    ref = weakref.ref(first)
    entries, sizes, hit = cache.entries([[first]])
    assert not hit and sizes == (1,)
    del first, entries
    assert ref() is None
    next_view = torch.empty(20)[5:15]
    entries, _, hit = cache.entries([[next_view]])
    assert hit and entries[0].tensor.storage_offset() == 5
    for n in range(40):
        cache.entries([[torch.empty(n)]])
    assert len(cache._entries) == 32


def encode_blobs(codec, groups, stream):
    blobs = []
    def allocate(index, layout):
        assert index == len(blobs)
        blob = SimpleNamespace(tensor=torch.empty(layout.serialized_size, dtype=torch.uint8,
                                                  pin_memory=True), host_transfer_spec=lambda: (0, 0))
        blobs.append(blob)
        return blob
    stream.wait_stream(torch.cuda.current_stream())
    codec.compress_tensor_groups_into(groups, allocate, external_stream=stream.cuda_stream)
    return blobs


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
    blobs = encode_blobs(codec, inputs, stream)
    for blob in blobs:
        meta, _, _ = _parse_blob_views(blob.tensor)
        assert meta.compression_mode == getattr(bftc.CompressionMode, mode.upper())
        assert codec.declared_blob_size(blob) == blob.tensor.numel()
        for desc in meta.tensors:
            copy = _clone_descriptor(desc)
            assert list(copy.sm_low_level_subchunk_compressed_sizes) == list(desc.sm_low_level_subchunk_compressed_sizes)
            assert copy.exp_codec_data_type == desc.exp_codec_data_type
            assert copy.direct_byte_fallback == desc.direct_byte_fallback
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
            blob = encode_blobs(codec, [[value]], stream)[0]
            signatures.add(_blob_merge_signature(_parse_blob_views(blob.tensor)[0]))
            blobs.append(blob)
            inputs.append([value])
    assert len(signatures) == 4
    outputs = [[torch.empty_like(group[0])] for group in inputs]
    create_bftc_blob_codec({"gpu": 0}).decompress_blobs_to_tensor_groups(
        blobs, outputs, external_stream=stream.cuda_stream)
    for before, after in zip(inputs, outputs):
        assert torch.equal(before[0].view(torch.uint8), after[0].view(torch.uint8))


@pytest.mark.cuda
def test_byte_boundaries_and_repeated_geometry(monkeypatch):
    codec = create_bftc_blob_codec({"gpu": 0, "batch_bytes": 512, "generate_report": True})
    stream = torch.cuda.Stream()
    groups = [[torch.zeros(257, dtype=torch.bfloat16, device="cuda")],
              [torch.zeros(515, dtype=torch.float16, device="cuda")]]
    native = bftc.tensors_split_compress_to_segments
    calls = []
    def observed(entries, *args, **kwargs):
        calls.append(len(entries))
        return native(entries, *args, **kwargs)
    monkeypatch.setattr(bftc, "tensors_split_compress_to_segments", observed)
    for _ in range(2):
        blobs = encode_blobs(codec, groups, stream)
        outputs = [[torch.empty_like(group[0])] for group in groups]
        codec.decompress_blobs_to_tensor_groups(blobs, outputs, external_stream=stream.cuda_stream)
        for before, after in zip(groups, outputs):
            assert torch.equal(before[0].view(torch.uint8), after[0].view(torch.uint8))
    assert calls == [1, 1, 1, 1]
    assert len(codec._geometry._entries) == 2


@pytest.mark.cuda
def test_restore_byte_budget_does_not_charge_other_keys_storage_prefix(monkeypatch):
    source = torch.arange(16 * 257, dtype=torch.float32, device="cuda").reshape(16, 257)
    groups = [[source[index]] for index in range(16)]
    stream = torch.cuda.Stream()
    blobs = encode_blobs(create_bftc_blob_codec({"gpu": 0}), groups, stream)
    selected = blobs[-4:]
    logical = sum(t.numel() * t.element_size() for group in groups[-4:] for t in group)
    metadata = [_parse_blob_views(blob.tensor) for blob in selected]
    assert sum(meta.original_packed_storage_bytes for meta, _, _ in metadata) > logical
    budget = logical + sum(exp.numel() + sm.numel() for _, exp, sm in metadata)
    decoder = create_bftc_blob_codec({"gpu": 0, "batch_bytes": budget, "generate_report": True})
    native = bftc.tensors_decompress_merge_segments
    calls = []
    def observed(meta, *args, **kwargs):
        result = native(meta, *args, **kwargs)
        calls.append((meta.tensor_count, result.report.batch_planner.stream_count))
        return result
    monkeypatch.setattr(bftc, "tensors_decompress_merge_segments", observed)
    outputs = [[torch.empty_like(group[0])] for group in groups[-4:]]
    decoder.decompress_blobs_to_tensor_groups(selected, outputs, external_stream=stream.cuda_stream)
    assert calls == [(4, 1)]  # One logical batch, no unnecessary transfer stream.
    for expected, output in zip(groups[-4:], outputs):
        assert torch.equal(expected[0].view(torch.uint8), output[0].view(torch.uint8))
