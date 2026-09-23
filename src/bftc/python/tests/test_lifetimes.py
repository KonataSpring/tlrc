from __future__ import annotations

import gc

import pytest
import torch

import bftc
from test_utils import (COMPRESSION_MODES, assert_selected_equal, make_bit_tensor,
                        make_codec, make_scheduler, rebuild_package_with_binary_meta)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("backend", [bftc.BatchedCodecBackend.LOW_LEVEL])
@pytest.mark.parametrize("reuse", [0, 1])
@pytest.mark.parametrize("location", ["cpu", "cuda"])
def test_returned_storage_survives_input_result_and_package_destruction(mode, backend, reuse, location):
    expected = make_bit_tensor(torch.float16, 257)
    expected.view(torch.uint8).bitwise_xor_(0x35)
    scheduler = make_scheduler(backend=backend, reuse=reuse)
    stream = torch.cuda.Stream()
    scheduler.external_stream = int(stream.cuda_stream)
    with torch.cuda.stream(stream):
        source = make_bit_tensor(torch.float16, 257, "cuda")
        source.view(torch.uint8).bitwise_xor_(0x35)
        compressed = bftc.tensors_split_compress({"x": source}, scheduler=scheduler,
            codec=make_codec(bftc.CodecAlgorithm.ANS), compression_mode=mode, output_location=location)
        held = rebuild_package_with_binary_meta(compressed.package)
        del source, compressed
        gc.collect()
        # Exercise allocator/pool reuse while the previously returned package stays live.
        churn = torch.full((1024 * 1024,), 0xA5, dtype=torch.uint8, device="cuda")
        other = bftc.tensors_split_compress({"other": make_bit_tensor(torch.float16, 257, "cuda")},
            scheduler=scheduler, codec=make_codec(bftc.CodecAlgorithm.ANS), compression_mode=mode)
        del other, churn
        restored = bftc.tensors_decompress_merge(held, scheduler=scheduler)
        entries = list(restored.entries)
        del held, restored
        gc.collect()
    assert_selected_equal({"x": expected}, entries)


@pytest.mark.parametrize("mode", ["exp", "both", "direct"])
def test_mmap_package_owns_mapping_after_loader_result_is_deleted(tmp_path, mode):
    expected = make_bit_tensor(torch.float8_e5m2, 513)
    original = bftc.tensors_split_compress({"x": expected}, compression_mode=mode)
    path = tmp_path / "owned-mapping.bftc"
    bftc.save_compression_package_to_file(original.package, path)
    loaded = bftc.load_compression_package_from_file(path, target="host_mmap", return_result=True)
    package = loaded.package
    del loaded, original
    gc.collect()
    restored = bftc.tensors_decompress_merge(package)
    entries = list(restored.entries)
    del restored, package
    gc.collect()
    assert_selected_equal({"x": expected}, entries)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_payload_ownership_across_current_device_switch():
    initial = torch.cuda.current_device()
    try:
        with torch.cuda.device(0):
            expected = make_bit_tensor(torch.bfloat16, 1025)
            result = bftc.tensors_split_compress({"x": expected.to("cuda:0")}, compression_mode="both")
            held = rebuild_package_with_binary_meta(result.package)
        with torch.cuda.device(1):
            del result
            gc.collect()
        with torch.cuda.device(0):
            restored = bftc.tensors_decompress_merge(held)
            assert_selected_equal({"x": expected}, restored.entries)
        with torch.cuda.device(1):
            del held, restored
            gc.collect()
    finally:
        torch.cuda.set_device(initial)


@pytest.mark.parametrize("reports", [False, True])
def test_external_stream_reports_and_owner_lifetime(reports):
    stream = torch.cuda.Stream()
    scheduler = make_scheduler(execution=bftc.ExecutionMode.MULTI_STREAM)
    scheduler.external_stream = stream.cuda_stream
    scheduler.batch_memory_fraction = 1e-8  # Force isolated whole-group rounds.
    with torch.cuda.stream(stream):
        source = {f"x{i}": make_bit_tensor(torch.float16, 33 + i, "cuda") for i in range(4)}
        compressed = bftc.tensors_split_compress(
            source, compression_mode="both", scheduler=scheduler, generate_report=reports)
        package = rebuild_package_with_binary_meta(compressed.package)
        del compressed
        gc.collect()
        result = bftc.tensors_decompress_merge(
            package, scheduler=scheduler, generate_report=reports)
    assert (result.report is not None) == reports
    del package
    gc.collect()
    assert_selected_equal(source, result.entries)
