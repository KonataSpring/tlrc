from __future__ import annotations

import pytest
import torch

import tlrc
from test_utils import (
    ALL_CODEC_ALGORITHMS, COMPRESSION_MODES, assert_selected_equal, layer_names_for,
    allocate_reuse_tensor_like, make_bit_tensor, make_codec, make_mixed_bit_tensors,
    make_scheduler, rebuild_package_with_binary_meta,
)

CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.cuda
@CUDA_ONLY
@pytest.mark.parametrize("mode", COMPRESSION_MODES)
@pytest.mark.parametrize("execution", [tlrc.ExecutionMode.SEQUENTIAL, tlrc.ExecutionMode.MULTI_STREAM])
@pytest.mark.parametrize("backend", [ tlrc.BatchedCodecBackend.LOW_LEVEL])
@pytest.mark.parametrize("location", ["cpu", "cuda"])
def test_modes_mixed_precision_roundtrip(mode, execution, backend, location):
    source = make_mixed_bit_tensors("cuda")
    scheduler = make_scheduler(backend, execution)
    compressed = tlrc.encode(source, layer_names=layer_names_for(source),
        codec=make_codec(tlrc.CodecAlgorithm.ANS), scheduler=scheduler,
        compression_mode=mode, output_location=location, generate_report=True)
    meta = compressed.package.meta
    assert meta.version == 6
    assert meta.compression_mode == getattr(tlrc.CompressionMode, mode.upper())
    assert compressed.report.compression_mode == meta.compression_mode
    exp_compressed = mode in ("direct", "exp", "both")
    sm_compressed = mode in ("sm", "both")
    for desc in meta.tensors:
        assert desc.exp_storage_kind == (tlrc.StoredPartKind.COMPRESSED if exp_compressed else tlrc.StoredPartKind.RAW)
        assert desc.sm_storage_kind == (tlrc.StoredPartKind.COMPRESSED if sm_compressed else tlrc.StoredPartKind.RAW)
        if mode in ("none", "direct"):
            tensor = source[desc.name]
            assert desc.exp_logical_bytes == tensor.numel() * tensor.element_size()
            assert desc.sm_logical_bytes == desc.sm_stored_bytes == 0
        for part, encoded in (("exp", exp_compressed), ("sm", sm_compressed)):
            sizes = list(getattr(desc, f"{part}_low_level_subchunk_compressed_sizes"))
            logical = getattr(desc, f"{part}_logical_bytes")
            if encoded and backend == tlrc.BatchedCodecBackend.LOW_LEVEL:
                assert len(sizes) == (logical + meta.codec_opts.chunk_size - 1) // meta.codec_opts.chunk_size
                assert all(size > 0 for size in sizes)
            else:
                assert sizes == []
    rebuilt = rebuild_package_with_binary_meta(compressed.package)
    restored = tlrc.decode(rebuilt, scheduler=scheduler, generate_report=True)
    assert restored.report.compression_mode == meta.compression_mode
    assert_selected_equal(source, restored.entries)


@pytest.mark.cuda
@CUDA_ONLY
@pytest.mark.parametrize("algorithm", ALL_CODEC_ALGORITHMS)
@pytest.mark.parametrize("backend", [ tlrc.BatchedCodecBackend.LOW_LEVEL])
def test_direct_codec_datatype_selection_and_roundtrip(algorithm, backend):
    source = make_mixed_bit_tensors("cuda")
    scheduler = make_scheduler(backend)
    result = tlrc.encode(source, codec=make_codec(algorithm),
        scheduler=scheduler, compression_mode="direct", generate_report=True)
    expected_types, expected_fallbacks = [], []
    for desc in result.package.meta.tensors:
        tensor = source[desc.name]
        if algorithm == tlrc.CodecAlgorithm.ANS:
            expected = (tlrc.DataType.FLOAT16 if tensor.dtype in (torch.float16, torch.bfloat16)
                        else tlrc.DataType.FLOAT8_E4M3 if tensor.dtype == torch.float8_e4m3fn else tlrc.DataType.CHAR)
        elif algorithm in (tlrc.CodecAlgorithm.CASCADED, tlrc.CodecAlgorithm.BITCOMP):
            expected = {1: tlrc.DataType.UCHAR, 2: tlrc.DataType.USHORT, 4: tlrc.DataType.UINT}[tensor.element_size()]
        else:
            expected = tlrc.DataType.CHAR
        fallback = algorithm == tlrc.CodecAlgorithm.ANS and tensor.dtype in (torch.float32, torch.float8_e5m2)
        assert desc.exp_codec_data_type == expected
        assert desc.direct_byte_fallback == fallback
        expected_types.append(expected)
        expected_fallbacks.append(fallback)
    assert list(result.report.codec_data_types) == expected_types
    assert list(result.report.direct_byte_fallbacks) == expected_fallbacks
    assert_selected_equal(source, tlrc.decode(result.package, scheduler=scheduler).entries)


@pytest.mark.cuda
@CUDA_ONLY
@pytest.mark.parametrize("device,reports", [("cpu", False), ("cpu", True), ("cuda", True)])
def test_none_preserves_bytes_and_ignores_unused_codec_options(device, reports):
    source = make_mixed_bit_tensors(device)
    expected = {name: tensor.clone() for name, tensor in source.items()}
    codec = make_codec(tlrc.CodecAlgorithm.ANS)
    codec.chunk_size = 0  # Invalid for compression; NONE must not invoke a codec.
    result = tlrc.encode(source, codec=codec,
        compression_mode=tlrc.CompressionMode.NONE, output_location=device, generate_report=reports)
    if reports:
        assert result.report.batch_planner.task_count == 0
    else:
        assert result.report is None
    assert result.package.meta.sm_payload_bytes == 0
    for desc in result.package.meta.tensors:
        stored = result.package.exp_payload[desc.exp_payload_offset:desc.exp_payload_offset + desc.exp_stored_bytes]
        expected_bytes = expected[desc.name].reshape(-1).view(torch.uint8)
        assert torch.equal(stored, expected_bytes)
    for tensor in source.values():
        tensor.zero_()  # The package must own an independent copy.
    outputs = {name: torch.empty_like(tensor) for name, tensor in source.items()}
    restored = tlrc.decode(result.package, outputs=outputs)
    assert_selected_equal(expected, restored.entries)


@pytest.mark.cuda
@CUDA_ONLY
@pytest.mark.parametrize("mode", ["none", "direct"])
@pytest.mark.parametrize("reuse", [0, 1])
def test_raw_modes_preserve_offsets_and_storage_span(mode, reuse):
    base = make_bit_tensor(torch.float16, 257, "cuda")
    source = {"contiguous": base[3:36], "strided": base[1:82:2]}
    scheduler = make_scheduler(reuse=reuse)
    compressed = tlrc.encode(source, scheduler=scheduler,
        codec=make_codec(tlrc.CodecAlgorithm.ANS), compression_mode=mode)
    for descriptor in compressed.package.meta.tensors:
        tensor = source[descriptor.name]
        expected_bytes = (tensor.numel() * tensor.element_size() if tensor.is_contiguous()
                          else descriptor.source_storage_byte_size)
        assert descriptor.exp_logical_bytes == expected_bytes
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda") for name, tensor in source.items()}
    restored = tlrc.decode(compressed.package, scheduler=scheduler, outputs=outputs)
    for entry in restored.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()
    assert_selected_equal(source, restored.entries)
    bad_output = torch.empty(257, dtype=torch.float16, device="cuda").as_strided((41,), (2,), 0)
    with pytest.raises(ValueError):
        tlrc.decode(compressed.package, scheduler=scheduler,
                                     outputs={**outputs, "strided": bad_output})


@pytest.mark.parametrize("bad_mode,error", [("invalid", ValueError), (7, TypeError), (None, TypeError)])
def test_invalid_compression_mode_is_rejected_by_python(bad_mode, error):
    with pytest.raises(error, match="compression_mode"):
        tlrc.encode({}, compression_mode=bad_mode)


@pytest.mark.cuda
@CUDA_ONLY
def test_direct_mixed_alignment_with_reused_outputs():
    base = make_bit_tensor(torch.float16, 193, "cuda")
    source = {"aligned": base[:64], "offset": base[1:65], "tail": base[3:68]}
    scheduler = make_scheduler()
    package = tlrc.encode(
        source, compression_mode="direct", scheduler=scheduler).package
    outputs = {name: allocate_reuse_tensor_like(tensor, "cuda") for name, tensor in source.items()}
    result = tlrc.decode(package, scheduler=scheduler, outputs=outputs)
    assert_selected_equal(source, result.entries)
    for entry in result.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()
