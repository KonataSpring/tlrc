"""Output ownership, bounded HOST restore, and direct HOST assembly contracts."""
import pytest
import torch

import bftc
from test_utils import assert_selected_equal, make_scheduler, make_tail_bit_tensors

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("reports", [False, True])
def test_host_package_is_assembled_without_gpu_gather(mode, reports):
    source = {f"t{i}": torch.arange(1025 + i, dtype=torch.float32) for i in range(4)}
    result = bftc.tensors_split_compress(source, compression_mode=mode,
        output_location="cpu", generate_report=reports)
    assert result.package.exp_payload.device.type == "cpu"
    assert result.package.sm_payload.device.type == "cpu"
    if reports:
        assert result.report.batch_planner.assembly_device_copy_bytes == 0
        assert result.report.batch_planner.assembly_required_additional_bytes == 0
    # Persisted metadata remains authoritative after discarding runtime objects.
    meta = bftc.serialize_compression_package_meta_binary(result.package.meta)
    result.package.meta = bftc.deserialize_compression_package_meta_binary(meta)
    restored = bftc.tensors_decompress_merge(result.package)
    assert_selected_equal(source, restored.entries)


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("reports", [False, True])
def test_cpu_restore_output_is_bounded_by_batch(mode, reports):
    source = {f"t{i}": torch.arange(131073, dtype=torch.float32) + i for i in range(6)}
    package = bftc.tensors_split_compress(source, compression_mode=mode).package
    outputs = {name: torch.empty_like(value) for name, value in source.items()}
    scheduler = make_scheduler(execution=bftc.ExecutionMode.SEQUENTIAL, reuse=0)
    result = bftc.tensors_decompress_merge(package, outputs=outputs,
        scheduler=scheduler, generate_report=reports)
    assert_selected_equal(source, result.entries)
    if reports:
        assert result.report.batch_planner.executed_batch_count == len(source)
        # Async retirement can briefly overlap, but must not stage the whole set.
        assert 0 < result.report.batch_planner.output_staging_peak_bytes < sum(
            value.numel() * value.element_size() for value in source.values())
    for entry in result.entries:
        assert entry.tensor.data_ptr() == outputs[entry.name].data_ptr()


@pytest.mark.parametrize("mode", ["exp", "sm", "both"])
@pytest.mark.parametrize("layout", ["offset", "strided", "transpose", "scalar"])
def test_host_restore_preserves_unwritten_storage(mode, layout):
    backing = torch.arange(128, dtype=torch.float32)
    target_backing = torch.full((128,), -1234.0, dtype=torch.float32)
    if layout == "offset":
        source, target = backing[3:36], target_backing[3:36]
    elif layout == "strided":
        source, target = backing[3:70:2], target_backing[3:70:2]
    elif layout == "transpose":
        source = backing[3:35].view(4, 8).t()
        target = target_backing[3:35].view(4, 8).t()
    else:
        source, target = backing[3], target_backing[3]
    expected = target_backing.clone()
    expected_view = expected.as_strided(target.shape, target.stride(), target.storage_offset())
    expected_view.copy_(source)
    package = bftc.tensors_split_compress({"x": source}, compression_mode=mode).package
    bftc.tensors_decompress_merge(package, outputs={"x": target}, generate_report=False)
    assert torch.equal(target_backing.view(torch.uint8), expected.view(torch.uint8))


def test_payload_padding_is_zero_after_gather():
    source = make_tail_bit_tensors()
    scheduler = make_scheduler(execution=bftc.ExecutionMode.MULTI_STREAM)
    codec = bftc.CodecOptions()
    codec.algorithm = bftc.CodecAlgorithm.SNAPPY
    codec.chunk_size = 32  # Exercise internal subchunk padding as well as section gaps.
    package = bftc.tensors_split_compress(
        source, codec=codec, compression_mode="both", scheduler=scheduler).package
    internal_padding_bytes = 0
    for field in ("exp", "sm"):
        payload = getattr(package, f"{field}_payload").cpu()
        end = 0
        for desc in package.meta.tensors:
            begin = getattr(desc, f"{field}_payload_offset")
            size = getattr(desc, f"{field}_stored_bytes")
            if not size:
                continue
            assert torch.count_nonzero(payload[end:begin]).item() == 0
            end = begin + size
            chunks = list(getattr(desc, f"{field}_low_level_subchunk_compressed_sizes"))
            assert chunks
            cursor = (4 + 4 * len(chunks) + 7) // 8 * 8
            assert torch.count_nonzero(payload[begin:begin + cursor]).item() == 0
            for chunk in chunks:
                aligned = (cursor + 7) // 8 * 8
                assert torch.count_nonzero(payload[begin + cursor:begin + aligned]).item() == 0
                internal_padding_bytes += aligned - cursor
                cursor = aligned + chunk
            assert cursor == size
    assert internal_padding_bytes > 0  # Ensure the padding checks actually execute.
    assert_selected_equal(source, bftc.tensors_decompress_merge(package, scheduler=scheduler).entries)
