"""The codec consumes and produces GPU data; its host owns payload transport."""
import pytest
import torch
import tlrc

from tlrc.integrations.lmcache.codec import create_tlrc_blob_codec


@pytest.mark.parametrize("options", [
    {"unregistered_option": 1}, {"codec_chunk_size": 0},
    {"compression_mode": "none"}, {"compression_mode": "unregistered"},
])
def test_codec_configuration_domain(options):
    with pytest.raises((ValueError, TypeError)):
        create_tlrc_blob_codec(options)


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true"])
def test_codec_policy_switch_requires_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        create_tlrc_blob_codec(policy_optimizations=value)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("policy_optimizations", [False, True])
def test_device_codec_container_roundtrip(mode, policy_optimizations):
    tensors = [
        torch.randn((2, 33), device="cuda", dtype=torch.bfloat16),
        torch.randn((3, 17), device="cuda", dtype=torch.float32),
    ]
    codec = create_tlrc_blob_codec(
        {"compression_mode": mode}, policy_optimizations=policy_optimizations)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    blob = codec.encode(tensors, external_stream=stream.cuda_stream)
    assert blob.is_cuda and blob.dtype == torch.uint8
    # Transport is deliberately performed by the caller, not the codec.
    host = blob.cpu()
    info = codec.inspect(host)
    targets = [torch.empty_like(t) for t in tensors]
    codec.decode(host.cuda(), info, targets, external_stream=stream.cuda_stream)
    for expected, actual in zip(tensors, targets, strict=True):
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
    with pytest.raises(ValueError):
        codec.inspect(host[:-1])
    with pytest.raises(ValueError):
        codec.inspect(torch.cat((host, torch.zeros(1, dtype=torch.uint8))))


@pytest.mark.cuda
@pytest.mark.parametrize("borrow_payloads", [False, True])
def test_device_package_payload_ownership(borrow_payloads):
    import gc
    from tlrc.integrations.lmcache.package import device_package

    codec = create_tlrc_blob_codec({"compression_mode": "exp"})
    source = torch.randn(4097, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    blob = codec.encode([source], external_stream=stream.cuda_stream)
    info = codec.inspect(blob.cpu())
    package = device_package(blob, info, borrow_payloads=borrow_payloads)
    assert (
        package.exp_payload.data_ptr() == blob.data_ptr() + info.exp_offset
    ) is borrow_payloads
    assert (
        package.sm_payload.data_ptr() == blob.data_ptr() + info.sm_offset
    ) is borrow_payloads
    if not borrow_payloads:
        # Independent payloads must survive mutation of the receive buffer.
        blob.zero_()
    del blob
    gc.collect()
    # The direct native call below may use a different stream from the copies.
    torch.cuda.current_stream().synchronize()
    result = tlrc.decode(package)
    assert torch.equal(result.entries[0].tensor.view(torch.uint8), source.view(torch.uint8))


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_shifted_receive_buffer_preserves_container(mode: str) -> None:
    stream = torch.cuda.Stream()
    tensors = [torch.randn(4097, device="cuda", dtype=torch.bfloat16),
               torch.randn(3073, device="cuda", dtype=torch.float32)]
    outputs = [torch.empty_like(t) for t in tensors]
    stream.wait_stream(torch.cuda.current_stream())
    codec = create_tlrc_blob_codec(
        {"compression_mode": mode}, policy_optimizations=True)
    encoded = codec.encode(tensors, external_stream=stream.cuda_stream)
    host = encoded.cpu()
    info = codec.inspect(host)
    with torch.cuda.stream(stream):
        blob = codec.allocate_decode_buffer(info, tensors[0].device)
        assert blob.is_contiguous() and blob.numel() == info.total_bytes
        if mode == "exp":
            offset = info.sm_offset
        elif mode == "sm":
            offset = info.exp_offset
        else:
            offset = info.exp_offset if info.exp_bytes >= info.sm_bytes else info.sm_offset
        assert (blob.data_ptr() + offset) % info.meta.payload_alignment == 0
        blob.copy_(host, non_blocking=True)
        codec.decode(blob, info, outputs, external_stream=stream.cuda_stream)
        assert torch.equal(blob.cpu(), host)
        for expected, actual in zip(tensors, outputs, strict=True):
            assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
    tlrc.shutdown_workspace_pool()
