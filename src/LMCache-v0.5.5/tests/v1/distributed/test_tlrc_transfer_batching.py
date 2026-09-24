# SPDX-License-Identifier: Apache-2.0
"""Real paged CUDA transfers; boundary doubles isolate batching and slot order."""
from types import SimpleNamespace

import pytest
import torch

from lmcache import device_ops, lmcache_native
from lmcache.utils import EngineType
from lmcache.v1.memory_management import MemoryObjMetadata, TensorMemoryObj
from lmcache.v1.platform.cuda.cache_context import GPUCacheContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer

pytestmark = pytest.mark.cuda


class LocalTensor:
    def __init__(self, tensor):
        self.tensor = tensor

    def to_tensor(self):
        return self.tensor

    def close(self):
        pass  # Test owns the engine tensors; there is no IPC mapping.


@pytest.fixture
def cache():
    count, blocks_per_key = 19, 2
    layers = [
        torch.arange(2 * count * blocks_per_key * 16 * 32, device="cuda")
        .reshape(2, count * blocks_per_key, 16, 1, 32).remainder(127).to(dtype)
        for dtype in (torch.bfloat16, torch.bfloat16, torch.float16)
    ]
    context = GPUCacheContext(
        [LocalTensor(t) for t in layers], lmcache_tokens_per_chunk=32,
        layout_hints={"kv_layout": "NHD"}, engine_type=EngineType.VLLM,
    )
    context.stream.wait_stream(torch.cuda.current_stream())
    group_ids = context.kv_layer_groups_manager.object_groups[0].kernel_group_indices
    ids = torch.arange(count * blocks_per_key - 1, -1, -1, device="cuda")
    context.stream.wait_stream(torch.cuda.current_stream())
    yield SimpleNamespace(ctx=context, layers=layers, ids=[ids for _ in group_ids],
                          groups=group_ids, count=count, blocks=blocks_per_key)
    context.close()


def spy_transfers(monkeypatch):
    calls = []
    original = device_ops.multi_layer_block_kv_transfer

    def run(*args, **kwargs):
        calls.append((len(args[1]), args[2], args[4], args[-1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(device_ops, "multi_layer_block_kv_transfer", run)
    return calls


@pytest.mark.parametrize("gaps", [False, True])
def test_store_gathers_whole_contiguous_runs(cache, monkeypatch, gaps):
    c = cache
    excluded = {2, 6, 12} if gaps else set()
    existing = {8} if gaps else set()
    batches = []
    snapshots = {}
    calls = spy_transfers(monkeypatch)

    def encode(items, layout, *, external_stream):
        assert external_stream == c.ctx.stream.cuda_stream
        batches.append([key for key, _ in items])
        for key, groups in items:
            snapshots[key] = [t.clone() for t in groups]
        return [(key, 1) for key, _ in items]

    manager = SimpleNamespace(
        store_compress_batch_chunks=16, tlrc_batch_bytes=128 << 20,
        should_store_gpu_staging=lambda key: key not in existing,
        store_compressed_gpu_staging_batch=encode,
        record_tlrc_store_gather=lambda **kwargs: None,
    )
    host = SimpleNamespace(_ctx=SimpleNamespace(storage_manager=manager, chunk_size=32))
    successful = []
    with torch.cuda.stream(c.ctx.stream):
        count, _ = transfer.LMCacheDrivenTransferModule._store_tlrc_gpu_staging(
            host, c.ctx, c.ids, [list(range(c.count))], 1, successful,
            [[i in excluded for i in range(c.count)]],
        )
    c.ctx.stream.synchronize()
    expected = [i for i in range(c.count) if i not in excluded | existing]
    assert successful == expected and count == len(expected)
    assert [key for batch in batches for key in batch] == expected
    assert all(len(batch) <= 16 for batch in batches)
    assert all(1 <= n <= 4 and direction == lmcache_native.TransferDirection.D2H
               for n, _, direction, _ in calls)
    if not gaps:
        assert len(calls) == 5 * len(c.groups)  # 19 keys: 4+4+4+4+3.
    assert all(ids.untyped_storage().data_ptr() == c.ids[0].untyped_storage().data_ptr()
               for _, ids, _, _ in calls)  # Slices, not concatenated index uploads.
    for key, groups in snapshots.items():
        ids = c.ids[0][key * c.blocks:(key + 1) * c.blocks]
        for kg, actual in zip(c.groups, groups, strict=True):
            info = c.ctx.kv_layer_groups_manager.kernel_groups[kg]
            reference = torch.stack(
                [c.layers[layer][:, ids].reshape(2, 32, 32)
                 for layer in info.layer_indices], dim=1,
            )
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))


@pytest.mark.parametrize("skip_tokens", [0, 5 * 32 + 16])
@pytest.mark.parametrize("mixed_raw", [False, True])
@pytest.mark.parametrize("retained_window", [False, True])
def test_restore_codec_batch_is_independent_of_scatter_width(
    cache, monkeypatch, skip_tokens, mixed_raw, retained_window
):
    c = cache
    c.ctx.configure_tlrc_staging(16, 128 << 20)
    base = c.ctx.get_tlrc_object_group_buffer(0, 0)
    objects = []
    for key in range(c.count):
        # Concatenate differently typed kernel groups on CPU in their true layout.
        raw = torch.empty(base.numel(), dtype=torch.uint8, pin_memory=True)
        offset = 0
        for kg in c.groups:
            template = c.ctx.get_tlrc_kernel_group_buffer(0, kg)
            value = torch.full(template.shape, key + 1, dtype=template.dtype)
            bits = value.view(torch.uint8).reshape(-1)
            raw[offset:offset + bits.numel()].copy_(bits)
            offset += bits.numel()
        meta = MemoryObjMetadata(raw.shape, raw.dtype, raw.data_ptr(), raw.numel(), 1)
        objects.append(TensorMemoryObj(raw, meta, None))
    identities = {id(obj): i for i, obj in enumerate(objects)}
    if retained_window:
        monkeypatch.setattr(c.ctx.kv_layer_groups_manager, "get_attn_desc", lambda:
                            SimpleNamespace(is_full_attention=lambda _: False,
                                            num_chunks_in_sw={0: 7}))
        objects[:12] = [None] * 12  # Same omitted-prefix contract as MP retrieve.
    callbacks = []
    calls = spy_transfers(monkeypatch)

    def restore(objs, groups):
        callbacks.append(len(objs))
        mask = []
        for obj, tensors in zip(objs, groups, strict=True):
            key = identities[id(obj)]
            handled = not mixed_raw or key % 2 == 0
            mask.append(handled)
            if handled:
                for tensor in tensors:
                    tensor.fill_(key + 1)
        return mask

    with torch.cuda.stream(c.ctx.stream):
        for layer in c.layers:
            layer.fill_(-1)
        transfer.transfer_kv_per_object_group(
            c.ctx, c.ids, objects, object_group_id=0, batch_size=16,
            skip_first_n_tokens=skip_tokens,
            direction=lmcache_native.TransferDirection.H2D,
            transfer_key="batching-test", restore_batch_callback=restore,
        )
    c.ctx.stream.synchronize()
    expected_batches = [7] if retained_window else [16, 3] if not skip_tokens else [14]
    assert callbacks == expected_batches
    assert all(n <= 4 for n, _, _, _ in calls)
    for key in range(c.count):
        for block in range(c.blocks):
            physical = c.ids[0][key * c.blocks + block].item()
            untouched = (
                (retained_window and key < 12) or key * 32 + block * 16 < skip_tokens
            )
            value = -1 if untouched else key + 1
            for layer in c.layers:
                assert torch.all(layer[:, physical] == value)


def test_staging_budget_and_shared_allocation(cache):
    ctx = cache.ctx
    slot_bytes = ctx.get_temp_object_group_buffer(0, 0).numel()
    assert ctx.configure_tlrc_staging(16, slot_bytes * 3) == 3
    ptr = ctx.get_tlrc_object_group_buffer(0, 0).data_ptr()
    assert ctx.configure_tlrc_staging(16, slot_bytes * 3) == 3
    assert ctx.get_tlrc_object_group_buffer(0, 0).data_ptr() == ptr
    assert ctx.tlrc_staging_bytes == slot_bytes * 3
    assert not hasattr(ctx, "configure_store_compress_staging")
    with pytest.raises(ValueError, match="another budget"):
        ctx.configure_tlrc_staging(8, slot_bytes * 3)


def test_oversized_key_uses_one_whole_slot(cache):
    ctx = cache.ctx
    slot_bytes = ctx.get_temp_object_group_buffer(0, 0).numel()
    assert ctx.configure_tlrc_staging(16, 1) == 1
    assert ctx.tlrc_staging_bytes == slot_bytes


@pytest.mark.parametrize("keys,budget", [(0, 1), (1, 0), (-1, 128)])
def test_invalid_staging_budget_rejected_before_allocation(cache, keys, budget):
    with pytest.raises(ValueError, match="positive"):
        cache.ctx.configure_tlrc_staging(keys, budget)
    assert cache.ctx.tlrc_staging_bytes == 0


def test_staging_allocation_failure_can_retry(cache, monkeypatch):
    from lmcache.v1.platform.cuda import cache_context

    def fail(**kwargs):
        raise torch.OutOfMemoryError("controlled staging allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(cache_context, "_TempGPUBuffer", fail)
        with pytest.raises(torch.OutOfMemoryError, match="controlled"):
            cache.ctx.configure_tlrc_staging(16, 128 << 20)
    assert cache.ctx.tlrc_staging_bytes == cache.ctx.tlrc_staging_capacity == 0
    assert cache.ctx.configure_tlrc_staging(16, 128 << 20) == 16


def test_restore_failure_does_not_scatter_current_batch(cache, monkeypatch):
    c = cache
    c.ctx.configure_tlrc_staging(16, 128 << 20)
    calls = spy_transfers(monkeypatch)

    def fail(objs, groups):
        groups[0][0].fill_(9)
        raise RuntimeError("controlled restore failure")

    with (
        torch.cuda.stream(c.ctx.stream),
        pytest.raises(RuntimeError, match="controlled"),
    ):
        transfer.transfer_kv_per_object_group(
            c.ctx, c.ids, [object()] * c.count, object_group_id=0, batch_size=16,
            skip_first_n_tokens=0, direction=lmcache_native.TransferDirection.H2D,
            transfer_key="failure-test", restore_batch_callback=fail,
        )
    c.ctx.stream.synchronize()
    assert not calls
