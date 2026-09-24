# SPDX-License-Identifier: Apache-2.0
"""Real pinned L1 ownership across segmented restore validation and DMA boundaries."""
import time

import pytest
import torch
import tlrc

from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchRequestSpec
from lmcache.v1.distributed.config import (
    TlrcModeConfig, EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager

pytestmark = pytest.mark.cuda


def acquire(manager, keys, layout):
    handle = manager.submit_prefetch_task(PrefetchRequestSpec(keys, {0: layout}))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        ready = manager.query_prefetch_status(handle)
        if ready is not None and ready.count_leading_ones() == len(keys):
            return
        time.sleep(0.01)
    pytest.fail("L1 prefetch did not complete")


@pytest.mark.parametrize("reports", [False, True])
def test_restore_validation_failure_unlocks_once_and_can_retry(monkeypatch, reports):
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(
            size_in_bytes=16 << 20, use_lazy=True, init_size_in_bytes=8 << 20)),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        tlrc_mode=TlrcModeConfig.from_dict({"gpu": 0, "generate_report": reports}),
    )
    manager = StorageManager(config)
    stream = torch.cuda.Stream()
    source = torch.zeros((2, 2, 2, 256, 32), dtype=torch.bfloat16, device="cuda")
    groups = [[source[i]] for i in range(2)]  # Nonzero slot offset for the second key.
    outputs = [[torch.full_like(source[i], -1)] for i in range(2)]
    layout = MemoryLayoutDesc(shapes=[source[0].shape], dtypes=[source.dtype])
    keys = [ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i + 990), model_name="restore-failure", kv_rank=0)
            for i in range(2)]
    injected = []
    unlocks = []
    try:
        stream.wait_stream(torch.cuda.current_stream())
        results = manager.store_compressed_gpu_staging_batch(
            list(zip(keys, groups)), layout, external_stream=stream.cuda_stream)
        assert all(size is not None for _, size in results)
        assert manager.publish_unpublished_writes(keys, include_reserved=False) == keys
        acquire(manager, keys, layout)

        def reject_segments(*args, **kwargs):
            # No adapter-owned upload precedes the public core call. Partial
            # native upload cleanup is exercised by test_input_prefetch.cpp.
            package = args[0]
            assert package.exp_segments and package.sm_segments
            assert all(not part.buffer.is_cuda for part in package.exp_segments + package.sm_segments)
            injected.append(True)
            raise RuntimeError("controlled failure at segmented core boundary")

        original_finish = manager._l1_manager.finish_read

        def finish_after_completion(keys_to_finish):
            assert injected
            unlocks.append(list(keys_to_finish))
            return original_finish(keys_to_finish)

        with monkeypatch.context() as patch:
            patch.setattr(manager._l1_manager, "finish_read", finish_after_completion)
            patch.setattr(tlrc, "decode", reject_segments)
            with pytest.raises(RuntimeError, match="controlled failure"):
                with manager.read_prefetched_results(keys) as objects:
                    assert objects is not None
                    manager.restore_compressed_gpu_staging_batch(
                        objects, outputs, external_stream=stream.cuda_stream)
        assert unlocks == [keys]
        for group in outputs:
            assert torch.all(group[0] == -1)

        acquire(manager, keys, layout)
        with manager.read_prefetched_results(keys) as objects:
            assert manager.restore_compressed_gpu_staging_batch(
                objects, outputs, external_stream=stream.cuda_stream) == [True, True]
        manager.finish_read_prefetched(keys)
        for expected, actual in zip(groups, outputs):
            assert torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
    finally:
        stream.synchronize()
        manager.close()


def test_blob_crossing_lazy_pinned_registration_boundary():
    """A real L1 blob straddles two separately registered 64 MiB regions."""
    from lmcache.v1.distributed.error import L1Error
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 << 20, use_lazy=True, init_size_in_bytes=64 << 20)),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        tlrc_mode=TlrcModeConfig.from_dict({"gpu": 0, "generate_report": True}),
    )
    manager = StorageManager(config)
    padding = []
    stream = torch.cuda.Stream()
    try:
        error, padding = manager._l1_manager.allocate_untracked(
            MemoryLayoutDesc(shapes=[torch.Size([63 << 20])], dtypes=[torch.uint8]), 1)
        assert error == L1Error.SUCCESS
        source = torch.zeros((2, 4, 256, 1024), dtype=torch.bfloat16, device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        layout = MemoryLayoutDesc(shapes=[source.shape], dtypes=[source.dtype])
        key = ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(8080), model_name="pin-boundary", kv_rank=0)
        # The expansion worker registers the second region independently.
        time.sleep(0.2)
        results = manager.store_compressed_gpu_staging_batch([(key, [source])], layout,
                                                            external_stream=stream.cuda_stream)
        assert results[0][1] is not None
        manager.publish_unpublished_writes([key], include_reserved=False)
        acquire(manager, [key], layout)
        with manager.read_prefetched_results([key]) as objects:
            offset, granularity = objects[0].host_transfer_spec()
            assert offset == 63 << 20 and granularity == 64 << 20
            actual = torch.empty_like(source)
            manager.restore_compressed_gpu_staging_batch(objects, [[actual]], external_stream=stream.cuda_stream)
        manager.finish_read_prefetched([key])
        assert torch.equal(actual.view(torch.uint8), source.view(torch.uint8))
        metrics = manager.report_status()["tlrc_controller"]["metrics"]
        assert metrics["store_adapter_d2h_calls_sum"] == 0
        assert metrics["store_core_output_d2h_calls_sum"] == 3
        assert metrics["retrieve_adapter_h2d_calls_sum"] == 0
        assert metrics["retrieve_core_input_h2d_calls_sum"] == 3
        assert metrics["store_core_output_d2h_bytes_sum"] == metrics["retrieve_core_input_h2d_bytes_sum"]
    finally:
        stream.synchronize()
        if padding:
            manager._l1_manager.free_untracked(padding)
        manager.close()
