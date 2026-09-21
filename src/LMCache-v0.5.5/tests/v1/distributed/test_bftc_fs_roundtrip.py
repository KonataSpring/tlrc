# SPDX-License-Identifier: Apache-2.0
"""Real CUDA codec + pinned L1 + filesystem L2, with an L1 eviction between reads."""
import time

import pytest
import torch

from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchRequestSpec
from lmcache.v1.distributed.config import (
    BftcModeConfig, EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager

pytestmark = pytest.mark.cuda


def wait_for(fn, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(0.01)
    pytest.fail("timed out waiting for real storage completion")


@pytest.mark.parametrize("mode", [None, "exp", "sm", "both", "direct"])
def test_fs_hit_after_l1_eviction(tmp_path, mode):
    memory = L1MemoryManagerConfig(size_in_bytes=32 * 1024**2, use_lazy=True,
                                  init_size_in_bytes=16 * 1024**2, align_bytes=4096)
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(memory_config=memory),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig([FSL2AdapterConfig(base_path=str(tmp_path))]),
        bftc_mode=None if mode is None else BftcModeConfig.from_dict({"compression_mode": mode, "gpu": 0}),
    )
    manager = StorageManager(config)
    source = torch.zeros(65536, dtype=torch.bfloat16, device="cuda")
    layout = MemoryLayoutDesc(shapes=[source.shape], dtypes=[source.dtype])
    key = ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(71), model_name="bftc-fs-test", kv_rank=0)
    stream = torch.cuda.Stream()
    try:
        if mode is None:
            objects = manager.reserve_write([key], layout, mode="new")
            objects[key].tensor.copy_(source.cpu())
            manager.finish_write([key])
        else:
            results = manager.store_compressed_gpu_staging_batch(
                [(key, [source])], layout, external_stream=stream.cuda_stream)
            assert results[0][1] is not None
            assert manager.publish_unpublished_writes([key], include_reserved=False) == [key]
        wait_for(lambda: list(tmp_path.rglob("*.data")))

        # Delete only when eligible; wait for the background store to release its pin.
        wait_for(lambda: manager.delete_l1_keys([key], force=False)[0] == 1)

        handle = manager.submit_prefetch_task(PrefetchRequestSpec([key], {0: layout}))
        assert handle.l1_hit_chunks == 0
        ready = wait_for(lambda: manager.query_prefetch_status(handle))
        assert ready.count_leading_ones() == 1
        with manager.read_prefetched_results([key]) as objects:
            assert objects is not None
            if mode is None:
                actual = objects[0].tensor.to("cuda")
            else:
                actual = torch.empty_like(source)
                assert manager.restore_compressed_gpu_staging_batch(
                    objects, [[actual]], external_stream=stream.cuda_stream) == [True]
            assert torch.equal(actual.view(torch.uint8), source.view(torch.uint8))
        manager.finish_read_prefetched([key])
    finally:
        manager.close()
