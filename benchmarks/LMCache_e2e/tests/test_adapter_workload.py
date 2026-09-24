"""Synthetic engine envelope; real LMCache paged kernels, allocator and codec."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_adapter import SyntheticPagedKV, iteration
from lmcache.v1.distributed.config import (
    TlrcModeConfig, EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
@pytest.mark.parametrize("reports", [False, True])
@pytest.mark.parametrize("keys", [4, 16])
def test_mixed_paged_groups_and_offset_slots(mode, reports, keys):
    engine = SyntheticPagedKV("mixed_groups", keys, "skewed")
    manager = None
    try:
        manager = StorageManager(StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(
                size_in_bytes=32 << 20, use_lazy=True, init_size_in_bytes=16 << 20)),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            tlrc_mode=TlrcModeConfig.from_dict({"compression_mode": mode, "gpu": 0,
                                               "generate_report": reports}),
        ))
        assert len(engine.groups[0]) == 2
        assert engine.groups[1][0].storage_offset() > 0
        row = iteration(manager, engine, 1, 1)
        assert row["verified"] and row["admitted_keys"] == keys
        row = iteration(manager, engine, 2)
        assert row["verified"] and row["status"] == "ok"
        assert row["restore_batch"] == engine.context.tlrc_staging_capacity == keys
        if reports:
            assert row["store_adapter_d2h_calls_sum"] == 0
            assert row["store_core_assembly_device_copy_bytes_sum"] == 0
            assert row["store_adapter_device_payload_bytes_max"] == 0
            assert row["store_core_output_d2h_calls_sum"] > 0
            assert row["retrieve_adapter_h2d_bytes_sum"] == 0
            assert row["retrieve_adapter_device_payload_bytes_max"] == 0
            assert 0 < row["store_core_output_d2h_bytes_sum"] + row["store_adapter_prefix_bytes_sum"] <= row["serialized_blob_bytes"]
            assert 0 < row["retrieve_core_input_h2d_bytes_sum"] <= row["serialized_blob_bytes"]
        else:
            assert not any("adapter_" in key for key in row)
    finally:
        if manager is not None:
            manager.close()
        engine.close()
