# SPDX-License-Identifier: Apache-2.0
"""Allocation policy changes never relax byte-object ownership or rollback."""

# Standard
import threading
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import L1Manager
from lmcache.v1.distributed.memory_manager.l1_memory_manager import L1MemoryManager
from lmcache.v1.distributed.storage_controllers.store_controller import StoreListener


def _manager() -> L1Manager:
    manager = object.__new__(L1Manager)
    manager._lock = threading.Lock()
    manager._objects = {}
    manager._registered_listeners = []
    manager._event_bus = MagicMock()
    manager._read_ttl_seconds = 300
    manager._write_ttl_seconds = 600
    manager._memory_manager = object.__new__(L1MemoryManager)
    manager._memory_manager.allocate = MagicMock()
    manager._memory_manager.allocate_bytes = MagicMock()
    manager._memory_manager.free = MagicMock()
    return manager


@pytest.mark.parametrize("enabled", [False, True])
def test_variable_size_reservation_selects_allocation_policy(enabled: bool) -> None:
    manager = _manager()
    first, second = MagicMock(), MagicMock()
    manager._memory_manager.allocate.side_effect = [
        (L1Error.SUCCESS, [first]), (L1Error.SUCCESS, [second])
    ]
    manager._memory_manager.allocate_bytes.return_value = (
        L1Error.SUCCESS, [first, second]
    )

    results = manager.reserve_write_bytes(
        ["a", "b"], [False, True], [13, 29], policy_optimizations=enabled
    )

    assert results == {"a": (L1Error.SUCCESS, first), "b": (L1Error.SUCCESS, second)}
    assert manager._objects["b"].is_temporary
    manager._memory_manager.free.assert_not_called()
    if enabled:
        manager._memory_manager.allocate.assert_not_called()
        manager._memory_manager.allocate_bytes.assert_called_once_with([13, 29])
    else:
        manager._memory_manager.allocate_bytes.assert_not_called()
        calls = manager._memory_manager.allocate.call_args_list
        assert [call.args[0].shapes for call in calls] == [
            [torch.Size([13])], [torch.Size([29])]
        ]
        assert all(call.args[0].dtypes == [torch.uint8] for call in calls)
        assert all(call.args[1] == 1 for call in calls)


@pytest.mark.parametrize("failure", ["oom", "exception"])
def test_native_variable_size_reservation_rolls_back_before_publication(
    failure: str,
) -> None:
    manager = _manager()
    first = MagicMock()
    failed_result = (
        (L1Error.OUT_OF_MEMORY, []) if failure == "oom" else RuntimeError("allocate")
    )
    manager._memory_manager.allocate.side_effect = [
        (L1Error.SUCCESS, [first]), failed_result
    ]

    if failure == "oom":
        result = manager.reserve_write_bytes(["a", "b"], [False, False], [13, 29])
        assert result == {
            "a": (L1Error.OUT_OF_MEMORY, None), "b": (L1Error.OUT_OF_MEMORY, None)
        }
    else:
        with pytest.raises(RuntimeError, match="allocate"):
            manager.reserve_write_bytes(["a", "b"], [False, False], [13, 29])
    manager._memory_manager.free.assert_called_once_with([first])
    assert manager._objects == {}
    manager._event_bus.publish.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_invalid_byte_size_is_rejected_before_either_allocator(enabled: bool) -> None:
    manager = _manager()
    with pytest.raises(ValueError, match="positive integers"):
        manager.reserve_write_bytes(
            ["a", "b"], [False, False], [13, 0], policy_optimizations=enabled
        )
    manager._memory_manager.allocate.assert_not_called()
    manager._memory_manager.allocate_bytes.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_dispatch_tracking_is_only_needed_for_demand_recovery(enabled: bool) -> None:
    listener = object.__new__(StoreListener)
    listener._policy_optimizations = enabled
    listener._pending_keys = ["a", "b"]
    listener._dispatching_keys = set()
    listener._lock = threading.Lock()

    assert listener.pop_pending_keys() == ["a", "b"]
    assert listener.pending_count() == (2 if enabled else 0)
    assert listener.protected_keys() == ({"a", "b"} if enabled else set())
    listener.finish_dispatch()
    assert listener.pending_count() == 0
