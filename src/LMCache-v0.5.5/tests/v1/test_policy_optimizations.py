# SPDX-License-Identifier: Apache-2.0
"""Contracts for native flows and optional project integration optimizations."""

# Standard
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchMode
from lmcache.v1.distributed.config import parse_args, validate_storage_manager_config
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.tlrc import StoreBatchState, TlrcBridge
from lmcache.v1.memory_management import TensorMemoryObj


HOST_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]


@pytest.mark.parametrize(
    "flag,expected",
    [([], False), (["--policy-optimizations"], True),
     (["--no-policy-optimizations"], False)],
)
def test_host_switch_is_explicit_and_codec_independent(flag, expected):
    for codec in [[], ["--tlrc-mode", '{"algorithm":"ans"}']]:
        config = parse_args(HOST_ARGS + flag + codec)
        assert config.policy_optimizations is expected
        assert config.prefetch_policy == "default"


def test_programmatic_switch_rejects_non_boolean():
    config = parse_args(HOST_ARGS)
    for value in ["false", 0, 1, None]:
        config.policy_optimizations = value
        with pytest.raises(ValueError, match="boolean"):
            validate_storage_manager_config(config)


@pytest.mark.parametrize("enabled", [False, True])
def test_storage_manager_only_wires_demand_recovery_when_enabled(enabled):
    import lmcache.v1.distributed.storage_manager as module

    config = parse_args(HOST_ARGS + (["--policy-optimizations"] if enabled else []))
    with ExitStack() as stack:
        mocks = {name: stack.enter_context(patch.object(module, name)) for name in (
            "L1Manager", "L1EvictionController", "L2EvictionController",
            "StoreController", "PrefetchController", "register_gauge",
        )}
        stack.enter_context(patch.object(module.PeriodicEventNotifier, "create"))
        manager = StorageManager(config)
        assert manager.policy_optimizations is enabled
        received = mocks["PrefetchController"].call_args.kwargs["eviction_controller"]
        expected = mocks["L1EvictionController"].return_value if enabled else None
        assert received is expected


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_oom_fallback_only_tries_recovery_in_ablation(enabled, compressed):
    key = ObjectKey(b"x" * 32, "model", 0)
    controller = PrefetchController.__new__(PrefetchController)
    controller._policy_optimizations = enabled
    controller._object_codec = object() if compressed else None
    recovery = Mock()
    recovery.recover_write_reservation.return_value = None
    controller._eviction_controller = recovery if enabled else None
    controller._allocation_retries = controller._allocation_retry_successes = 0
    controller._policy = Mock()
    controller._policy.select_l1_retentions.return_value = [False]
    controller._l1_manager = Mock()
    rejected = {key: (L1Error.OUT_OF_MEMORY, None)}
    controller._l1_manager.reserve_write.return_value = rejected
    controller._l1_manager.reserve_write_bytes.return_value = rejected
    controller._event_bus = Mock()
    request = SimpleNamespace(
        request_id=1, mode=PrefetchMode.LOOKUP,
        group_layout_descs={
            0: MemoryLayoutDesc([torch.Size([16])], [torch.uint8])
        },
        load_object_sizes={key: 16}, write_reserved_keys=[], write_reserved_objs={},
    )
    assert controller._reserve_load_buffers(request, [key]) == set()
    assert recovery.recover_write_reservation.call_count == int(enabled)
    assert controller._allocation_retries == int(enabled)
    assert request.write_reserved_objs == {}


@pytest.mark.parametrize("enabled", [False, True])
def test_codec_capacity_stop_is_an_ablation_not_default(enabled):
    factory = Mock()
    codec = factory.create_tlrc_blob_codec.return_value
    codec.encode.return_value = SimpleNamespace(numel=lambda: 16)
    with patch("lmcache.v1.distributed.tlrc.import_module", return_value=factory):
        bridge = TlrcBridge({}, policy_optimizations=enabled)
    key = ObjectKey(b"x" * 32, "model", 0)
    manager = Mock()
    manager.reserve_write_results.return_value = {key: (L1Error.OUT_OF_MEMORY, None)}
    manager.is_new_write_candidate.return_value = True
    batch = StoreBatchState(reservations={})
    assert bridge.store([], key, manager, SimpleNamespace(cuda_stream=0), batch) is None
    assert bridge.should_encode(key, manager, batch) is (not enabled)


@pytest.mark.parametrize("enabled", [False, True])
def test_codec_existing_key_precheck_is_optional(enabled):
    factory = Mock()
    with patch("lmcache.v1.distributed.tlrc.import_module", return_value=factory):
        bridge = TlrcBridge({}, policy_optimizations=enabled)
    factory.create_tlrc_blob_codec.assert_called_once_with(
        {}, policy_optimizations=enabled)
    key = ObjectKey(b"x" * 32, "model", 0)
    manager = Mock()
    manager.is_new_write_candidate.return_value = False
    batch = StoreBatchState(reservations={})
    assert bridge.should_encode(key, manager, batch) is (not enabled)
    assert manager.is_new_write_candidate.call_count == int(enabled)
    assert batch.skipped_existing == int(enabled)


@pytest.mark.parametrize("enabled", [False, True])
def test_codec_inspection_is_required_but_metadata_cache_is_optional(enabled):
    factory = Mock()
    codec = factory.create_tlrc_blob_codec.return_value
    with patch("lmcache.v1.distributed.tlrc.import_module", return_value=factory):
        bridge = TlrcBridge({}, policy_optimizations=enabled)
    obj = Mock(spec=TensorMemoryObj)
    obj.raw_data = torch.zeros(32, dtype=torch.uint8)
    obj.get_size.return_value = 16
    obj.is_valid.return_value = True
    for _ in range(2):
        bridge.validate_stored(obj)
    if enabled:
        assert obj.inspect_cached.call_count == 2
        codec.inspect.assert_not_called()
    else:
        obj.inspect_cached.assert_not_called()
        assert codec.inspect.call_count == 2
        assert codec.inspect.call_args.args[0].numel() == 16


@pytest.mark.parametrize("enabled", [False, True])
def test_vllm_lookup_scope_switch(enabled):
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
    from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestState
    from vllm.v1.request import RequestStatus

    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector._policy_optimizations = enabled
    connector._hit_alignment_tokens = 16
    tokens = list(range(1280))
    tracker = SimpleNamespace(
        state=LMCacheMPRequestState.PREFETCHING,
        num_lmcache_hit_tokens=0, num_vllm_hit_tokens=0,
        cache_salt="", request_configs=None, get_token_ids=lambda: tokens,
        increase_num_stored_tokens=Mock(),
    )
    connector._get_or_create_request_tracker = lambda _: tracker
    connector.scheduler_adapter = SimpleNamespace(
        lmcache_tokens_per_chunk=256, maybe_submit_lookup_request=Mock(),
        check_lookup_result=lambda _: 1024,
        lookup_start=lambda _: 768 if enabled else 0,
    )
    req = SimpleNamespace(
        request_id="r", status=RequestStatus.WAITING,
        num_computed_tokens=0, all_token_ids=tokens,
    )
    assert connector.get_num_new_matched_tokens(req, 780) == (244, True)
    call = connector.scheduler_adapter.maybe_submit_lookup_request.call_args
    assert call.kwargs["start"] == (768 if enabled else 0)
    assert tracker.increase_num_stored_tokens.call_count == int(not enabled)


@pytest.mark.parametrize(
    "enabled,eager,expected", [(False, True, 1), (False, False, 0), (True, True, 0)]
)
def test_native_eager_lookup_is_preserved(enabled, eager, expected):
    from lmcache.integration.vllm.lmcache_mp_connector import (
        KVConnectorRole,
        LMCacheMPConnector,
    )

    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector._role = KVConnectorRole.SCHEDULER
    connector._policy_optimizations = enabled
    connector._eager_prefetch = eager
    connector.scheduler_adapter = SimpleNamespace(maybe_submit_lookup_request=Mock())
    connector._get_or_create_request_tracker = lambda _: SimpleNamespace(
        get_token_ids=lambda: [1] * 1024, cache_salt="", request_configs=None
    )
    connector.on_new_request(SimpleNamespace(request_id="r", resumable=False))
    assert connector.scheduler_adapter.maybe_submit_lookup_request.call_count == expected
