# SPDX-License-Identifier: Apache-2.0
"""CPU ownership/publication tests using real host classes and explicit boundary doubles."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import TlrcModeConfig, validate_tlrc_l2_adapter_config
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_compression_blob import CompressedMemoryObj
from lmcache.v1.distributed import l1_compression_controller as controller_module
from lmcache.v1.memory_management import MemoryObjMetadata, TensorMemoryObj


def storage(size=32, physical=64):
    tensor = torch.zeros(physical, dtype=torch.uint8)
    meta = MemoryObjMetadata(torch.Size([size]), torch.uint8, tensor.data_ptr(), physical, 1)
    return TensorMemoryObj(tensor, meta, None)


RAW = MemoryLayoutDesc(shapes=[torch.Size([128])], dtypes=[torch.uint8])


@pytest.mark.parametrize("mode", ["exp", "sm", "both", "direct"])
def test_mode_config(mode):
    assert TlrcModeConfig.from_dict({"compression_mode": mode}).kwargs["compression_mode"] == mode


@pytest.mark.parametrize("kwargs", [
    {"compression_mode": "none"}, {"compression_mode": "bad"}, {"type": "other"},
    {"store_batch_chunks": 0}, {"store_batch_chunks": True}, {"retain_prefetched": "yes"},
])
def test_config_rejection(kwargs):
    with pytest.raises(ValueError):
        TlrcModeConfig.from_dict(kwargs)


def test_named_integration_contract_and_old_configuration_rejected():
    from lmcache.v1.distributed.config import (
        StorageManagerConfig, get_arg_parser, parse_args, parse_args_to_config,
    )
    base = ["--l1-size-gb", "1", "--l1-init-size-gb", "1", "--eviction-policy", "LRU"]
    assert parse_args(base).tlrc_mode is None
    enabled = parse_args(base + ["--tlrc-mode", '{"type":"tlrc"}'])
    assert enabled.tlrc_mode.type == "tlrc"
    with pytest.raises(ValueError, match="type"):
        TlrcModeConfig.from_dict({"type": "bftc"})
    with pytest.raises(TypeError):
        StorageManagerConfig(bftc_mode=None)
    with pytest.raises(SystemExit):
        get_arg_parser().parse_args(base + ["--bftc-mode", "{}"])
    args = get_arg_parser().parse_args(base)
    args.bftc_mode = None
    with pytest.raises(ValueError, match="bftc_mode"):
        parse_args_to_config(args)


def test_unsupported_storage_and_serde(monkeypatch):
    from lmcache.v1.distributed import config
    monkeypatch.setattr(config, "get_type_name_for_config", lambda _: "fs")
    validate_tlrc_l2_adapter_config(SimpleNamespace(serde_config=None))
    with pytest.raises(ValueError, match="serde"):
        validate_tlrc_l2_adapter_config(SimpleNamespace(serde_config=object()))
    monkeypatch.setattr(config, "get_type_name_for_config", lambda _: "unsupported")
    with pytest.raises(ValueError, match="exact-size"):
        validate_tlrc_l2_adapter_config(SimpleNamespace(serde_config=None))


def test_wrapper_retains_allocator_owner_and_sizes():
    owner = storage()
    obj = CompressedMemoryObj(owner, RAW, 24)
    assert obj.allocator_owned_obj() is owner
    assert obj.get_size() == 24
    assert obj.get_physical_size() == 64
    assert obj.raw_size == 128
    obj.ref_count_up()
    assert owner.get_ref_count() == 2
    obj.ref_count_down()
    assert owner.get_ref_count() == 1
    assert obj.tensor.data_ptr() == owner.tensor.data_ptr()


class Host:
    def __init__(self):
        self.allocated = []
        self.freed = []
        self.pending = {}
        self.synced = False
        self.fail_allocate = False
        self.fail_insert = False
        self.existing = False

    def allocate_untracked(self, layout, count):
        if self.fail_allocate:
            return L1Error.OUT_OF_MEMORY, []
        obj = storage(layout.shapes[0].numel())
        self.allocated.append(obj)
        return L1Error.SUCCESS, [obj]

    def free_untracked(self, objects):
        for obj in objects:
            owner = obj.allocator_owned_obj()
            assert owner not in self.freed
            self.freed.append(owner)
        return L1Error.SUCCESS

    def insert_unpublished_if_absent(self, key, obj):
        assert self.synced
        if self.fail_insert and self.pending:
            raise RuntimeError("insert failed")
        if self.existing:
            return False
        self.pending[key] = obj
        return True

    def discard_unpublished_writes(self, keys):
        self.free_untracked([self.pending.pop(key) for key in keys])


@pytest.fixture
def setup_controller(monkeypatch):
    host = Host()
    codec = MagicMock()
    codec.blob_size = 24
    codec.failure_phase = None
    def compress(groups, allocate, **kwargs):
        for index in range(len(groups)):
            allocate(index, SimpleNamespace(serialized_size=codec.blob_size))
            if codec.failure_phase == "copy":
                raise RuntimeError("copy failed")
        if codec.failure_phase == "sync":
            raise RuntimeError("sync failed")
        assert host.pending == {}
        host.synced = True
        return None
    codec.compress_tensor_groups_into.side_effect = compress
    monkeypatch.setattr(controller_module, "import_module",
                        lambda name: SimpleNamespace(create_tlrc_blob_codec=lambda _: codec)
                        if name == "tlrc.integrations.lmcache.codec" else pytest.fail(name))
    controller = controller_module.L1CompressionController(host, TlrcModeConfig("tlrc"))
    return controller, host, codec


def store_two(controller):
    return controller.store_gpu_staging_batch([("a", []), ("b", [])], RAW, external_stream=1)


def test_store_waits_before_inserting_unpublished(setup_controller):
    controller, host, codec = setup_controller
    result, failures = store_two(controller)
    assert result == [("a", 64), ("b", 64)]
    assert not failures
    assert len(host.pending) == 2
    codec.compress_tensor_groups_into.assert_called_once()
    controller.close()
    controller.close()


@pytest.mark.parametrize("phase", ["copy", "sync", "insert"])
def test_failure_releases_each_allocation_once(setup_controller, phase):
    controller, host, codec = setup_controller
    if phase == "copy":
        codec.failure_phase = "copy"
    elif phase == "sync":
        codec.failure_phase = "sync"
    else:
        host.fail_insert = True
    with pytest.raises(RuntimeError):
        store_two(controller)
    assert not host.pending
    assert len(host.freed) == len(host.allocated)
    assert len({id(x) for x in host.freed}) == len(host.freed)


def test_expanded_objects_not_allocated(setup_controller):
    controller, host, codec = setup_controller
    codec.blob_size = 129
    assert store_two(controller)[0] == [("a", None), ("b", None)]
    assert not host.allocated
    codec.compress_tensor_groups_into.assert_called_once()


def test_existing_objects_release_candidate(setup_controller):
    controller, host, codec = setup_controller
    host.existing = True
    assert store_two(controller)[0] == [("a", None), ("b", None)]
    assert len(host.freed) == 2


def test_prefetch_exact_size_and_invalid_container(setup_controller):
    controller, host, codec = setup_controller
    obj = storage(24)
    codec.declared_blob_size.return_value = 24
    wrapped = controller.wrap_prefetched_blob(obj, RAW)
    assert wrapped.allocator_owned_obj() is obj
    codec.declared_blob_size.return_value = 23
    with pytest.raises(ValueError, match="size mismatch"):
        controller.wrap_prefetched_blob(obj, RAW)
    codec.declared_blob_size.side_effect = ValueError("invalid metadata")
    with pytest.raises(ValueError, match="invalid metadata"):
        controller.wrap_prefetched_blob(obj, RAW)


def test_allocation_failure_is_reported_without_publication(setup_controller):
    controller, host, codec = setup_controller
    host.fail_allocate = True
    results, failures = store_two(controller)
    assert results == [("a", None), ("b", None)]
    assert failures == ["a", "b"]
    assert not host.pending
    assert not host.allocated
    codec.compress_tensor_groups_into.assert_called_once()
