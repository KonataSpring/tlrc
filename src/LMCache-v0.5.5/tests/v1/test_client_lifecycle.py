# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from lmcache.v1.multiprocess import client_lifecycle as lifecycle


def future(value=None, error=None):
    result = Future()
    if error:
        result.set_exception(error)
    else:
        result.set_result(value)
    return result


def test_chunk_query_and_ping():
    client = SimpleNamespace(get_chunk_size=lambda: future(256), ping=lambda _: future(True))
    assert lifecycle.get_lmcache_chunk_size(client) == 256
    assert lifecycle.send_ping(client, 1)


def test_query_timeout_and_ping_failure():
    client = SimpleNamespace(get_chunk_size=lambda: future(error=TimeoutError()),
                             ping=lambda _: future(error=TimeoutError()))
    with pytest.raises(TimeoutError):
        lifecycle.get_lmcache_chunk_size(client, timeout=0.01)
    assert not lifecycle.send_ping(client, 0.01)


def test_old_vllm_helper_exports_removed():
    from lmcache.integration.vllm import vllm_multi_process_adapter as old
    for name in ("HeartbeatThread", "get_lmcache_chunk_size", "send_ping",
                 "DEFAULT_MQ_TIMEOUT", "DEFAULT_HEARTBEAT_INTERVAL"):
        assert not hasattr(old, name)
