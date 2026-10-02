# SPDX-License-Identifier: Apache-2.0
"""CPU-only lock-range contracts shared by raw and TLRC multiprocess serving."""

# Standard
from collections.abc import Iterable
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, ipc_key_to_object_keys
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.modules.lookup import (
    LookupModule,
    resolve_prefetched_obj_keys,
)
from lmcache.v1.multiprocess.session import Session, SessionManager
from lmcache.v1.multiprocess.token_hasher import TokenHasher


def make_context(
    *, chunk_size: int = 256, chunks: int = 8, start_chunk: int = 0,
    end_chunk: int | None = None, windows: tuple[int, ...] = (-1,),
    locked_gids: tuple[int, ...] | None = None, world_size: int = 1,
    readers: int = 1, tlrc_enabled: bool = False,
) -> tuple[SimpleNamespace, IPCCacheServerKey, Session]:
    hasher = TokenHasher(chunk_size=chunk_size, hash_algorithm="blake3")
    sessions = SessionManager(hasher, cleanup_interval=None)
    end_chunk = chunks if end_chunk is None else end_chunk
    key = IPCCacheServerKey.from_token_ids(
        model_name="test-model", world_size=world_size, worker_id=None,
        token_ids=list(range(chunks * chunk_size)), start=start_chunk * chunk_size,
        end=end_chunk * chunk_size, request_id="request", cache_salt="tenant",
        num_kv_readers=readers,
    )
    session = sessions.get_or_create(key.request_id)
    session.set_tokens(key.token_ids)
    session.begin_lookup(key, windows)
    session.get_hashes(0, key.end)
    session.record_prefetch_result(
        end_chunk, tuple(range(len(windows))) if locked_gids is None else locked_gids
    )
    storage = SimpleNamespace(
        tlrc=object() if tlrc_enabled else None, finish_read_prefetched=Mock()
    )
    ctx = SimpleNamespace(
        chunk_size=chunk_size, session_manager=sessions, storage_manager=storage,
        layout_desc_registry=SimpleNamespace(
            find_attn_desc=lambda *_: SimpleNamespace(num_chunks_in_sw=windows)
        ),
    )
    return ctx, key, session


def expected_keys(
    key: IPCCacheServerKey, session: Session, indices: Iterable[int], group: int = 0,
) -> list[ObjectKey]:
    hashes = [TokenHasher.hash_to_bytes(session.chunk_hashes[i]) for i in indices]
    return ipc_key_to_object_keys(key, hashes, [group])[0]


@pytest.mark.parametrize("tlrc_enabled", [False, True])
@pytest.mark.parametrize(
    "end,last_complete",
    [(96448, 376), (96480, 376), (78528, 306), (75072, 293), (102336, 399)],
)
def test_reported_gemma_boundaries_reuse_hashes(tlrc_enabled, end, last_complete):
    ctx, key, session = make_context(chunks=400, tlrc_enabled=tlrc_enabled)
    module = LookupModule.__new__(LookupModule)
    module._ctx = ctx
    with patch.object(
        session.hasher, "hash_tokens", wraps=session.hasher.hash_tokens
    ) as hashed:
        module.free_lookup_locks(replace(key, end=end), tp_size=1)
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        expected_keys(key, session, range(last_complete)), read_locks=1
    )
    hashed.assert_not_called()


@pytest.mark.parametrize("chunk_size", [256, 528])
def test_partial_gpu_prefix_keeps_retrieve_boundary_chunk(chunk_size):
    ctx, key, session = make_context(chunk_size=chunk_size, start_chunk=3)
    with patch.object(session, "get_hashes", wraps=session.get_hashes) as hashed:
        # Only the partial first chunk of the looked-up suffix is on GPU.
        assert resolve_prefetched_obj_keys(
            ctx, replace(key, start=0, end=3 * chunk_size + 7), 8, (0,)
        ) == []
    hashed.assert_not_called()
    result = resolve_prefetched_obj_keys(
        ctx, replace(key, start=0, end=4 * chunk_size + 7), 8, (0,)
    )
    assert result == expected_keys(key, session, [3])


def test_release_intersects_lookup_and_group_windows():
    ctx, key, session = make_context(
        start_chunk=2, end_chunk=6, windows=(-1, 2, 1), locked_gids=(0, 1)
    )
    result = resolve_prefetched_obj_keys(
        ctx, replace(key, start=0, end=2048), 6, (0, 1)
    )
    assert result == (expected_keys(key, session, [2, 3, 4, 5], 0)
                      + expected_keys(key, session, [4, 5], 1))


def test_non_aligned_start_uses_containing_chunk_but_not_partial_end():
    ctx, key, session = make_context()
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, start=300, end=900), 8, (0,)
    ) == expected_keys(key, session, [1, 2])
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, start=300, end=300), 8, (0,)
    ) == []


@pytest.mark.parametrize("world_size,readers", [(1, 1), (2, 1), (1, 2)])
def test_scheduler_preserves_rank_and_reader_counts(world_size, readers):
    ctx, key, session = make_context(world_size=world_size, readers=readers)
    module = LookupModule.__new__(LookupModule)
    module._ctx = ctx
    module.free_lookup_locks(replace(key, end=700), tp_size=world_size)
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        expected_keys(key, session, [0, 1]), read_locks=readers
    )


def test_unknown_result_releases_only_full_attention_groups():
    ctx, key, session = make_context(windows=(-1, 2))
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, end=700), -1, (), group_windows=(-1, 2)
    ) == expected_keys(key, session, [0, 1])


def test_missing_session_or_empty_intersection_never_guesses_ownership():
    ctx, key, session = make_context(start_chunk=3)
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, start=0, end=500), 8, (0,)
    ) == []
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, request_id="unregistered"), 8, (0,)
    ) == []
    session.lookup_ipc_key = None
    assert resolve_prefetched_obj_keys(ctx, key, 8, (0,)) == []


def test_invalid_range_is_not_hidden_by_rounding():
    ctx, key, _ = make_context()
    for start, end in [(-1, 256), (512, 256)]:
        with pytest.raises(ValueError, match="Release range"):
            resolve_prefetched_obj_keys(
                ctx, replace(key, start=start, end=end), 8, (0,)
            )


def test_strict_hash_interface_is_preserved():
    _, _, session = make_context()
    with pytest.raises(AssertionError, match="multiple"):
        session.get_hashes(0, 700)


def test_worker_failure_release_is_rank_scoped_and_idempotent():
    # Import only for this boundary check; no engine or device context is created.
    from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
        LMCacheDrivenTransferModule,
    )

    ctx, key, session = make_context(world_size=2)
    worker_key = replace(key, worker_id=1, start=256, end=700)
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)
    module._ctx = ctx
    module._release_failed_retrieve_locks(worker_key, instance_id=7)
    module._release_failed_retrieve_locks(worker_key, instance_id=7)
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        expected_keys(worker_key, session, [1]), read_locks=1
    )


@pytest.mark.parametrize("chunk_size", [256, 528])
def test_aligned_start_matches_original_complete_chunk_hashes(chunk_size):
    ctx, key, session = make_context(chunk_size=chunk_size)
    requested = replace(key, start=chunk_size, end=5 * chunk_size + 13)
    original_hashes = session.hasher.compute_chunk_hashes(
        list(key.token_ids), start=requested.start, end=requested.end
    )
    assert resolve_prefetched_obj_keys(ctx, requested, 8, (0,)) == (
        ipc_key_to_object_keys(requested, original_hashes, [0])[0]
    )


def test_release_end_is_bounded_by_tokens_and_actual_lookup():
    ctx, key, session = make_context(chunks=4, start_chunk=1)
    assert resolve_prefetched_obj_keys(
        ctx, replace(key, start=0, end=5000), 4, (0,)
    ) == expected_keys(key, session, [1, 2, 3])
