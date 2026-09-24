#!/usr/bin/env python3
"""Engine-free LMCache/BFTC baseline using real paged transfers and pinned L1."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import sys
from pathlib import Path
import time

os.environ.setdefault("LMCACHE_TRACK_USAGE", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")

import torch

from lmcache import device_ops
from lmcache import lmcache_native
from lmcache.utils import EngineType
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchRequestSpec
from lmcache.v1.distributed.config import (
    BftcModeConfig, EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig, StorageManagerConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.platform.cuda.cache_context import GPUCacheContext


PROFILES = {
    # Attention-only geometry example; not a model or serving correctness claim.
    "attention_8mib": [(8, 4, 256, torch.bfloat16)],
    "mixed_groups": [(4, 2, 128, torch.bfloat16), (2, 1, 128, torch.float16)],
}


def wait_for(fn, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.005)
    raise TimeoutError("LMCache operation did not finish")


class LocalEngineTensor:
    """Registration handle for a locally owned tensor, without IPC transport.

    Only the engine-side ownership envelope is simulated. CUDA allocations,
    LMCache layout discovery and all transfer kernels are real.
    """

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        return self.tensor

    def close(self) -> None:
        pass  # GPUCacheContext drains work; the synthetic engine owns the storage.


class SyntheticPagedKV:
    """Engine-owned page tensors plus the real LMCache registration/staging layer."""

    def __init__(self, profile: str, keys: int, distribution: str):
        self.keys = keys
        self.chunk_tokens, self.block_tokens = 256, 16
        self.blocks_per_chunk = self.chunk_tokens // self.block_tokens
        blocks = keys * self.blocks_per_chunk
        generator = torch.Generator(device="cuda").manual_seed(173)
        self.layers = []
        for layers, heads, head_dim, dtype in PROFILES[profile]:
            for _ in range(layers):
                shape = (2, blocks, self.block_tokens, heads, head_dim)
                if distribution == "skewed":
                    tensor = torch.randint(-8, 9, shape, device="cuda", generator=generator).to(dtype)
                else:
                    tensor = torch.randint(0, 256, (*shape[:-1], shape[-1] * 2),
                                           dtype=torch.uint8, device="cuda", generator=generator).view(dtype)
                self.layers.append(tensor)
        self.expected = [tensor.clone() for tensor in self.layers]
        self.context = GPUCacheContext([LocalEngineTensor(t) for t in self.layers], lmcache_tokens_per_chunk=256,
                                       layout_hints={"kv_layout": "NHD"}, engine_type=EngineType.VLLM)
        self.context.configure_bftc_staging(keys, 128 << 20)
        self.context.stream.wait_stream(torch.cuda.current_stream())
        # Nontrivial physical placement exercises real paged gather/scatter.
        self.block_ids = torch.arange(blocks - 1, -1, -1, device="cuda", dtype=torch.int64)
        self.context.stream.wait_stream(torch.cuda.current_stream())
        self.kernel_ids = self.context.kv_layer_groups_manager.object_groups[0].kernel_group_indices
        self.groups = [[self.context.get_bftc_kernel_group_buffer(i, kg)
                        for kg in self.kernel_ids] for i in range(keys)]
        self.layout = MemoryLayoutDesc(shapes=[t.shape for t in self.groups[0]],
                                       dtypes=[t.dtype for t in self.groups[0]])
        self.raw_per_key = sum(t.numel() * t.element_size() for t in self.groups[0])

    def transfer(self, groups, start: int, direction) -> float:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ctx = self.context
        with torch.cuda.stream(ctx.stream):
            begin.record(ctx.stream)
            for index, tensors in enumerate(groups):
                pos = start + index
                ids = self.block_ids[pos * self.blocks_per_chunk:(pos + 1) * self.blocks_per_chunk]
                for kg, tensor in zip(self.kernel_ids, tensors, strict=True):
                    device_ops.multi_layer_block_kv_transfer(
                        ctx.get_kernel_group_kv_pointers(kg), [tensor.data_ptr()], ids, ctx.device,
                        direction, ctx.get_shape_desc(kg), ctx.get_slots_per_chunk_in_sw(kg),
                        ctx.get_engine_kv_format(kg), 0,
                    )
            end.record(ctx.stream)
        # Benchmark boundary only: isolate gather/scatter from adapter intervals.
        end.synchronize()
        return begin.elapsed_time(end)

    def reset_engine(self) -> None:
        with torch.cuda.stream(self.context.stream):
            for layer, expected in zip(self.layers, self.expected, strict=True):
                layer.copy_(expected)
        self.context.stream.synchronize()

    def verify(self) -> None:
        for actual, expected in zip(self.layers, self.expected, strict=True):
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise AssertionError("paged KV bit-exact restoration failed")

    def close(self) -> None:
        self.context.close()


def iteration(manager, engine: SyntheticPagedKV, repeat: int, restore_batch: int | None = None) -> dict:
    if restore_batch is None:
        restore_batch = engine.context.bftc_staging_capacity
    if not 0 < restore_batch <= engine.context.bftc_staging_capacity:
        raise ValueError("restore batch exceeds the configured BFTC staging capacity")
    keys = [ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(repeat * 100 + i),
                      model_name="synthetic-paged-kv", kv_rank=0) for i in range(engine.keys)]
    engine.reset_engine()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    gather_ms = engine.transfer(engine.groups, 0, lmcache_native.TransferDirection.D2H)
    before_status = manager.report_status()
    before = before_status["bftc_controller"]["metrics"]
    start = time.perf_counter()
    results = manager.store_compressed_gpu_staging_batch(
        list(zip(keys, engine.groups)), engine.layout, external_stream=engine.context.stream.cuda_stream)
    admitted = [key for key, size in results if size is not None]
    manager.publish_unpublished_writes(admitted, include_reserved=False)
    store_ms = (time.perf_counter() - start) * 1000
    row = dict(store_keys=engine.keys, restore_batch=restore_batch, raw_bytes_per_key=engine.raw_per_key,
               admitted_keys=len(admitted), gather_gpu_ms=gather_ms, store_host_ms=store_ms,
               restore_host_ms=None, scatter_gpu_ms=None, verified=False)
    if len(admitted) == len(keys):
        row.update(restore_host_ms=0.0, scatter_gpu_ms=0.0)
        # This simulates reusing the engine's destination pages before a later load.
        with torch.cuda.stream(engine.context.stream):
            for tensor in engine.layers:
                tensor.zero_()
        engine.context.stream.synchronize()
        for start_index in range(0, len(keys), restore_batch):
            batch = keys[start_index:start_index + restore_batch]
            handle = manager.submit_prefetch_task(PrefetchRequestSpec(batch, {0: engine.layout}))
            wait_for(lambda: (r := manager.query_prefetch_status(handle)) is not None
                     and r.count_leading_ones() == len(batch))
            groups = [[engine.context.get_bftc_kernel_group_buffer(i, kg) for kg in engine.kernel_ids]
                      for i in range(len(batch))]
            start = time.perf_counter()
            with manager.read_prefetched_results(batch) as objects:
                if objects is None:
                    raise RuntimeError("published L1 keys were not available")
                if manager.restore_compressed_gpu_staging_batch(
                    objects, groups, external_stream=engine.context.stream.cuda_stream) != [True] * len(batch):
                    raise RuntimeError("restore did not complete every key")
            row["restore_host_ms"] += (time.perf_counter() - start) * 1000
            row["scatter_gpu_ms"] += engine.transfer(groups, start_index, lmcache_native.TransferDirection.H2D)
            manager.finish_read_prefetched(batch)
        engine.verify()
        row["verified"] = True
        row["status"] = "ok"
    else:
        # Expanded representations are intentionally not cached; no fabricated restore timing.
        row["status"] = "not_admitted"
    after_status = manager.report_status()
    after = after_status["bftc_controller"]["metrics"]
    row["allocation_failed_keys"] = (after_status["l1_admission_metrics"]["store_oom_rejected_keys_total"]
                                     - before_status["l1_admission_metrics"]["store_oom_rejected_keys_total"])
    if row["allocation_failed_keys"]:
        row["status"] = "allocation_failed"
    row["serialized_blob_bytes"] = after["store_blob_bytes_total"] - before["store_blob_bytes_total"]
    row["l1_physical_bytes"] = sum(size for _, size in results if size is not None)
    for key, value in after.items():
        if isinstance(value, (int, float)) and ("adapter_" in key or "_report_" in key
                                               or "_core_" in key or "staging_peak_bytes" in key):
            row[key] = value if key.endswith("_max") or "_max_" in key else value - before.get(key, 0)
    row["torch_resident_bytes"] = baseline
    row["torch_peak_extra_bytes"] = max(0, torch.cuda.max_memory_allocated() - baseline)
    if admitted:
        remaining = set(admitted)
        def delete_ready():
            manager.delete_l1_keys(list(remaining), force=False)
            remaining.intersection_update(k for k in list(remaining) if manager.should_store_gpu_staging(k) is False)
            return not remaining
        wait_for(delete_ready)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    parser.add_argument("--store-keys", nargs="+", type=int, choices=[1, 4, 16], default=[1, 4, 16])
    parser.add_argument("--distributions", nargs="+", choices=["skewed", "uniform"], default=["skewed", "uniform"])
    parser.add_argument("--mode", choices=["exp", "sm", "both", "direct"], default="exp")
    parser.add_argument("--source-revision", default="unrecorded", help="Revision plus dirty-state label used to build installed packages")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative; repeats must be positive")
    if args.output.exists():
        parser.error("output must not exist")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and installed BFTC/LMCache native extensions are required")
    rows = []
    for profile in args.profiles:
        for distribution in args.distributions:
            for count in args.store_keys:
                engine = SyntheticPagedKV(profile, count, distribution)
                manager = None
                try:
                    config = StorageManagerConfig(
                        l1_manager_config=L1ManagerConfig(memory_config=L1MemoryManagerConfig(
                            size_in_bytes=256 << 20, use_lazy=True, init_size_in_bytes=64 << 20)),
                        eviction_config=EvictionConfig(eviction_policy="LRU"),
                        bftc_mode=BftcModeConfig.from_dict({"compression_mode": args.mode, "gpu": 0,
                                                           "generate_report": True, "workspace_reuse": True}),
                    )
                    manager = StorageManager(config)
                    geometry = json.dumps([{"shape": list(t.shape), "dtype": str(t.dtype),
                                             "stride": list(t.stride())} for t in engine.groups[0]])
                    for repeat in range(args.warmup + args.repeats):
                        print(f"case={profile}/{distribution}/{count} iteration={repeat}", file=sys.stderr, flush=True)
                        row = iteration(manager, engine, repeat + 1)
                        row.update(profile=profile, distribution=distribution, mode=args.mode,
                                   iteration=repeat, warmup=repeat < args.warmup, geometry=geometry,
                                   gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                                   python_version=sys.version.split()[0], torch_cuda=torch.version.cuda,
                                   bftc_version=importlib.metadata.version("bitfaith-tensor-compress"),
                                   lmcache_version=importlib.metadata.version("lmcache"),
                                   source_revision=args.source_revision,
                                   slot_offsets=json.dumps([[t.storage_offset() for t in group] for group in engine.groups]),
                                   seed=173, generate_report=True)
                        rows.append(row)
                finally:
                    if manager is not None:
                        manager.close()
                    engine.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows written to {args.output}")


if __name__ == "__main__":
    main()
