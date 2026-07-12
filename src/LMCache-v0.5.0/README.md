# LMCache v0.5.0 Runtime Fork

- **Upstream release:** [LMCache v0.5.0](https://github.com/LMCache/LMCache/tree/v0.5.0)
- **Upstream README:** [LMCache v0.5.0 README](https://github.com/LMCache/LMCache/blob/v0.5.0/README.md)
- **Integration project:** [TensorCuComp](https://github.com/KonataSpring/TensorCuComp)

This directory is a trimmed runtime source fork of LMCache v0.5.0. It keeps the
Python package, native extension sources, dependency manifests, and build
metadata required by the TensorCuComp Docker and E2E workflows. Upstream CI,
documentation, examples, benchmarks, Kubernetes operator sources, tests, and
standalone development tools are intentionally omitted; use the links above for
the complete upstream repository.

## Retained Layout

```text
LMCache-v0.5.0/
  csrc/                 Native C++ and CUDA extension sources
  lmcache/              LMCache runtime Python package
  requirements/         Build and runtime dependency manifests
  setup_extensions/     Native extension build profiles
  CMakeLists.txt
  LICENSE
  MANIFEST.in
  pyproject.toml
  setup.py
```

The upstream Apache-2.0 license is retained in `LICENSE`.

## TensorCuComp Workflow

When `tensor_cucomp_mode` is disabled, LMCache follows its regular raw-object
path. When enabled, the MP transfer path gathers KV chunks into a dedicated GPU
staging area, stores them as compact TensorCuComp blobs in CPU L1 and FS L2,
and restores a hit directly into the target GPU staging views before LMCache
writes the paged KV layout.

```text
vLLM or SGLang
  -> LMCache MP transfer
  -> GPU staging
  -> TensorCuComp split/compress
  -> compressed CPU L1 / FS L2
  -> TensorCuComp decompress/merge
  -> target GPU KV layout
```

The integration is opt-in. The default object ownership, fixed-size FS load,
prefetch, and raw D2H/H2D paths remain active when the mode is absent.

## Added Files

These files do not exist in the upstream v0.5.0 source tree.

| File | Purpose |
|---|---|
| `lmcache/v1/distributed/l1_compression.py` | Stable aggregation point for the compressed L1 implementation. |
| `lmcache/v1/distributed/l1_compression_blob.py` | Compressed `MemoryObj` wrapper, original-layout metadata, and allocator ownership bridge. |
| `lmcache/v1/distributed/l1_compression_controller.py` | Batched store, restore, prefetch compaction, rollback, and TensorCuComp lifecycle orchestration. |
| `lmcache/v1/distributed/l1_compression_metrics.py` | Low-overhead in-process counters and status snapshots for the compressed path. |
| `lmcache/v1/mp_observability/subscribers/metrics/tensor_cucomp.py` | OpenTelemetry subscriber for TensorCuComp MP events. |

## Modified Upstream Files

### Required Data-Path Extensions

| File | Integration change |
|---|---|
| `lmcache/v1/distributed/config.py` | Parses and validates `tensor_cucomp_mode`; restricts compressed variable-size L2 objects to supported adapters. |
| `lmcache/v1/distributed/storage_manager.py` | Owns the compression controller and exposes compressed store, restore, publication, rollback, status, and shutdown hooks; also reports capacity-driven L1 store admission rejections. |
| `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py` | Selects compressed GPU-staging store/retrieve while preserving the original raw transfer branch. |
| `lmcache/v1/platform/cuda/cache_context.py` | Provides a dedicated, stream-owned GPU staging buffer for batched compressed stores. |
| `lmcache/v1/distributed/l1_manager.py` | Adds untracked allocation, unpublished writes, atomic prefix publication, replacement, and failure rollback. |
| `lmcache/v1/memory_management.py` | Adds allocator-owner resolution and explicit variable-size load state, including allocator-reuse reset. |
| `lmcache/v1/distributed/memory_manager/l1_memory_manager.py` | Returns the concrete allocator-owned object rather than a logical compressed wrapper. |
| `lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py` | Reads the exact stored length only for objects that explicitly opt into variable-size loading. |
| `lmcache/v1/distributed/storage_controllers/prefetch_controller.py` | Reserves an upper-bound buffer, loads a variable-size blob, compacts it, and atomically replaces or discards the reservation; reports pending and in-flight high-watermarks. |

### Observability Extensions

These changes are not required for compression correctness; they expose the
store, retrieve, gather, and prefetch-compaction path through LMCache's existing
event and OpenTelemetry infrastructure.

| File | Integration change |
|---|---|
| `lmcache/v1/mp_observability/event.py` | Declares TensorCuComp MP event types. |
| `lmcache/v1/mp_observability/config.py` | Registers the TensorCuComp metrics subscriber. |
| `lmcache/v1/mp_observability/subscribers/metrics/__init__.py` | Exports the subscriber through the standard metrics package. |
| `lmcache/v1/distributed/storage_controllers/eviction_controller.py` | Adds cumulative trigger, successful-eviction, and failed-eviction outcomes to the existing L1 controller status without changing its policy. |
| `lmcache/v1/distributed/storage_controllers/store_controller.py` | Adds pending-key and in-flight-task high-watermarks to preserve asynchronous backlog pressure after a drain. |

The added values are exposed under `GET /status -> storage_manager`:

- `store_controller`: `pending_keys_high_watermark` and
  `in_flight_task_high_watermark`.
- `prefetch_controller`: `pending_queue_high_watermark` and
  `in_flight_request_high_watermark`.
- `l1_eviction_controller`: `trigger_count`, `evicted_keys_total`, and
  `failed_keys_total`.
- `l1_admission_metrics`: `store_oom_rejection_event_count` and
  `store_oom_rejected_keys_total`.

These are cumulative process-lifetime counters or high-watermarks. The E2E
runner snapshots them at committed boundaries and computes deltas where a
subtraction has a well-defined meaning.

## Supported Storage Boundary

The current compressed-at-rest mode requires tensor-backed CPU L1 memory and
the standard FS L2 adapter. GDS L1, per-adapter serde, and other variable-size
L2 adapters are rejected during configuration instead of falling back to an
ambiguous or partially supported path.

## Source Installation

The project Dockerfile installs this tree in both serving environments. A
manual source installation follows the same dependency order:

```bash
python -m pip install -r requirements/build.txt
python -m pip install -r requirements/cuda13_core.txt -r requirements/common.txt
SETUPTOOLS_SCM_PRETEND_VERSION=0.5.0+tensorcucomp.local \
  python -m pip install --no-build-isolation --no-deps .
```

TensorCuComp must be installed in the same Python environment before enabling
`tensor_cucomp_mode`.
