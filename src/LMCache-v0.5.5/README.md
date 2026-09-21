# LMCache v0.5.5 Runtime Fork

- **Upstream release:** [LMCache v0.5.5](https://github.com/LMCache/LMCache/tree/v0.5.5)
- **Upstream README:** [LMCache v0.5.5 README](https://github.com/LMCache/LMCache/blob/v0.5.5/README.md)
- **Integration project:** [BFTC](https://github.com/KonataSpring/bitfaith-tensor-compress)

This directory is a trimmed runtime source fork of LMCache v0.5.5. It keeps the
Python package, native extension sources, dependency manifests, and build
metadata required by the BFTC Docker and E2E workflows. Upstream CI,
documentation, examples, benchmarks, Kubernetes operator sources, the full upstream test suite, and
standalone development tools are intentionally omitted; use the links above for
the complete upstream repository.

## Retained Layout

```text
LMCache-v0.5.5/
  csrc/                 Native C++ and CUDA extension sources
  lmcache/              LMCache runtime Python package
  requirements/         Build and runtime dependency manifests
  tests/                Focused upstream and BFTC regression suites
  setup_extensions/     Native extension build profiles
  CMakeLists.txt
  LICENSE
  MANIFEST.in
  pyproject.toml
  setup.py
```

The upstream Apache-2.0 license is retained in `LICENSE`.

## BFTC Workflow

When `bftc_mode` is disabled, LMCache follows its regular raw-object
path. When enabled, the MP transfer path gathers KV chunks into a dedicated GPU
staging area, stores them as compact BFTC blobs in CPU L1 and FS L2,
and restores a hit directly into the target GPU staging views before LMCache
writes the paged KV layout.

Each independently managed LMCache key stores a canonical BFTC
`BFTCPK01` container: a 64-byte header followed by binary metadata, EXP, and SM.
The file loader and LMCache therefore share one physical format and one
validator. LMCache retains its per-key object granularity and writes payloads
directly into pinned CPU `MemoryObj` storage; it does not invoke package file
I/O or materialize an additional whole-blob copy.

The current core writes package metadata version 6, with tightly packed FP16,
FP8 E5M2, and FP8 E4M3FN fields. Rebuild BFTC and regenerate older
persisted compressed cache objects when upgrading; there is no legacy decoder.
The integration copies descriptor sizes and reserves the actual container byte
length, so it does not assume an integer EXP/SM byte count per tensor element.
Core FP8 support requires correctly typed FP8 tensors at the staging boundary;
it does not reinterpret an engine's opaque `uint8` cache or manage its scales.

The BFTC JSON option `compression_mode` selects `exp` (default), `sm`, `both`,
or `direct`. The mode and both fields' backend/subchunk descriptors survive
per-key slicing and batched restore. DIRECT uses the core's algorithm-specific
datatype dispatch. NONE is intentionally the native LMCache raw path: disable
`bftc_mode`; configuring a NONE container is rejected explicitly. The existing
expanded-container admission rule is unchanged for all encoded modes.
Rebuild BFTC and clear persistent older-version cache objects after this format
upgrade; package metadata v5 is no longer accepted.

```text
vLLM or SGLang
  -> LMCache MP transfer
  -> GPU staging
  -> BFTC split/compress
  -> compressed CPU L1 / FS L2
  -> BFTC decompress/merge
  -> target GPU KV layout
```

The integration is opt-in. The default object ownership, fixed-size FS load,
prefetch, and raw D2H/H2D paths remain active when the mode is absent.

For compressed prefetch, the FS lookup returns each container's stored byte
length, L1 reserves that logical size for the corresponding key, and the load
writes directly into the final allocation. Physical L1 usage still follows the
configured allocator alignment, and LMCache continues to account and evict by
that allocator-reported physical usage.

## Integration Development Boundaries

Integration changes follow the existing subsystem ownership:

- The external `bftc.integrations.lmcache.codec` adapter translates tensor
  groups/options and canonical blobs through public BFTC APIs.
- The compression controller coordinates store/restore and rollback. L1 and
  storage managers own reservations, allocator references, pending visibility,
  publication, accounting and shutdown through named host interfaces.
- MP transfer and CUDA cache contexts own staging and stream order. Engine
  adapters own requests and slot mappings; `gpu_connector/kv_format/` owns
  layout detection/specifications. Keep model-specific shape branches out of
  the compression core.
- Storage adapters own lookup/read/write behavior, config owns opt-in and
  capability rejection, and observability modules own events/exporters.
  Benchmark runners must not carry patches or runtime policy.

Prefer existing extension interfaces. Required upstream edits should call
small named controller/adapter methods, retain licenses and modification
markers, preserve disabled behavior, and be listed in the tables below. Avoid
private-field mutation across subsystems, global monkeypatches, `sys.path`
injection and edits to installed `site-packages`.

Shared heartbeat, ping, default timeouts and chunk-size queries live in
`v1/multiprocess/client_lifecycle.py`. Both engine adapters import that module;
the former vLLM helper exports are removed. All project callers and test patch
targets use the new definition module.

Focused tests now live in `tests/`: six upstream manager/prefetch/engine modules
and their support utilities, plus BFTC configuration, allocator-wrapper,
publication/rollback and shared-client tests. The minimal fixtures retain real
native imports without the upstream global allocator substitutes. Tests use the
installed fork; the reference checkout is not a runtime dependency.

## Added Files

These files do not exist in the upstream v0.5.5 source tree.

| File | Purpose |
|---|---|
| `lmcache/v1/distributed/l1_compression.py` | Stable aggregation point for the compressed L1 implementation. |
| `lmcache/v1/distributed/l1_compression_blob.py` | Compressed `MemoryObj` wrapper, original-layout metadata, and allocator ownership bridge. |
| `lmcache/v1/distributed/l1_compression_controller.py` | Batched store, restore, exact-size prefetch validation, rollback, and BFTC lifecycle orchestration. |
| `lmcache/v1/distributed/l1_compression_metrics.py` | Low-overhead in-process counters and status snapshots for the compressed path. |
| `lmcache/v1/mp_observability/subscribers/metrics/bftc.py` | OpenTelemetry subscriber for BFTC MP events. |

## Modified Upstream Files

`requirements/build.txt` and `pyproject.toml` pin `grpcio`/`grpcio-tools` to
1.81.1, matching SGLang 0.5.20's minimum. `requirements/common.txt` requires
`grpcio>=1.81.1` and `protobuf>=6.33.5,<7` so installed runtimes can import
stubs produced by that generator. This replaces upstream's incompatible 1.78.0
build pin without changing the wire schemas.

### Required Data-Path Extensions

| File | Integration change |
|---|---|
| `lmcache/v1/distributed/config.py` | Parses and validates `bftc_mode`; restricts compressed objects to L2 adapters that report exact sizes during lookup. |
| `lmcache/v1/distributed/storage_manager.py` | Owns the compression controller and exposes compressed store, restore, publication, rollback, status, and shutdown hooks; also reports capacity-driven L1 store admission rejections. |
| `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py` | Selects compressed GPU-staging store/retrieve while preserving the original raw transfer branch. |
| `lmcache/v1/platform/cuda/cache_context.py` | Provides a dedicated, stream-owned GPU staging buffer for batched compressed stores. |
| `lmcache/v1/distributed/l1_manager.py` | Adds untracked allocation, exact per-key write reservation, unpublished writes, atomic prefix publication, wrapper replacement, and failure rollback. |
| `lmcache/v1/memory_management.py` | Adds allocator-owner resolution so logical compressed wrappers return their concrete blocks to the original allocator. |
| `lmcache/v1/distributed/memory_manager/l1_memory_manager.py` | Returns the concrete allocator-owned object rather than a logical compressed wrapper. |
| `lmcache/v1/distributed/l2_adapters/base.py` | Adds an optional enriched lookup result carrying each key's exact stored byte length while retaining the original bitmap-only adapter contract. |
| `lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py` | Captures existence and exact stored length in one asynchronous lookup stat, then reads into the fixed exact-size destination. |
| `lmcache/v1/distributed/storage_controllers/prefetch_controller.py` | Filters compressed hits without valid sizes, reserves exact per-key buffers, loads directly into them, and installs validated wrappers without a compact-copy stage; reports pending and in-flight high-watermarks. |

### Observability Extensions

These changes are not required for compression correctness; they expose the
store, retrieve, and gather paths through LMCache's existing
event and OpenTelemetry infrastructure.

| File | Integration change |
|---|---|
| `lmcache/v1/mp_observability/event.py` | Declares BFTC MP event types. |
| `lmcache/v1/mp_observability/config.py` | Registers the BFTC metrics subscriber. |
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
the standard FS L2 adapter. GDS L1, per-adapter serde, and adapters without
exact-size lookup are rejected during configuration instead of falling back to
an ambiguous or partially supported path.

## Source Installation

The project Dockerfile installs this tree in both serving environments. First
resolve the serving framework together with this tree's requirements, following
the [benchmark setup guide](../../benchmarks/README.md). Then build against that
environment's existing Torch 2.13.0; do not replace this fork with a stock wheel:

```bash
export PYTHON=/path/to/serving-environment/bin/python

SETUPTOOLS_SCM_PRETEND_VERSION=0.5.5+bftc.local \
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.5.5+bftc.local \
TORCH_CUDA_ARCH_LIST=8.6 \
  uv pip install --python "$PYTHON" --no-cache \
    --no-build-isolation --no-deps .

uv pip check --python "$PYTHON"
"$PYTHON" -I -c "import torch, lmcache.lmcache_native, lmcache.cuda_ops; from lmcache import device_ops; print(lmcache.__file__)"
```

Use `-I` for this installed-package check even when running it from the source
directory: a regular `python -c` would import the local `lmcache/` tree, where
the wheel's compiled extensions are not present. The printed path should be
inside the serving environment's `site-packages`.

BFTC must be installed in the same Python environment before enabling
`bftc_mode`. Replace `TORCH_CUDA_ARCH_LIST=8.6` with the compute
capability of the target GPU.

`TCCLMC01` blobs produced by older BFTC integration builds are not
accepted. Clear persistent LMCache L2 storage once when upgrading to this
version; CPU L1 objects disappear with the old process and require no separate
migration.

## Runtime 0.5.5 Integration

- vLLM 0.29.0 explicitly loads
  `lmcache.integration.vllm.lmcache_mp_connector.LMCacheMPConnector`.
- SGLang 0.5.20 uses its MP radix-cache integration and the connector in this
  package. CPU budget, chunk size and compression policy belong to the daemon,
  not a separate SGLang in-process cache configuration.
- Transfer uses upstream `device_ops`, per-kernel-group KV formats, and the
  event IPC backend. Raw transfers retain the native object-group fast path.
  Compressed transfers restore into typed staging views before paged scatter.
- Prefetch retains upstream's L1/L2 union, attention-window trimming, WARM
  behavior and read-lock lifetime. Exact lengths and validation are added at
  reservation/publication boundaries, with one raw layout per object group.
- Store skips upstream all-null chunks and publishes only completed compressed
  objects. Context teardown reuses upstream's stream drain before freeing our
  staging area; it does not add another synchronization.
- New L1 publication events include upstream `L1ObjectMeta`. Existing benchmark
  key counters remain under `/status`; upstream token-level hit attribution
  remains separate, with its own units.

See [Runtime Compatibility](../../docker/runtime-compatibility.md) for static
audit results and the remaining server-side validation boundary.
