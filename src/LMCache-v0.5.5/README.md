# LMCache v0.5.5 Runtime Fork

- **Upstream release:** [LMCache v0.5.5](https://github.com/LMCache/LMCache/tree/v0.5.5)
- **Upstream README:** [LMCache v0.5.5 README](https://github.com/LMCache/LMCache/blob/v0.5.5/README.md)
- **Integration project:** [TLRC](https://github.com/KonataSpring/tlrc)

This directory contains the LMCache v0.5.5 runtime used by the TLRC Docker and
E2E workflows: its Python package, native extensions, dependency/build manifests,
and focused regression tests. The links above identify the upstream source and
documentation; local integration modules and host hooks are described below.

## Source Layout

```text
LMCache-v0.5.5/
  csrc/                 Native C++ and CUDA extension sources
  lmcache/              LMCache runtime Python package
  requirements/         Build and runtime dependency manifests
  tests/                Focused upstream and TLRC regression suites
  setup_extensions/     Native extension build profiles
  CMakeLists.txt
  LICENSE
  MANIFEST.in
  pyproject.toml
  setup.py
```

The upstream Apache-2.0 license is retained in `LICENSE`.

## TLRC Workflow

When `tlrc_mode` is disabled, LMCache follows its regular raw-object
path. When enabled, the MP transfer path gathers KV chunks into a dedicated GPU
staging area, stores them as compact TLRC blobs in CPU L1 and FS L2,
and restores a hit directly into the target GPU staging views before LMCache
writes the paged KV layout.

Each independently managed LMCache key stores a canonical TLRC
`TLRPK001` container: a 64-byte header followed by binary metadata, EXP, and SM.
The file loader and LMCache therefore share one physical format and one
validator. LMCache retains its per-key object granularity and writes payloads
directly into pinned CPU `MemoryObj` storage; it does not invoke package file
I/O or materialize an additional whole-blob copy.

The core writes and reads package metadata version 6, with tightly packed FP16,
FP8 E5M2, and FP8 E4M3FN fields.
The integration copies descriptor sizes and reserves the actual container byte
length, so it does not assume an integer EXP/SM byte count per tensor element.
Core FP8 support requires correctly typed FP8 tensors at the staging boundary;
it does not reinterpret an engine's opaque `uint8` cache or manage its scales.

For vLLM's unified recurrent-state pages, registration uses the engine's
`MambaSpec.shapes` and `dtypes` to expose each real state as a typed, borrowed
view. Each snapshot is one physical slot with the original logical block size.
The same grouping and block IDs drive raw and TLRC transfers. Gather/scatter
touch only state bytes; page padding and sibling layers remain unchanged in
the engine allocation. No numeric cast, model-name inference or extra repacking
copy is required. BF16 convolution state and FP32 recurrent state therefore
reach TLRC as their actual types, rather than as an opaque INT8 transfer pool.
Cache contents are layout-specific: use a fresh cache namespace when registered
state layouts change. Paper runs start each case with an empty L2 directory.
True `torch.int8` quantized tensors use TLRC DIRECT; integer tensors are not
eligible for EXP/SM/BOTH and their quantization parameters remain host-owned.

The TLRC JSON option `compression_mode` selects `exp` (default), `sm`, `both`,
or `direct`. The mode and both fields' backend/subchunk descriptors survive
per-key slicing and batched restore. DIRECT uses the core's algorithm-specific
datatype dispatch. NONE is intentionally the native LMCache raw path: disable
`tlrc_mode`; configuring a NONE container is rejected explicitly. Encoded modes
use an admission check that skips containers larger than their raw representation.

```text
vLLM or SGLang
  -> LMCache MP transfer
  -> GPU staging
  -> TLRC split/compress
  -> compressed CPU L1 / FS L2
  -> TLRC decompress/merge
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

- The external `tlrc.integrations.lmcache.codec` adapter translates tensor
  groups/options and canonical blobs through public TLRC APIs.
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
`lmcache/v1/multiprocess/client_lifecycle.py`. The vLLM and SGLang MP adapters
depend on this engine-neutral module for client lifecycle behavior.

Focused tests live in `tests/`: six upstream-derived manager/prefetch/engine modules
and their support utilities, plus TLRC configuration, allocator-wrapper,
publication/rollback and shared-client tests. The minimal fixtures retain real
native imports without the upstream global allocator substitutes. Tests use the
installed fork; the reference checkout is not a runtime dependency.

## TLRC Adapter Modules

The adapter lives in the TLRC package, outside the LMCache host tree:
[`tlrc.integrations.lmcache`](../tlrc/python/src/tlrc/integrations/lmcache/).
These modules translate public TLRC operations into the per-key blob contract.

| Adapter module | Capability |
|---|---|
| `options.py` | Configuration validation, codec/scheduler options and external-stream handoff. |
| `package.py` | Actual-size per-key container layouts, descriptor rebasing and combined restore metadata. |
| `io.py` | Byte views, canonical container checks, CPU prefixes and destination segment views. |
| `batching.py` | Whole-key byte admission and bounded immutable geometry reuse. |
| `reports.py` | Conversion and aggregation of core measurements for host counters. |
| `codec.py` | `TlrcBlobCodec` and `create_tlrc_blob_codec`; translates tensor-backed host objects and coordinates store/restore. |

## LMCache Compression Modules

The following host modules implement compressed-object ownership and coordination.
They keep LMCache allocation, publication and failure handling in the host runtime.

| File | Purpose |
|---|---|
| `lmcache/v1/distributed/l1_compression.py` | Stable aggregation point for the compressed L1 implementation. |
| `lmcache/v1/distributed/l1_compression_blob.py` | Compressed `MemoryObj` wrapper, original-layout metadata, and allocator ownership bridge. |
| `lmcache/v1/distributed/l1_compression_controller.py` | Batched store, restore, exact-size prefetch validation, rollback, and TLRC lifecycle orchestration. |
| `lmcache/v1/distributed/l1_compression_metrics.py` | Low-overhead in-process counters and status snapshots for the compressed path. |
| `lmcache/v1/mp_observability/subscribers/metrics/tlrc.py` | OpenTelemetry subscriber for TLRC MP events. |

## Host Integration Hooks and Dependencies

`requirements/build.txt` and `pyproject.toml` pin `grpcio`/`grpcio-tools` to
1.81.1, matching SGLang 0.5.20's minimum. `requirements/common.txt` requires
`grpcio>=1.81.1` and `protobuf>=6.33.5,<7` so installed runtimes can import
stubs produced by that generator. These dependency constraints support the
runtime's generated gRPC interfaces.

### Required Data-Path Extensions

| Host code location | Capability provided |
|---|---|
| `lmcache/v1/multiprocess/client_lifecycle.py` | Shared heartbeat, ping, timeout and chunk-size queries for both serving engines. |
| `lmcache/integration/vllm/vllm_multi_process_adapter.py` | vLLM MP request/transfer adaptation and client lifecycle handoff. |
| `lmcache/integration/vllm/recurrent_state_views.py`, `lmcache_mp_connector.py` | Validate unified recurrent-state regions, register zero-copy typed views, and regroup their transfer geometry while preserving engine block IDs, snapshot windows and allocation ownership. |
| `lmcache/integration/sglang/multi_process_adapter.py` | SGLang MP request/transfer adaptation and client lifecycle handoff. |
| `lmcache/v1/distributed/config.py` | Parses and validates `tlrc_mode`; restricts compressed objects to L2 adapters that report exact sizes during lookup. |
| `lmcache/v1/distributed/storage_manager.py` | Owns the compression controller and exposes compressed store, restore, publication, rollback, status, and shutdown hooks; also reports capacity-driven L1 store admission rejections. |
| `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py` | Selects compressed GPU-staging store/retrieve while preserving the original raw transfer branch. |
| `lmcache/v1/platform/cuda/cache_context.py` | Owns bounded, stream-ordered GPU staging shared by TLRC store and restore, separate from the regular raw transfer buffer. |
| `lmcache/v1/distributed/l1_manager.py` | Provides untracked allocation, exact per-key write reservation, unpublished writes, atomic prefix publication, wrapper replacement, and failure rollback. |
| `lmcache/v1/memory_management.py` | Provides allocator-owner resolution so logical compressed wrappers return their concrete blocks to the original allocator. |
| `lmcache/v1/memory_allocators/lazy_memory_allocator.py` | Exposes the host registration granularity for boundary-safe compressed-payload DMA. |
| `lmcache/v1/distributed/memory_manager/l1_memory_manager.py` | Returns the concrete allocator-owned object rather than a logical compressed wrapper. |
| `lmcache/v1/distributed/l2_adapters/base.py` | Provides an optional enriched lookup result carrying each key's exact stored byte length while retaining the original bitmap-only adapter contract. |
| `lmcache/v1/distributed/l2_adapters/fs_l2_adapter.py` | Captures existence and exact stored length in one asynchronous lookup stat, then reads into the fixed exact-size destination. |
| `lmcache/v1/distributed/storage_controllers/prefetch_controller.py` | Filters compressed hits without valid sizes, reserves exact per-key buffers, loads directly into them, and installs validated wrappers without a compact-copy stage; reports pending and in-flight high-watermarks. |

### Observability Extensions

These observability hooks are independent of compression correctness; they expose the
store, retrieve, and gather paths through LMCache's existing
event and OpenTelemetry infrastructure.

| Host code location | Capability provided |
|---|---|
| `lmcache/v1/mp_observability/event.py` | Declares TLRC MP event types. |
| `lmcache/v1/mp_observability/config.py` | Registers the TLRC metrics subscriber. |
| `lmcache/v1/mp_observability/subscribers/metrics/__init__.py` | Exports the subscriber through the standard metrics package. |
| `lmcache/v1/distributed/storage_controllers/eviction_controller.py` | Reports cumulative trigger, successful-eviction, and failed-eviction outcomes to the existing L1 controller status without changing its policy. |
| `lmcache/v1/distributed/storage_controllers/store_controller.py` | Reports pending-key and in-flight-task high-watermarks to preserve asynchronous backlog pressure after a drain. |

The counters are exposed under `GET /status -> storage_manager`:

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

Store uses `compress_tensor_groups_into(groups, allocate, external_stream=...)`.
After compression determines actual sizes, the adapter supplies each key's
`TlrcBlobLayout` to the host allocator callback. LMCache skips expanded objects,
allocates exact logical sizes, and retains candidates until the call finishes.
The core writes codec slabs directly into these CPU L1 destinations. The adapter
writes only the CPU prefix. No final encoded GPU package is assembled and no
controller-level CUDA wait is needed after the synchronous operation. Publication
still occurs only after the entire transaction succeeds; failures release all
unpublished candidates, including those completed in earlier byte batches.

`batch_bytes` is a positive integer, default 128 MiB. Store batches use logical
input bytes; restore buckets charge logical output plus stored payload bytes.
Logical output comes from the supplied tensor views' element counts and dtypes;
metadata storage extents include offsets and are not a batching byte count.
Both greedily pack whole keys without splitting them to fill a tail. An oversized
key progresses alone; the core's live-memory planner still owns physical GPU
admission and retries. The adapter caches at most 32 immutable geometry signatures
(dtype, shape, stride and generated names), never tensor pointers, offsets,
sidecars or allocator owners. Descriptor copies use the public native copy
constructor and preserve dynamic metadata.
The 32-entry cache retains at most 4096 tensor descriptions per signature;
larger requests are normalized without retaining their geometry.

`GPUCacheContext` owns one shared TLRC staging allocation for store and restore.
Whole-key capacity is the smaller of `store_batch_chunks` (default 16) and the
adapter's validated `batch_bytes` divided by the complete staging slot size.
A key larger than that byte target gets one slot; physical allocation failure
remains an error. The regular four-slot buffer and disabled/raw transfer path
keep their own contracts. The cache context exposes `tlrc_staging_capacity` and
`tlrc_staging_bytes` for inspecting the configured allocation.

In `multiprocess/modules/lmcache_driven_transfer.py`, store gathers contiguous
logical key runs in groups of up to four, using slices of existing GPU block IDs.
Skipped keys break a run rather than adding index concatenation or upload.
Restore fills a bounded codec batch and scatters in groups of at most four;
codec calls are not repeated for each scatter. Adapter byte/configuration
grouping may still split a staging batch. Whole APC-owned prefix keys are skipped
before decode; partial-key skips and sliding-window positions stay local to
each scatter. Raw members of mixed batches use normal H2D into the same slots.
Same-stream ordering protects slots until prior scatter readers finish.
The LMCache-driven transport routes a client's store/retrieve submissions through
the same affinity worker. Helpers using this shared context require serialized
host submission as well as the stream ordering; they are not independent
concurrent entry points into one staging allocation.

`MemoryObj.host_transfer_spec()` returns the concrete owner's byte offset and
host-registration granularity. Store copies consume those plain values; restore
passes them to the core with borrowed `PayloadSegment` views. Lazy L1 allocations use separately
registered regions; an individual DMA range stays within a registration boundary.
This changes neither the container layout nor the allocator's ownership policy.

Restore merges logical metadata offsets, not physical payload storage. Each per-key
section remains a borrowed HOST segment. The core admits complete tensor groups
and uploads their fields through its bounded input slots; it does not require an
adapter-owned GPU buffer for the complete bucket. Stored fields stay whole within
a segment; unused section alignment gaps need not be uploaded. Adjacent registered
fields within the same validated segment share a DMA when source gaps and
destination alignment permit; registration boundaries still split safe pieces.

The core drains partially submitted transfers on failure. Source MemoryObjs,
their read locks and destination buffers stay live until the synchronous call
returns or throws. The adapter adds no successful-path completion wait. LMCache
still owns allocator references, read-lock release and publication.

When `generate_report` is enabled, `tlrc_controller.metrics` includes `store_adapter_*`
and `retrieve_adapter_*` counters for CPU preparation, native API calls, transfer
bytes/calls, enqueue intervals and D2H completion waits. `*_sum` values accumulate;
`*_max` values are high-watermarks. `*_core_*` counters distinguish transfers and
assembly inside TLRC from copies performed by its adapter. Restore H2D traffic is
reported as `retrieve_core_input_h2d_*`; adapter H2D and device-payload allocation
counters are zero for this path. Direct store uses `store_core_output_d2h_*`;
adapter D2H and device-payload allocation counters are zero. Actual transfer bytes
may include coalesced initialized alignment gaps. Profiling events are
not created when reporting is disabled. Intervals with overlap must not be added
to infer end-to-end latency.
Controller compression wall time includes the destination-allocation callback,
prefix preparation and completed D2H. Allocation time is a nested interval;
`blob_write_ms` has no separate controller copy stage. Compare end-to-end
`store_host_ms`/`restore_host_ms` across implementations, not sums of these intervals.

The current compressed-at-rest mode requires tensor-backed CPU L1 memory and
the standard FS L2 adapter. GDS L1, per-adapter serde, and adapters without
exact-size lookup are rejected during configuration instead of falling back to
an ambiguous or partially supported path.

## Source Installation

The project Dockerfile installs this tree in both serving environments. First
resolve the serving framework together with this tree's requirements, following
the [benchmark setup guide](../../benchmarks/README.md). Then build against that
environment's resolved Torch installation. Use this source tree for the
TLRC-enabled host hooks:

```bash
export PYTHON=/path/to/serving-environment/bin/python

SETUPTOOLS_SCM_PRETEND_VERSION=0.5.5+tlrc.local \
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.5.5+tlrc.local \
  uv pip install --python "$PYTHON" --no-cache \
    --no-build-isolation --no-deps .

uv pip check --python "$PYTHON"
"$PYTHON" -I -c "import torch, lmcache.lmcache_native, lmcache.cuda_ops; from lmcache import device_ops; print(lmcache.__file__)"
```

Use `-I` for this installed-package check even when running it from the source
directory: a regular `python -c` would import the local `lmcache/` tree, where
the wheel's compiled extensions are not present. The printed path should be
inside the serving environment's `site-packages`.

TLRC must be installed in the same Python environment before enabling
`tlrc_mode`. CUDA source builds default to nvcc `-arch=all`, covering the
compiler's supported targets without a visible GPU. The wheel-build configuration
uses the same default. To narrow this extension only, prefix its install command
with `TORCH_CUDA_ARCH_LIST="8.6;9.0"` (numeric capabilities separated by semicolons).
Use `+PTX` when explicitly requesting an additional virtual target, for example
`8.6;9.0+PTX`. Invalid numeric targets are rejected by nvcc, not replaced with a
default. Do not export this setting into third-party package installs.

The architecture flag owner is `setup_extensions/build_profiles/cuda.py`.
It passes the selected flags only to `lmcache.cuda_ops`; the CUDA compiler
validates the requested targets. The cibuildwheel environment does not carry a
separate architecture list.

Persisted compressed objects must be canonical `TLRPK001` containers with
metadata v6 and valid descriptors. CPU L1 objects have process-local lifetimes.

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
  behavior and read-lock lifetime. Reservation and publication validate exact
  lengths, with one raw layout per object group.
- Store skips upstream all-null chunks and publishes only completed compressed
  objects. Context teardown reuses upstream's stream drain before freeing our
  staging area; it does not add another synchronization.
- L1 publication events carry `L1ObjectMeta`. Benchmark key counters are exposed
  under `/status`; token-level hit attribution uses separate metrics and units.

Serving validation covers model/connector compatibility, raw and compressed
store/retrieve, filesystem L2 hits and orderly shutdown. Unit tests and successful
installation do not establish those service-level properties.
