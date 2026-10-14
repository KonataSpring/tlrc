# LMCache v0.5.5 with TLRC codec integration

Upstream: [LMCache v0.5.5](https://github.com/LMCache/LMCache/tree/05a013b29da78cf2321b9b46ec5039dde2fb0bb0),
commit `05a013b29da78cf2321b9b46ec5039dde2fb0bb0`.
The [upstream README](https://github.com/LMCache/LMCache/blob/v0.5.5/README.md)
and Apache-2.0 `LICENSE` describe the upstream project.

## Responsibilities

LMCache owns keys, requests, worker routing, batches, the ordinary GPU staging
buffer, L1 allocation, CPU/GPU payload transfers, L2 storage, locks, eviction,
prefetch and completion callbacks. TLRC is an optional GPU codec at that boundary.
Disabling `tlrc_mode` selects the raw transfer path. Both variants use the same
selected host policies. `policy_optimizations` defaults to false: shared execution
and cache decisions follow v0.5.5, with the necessary layout/codec adaptations and
correctness checks. The same switch enables optional shared implementation,
cache-policy and TLRC-specific implementation optimizations. It does not control
the standalone TLRC core's kernels, planner or workspace defaults.

Store follows the upstream one-object batch: gather into the normal staging
views, encode on GPU, reserve an ordinary byte MemoryObj using the actual encoded
length, and call LMCache's `lmcache_memcpy_async_d2h`. Its existing finish-write
callback controls visibility. Objects larger than their original representation
remain eligible under the ordinary allocator/quota rules.
By default, encoding precedes the ordinary exact-size reservation, which rejects
existing keys and capacity failures. Subsequent objects may still be encoded and
admitted. With `--policy-optimizations`, existing L1 keys are skipped before
gather/encode; the actual reservation still arbitrates concurrent writers.
The first capacity failure stops further encoding in
that store batch, across object groups, while already submitted objects complete
normally. Key conflicts do not stop the batch, and later stores can retry. The
first rejected object's encoding cost is unavoidable without predicting its size;
no estimated compression ratio or raw-size bound controls admission.

Restore follows the host's existing batch and window traversal: LMCache copies
stored bytes with `lmcache_memcpy_async_h2d`, TLRC decodes into the normal staging
views, and the upstream kernel scatters those views into engine KV pages.
There is no independent compression queue, key-batch limit, staging pool, host
transfer scheduler, cross-key package merge, or codec-specific retention policy.

## Codec and object contract

Each key holds one canonical `TLRPK001` container. The adapter uses public TLRC
serialization/inspection APIs; it does not implement another format parser.
The GPU codec input and output are device-resident. Building a device container
includes a small host-generated metadata prefix and device payload assembly;
KV payload D2H/H2D belongs to LMCache. By default, LMCache receives the container
in an ordinary GPU byte tensor and the adapter copies its EXP/SM sections into
independent device payloads before decoding. With `policy_optimizations`, the
codec supplies a receive view whose starting offset aligns the RAW section when
present (otherwise the larger encoded section), and the adapter borrows EXP/SM
views directly. In both modes LMCache owns the receive tensor and copies the
unchanged container bytes using its normal H2D operation. The core always checks
codec alignment and stages compressed inputs when required. No persisted padding
or container offsets change. Adapter copies are included in integration wall
time; core-side alignment copies appear in its input D2D counters. The codec
returns a ready device container.
The ordinary Torch allocator's stream tracking retains that output through async
D2H. On restore, the host retains CPU objects through H2D and codec completion.
The enclosing host store owns unpublished reservations before D2H and drains
its stream once before rolling them back on copy failure. Restore errors drain
submitted work before the read context unwinds. The codec's ready-return and
container-assembly lifetime synchronization remain required; this integration
does not change the public synchronous encode/decode contract.
No upstream TTL or lock semantics are replaced.

CPU L1 objects use ordinary uint8 MemoryObj allocations, with their real byte
length and allocator alignment. No MemoryObj ownership wrapper or unpublished
allocation subsystem is used. FS lookup exposes actual stored lengths only for
compressed lookups. By default, L1 reserves variable-sized byte objects through
ordinary per-object allocation under the L1 lock, rolling back every reserved span
if the batch cannot be completed. With `policy_optimizations`, it uses one
allocator address transaction with physical alignment and first-fit free-block
checks. That planner uses detached descriptors and commits only when the whole
batch fits. Tensor-object construction failures roll back before publication in
both modes. The existing fixed and lazily grown CPU arenas both support this
path; there is no additional pool. Load plans, retention and completion remain
host-owned. Loaded containers are validated before
codec use. Unsupported L2 backends and per-adapter serde are rejected when TLRC is
selected; their upstream raw capabilities remain available.

Container inspection runs for both prefetch validation and restoration. With
`policy_optimizations`, parsed metadata is cached on the individual tensor-backed
MemoryObj and reused while bytes are immutable under host locks. Write admission,
logical-length changes and allocator release invalidate it; a new object at the
same address cannot inherit it. Without the switch, each inspection parses the
container again. This cache contains neither payload copies nor decode plans.
Device/layout validation and nvCOMP preflight/completion checks always run.

For unified recurrent state, the vLLM registration hook uses actual MambaSpec
shapes/dtypes to expose separate BF16/FP32 (or engine-declared) views without
numeric conversion. Logical block IDs/windows are preserved. State transfers do
not touch page padding or sibling storage. This shared layout compatibility hook
applies to raw and compressed registration and is recorded separately from codec
performance; the raw comparison therefore includes this explicit compatibility
adaptation. Cache namespaces must match their registered layouts.

## GPU prefix and lookup lifecycle

The default vLLM MP connector requests the native full-prefix lookup. It preserves
upstream `lmcache.mp.eager_prefetch` behavior (false by default): if enabled,
lookup may start when a request enters the waiting queue. GPU-local coverage
still determines which matched tokens need actual restoration.

When project `policy_optimizations` is enabled, lookup instead waits until the
scheduler supplies GPU coverage and requests the missing aligned suffix. The
existing IPC key carries the full token sequence for hashing and an aligned
`[start, end)` range. Windowed groups retain the overlap needed for restoration.
Fully GPU-covered complete chunks do not trigger L2 loads. Results remain
absolute token/chunk endpoints, while LMCache lookup counters count only the
range actually queried. Native full-prefix and optimized suffix lookup therefore
have different query populations; compare their counts as well as hit rates.
SGLang retains its native connector lookup scheduling in either mode.

By default, lookup and lock cleanup use the upstream independent hash computation;
transfers retain the upstream session hash cache and session-end behavior. With
`policy_optimizations`, lookup, lock cleanup and transfer share session-owned
incremental hashes.
Token replacement and hash access are atomic, and only hashes whose full token
prefix still matches can be reused. Empty lookup ranges return before hashing;
session-end touching consumes only hashes already used by lookup or transfer.
Hash caches end with their sessions rather than accumulating across requests.
The optimized lock-release path normalizes token ranges at the lookup boundary: it includes
the chunk containing the start, excludes an incomplete end chunk and intersects
the result with the recorded lookup and per-group lock windows. This protects
the partially GPU-covered chunk still needed by retrieve. Session hash queries
retain their strict alignment checks; raw and TLRC share this release path.

## L1 admission recovery

By default, a failed L1 reservation abandons the L2 load plan and falls back to
the already available L1 prefix or a miss. Periodic eviction remains active;
there is no demand-driven reclaim/retry on that path.

With `--policy-optimizations`, raw and TLRC CPU-L1 prefetches share one bounded
allocation-recovery path. The prefetch controller asks the existing eviction
controller to recover failed reservations once. Key conflicts do not trigger
recovery. Layouts, object grouping, retention decisions and successful
reservations are reused across the attempt. The following preview and commit
rules describe this opt-in path.

The configured policy supplies a bounded candidate snapshot in its normal order,
without constructing a full-cache list. Destination and salt isolation remain
policy-owned; a recovery spanning multiple isolated salts is declined. L1 protects
read/write-locked objects, temporary objects and queued or dispatching stores.
Submitted stores retain ordinary read locks through their I/O. Eligibility and
pending-store protection are checked under L1's lock. No codec-specific ranking,
forced unlock, retention override or new memory pool is introduced.

The allocator previews releases against a detached free-extent map, using the
same first-fit placement as ordinary variable-size allocation. A preview clones
only descriptors it modifies. Total free bytes and the largest extent provide
cheap rejection checks before a full placement preview. It coalesces only
adjacent free ranges and requires space for the complete failed batch. Free byte
count alone does not establish admission. L1 and allocator locks remain held
through preparation and commit, including exclusion of lazy arena expansion.
New views and metadata are prepared before commit. Only the new keys and victims
participate in dictionary updates; the full L1 object table is not copied. New
entries are inserted under the locks before old addresses are released, so an
insertion failure rolls back those entries while preserving every victim.
Eviction and allocation become visible together, without a second allocation race.
Rejected previews and failures before commit leave cached objects intact. A
notification failure after commit aborts the new unpublished reservations.

Recovery has a one-second preparation/lock-wait budget, scans at most 4,096
policy candidates (including entries later found protected) and bounds reclaimed
physical bytes by the failed batch's demand. Hitting a scan/time bound may leave
otherwise usable later candidates unexplored; it does not authorize forced eviction. Periodic and demand eviction are serialized without queuing behind
another recovery. There is no compaction, payload copying, CUDA synchronization,
disk access or wait for the periodic tick. Oversized batches are rejected without
eviction; unsuccessful admission remains an existing L1 prefix hit or a miss.
Only successful admission submits the normal L2 load. Other L1 backends retain
their allocation behavior.

Status reports expose attempts, committed reclaimed bytes, no-progress and busy
counts under `l1_eviction_controller`. `last_allocation_recovery` records initial
free bytes, largest extent, extent count, requested physical bytes, previewed
reclamation, candidate/eligibility counts and the outcome, including fragmentation
or timeout. Prefetch's
`allocation_retries` counts bounded recovery attempts and
`allocation_retry_successes` counts successful write reservations, not successful
L2 loads or decodes. Store admission, L2 deduplication, TTLs and partial-prefix
loading remain owned by their existing controllers.

In optimized lookup mode, the submitted range is frozen until completion. If the engine's usable GPU
prefix shrinks below it, the connector waits for completion, releases this
lookup's locks and falls back to local computation. It never advertises a suffix
as a complete remote prefix or frees in-flight I/O buffers. Lock cleanup is
clipped to the session's actual lookup range. Early queue-entry prefetch is not
used; lookup starts when GPU coverage is known, for both raw and TLRC.

The server's `storage_manager.tlrc` status separates capacity and key-conflict
rejections, objects skipped before encoding because they already exist, and
objects skipped after the batch exhausts capacity. Skip counters are published
once per completed or aborted host batch. Encode attempts remain visible while
in flight; completion counters are updated together. Lookup completion events include
`lookup_start_tokens` so partial-range hit counters remain interpretable.

## Configuration

The native server option is `--tlrc-mode` with a JSON object. Accepted codec keys:

- `compression_mode`: exp (default), sm, both, direct. NONE uses the disabled raw path.
- `algorithm`: parsed by the public TLRC algorithm domain; default ans.
- `codec_chunk_size`: positive uncompressed codec bytes; default 65536.

For example: `--tlrc-mode '{"compression_mode":"exp","algorithm":"ans"}'`.
The codec uses the host's external CUDA stream and normal TLRC device-operation
defaults. No cache batching or host DMA controls are accepted in the codec JSON.
INT8 is a genuine tensor type for DIRECT; EXP/SM/BOTH require floating-point types.
Quantization scales and zero points remain caller-owned.

The host switch is `--policy-optimizations` (off by default;
`--no-policy-optimizations` explicitly selects native shared execution and cache
decisions with the basic codec adaptation).
Programmatic configuration uses `StorageManagerConfig.policy_optimizations`.
vLLM connector configuration uses the same boolean under
`lmcache.mp.policy_optimizations`; set it together with the server flag. The
benchmark forwards its single switch to both endpoints and checks the server's
reported setting. It does not belong in the codec-only `--tlrc-mode` JSON.
The server status exposes `storage_manager.policy_optimizations` for raw and TLRC.
SGLang receives the shared server and codec behavior; its connector keeps its
native lookup scheduling. The switch does not add the vLLM suffix-lookup policy
to SGLang.

| Scope | Disabled | Enabled |
| --- | --- | --- |
| Shared lookup/hash preparation | Upstream independent lookup/cleanup hashing and native session use | Session hash reuse with atomic input snapshots and invalidation |
| vLLM lookup | Native full-prefix/eager-prefetch behavior | GPU-coverage-aware suffix lookup |
| Prefetch reservation failure | Native L1-prefix/miss fallback | One bounded reclaim/retry with reused preparation |
| Shared controller bookkeeping | Native periodic eviction and store queue behavior | Demand-recovery coordination and dispatch protection |
| TLRC store preparation | Encode, then ordinary reservation | Skip existing keys before encoding; stop after capacity rejection |
| TLRC metadata | Inspect on every use | Object-owned parsed metadata cache |
| TLRC restore payloads | Independent EXP/SM device copies | Aligned receive view and borrowed sections |
| TLRC variable-size L2 allocation | Ordinary allocations with full failure rollback | Atomic batch address planning |

Typed recurrent views, exact blob lengths, quota accounting, container validation,
stream/ownership safety and rollback apply in both modes. Raw and TLRC comparisons
must use the same switch value. Raw therefore retains the same necessary typed
layout adaptation; it is not an entirely unmodified upstream installation.

Use upstream options for storage policy, retention, concurrency and TTL. The
project benchmark sets read/write TTL to 1200 seconds for both variants, while
this source retains upstream defaults (300/600 seconds). `retain` is an upstream
prefetch policy, not a TLRC feature. This integration does not change upstream
behavior when operations outlive a configured lock TTL.

## Code locations

| Owner | Responsibility |
| --- | --- |
| `tlrc.integrations.lmcache.options` | Codec-only configuration parsing |
| `tlrc.integrations.lmcache.package` | Canonical device-container assembly and host inspection |
| `tlrc.integrations.lmcache.codec` | GPU encode/decode of one host object |
| `lmcache/v1/distributed/tlrc.py` | GPU codec bridge, exact-size reservations, batch capacity feedback and counters |
| `distributed/config.py`, `storage_manager.py` | Opt-in, capabilities and lifecycle wiring |
| `distributed/l1_manager.py`, `memory_manager/l1_memory_manager.py` | Atomic byte reservations and DMA-completed write rollback |
| `distributed/storage_controllers/eviction_controller.py`, `store_controller.py`, `distributed/eviction.py`, `eviction_policy/` | Bounded candidate scans under the configured policy; demand recovery and pending-store protection |
| `memory_management.py`, `memory_allocators/` | Variable-size address planning, object allocation and parsed metadata lifetime |
| `multiprocess/modules/lmcache_driven_transfer.py` | Codec hooks around upstream gather/scatter stages |
| `distributed/l2_adapters/base.py`, `fs_l2_adapter.py` | Optional length-bearing lookup contract |
| `distributed/storage_controllers/prefetch_controller.py` | Byte allocation descriptors and validation for variable-length objects |
| `integration/vllm/recurrent_state_views.py`, `lmcache_mp_connector.py` | Typed recurrent-state registration and GPU-prefix-aware lookup |
| `integration/vllm/vllm_multi_process_adapter.py`, `multiprocess/modules/lookup.py` | Aligned lookup ranges, absolute result endpoints and range-scoped lock cleanup |
| `multiprocess/session.py`, `engine_context.py`, `modules/blend/` | Shared incremental token hashing and session lifecycle |

Paths without the package prefix are relative to `lmcache/v1/`. Native/CUDA
kernels, staging allocation, TTL lock primitives and eviction policy follow upstream.
Upstream client lifecycle code and worker affinity are retained.

`GET /status -> storage_manager -> tlrc` reports encode attempts/successes/errors,
submitted/rejected stores and byte counts, decode attempts/successes/errors and
restored byte counts. Rejected reservations are not codec errors. Encode wall
cost includes container assembly; restore wall cost includes the preceding H2D
and decode, so neither is advertised as isolated kernel latency. These counters
are observational and do not control correctness or scheduling.

## Build and validation

The deployment uses separate vLLM/SGLang Torch environments. Build TLRC and LMCache
against each environment with no dependency replacement or build isolation.
The CUDA build profile defaults to all targets supported by nvcc and permits an
explicit per-build subset; grpcio/protobuf constraints support the selected
serving environments. These are build compatibility differences, not runtime
scheduling changes.

Library/adapter checks are under `src/tlrc/python/tests/integrations/` in the parent
repository. The retained LMCache tests under `tests/` follow their upstream files;
optional test dependencies and supported hardware are required. Developer probes
and performance results belong in the parent's ignored `.tmp/` directory.
