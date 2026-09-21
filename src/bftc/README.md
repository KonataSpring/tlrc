# bitfaith-tensor-compress (BFTC)

BFTC is a CUDA/NVIDIA nvCOMP based library for lossless tensor storage. Its default
representation splits floating-point tensors into `EXP` and `SM`, compresses
`EXP`, and preserves `SM`. Explicit compression modes also support independent
field compression, direct tensor compression, and uncompressed storage.

Release 0.2.0 uses the Python distribution `bitfaith-tensor-compress`, Python
module `bftc`, and C++ namespace `bftc`. CMake requires nvCOMP 5.3.0, whose
official archive/package version is `5.3.0.16`.

<!-- ------------------for lmcache+bftc------------------ -->
The Python package also provides an optional
`bftc.integrations.lmcache.codec` plugin. It exposes a compact, versioned
blob codec for LMCache compressed-at-rest objects without changing the core
in-memory `CompressionPackage` representation. LMCache MP mode uses contiguous
GPU staging slots whenever BFTC mode is enabled, avoiding raw CPU KV
staging while preserving framework-native paged KV layout. Compact blob payloads
use allocator-owned zero-copy views. LMCache gathers chunks into a reusable GPU
staging buffer, invokes the synchronous BFTC core in batches, and
publishes each compressed object only after its package data is ready.
<!-- ------------------for lmcache+bftc------------------ -->

The repository currently provides:

- A C++ library with a top-level API in [`include/bftc/bftc.h`](include/bftc/bftc.h)
- An optional ATen/libtorch adapter in [`include/bftc/aten.h`](include/bftc/aten.h)
- A Python package in [`python/`](python/) that wraps the same top-level workflow for `torch.Tensor`

## Repository Layout

```text
bftc/
|-- include/bftc/                Public C++ and optional ATen headers
|-- src/
|   |-- common/                  CUDA, memory, metrics, and workspace utilities
|   |-- split_merge/             Tensor split/merge CUDA primitives
|   |-- nvcomp_codec/
|   |   |-- common/              Shared codec options and buffer helpers
|   |   |-- batched/             Backend dispatch and pending/finalization facade
|   |   |-- high_level/          nvCOMP high-level manager implementation
|   |   `-- low_level/           Low-level batched codec and packed sidecars
|   `-- top/
|       |-- execution/           Sequential and stream execution strategies
|       |-- planner/             Compression/decompression memory planners
|       `-- package/             Container, metadata, loading, and validation
|-- python/
|   |-- csrc/binding/            Pybind registration and ATen ownership bridge
|   |-- src/bftc/                Public Python API, result types, and exports
|   |   `-- integrations/       Optional framework-specific adapters
|   `-- tests/                   Python and CUDA-facing tests
|-- cmake/                       CMake package configuration
|-- CMakeLists.txt               C++ build and install entry
`-- Dockerfile                   Standalone core development image
```

The `top/` layer owns orchestration. Codec backends and split/merge primitives
do not depend on it, while `common/` contains only infrastructure shared across
those layers.

### Development ownership

Choose a location by the behavior it owns. A feature spanning several layers
should extend each owner rather than put the whole workflow into one file.

| Location | Responsibility | Excluded responsibilities |
| --- | --- | --- |
| `include/bftc/` | Supported public native types, options, results, primitive and tensor APIs; optional ATen adapter | Private plans/sessions, framework cache objects or implementation helpers |
| `src/top/` | Tensor-view normalization, request validation, staging coordination and operation dispatch | Kernel bodies, vendor API implementation, serving policy |
| `src/top/planner/` | Batch grouping, budgets, bounds/capability queries, selection mapping, plan caches and reports | Running the data path, stream completion or package serialization |
| `src/top/execution/` | Plan execution, stream/event ordering, arenas, retries and cleanup | Binary format definitions or independent copies of planning policy |
| `src/top/package/` | Metadata/container encoding and validation, assembly, package ownership, file/mmap I/O | Serving keys, eviction/quota or scheduler policy |
| `src/nvcomp_codec/batched/` | Backend-neutral batch dispatch and pending/finalization lifecycle | Tensor-view scheduling or serving publication |
| `src/nvcomp_codec/high_level/`, `low_level/` | Backend-specific operations, state, workspace and packing | The other backend's private implementation or top-level requests |
| `src/nvcomp_codec/common/` | Shared codec options, validation, errors and internal contracts; existing API forwarding | General project policy or framework lifecycle |
| `src/split_merge/` | Bit layout, indexing, vectorized I/O, kernels and primitive launches | Compression, container interpretation or model detection |
| `src/common/` | Shared CUDA, allocation, workspace, checked arithmetic and runtime mechanisms | Package assembly, planner or cache policy |
| `python/csrc/binding/` | Argument/ATen conversion, lifetime handling, registration and core calls | A second implementation of codec, planner or format logic |
| `python/src/bftc/` | Python API normalization, types, exports and optional integration boundary | Native algorithms or host cache ownership |
| `python/tests/` | Focused correctness and compatibility tests | Experiment runners or production implementation |

The native dependency direction is `top -> codec / split_merge / common`.
Codec and split/merge do not call one another or include private `top/` headers.
Lower layers may consume shared public value types without calling upper-layer
operations. Package assembly may consume plan/layout data; serialization must
not run planner policy or execution strategies. Serving adapters use public
BFTC APIs; framework-specific layout, allocation and lifecycle stay
outside the native core. The optional ATen header is the explicit Torch boundary.

Private declarations stay with their owner under `src/`; only supported caller
contracts go into installed `include/bftc/`. Prefer direct, narrow includes over
umbrella headers. Helpers remain local until independent production consumers
justify sharing; a `common` or `utils` name does not justify moving policy there.

For additions, changes, moves and removals, update the owning implementation,
declarations, callers, CMake registration, Python exports, affected docs and
regression coverage together. `BFTC_SPLIT_MERGE_SOURCES` owns primitives;
`BFTC_CORE_SOURCES` owns the remaining native implementation. The Python
CMake embeds that core inventory and separately lists binding sources. Preserve
one implementation and update all callers in a breaking migration; do not add
legacy import aliases or forwarding shims. Check references before removing a symbol;
public or persisted contracts require an explicit compatibility decision.

Request validation lives in `top/request_validation.*`, package validation in
`top/package/validation.*`, and pure selection in `top/selection.*`.
Bindings depend only on this narrow selection contract. Prepared-plan/cache
logic belongs to `top/planner/decompress_plan.*`; its fingerprint and LRU
behavior are unchanged. Package allocation/movement/free belongs to
`top/package/buffers.*`, while generic memory mechanisms remain in common.
Obsolete umbrella headers and duplicate internal forwarding entry points have
been removed.

Representation changes have explicit owners: `split_merge/cluster_packing.cuh`
owns field packing and bounded tails; `top/planner/representation.h` owns mode,
raw-span and DIRECT input-type decisions; `top/planner/execution_plan.*`
owns complete tensor groups, worker assignment, batches and global rounds.
`top/execution/executor.cpp` executes EXP/SM/BOTH/DIRECT through one framework;
`top/execution/copy_only.cpp` handles NONE before codec resources are created. Mode policy must not be independently reimplemented per scheduler
or framework. Use `SplitEncoding.exp_bytes(N)` and `sm_bytes(N)`; packed fields
are not necessarily an integer number of bytes per element.

### Scalar tensor layouts

The core, Python binding and optional ATen adapter support ranks **0 through 8**.
A rank-0 tensor has `shape=[]`, `strides=[]`, `numel=1`, and is contiguous.
It is distinct from a rank-1 singleton `[1]` and an empty `[0]` tensor.
A scalar view at storage offset `k` requires `k + 1` storage elements;
negative offsets, inconsistent scalar contiguity and overflowing extents are rejected.

All five compression modes retain scalar rank and storage-offset semantics,
including metadata/file round-trips, selection and reused outputs. Only the
split/merge launch descriptor maps a scalar to a one-element execution layout;
the tensor API and persisted metadata never change it to `[1]`.
There is no change to cluster packing, codec chunk size, the container layout,
or metadata version 6. Older builds that reject rank 0 cannot read scalar packages.

Scalar acceptance is covered by `python/tests/test_scalar_tensors.py` and
`tests/test_scalar_split_merge.cpp`; the latter links only `bftc::split_merge`
and CUDA runtime. The optional `tests/aten/` CMake project checks an installed
`bftc::core` against the selected Torch environment using `test_scalar_aten.cpp`.

## C++ API

### Floating-Point Representation

EXP contains exponent bits; SM contains the sign and explicit mantissa bits.
Fields are packed in logical element order, least significant bits first in
each byte. Clusters never cross tensor boundaries.

| Precision | Elements per storage cluster | EXP bytes per cluster | SM bytes per cluster |
|---|---:|---:|---:|
| BF16 | 1 | 1 | 1 |
| FP32 | 1 | 1 | 3 |
| FP16 | 8 | 5 | 11 |
| FP8 E5M2 | 8 | 5 | 3 |
| FP8 E4M3FN | 2 | 1 | 1 |

For `N` elements, each field occupies `ceil(N * field_bits / 8)` bytes.
Only the final byte of each field may contain zero padding. Tensor payload
alignment and container metadata are accounted separately. Use
`split_encoding_for_precision(precision).exp_bytes(N)` and `.sm_bytes(N)`
instead of multiplying by an integer byte count per element.

This split representation is used by `EXP`, `SM`, and `BOTH`, for all execution
modes and both codec backends. `NONE` and `DIRECT` bypass split/merge. The kernel execution width may cover several storage clusters;
contiguous, aligned input/output uses vector accesses, while strided views and
tails use the same bitstream with bounded scalar accesses. No float conversion
or quantization is performed, including for NaNs and signed zero. FP8 support
refers to E5M2 and E4M3FN, not FNUZ variants. Quantization scales belong to the
caller and must be preserved along with the encoded tensors where applicable.

Package metadata and its binary format use version **6**. The 8-byte magic
values are `BFTCPK01` for the container and `BFTCMTA1` for its binary metadata.
The container header remains 64 bytes. Previous magic values and older metadata
versions are rejected; regenerate persisted packages and LMCache blobs after
upgrading. There is no legacy import, namespace alias, or FP16 encoding switch.

### Compression Modes

Set `CompressTensorViewsRequest.compression_mode` (or
`AtenSplitCompressRequest.compression_mode`). It is independent of algorithm,
codec backend and execution mode; the default is `CompressionMode::EXP`.

| Mode | Input to nvCOMP | Unencoded data | Restore |
| --- | --- | --- | --- |
| `NONE` | No codec call | Original tensor bytes | Byte copy only |
| `EXP` | Packed exponent field | SM | Decode EXP, then merge |
| `SM` | Packed sign/mantissa field | EXP | Decode SM, then merge |
| `BOTH` | EXP and SM as independent buffers | None | Decode both, then merge |
| `DIRECT` | Original tensor bytes, without splitting or reordering | None | Decode original bytes; no merge |

`NONE` is not "split but do not compress". Necessary input/output storage copies
still occur. Contiguous views copy their logical bytes starting at storage_offset;
they do not include unrelated prefix storage. Noncontiguous views preserve the
declared storage span, including gaps, without a hidden gather/reordering kernel.
Such noncontiguous NONE/DIRECT restores require the original storage offset and a
sufficient destination span. No mode changes dtype or quantizes values.

The mode is persisted in metadata; restoration takes its mode from the package,
not a second caller flag. `NONE`/`DIRECT` use the primary (`exp_payload`) section
for original bytes and leave `sm_payload` empty. Section names are API names;
they do not imply exponent splitting in these modes. EXP and SM both have their
own storage kind, backend, sizes, offsets and LOW_LEVEL subchunk size tables.

### Direct Codec Input Types

The mapping is algorithm-specific, based on nvCOMP **5.3.0.16** headers and the
[official C API](https://docs.nvidia.com/cuda/nvcomp/c_api.html). A codec type is
not a numeric cast: input bits are never converted to another floating precision.

| Algorithm | BF16 / FP16 | FP32 | FP8 E5M2 | FP8 E4M3FN |
| --- | --- | --- | --- | --- |
| ANS | `FLOAT16` (all half-precision formats) | `CHAR`, byte fallback | `CHAR`, byte fallback | `FLOAT8_E4M3` |
| Bitcomp | `USHORT`, 16-bit words | `UINT`, 32-bit words | `UCHAR` | `UCHAR` |
| Cascaded | `USHORT`, 16-bit words | `UINT`, 32-bit words | `UCHAR` | `UCHAR` |
| LZ4 | Generic bytes | Generic bytes | Generic bytes | Generic bytes |
| Snappy | Generic bytes | Generic bytes | Generic bytes | Generic bytes |
| Deflate | Generic bytes | Generic bytes | Generic bytes | Generic bytes |
| GDeflate | Generic bytes | Generic bytes | Generic bytes | Generic bytes |
| Zstd | Generic bytes | Generic bytes | Generic bytes | Generic bytes |

LZ4 bitshuffle is not enabled. Bitcomp/Cascaded operate losslessly on same-width
integer bit patterns; they are not advertised as native floating-point codecs.
Packed EXP/SM fields remain byte streams, not complete floating-point values.
They therefore use `CHAR`, including when the original tensor was FP16/FP8.
Existing per-algorithm/backend chunk limits still apply. Typed direct chunks must
respect element width; LOW_LEVEL chunks also preserve the queried nvCOMP buffer
alignment. Unaligned direct views use an aligned temporary and byte copy only
when needed.

With `generate_report=1`, `LibraryRunReport` contains `compression_mode`,
`codec_data_types` and `direct_byte_fallbacks`, aligned with `per_tensor`.
The descriptor's `exp_codec_data_type` persists the actual direct codec choice
even with reporting disabled. The fallback flag identifies ANS inputs without a
native floating mode; generic byte-oriented algorithms simply report `CHAR`.

The tensor-view API derives codec types from the representation and original
precision; `CodecOptions.data_type` does not override that policy. The standalone
byte-buffer codec API still uses its explicitly supplied `data_type`.

All five modes retain the public allocator/RAII ownership contract. Temporary
arenas use `DeviceBufferOwner` and the stream-ordered workspace pool when enabled.
LOW_LEVEL sessions, including pinned staging, follow `workspace_reuse` and end
with their owning operation. Final payloads are allocated at measured size via
`PackageBufferAllocator`, never from the workspace pool; CUDA Python packages
remain PyTorch-owned. Final assembly uses one byte gather per section (or a
direct asynchronous copy for a single part), initializing only padding rather
than clearing bytes that will be overwritten. LOW_LEVEL packing also initializes
padding in its existing copy kernel; a single subchunk needs only a direct copy.
No deferred codec status/size finalization across batches is added.

All encoded modes schedule complete tensor groups. BOTH's fields remain paired
on one worker, with one normal split and one merge per tensor. Storage clusters
are a field layout, not scheduling units. Codec calls group compatible effective
backend/configuration/input types; DIRECT may therefore have several codec runs.

SEQUENTIAL uses one group per batch. SINGLE_STREAM batches whole groups by byte
budget. MULTI_STREAM assigns groups by descending estimated byte cost, breaking
ties by original index, then admits at most one batch per worker into each global
round. Completion order never changes metadata or per-tensor report order.
The budget is sampled after input staging. Peak estimates include raw final
payloads, previously retained compressed results, session workspaces and active
scratch, and separately the overlap with the newly allocated final payload and
assembly scratch. Pre-existing inputs/outputs are already reflected in free GPU
memory and are not deducted twice. The fraction is a scheduling target, not a
hard allocation cap: an oversized indivisible group runs alone.

Arena allocation failure drains submitted work and bisects only at complete
group boundaries; single-group failures propagate. Final payload allocation
failure propagates without re-encoding or spilling. NONE allocates independent
output and performs only copies and readiness waits, with no codec runs, sessions,
worker pool or transform arenas. Reports count encoded fields as `task_count`
and distinct tensors as batch `tensor_count`; they do not change completion checks.
CUDA timing events are read after normal completion, without per-batch host waits.
Single-group transforms use the existing single-tensor kernels; larger groups
use the batched kernels without changing cluster packing. DIRECT only stages
misaligned parts, leaving already aligned inputs/outputs in place.
Cross-round dependencies connect only different streams that participate in the
next round; same-stream and terminal-round barriers are omitted. Worker results
join the main stream with events before the final public completion wait.

Focused acceptance (one Linux/CUDA environment, no serving workloads):

```bash
cmake -S src/bftc -B build/core -DBFTC_CUDA_ARCHITECTURES=86 -DBFTC_BUILD_CORE_TESTS=ON
cmake --build build/core -j2
build/core/bftc_execution_plan_test --planner-only
build/core/bftc_execution_plan_test
python -m pytest src/bftc/python/tests/test_unified_execution.py --require-cuda -q
# Full core/binding and optional BFTC adapter contract suite (no serving services):
python -m pytest src/bftc/python/tests --require-cuda -q
```

The native test uses test-executable-only CUDA allocation wrapping; production
contains no allocation-failure switch. These correctness checks are not performance
evidence and do not replace separate integration acceptance.

The main public entry points are:

- `bftc::tensors_split_compress`
- `bftc::tensors_decompress_merge`
- `bftc::load_compression_package_from_file`
- `bftc::save_compression_package_to_file`
- `bftc::serialize_compression_package_meta_binary`
- `bftc::deserialize_compression_package_meta_binary`
- `bftc::serialize_compression_package_container_prefix`
- `bftc::compression_package_container_declared_size`
- `bftc::inspect_compression_package_container`

At a high level, the default `EXP` workflow is:

1. `tensors_split_compress` accepts tensor views
   - host or device input views are supported
   - the library stages to device only when needed
2. The library splits each tensor into `EXP` and `SM`
   - `EXP` is compressed with nvCOMP
   - `SM` is stored raw
3. `tensors_decompress_merge` takes the `CompressionPackage`
   - decompresses `EXP`
   - merges `EXP + SM`
   - writes directly into caller-owned output tensor views

The public C++ API is intentionally centered on the tensor-view workflow:

- `tensors_split_compress`
  - accepts host or device input views
  - stages to device only when needed
  - avoids first packing a synthetic `merge_payload`
  - returns a `CompressionPackage`
- `tensors_decompress_merge`
  - takes a `CompressionPackage` plus caller-owned output views
  - accepts host or device package payloads
  - accepts host or device output views
  - stages only when needed
  - merges directly into the provided output tensors
  - does not materialize an intermediate merged-payload package
- `load_compression_package_from_file`
  - rebuilds a full `CompressionPackage` from the single-file BFTC package container
  - supports the same `DEVICE_STAGED` and `HOST_MMAP` targets
- `save_compression_package_to_file`
  - writes a full `CompressionPackage` as one single-file BFTC package container
  - accepts HOST or DEVICE payloads; DEVICE payloads are staged through a bounded pinned buffer

The older explicit merged-payload package-flow implementation has been removed.
Format/tooling work should use the tensor-view API plus `CompressionPackage`
metadata serialization directly.

## Public Configuration

### `CodecOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `algorithm` | `ANS`, `BITCOMP`, `CASCADED`, `GDEFLATE`, `DEFLATE`, `LZ4`, `SNAPPY`, `ZSTD` | `ANS` | Selects the nvCOMP codec family used for the `EXP` stream. |
| `data_type` | `CHAR`, `UCHAR`, `SHORT`, `USHORT`, `INT`, `UINT`, `LONGLONG`, `ULONGLONG`, `FLOAT16`, `FLOAT8_E4M3` | `CHAR` | Explicit type for byte-buffer codec primitives. Tensor-view modes derive the type as described above. |
| `chunk_size` | Positive integer byte count (`> 0`) | `65536` | Internal chunk size passed to the nvCOMP manager. |
| `cascaded_internal_chunk_bytes` | Integer byte count in `[512, 16384]` | `4096` | Cascaded internal chunk size; official nvCOMP docs recommend this range and `4096` as the default. |
| `cascaded_rles` | Non-negative integer count (`>= 0`) | `4` | Number of RLE stages in the cascaded pipeline. |
| `cascaded_deltas` | Non-negative integer count (`>= 0`) | `2` | Number of delta stages in the cascaded pipeline. |
| `cascaded_use_bp` | `0`, `1` | `1` | Enables or disables final bitpacking in cascaded compression. |
| `bitcomp_algorithm` | `0`, `1` | `0` | Bitcomp mode: `0` is the default algorithm, `1` is the sparse-data algorithm. |
| `deflate_algorithm` | `0`, `1`, `2`, `3`, `4`, `5` | `1` | Deflate compression level from highest-throughput / entropy-only (`0`) to lowest-throughput / highest-compression (`5`). |
| `gdeflate_algorithm` | `0`, `1`, `2`, `3`, `4`, `5` | `1` | GDeflate compression level from highest-throughput / entropy-only (`0`) to lowest-throughput / highest-compression (`5`). |
| `ans_scheme` | `AUTO`, `RANS` | `RANS` | Selects the ANS scheme when `algorithm=ANS`. |
| `checksum_mode` | `NO_CHECKSUM`, `COMPUTE_AND_VERIFY` | `NO_CHECKSUM` | Controls checksum generation and verification. |
| `bitstream_mode` | `NVCOMP_NATIVE`, `RAW` | `NVCOMP_NATIVE` | Controls whether nvCOMP writes its native wrapped bitstream or the raw algorithm stream. |
| `decompress_backend` | `default`, `cuda`, `gpu`, `hardware`, `hw`, `de` | `"cuda"` | `cuda`/`gpu` explicitly select CUDA SM execution; `default` allows nvCOMP to choose; `hardware`/`hw`/`de` require a supported algorithm and decompression engine. |
| `sort_before_hw_decompress` | `0`, `1` | `0` | Enables pre-sort optimization for hardware decompression paths where supported. |

### `SchedulerOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `execution_mode` | `SEQUENTIAL`, `SINGLE_STREAM`, `MULTI_STREAM` | `SINGLE_STREAM` | Chooses the top-level scheduling strategy. |
| `max_concurrent_streams` | Non-negative integer count (`>= 0`) | `0` | Caps stream concurrency in multistream execution; `0` means implementation default. |
| `batch_memory_fraction` | Floating-point value in `(0, 1]` | `0.90` | Fraction of current free GPU memory considered usable for automatic byte-aware batching. |
| `batched_codec_backend` | `HIGH_LEVEL`, `LOW_LEVEL` | `LOW_LEVEL` | Chooses the batched codec backend. `LOW_LEVEL` uses nvCOMP batched low-level APIs with explicit `codec_opts.chunk_size` sub-chunking and backend-aware metadata. `HIGH_LEVEL` uses nvCOMP high-level batched managers. Both require `bitstream_mode=NVCOMP_NATIVE` for batched package semantics. |
| `workspace_reuse` | `0`, `1` | `0` | Reuses internal stream-ordered workspaces across batches. Final package payloads never enter the workspace pool. |
| `pinned_host_outputs` | `0`, `1` | `0` | Uses pinned host memory for library-owned HOST compression package payloads where applicable. |
| `use_default_stream` | `0`, `1` | `0` | Forces use of the CUDA default stream instead of a caller-provided external stream. |
| `external_stream` | CUDA stream handle or `nullptr` | `nullptr` | Lets callers bind work to a non-default CUDA stream. |

### `SplitMergeOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `gpu` | Integer device index (`>= 0`) | `0` | Selects the CUDA device used for staging and compute. |
| `use_default_stream` | `0`, `1` | `0` | Uses the CUDA default stream for the split/merge stage helpers. |

### `ReportOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `generate_report` | `0`, `1` | `0` | Enables or disables timing/statistics collection and report construction. |

When reports are enabled, `LibraryRunReport.batch_planner` records byte-aware
planning and retry observability for `SINGLE_STREAM` and `MULTI_STREAM`.
It includes budget provenance (`budget_source`, CUDA free/total memory,
fraction, and usable bytes), planned and executed batch lists,
per-batch timing, estimated memory breakdown, real EXP/SM/stored byte totals,
task indices, public tensor indices, names, layer names, and multistream
stream/round planned-load summaries. Retry observability includes
`oom_retry_count`, `oom_retry_split_count`, and `oom_retry_max_depth` for codec
retries, plus `split_merge_oom_retry_count`,
`split_merge_oom_retry_split_count`, and `split_merge_oom_retry_max_depth` for
batched split/merge retries. `SEQUENTIAL` keeps this report disabled because it does
not use the batched planner.

Byte-aware scheduling changes only internal execution policy (batch grouping,
round scheduling, and OOM retry behavior). It does not change the compression
package format, metadata schema, tensor descriptor semantics, or decode output
correctness.

### `DecompressSelection`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `tensor_names` | List of tensor names | Empty | Select specific tensors by name. |
| `layer_names` | List of layer names | Empty | Select specific layers by layer label. |
| `tensor_indices` | List of non-negative tensor indices | Empty | Select specific tensors by recorded tensor index. |
| `decompress_all` | `0`, `1` | `1` | `1` decompresses everything; `0` requires one or more selectors above. |

## Package Container And Metadata Serialization

`CompressionPackageMeta` is produced by the core compression path and can be
serialized independently of `exp_payload` / `sm_payload`.

The public C++ API exposes:

- `bftc::serialize_compression_package_meta_binary(...)`
- `bftc::deserialize_compression_package_meta_binary(...)`
- `bftc::load_compression_package_from_file(...)`
- `bftc::save_compression_package_to_file(...)`
- `bftc::serialize_compression_package_container_prefix(...)`
- `bftc::compression_package_container_declared_size(...)`
- `bftc::inspect_compression_package_container(...)`

The metadata helpers only encode/decode metadata. They do not serialize payload
buffers by themselves. `load_compression_package_from_file(...)` is the full
package loader: it reads binary metadata, validates payload sizes, and returns a
host-mapped or device-staged `CompressionPackage` without changing package
format. `save_compression_package_to_file(...)` is the matching package writer:
it stores a fixed container header, binary metadata, EXP payload, and SM payload
in one file.

`BFTCPK01` is the single physical container format for both file-backed
packages and in-memory cache objects. The layout is always `[64-byte
header][binary metadata][EXP payload][SM payload]`.
`serialize_compression_package_container_prefix(...)` returns the canonical
header and metadata prefix without copying either payload.
`compression_package_container_declared_size(...)` validates only the fixed
header and canonical section layout, allowing cache compaction to discover the
used byte count without deserializing tensor metadata.
`inspect_compression_package_container(...)` validates a host-resident
container and returns its metadata and section offsets without copying EXP or
SM. Its backing storage may be larger than the declared container, which lets
capacity-sized cache buffers be inspected before compaction.

For `DEVICE_STAGED`, `PackageLoadOptions.staging_chunk_bytes` is the per-buffer
CPU staging size. `PackageLoadOptions.staging_memory` selects pinned or pageable
host staging. Pinned staging is the default and gives CUDA the best chance to
overlap host file reads with the previous chunk's H2D copy. Pageable staging is
available as an experimental path to avoid expensive pinned allocation/free cost
when measuring loader behavior. Reported `payload_read_ms` remains host read
time, while `host_to_device_ms` is measured with CUDA events when
`PackageLoadOptions.collect_io_metrics` is enabled; because read and H2D can
overlap in the pinned path, their sum is not expected to equal loader wall time.
This package I/O switch is separate from `ReportOptions.generate_report`, which
controls split/compress/decompress reports. Higher-level benchmark flows bind
`collect_io_metrics` to `generate_report` by default, while standalone
loader/save experiments can enable it independently.

The intended runtime-facing flow is:

- `CompressionPackageMeta` in memory
- compact binary metadata bytes for storage or transport
- `CompressionPackageMeta` restored from those bytes

The runtime package-file path and the LMCache integration store these metadata
bytes inside the same single-file BFTC container. LMCache keeps one
independently evictable `BFTCPK01` package per cache key; this changes object
granularity, not the physical format. Optional debug metadata dumps are not part
of the default package layout.

## Optional ATen Adapter

If your downstream C++ project uses ATen/libtorch tensors, you can include:

- [`include/bftc/aten.h`](include/bftc/aten.h)

This header is intentionally header-only. It does not change the core
`bftc` target dependencies, so plain C++ consumers do not need Torch.

The adapter provides:

- `bftc::AtenTensorEntry`
- `bftc::AtenSplitCompressRequest`
- `bftc::AtenDecompressMergeRequest`
- `bftc::AtenDecompressMergeResult`
- ATen-friendly overloads of:
  - `bftc::tensors_split_compress(...)`
  - `bftc::tensors_decompress_merge(...)`

These overloads:

- accept `at::Tensor` inputs directly
- preserve shape/stride/storage_offset information
- map libtorch tensors into the existing tensor-view workflow
- allocate ATen outputs directly on CUDA during decompression by default
- allow caller-provided ATen output entries for explicit output reuse
- use only documented ATen tensor metadata APIs

For tensors with `storage_offset() != 0`, the adapter intentionally does not
guess the backing storage base pointer through undocumented storage internals.
Instead, populate `AtenTensorEntry.storage_base_ptr` explicitly for those
inputs. Tensors with `storage_offset() == 0` work directly from `tensor.data_ptr()`.

When using this adapter in a downstream CMake project, keep:

```cmake
find_package(bftc CONFIG REQUIRED)
find_package(Torch REQUIRED)
```

The core `bftc` package config does not force a Torch dependency.

Minimal shape:

```cpp
#include <bftc/aten.h>

std::vector<bftc::AtenTensorEntry> entries;
entries.push_back({"w1", some_aten_tensor, "layer0", 0});

auto compressed = bftc::tensors_split_compress(entries);
auto restored = bftc::tensors_decompress_merge(
    compressed.package,
    bftc::DecompressSelection{},
    c10::Device(c10::DeviceType::CUDA, 0));
```

## Compression Package Layout

`CompressionPackage` is descriptor-driven. Downstream readers must treat
`CompressionPackageMeta.tensors[*].exp_payload_offset` and
`CompressionPackageMeta.tensors[*].sm_payload_offset` as authoritative.

In particular:

- `SM` payload is currently stored tightly
- `EXP` payload may include alignment padding between tensor parts
- `CompressionPackageMeta.payload_holes` indicates whether such padding is present
- `CompressionPackageMeta.payload_alignment` records the alignment used for `EXP`
- LOW_LEVEL packages also store
  `TensorPartDescriptor.exp_low_level_subchunk_compressed_sizes` so decompression
  can build nvCOMP sub-chunk tables directly from metadata

That means low-level consumers must not assume:

- `exp_payload_bytes == sum(exp_stored_bytes)`
- the next `EXP` block starts immediately after the previous one

Always slice payloads through the recorded descriptor offsets and sizes.

## Workspace Reuse Notes

`SchedulerOptions.workspace_reuse` controls reuse of
`bftc`-managed device-side temporary buffers only. It does not control
nvCOMP/backend-internal scratch allocation; report-enabled scratch
observability records those allocations separately where the backend exposes
them.

When enabled, the internal workspace pool uses a per-device adaptive soft cache
limit. It combines a stable total-memory cap with a throttled free-memory cap:

- static cap = `clamp(totalGlobalMem * 0.10, 256 MiB, 2 GiB)`
- dynamic cap = `freeMem * 0.25`
- effective limit = `min(static cap, dynamic cap)`

`freeMem` is sampled with `cudaMemGetInfo(...)` when a device pool is first
used, then refreshed during release/recycle only when either:

- at least `64` buffers have been returned since the previous refresh
- the returned buffer is at least `128 MiB`

This is an internal policy, not a public runtime knob yet. If you need to tune
it for your environment, edit the constants in:

- [`src/common/workspace_pool.cpp`](src/common/workspace_pool.cpp)

Look for:

- `kWorkspaceReuseSoftLimitRatio`
- `kWorkspaceReuseSoftLimitMinBytes`
- `kWorkspaceReuseSoftLimitMaxBytes`
- `kWorkspaceReuseFreeMemLimitRatio`
- `kWorkspaceReuseFreeMemRefreshReleaseCount`
- `kWorkspaceReuseFreeMemRefreshLargeBufferBytes`

Prepared decompression plans are cached separately from `workspace_reuse`.
That cache is CPU-side metadata/planning state, not GPU workspace. Its capacity
is adaptive based on package tensor count, with internal bounds currently set in
[`src/top/tensor_view.cpp`](src/top/tensor_view.cpp):

- minimum capacity = `16`
- maximum capacity = `128`
- suggested capacity grows by roughly one cache entry per `8` tensors, rounded
  up to a power of two

## Host/Device Transfer Notes

Host/device staging copies owned by `bftc` are stream-ordered with
`cudaMemcpyAsync` and synchronized only at API/lifetime boundaries. The public
API remains synchronous: returned packages and output tensors are ready to use.

`SchedulerOptions.pinned_host_outputs` controls only library-owned HOST
compression package payloads:

- default `0`: HOST package payloads use normal pageable host memory
- `1`: HOST package payloads returned by compression use pinned host memory
  where applicable

The library does not register or replace caller-provided CPU tensors. If a
caller passes an already-pinned CPU tensor as input or reusable output, CUDA can
still benefit from the async transfer path naturally.

## Requirements

- CMake 3.24+
- A compiler toolchain with C++17 support and CUDA language support
- CUDA Toolkit 13.x (validated target). The project still compiles against CUDA 12 in principle since `find_package(CUDAToolkit)` accepts either, but **only CUDA 13 is officially supported**; CUDA 12 builds are out of scope for our Docker image and are not regression-tested.
- NVIDIA nvCOMP for CUDA 13 (`*_cuda13-archive.tar.xz`), installed with the CMake package files available to `find_package(nvcomp REQUIRED)`
- NVIDIA driver compatible with CUDA 13 (Linux >= 525.60.13 for nvCOMP 5.x; CUDA 13 requires a newer driver per the [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/))

### GPU Compatibility

`bftc` itself has no architecture floor beyond what nvCOMP requires. nvCOMP supports compute capability >= 6.0 (Pascal) and recommends >= 7.0 (Volta and newer). The project has been validated on Ampere (CC 8.6, e.g. RTX 3090, RTX A6000) and is expected to work on any Volta/Turing/Ampere/Ada/Hopper/Blackwell GPU paired with a matching CUDA Toolkit. Pin `BFTC_CUDA_ARCHITECTURES` to your target architectures to keep build time and binary size in check.

## Installation

`bftc` supports two deployment paths. Pick whichever matches the
environment you are working in:

- **Local install** - build the C++ core directly on the host and install the
  PyTorch bindings into the active Python environment. Best for development on
  a single workstation. The CUDA Toolkit and PyTorch are assumed to be
  preinstalled by you, and **nvCOMP must also be installed manually before
  cmake is invoked** - there is no auto-install step on this path. See
  [Install nvCOMP (prerequisite)](#install-nvcomp-prerequisite) for the
  recommended way to get it onto the host.
- **Standalone Docker install** - build a self-contained image for isolated
  `bftc` development and smoke testing. It bakes in the CUDA Toolkit,
  nvCOMP, PyTorch, and a prebuilt copy of `bftc`, but it is not the
  deployment image for the integrated vLLM/SGLang/LMCache serving stack. For
  those engine-specific images, use the workspace-level Docker files under
  [`../../docker/`](../../docker/).

### Local Install

The local path consists of four steps the user runs sequentially: install
nvCOMP as a prerequisite, build the C++ core, install it into a prefix, and
finally install the PyTorch bindings into the active Python environment. An
optional uninstall recipe is at the end.

> Unlike the Docker path, the local install does **not** auto-install nvCOMP
> for you. Make sure step 1 below succeeds before running cmake in step 2.

#### Install nvCOMP (prerequisite)

`bftc` consumes nvCOMP through `find_package(nvcomp REQUIRED)`, so a
matching nvCOMP must be present on the host before `cmake` is invoked.
Download the official CUDA 13 tarball from NVIDIA:

[https://developer.nvidia.com/nvcomp-downloads](https://developer.nvidia.com/nvcomp-downloads)

Pick the `*_cuda13-archive.tar.xz` artifact for your platform, follow the
extraction instructions on that page, and remember the install prefix you
extracted it under (for example `/opt/nvcomp`). You will pass that prefix to
cmake in the next step.

#### Build the C++ core

The recommended default for single-machine local builds is to let CMake match
the host's GPUs automatically:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
```

`CMAKE_CUDA_ARCHITECTURES=native` (CMake 3.24+) is forwarded to `nvcc`, which
queries every GPU visible to the build host through `cudaGetDeviceProperties`
and emits SASS for each unique compute capability. On a multi-GPU box this is
sufficient - for example a workstation with both an RTX 3090 and an RTX 6000
Ada will produce one binary that contains both `sm_86` and `sm_89` code paths.
Do note that any GPU hidden by `CUDA_VISIBLE_DEVICES` will be excluded, and a
build host without a GPU at all cannot use this mode.

If you installed nvCOMP under a custom prefix and did not export
`CMAKE_PREFIX_PATH` in step 1, pass it here instead:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/path/to/nvcomp \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
```

`/path/to/nvcomp` is the extraction prefix you used, for example `/opt/nvcomp`.

For build-once-deploy-many workflows, where the build host's GPUs are
different from (or absent compared to) the deployment hosts, pin the target
architectures explicitly through this project's `BFTC_CUDA_ARCHITECTURES`
cache variable (defined in [`CMakeLists.txt`](CMakeLists.txt)):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DBFTC_CUDA_ARCHITECTURES="80;86;89;90"
cmake --build build -j
```

If neither variable is provided, CMake falls back to nvcc's compiler-baked
default architecture (which under CUDA 13 is the toolkit's minimum supported
SM, currently `sm_75` - Turing). The build will succeed but the resulting
SASS will not target your actual GPUs, so we still recommend setting one of
the two variables above explicitly.

#### Install the C++ core

Install into a prefix:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix /path/to/bftc_install
```

This exports a CMake package config so downstream projects can use:

```cmake
find_package(bftc CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE bftc::core)
```

#### Install the Python bindings

The PyTorch bindings live in [`python/`](python/) and are part of the local
install path. Before installing them you must already have:

- the core source present in the parent directory; `python/CMakeLists.txt`
  builds it as a subproject, so a separate C++ installation is not required
- the exact PyTorch build you intend to use preinstalled in the active Python
  environment (the bindings are intentionally not bundled with a torch wheel)
- `scikit-build-core`, `cmake`, `ninja`, and `pybind11` available in that
  environment

Then install from the `python/` subdirectory:

```bash
cd python
pip install --no-build-isolation --no-deps .
```

For editable development installs:

```bash
cd python
pip install --no-build-isolation --no-deps -e .
```

See [`python/README.md`](python/README.md) for the full preinstall workflow,
the supported tensor types, and the tested examples.

#### Uninstall

The C++ install currently does not provide a dedicated `uninstall` target, so the cleanest approach is to install into a dedicated prefix and remove that prefix when you no longer need the installed version.

Recommended pattern:

```bash
cmake --install build --prefix /path/to/bftc_install
```

Then uninstall by removing that install directory.

If you installed into a shared prefix, CMake's build directory also records the installed file list in `install_manifest.txt`. You can use that manifest to see exactly which files were installed and remove them manually.

To remove the Python bindings:

```bash
pip uninstall bitfaith-tensor-compress
```

### Standalone Docker Install

The repository ships a [`Dockerfile`](Dockerfile) that builds the C++ core
library, links against the official nvCOMP CUDA 13 tarball/archive, and installs
the PyTorch bindings on top of NVIDIA's NGC PyTorch container. This image is a
standalone `bftc` environment for core-library development, smoke
tests, and small reproductions.

It is intentionally **not** the vLLM/SGLang/LMCache deployment image. The NGC
PyTorch base used here currently provides a different Torch stack from the
serving environments in this workspace. For integrated serving images, build
from the workspace-level [`../../docker/README.md`](../../docker/README.md)
instructions so `bftc` links against the exact PyTorch used by vLLM or
SGLang.

#### Host prerequisites

- NVIDIA GPU driver compatible with CUDA 13 (Linux: refer to the [CUDA 13 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) for the minimum driver version)
- Docker Engine 20.10+
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (`nvidia-container-toolkit`) so `docker run --gpus all` works

You can verify the driver is GPU-passthrough ready with:

```bash
docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.2-base-ubuntu24.04 nvidia-smi
```

#### Container choice

The default base image is [`nvcr.io/nvidia/pytorch:25.11-py3`](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch). It is intentionally chosen because it bundles a matched (CUDA Toolkit 13.0.2, PyTorch 2.10, Python 3.12, GCC 13, CMake, Ninja) toolchain on Ubuntu 24.04, which removes most version-pinning headaches when building both the C++ core and the Python bindings in the same step.

Do not use this standalone image as the base for the current vLLM/SGLang
integration: the serving stacks resolve their own CUDA-compatible PyTorch
environments, so `bftc` must be built inside the corresponding serving
environment instead.

If you only need the C++ library and want a slimmer image, you can swap the base for `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` and remove the Python build step from the Dockerfile.

#### Building the image

From the workspace root, build the standalone image with `src/bftc/`
as the Docker build context:

```bash
docker build \
    -t bftc:cu13 \
    -f src/bftc/Dockerfile \
    src/bftc
```

Useful build arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `NGC_PYTORCH_TAG` | `25.11-py3` | Pin a specific NGC PyTorch container tag. |
| `NVIDIA_DOWNLOAD_BASE_URL` | `https://developer.download.nvidia.com` | Base URL for downloading the nvCOMP tarball. Use `https://developer.download.nvidia.cn` on networks where the China endpoint is faster. |
| `BFTC_CUDA_ARCHS` | `86` | CUDA architectures forwarded to `BFTC_CUDA_ARCHITECTURES`. RTX 3090 and RTX A6000 are both Ampere CC 8.6, so the default suffices for both targets. Use an explicit list such as `"80;86;89;90"` for broader coverage. Avoid `native` in normal Docker builds because GPUs are not exposed to the build container. |
| `NVCOMP_VERSION` | `5.3.0.16` | Archive version for the nvCOMP 5.3.0 CUDA 13 release. |
| `TARGETARCH` | auto from BuildKit | Selects `linux-x86_64` for amd64/x86_64 builds and `linux-sbsa` for arm64/aarch64 builds. |
| `NVCOMP_SHA256_AMD64` | (matches `NVCOMP_VERSION`) | SHA-256 of the nvCOMP `linux-x86_64` tarball; the `RUN` step rejects the download if this does not match. |
| `NVCOMP_SHA256_ARM64` | (matches `NVCOMP_VERSION`) | SHA-256 of the nvCOMP `linux-sbsa` tarball; the `RUN` step rejects the download if this does not match. |

> Upgrading nvCOMP requires updating `NVCOMP_VERSION`,
> `NVCOMP_SHA256_AMD64`, and `NVCOMP_SHA256_ARM64` together. The Dockerfile
> pins nvCOMP 5.3.0 using the archive version and SHA-256 values from
> [`redistrib_5.3.0.json`](https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_5.3.0.json).
> Release label `5.3.0` and archive version `5.3.0.16` are distinct. A future
> upgrade must also update the exact CMake dependency in the core and exported
> package config. Only the CUDA 13 archive is wired into this image.

For example, to build a single image that covers RTX 3090 / RTX A6000 (Ampere) and also Hopper, run:

```bash
docker build \
    --build-arg BFTC_CUDA_ARCHS="86;90" \
    -t bftc:cu13 \
    -f src/bftc/Dockerfile \
    src/bftc
```

##### A note on `native` inside `docker build`

The local build path (see [Build the C++ core](#build-the-c-core)) can use
`-DCMAKE_CUDA_ARCHITECTURES=native` because nvcc can directly probe the host's
GPUs. Normal `docker build` does not expose GPUs to the build container, so
`native` is not a reliable Docker default. Use an explicit architecture list
instead, for example `--build-arg BFTC_CUDA_ARCHS="86;90"`.

If you need true GPU-visible build steps, use Docker Buildx with a CDI-enabled
GPU builder and adapt the Dockerfile for that environment. That is an advanced
path; the supported Docker workflow for this project is build-once with an
explicit architecture list, then run with `docker run --gpus all`.

#### Running the container

```bash
docker run --rm -it --gpus all bftc:cu13
```

For a development workflow, mount the repository in for in-place edits:

```bash
docker run --rm -it --gpus all \
    -v "$PWD":/workspace \
    -w /workspace \
    bftc:cu13 bash
```

If you also want to run the sibling `benchmarks/` against compressed model artifacts, mount your model and benchmark directories as well:

```bash
docker run --rm -it --gpus all \
    -v "$PWD/src/bftc":/opt/bftc_src \
    -v "$PWD/benchmarks":/workspace/benchmarks \
    -v "$PWD/model":/workspace/model \
    -w /workspace \
    bftc:cu13 bash
```

#### Smoke test

Once inside the container, confirm the C++ core, the nvCOMP runtime, and the Python bindings all load:

```bash
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import bftc as t; \
    import torch; \
    out = t.tensors_split_compress({'w': torch.arange(16, dtype=torch.float16, device='cuda')}); \
    rec = t.tensors_decompress_merge(out.package).to_dict(strict_unique_names=True); \
    print('roundtrip ok:', torch.equal(rec['w'], torch.arange(16, dtype=torch.float16, device='cuda')))"
```

For a fuller test, run the bundled pytest suite:

```bash
cd /opt/bftc_src/python
pytest -q
```

#### Moving the standalone image to multiple servers

Because the image already contains a build of the C++ library and the Python
bindings against CUDA 13, you do not need a separate compile step on hosts where
you only want to run standalone `bftc` checks. A typical workflow:

1. Build once on a build host (or your laptop):

   ```bash
   docker build -t bftc:cu13 -f src/bftc/Dockerfile src/bftc
   ```

2. Push to a registry your servers can reach (`docker push your-registry/bftc:cu13`), or `docker save | docker load` if you only need offline transport.

3. On each server, pull and run:

   ```bash
   docker pull your-registry/bftc:cu13
   docker run --rm -it --gpus all your-registry/bftc:cu13
   ```

Both servers share the same Ampere SM_86 binary, so a single standalone image is
sufficient for isolated `bftc` checks on both targets.

#### Notes and caveats

- nvCOMP 5.3.0 is fetched as the official `5.3.0.16_cuda13-archive.tar.xz`, verified against the architecture-specific SHA-256, and extracted to `/opt/nvcomp`. `nvcomp_DIR`, `CMAKE_PREFIX_PATH`, `LD_LIBRARY_PATH`, and the linker cache all point to that installation. CMake requires `nvcomp 5.3.0.16 EXACT CONFIG`.
- Future nvCOMP upgrades must update both Dockerfile digests and the CMake dependency declarations. The SHA-256 check rejects a mismatched archive; changing only the build argument is not a complete dependency upgrade.
- Only nvCOMP for CUDA 13 is wired up. CUDA 12 builds are out of scope; if you need them you must edit the Dockerfile yourself (different base image and a `*_cuda12-archive.tar.xz` URL).
- The NGC PyTorch container's preinstalled PyTorch is reused as-is; the Python bindings build with `--no-build-isolation --no-deps` so they always link against the container's torch, never an alternate copy from PyPI.
- `pip install nvidia-nvcomp-cu13` (the official Python binding to nvCOMP) is intentionally NOT installed because this project ships its own PyTorch-aware bindings under [`python/`](python/). Adding it is harmless but unnecessary.

## Minimal C++ Consumer Example

`CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.24)
project(bftc_demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(bftc CONFIG REQUIRED)

add_executable(demo main.cpp)
target_link_libraries(demo PRIVATE bftc::core)
```

`main.cpp`

```cpp
#include <bftc/bftc.h>

#include <iostream>
#include <utility>
#include <vector>

int main() {
  using namespace bftc;

  std::vector<uint16_t> bf16_values = {0x3f80, 0x4000, 0x4040, 0x4080};
  TensorInputView input;
  input.ptr = bf16_values.data();
  input.storage_byte_size = bf16_values.size() * sizeof(uint16_t);
  input.precision = TensorPrecision::BF16;
  input.layout = make_contiguous_layout(bf16_values.size());
  input.name = "demo";
  input.layer_name = "layer0";
  input.tensor_index = 0;

  CompressTensorViewsRequest compress_req;
  compress_req.tensors.push_back(input);
  compress_req.output_location = MemoryLocation::HOST;

  auto compressed = tensors_split_compress(compress_req);
  CompressionPackageOwner package(std::move(compressed.package));

  std::vector<uint16_t> restored_values(bf16_values.size(), 0);
  TensorOutputView output;
  output.ptr = restored_values.data();
  output.storage_byte_size = restored_values.size() * sizeof(uint16_t);
  output.precision = TensorPrecision::BF16;
  output.layout = make_contiguous_layout(restored_values.size());
  output.name = "demo";
  output.layer_name = "layer0";
  output.tensor_index = 0;

  DecompressIntoTensorViewsRequest decompress_req;
  decompress_req.package = package.get();
  decompress_req.outputs.push_back(output);
  decompress_req.selection.decompress_all = 1;

  auto restored = tensors_decompress_merge(decompress_req);

  std::cout << "exp bytes: " << package->exp_payload.bytes << "\n";
  std::cout << "sm bytes: " << package->sm_payload.bytes << "\n";
  std::cout << "restored elems: " << restored_values.size() << "\n";

  return 0;
}
```

## Notes

- The top-level API auto-detects whether input payload pointers are on host or device.
- `output_location` controls where returned compressed payload buffers live.
- The public API and internal safe path are tensor-view oriented; explicit merged-payload package-flow entry points are no longer kept.
- For the direct-view API, `TensorInputView.ptr` and `TensorOutputView.ptr` must point to the backing storage base that matches `TensorLayout.storage_offset`, not merely the first logical element pointer of a view tensor.
- `CompressionPackage` consumers must respect `exp_payload_offset`, `sm_payload_offset`, `payload_holes`, and `payload_alignment`; newer packages may include aligned holes in `EXP`.
- `tensors_decompress_merge` writes directly into caller-provided `TensorOutputView`s; automatic decompression-output allocation is provided by higher-level adapters such as the ATen adapter and Python bindings.
- Prefer `CompressionPackageOwner` for scope-bound C++ ownership. Plain
  `CompressionPackage` values that cross FFI or otherwise require explicit
  lifetime control can still be released with `free_compression_package`.
- `SchedulerOptions.execution_mode`, `batched_codec_backend`, and `workspace_reuse` can materially affect peak memory and throughput.
- When `ReportOptions.generate_report=1`, `report.summary` also includes
  safe-path management costs such as:
  - `validation_ms`
  - `selection_ms`
  - `plan_ms`
  - `host_to_device_stage_ms`
  - `device_to_host_stage_ms`
  - `output_alloc_ms`
  - `python_marshal_ms`
  - `package_assembly_ms`
  - `codec_finalize_sync_ms`

## Python Bindings

The Python/Torch package lives in [`python/`](python/). Installation is covered
in [Local Install -> Install the Python bindings](#install-the-python-bindings)
and the in-container variant of the same step is part of the
[Standalone Docker Install](#standalone-docker-install) flow. See [`python/README.md`](python/README.md)
for the detailed preinstall workflow and usage examples.

The top-level Python package intentionally exposes a small public surface:

- `bftc.tensors_split_compress(...)`
- `bftc.tensors_decompress_merge(...)`
- `bftc.load_compression_package_from_file(...)`
- `bftc.save_compression_package_to_file(...)`
- `bftc.serialize_compression_package_meta_binary(...)`
- `bftc.deserialize_compression_package_meta_binary(...)`
- `bftc.serialize_compression_package_container_prefix(...)`
- `bftc.compression_package_container_declared_size(...)`
- `bftc.inspect_compression_package_container(...)`

On the Python side, `tensors_decompress_merge(...)` supports both:

- automatic CUDA output allocation
- explicit output reuse through `outputs=...`

## Benchmarks

Benchmark scripts that use this library live in
[`benchmarks/pythonAPI/`](../../benchmarks/pythonAPI/) in the surrounding
workspace. The current benchmark flow is documented in the
[benchmark overview](../../benchmarks/README.md).

That benchmark README covers:

- paired raw/BFTC full-model package restore
- real LongBench-v2 KV-cache restore from GPU, CPU memory, and SSD tiers
- separation of offline encode/write costs from online restore latency
- required runtime workspace, model, dataset, and output locations
