# TLRC — Tensor Lossless Representation Codec

TLRC is a CUDA/NVIDIA nvCOMP based library for lossless tensor storage. Its default
representation splits floating-point tensors into `EXP` and `SM`, compresses
`EXP`, and preserves `SM`. Explicit compression modes also support independent
field compression, direct tensor compression, and uncompressed storage.

TLR (Tensor Lossless Representation) is the project's data representation and
package contract. TLRC encodes tensors into TLR and decodes them bit-exactly.
Canonical `.tlr` files use `TLRPK001` containers and `TLRMTA01` metadata.

Release 0.3.0 uses the Python distribution `tlrc`, Python
module `tlrc`, and C++ namespace `tlrc`. CMake requires nvCOMP 5.3.0, whose
official archive/package version is `5.3.0.16`.

<!-- ------------------for lmcache+tlrc------------------ -->
The Python package also provides an optional
`tlrc.integrations.lmcache.codec` plugin. It exposes a compact, versioned
blob codec for LMCache compressed-at-rest objects without changing the core
in-memory `TlrPackage` representation. LMCache MP mode uses contiguous
GPU staging slots whenever TLRC mode is enabled, avoiding raw CPU KV
staging while preserving framework-native paged KV layout. Compact blob payloads
use allocator-owned zero-copy views. LMCache gathers chunks into a reusable GPU
staging buffer, invokes the synchronous TLRC core in batches, and
publishes each compressed object only after its package data is ready.
<!-- ------------------for lmcache+tlrc------------------ -->

The repository currently provides:

- A C++ library with a top-level API in [`include/tlrc/tlrc.h`](include/tlrc/tlrc.h)
- An optional ATen/libtorch adapter in [`include/tlrc/aten.h`](include/tlrc/aten.h)
- A Python package in [`python/`](python/) that wraps the same top-level workflow for `torch.Tensor`

## Repository Layout

```text
tlrc/
|-- include/tlrc/                Public C++ and optional ATen headers
|-- src/
|   |-- common/                  CUDA, memory, metrics, and workspace utilities
|   |-- split_merge/             Tensor split/merge CUDA primitives
|   |-- nvcomp_codec/
|   |   |-- common/              Shared codec options and buffer helpers
|   |   |-- batched/             Backend dispatch and pending/finalization facade
|   |   `-- low_level/           Low-level batched codec and packed sidecars
|   `-- top/
|       |-- execution/           Sequential and stream execution strategies
|       |-- planner/             Compression/decompression memory planners
|       `-- package/             Container, metadata, loading, and validation
|-- python/
|   |-- csrc/binding/            Pybind registration and ATen ownership bridge
|   |-- src/tlrc/                Public Python API, result types, and exports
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
| `include/tlrc/` | Supported public native types, options, results, primitive and tensor APIs; optional ATen adapter | Private plans/sessions, framework cache objects or implementation helpers |
| `src/top/` | Tensor-view normalization, request validation, staging coordination and operation dispatch | Kernel bodies, vendor API implementation, serving policy |
| `src/top/planner/` | Batch grouping, budgets, bounds/capability queries, selection mapping, plan caches and reports | Running the data path, stream completion or package serialization |
| `src/top/execution/` | Plan execution, stream/event ordering, arenas, retries and cleanup | Binary format definitions or independent copies of planning policy |
| `src/top/package/` | Metadata/container encoding and validation, assembly, package ownership, file/mmap I/O | Serving keys, eviction/quota or scheduler policy |
| `src/nvcomp_codec/batched/` | Backend-neutral batch dispatch and pending/finalization lifecycle | Tensor-view scheduling or serving publication |
| `src/nvcomp_codec/low_level/` | nvCOMP batched operations, state, workspace and packing | Top-level requests or serving policy |
| `src/nvcomp_codec/common/` | Shared codec options, validation, errors and internal contracts; existing API forwarding | General project policy or framework lifecycle |
| `src/split_merge/` | Bit layout, indexing, vectorized I/O, kernels and primitive launches | Compression, container interpretation or model detection |
| `src/common/` | Shared CUDA, allocation, workspace, checked arithmetic and runtime mechanisms | Package assembly, planner or cache policy |
| `python/csrc/binding/` | Argument/ATen conversion, lifetime handling, registration and core calls | A second implementation of codec, planner or format logic |
| `python/src/tlrc/` | Python API normalization, types, exports and optional integration boundary | Native algorithms or host cache ownership |
| `python/tests/` | Focused correctness and compatibility tests | Experiment runners or production implementation |

Tensor-field source resolution validates each backing buffer or segment's memory
location once per resolver. Tensor fields retain independent range and
segment-coverage checks and inherit the backing view's validated location.
Decode validation returns one per-call preparation containing the selected plan,
checked payload spans and output locations. Execution consumes that preparation
without another plan-cache lookup, output-index map or pointer classification.
The caller retains immutable request metadata and borrowed buffers until synchronous
completion. Selection is resolved against the current metadata before each cache
lookup; current names, layer names, tensor indices and output views are bound per
call. The prepared-template LRU matches only the ordered selected descriptor
structure, with a fingerprint followed by exact comparison. Equivalent name,
layer and index selections, renamed tensors and independently created metadata
can share a template. Unselected tensors, object addresses and inactive layout
axes do not participate in matching. The cache retains at most 128 entries and
8 MiB of template/task/sidecar storage, with bounded entry overhead; oversized
templates are used without retention. Eviction does not invalidate active handles.
Templates contain no codec execution state, GPU pointers or available-memory
snapshot. The current package's codec options and runtime resources still drive
execution planning; payload/output validation and nvCOMP checks run on every call.
All codecs share one compressed-buffer alignment contract: both the 8-byte
packed layout and the vendor requirement must be satisfied. The capability layer
combines them for compression output and decompression input, and supplies the
same effective requirement to planner and launch validation. Tensor decode stages
only affected borrowed fields within its memory budget; the byte-buffer codec API
rejects insufficient alignment before decoder launch. Aligned fields remain
borrowed, and canonical container offsets do not change. Raw input, restored
output and workspace retain their independent vendor requirements.
Per-operation plans query packed/intermediate codec output bounds together for
each distinct input size. Transform descriptor budgets use the same capability
query as execution: small precision groups use launch parameters without a
device descriptor allocation; larger groups reuse one slab sized for the largest
nonempty precision group. Descriptor space depends on tensor counts, not tile
counts, and is accounted independently of retained codec workspace.
CUB pack-scan storage uses the same size-only query as execution,
cached per chunk count; restore plans do not reserve final package assembly.

`src/top/package/buffers.*` owns final payload allocation policy. Caller allocators
take precedence; library-owned HOST payloads follow `pinned_host_outputs` in both
NONE and encoded modes. Input windows and transform temporaries retain their
separate allocation and lifetime rules.

The native dependency direction is `top -> codec / split_merge / common`.
Codec and split/merge do not call one another or include private `top/` headers.
Lower layers may consume shared public value types without calling upper-layer
operations. Package assembly may consume plan/layout data; serialization must
not run planner policy or execution strategies. Serving adapters use public
TLRC APIs; framework-specific layout, allocation and lifecycle stay
outside the native core. The optional ATen header is the explicit Torch boundary.

Private declarations stay with their owner under `src/`; only supported caller
contracts go into installed `include/tlrc/`. Prefer direct, narrow includes over
umbrella headers. Helpers remain local until independent production consumers
justify sharing; a `common` or `utils` name does not justify moving policy there.

For additions, changes, moves and removals, update the owning implementation,
declarations, callers, CMake registration, Python exports, affected docs and
regression coverage together. `TLRC_SPLIT_MERGE_SOURCES` owns primitives;
`TLRC_CORE_SOURCES` owns the remaining native implementation. The Python
CMake embeds that core inventory and separately lists binding sources. Preserve
one implementation and update all callers in a breaking migration; do not add
legacy import aliases or forwarding shims. Check references before removing a symbol;
public or persisted contracts require an explicit compatibility decision.

Request validation lives in `top/request_validation.*`, package validation in
`top/package/validation.*`, and pure selection in `top/selection.*`.
Bindings depend only on this narrow selection contract. Prepared-plan/cache
logic, fingerprinting and LRU policy belong to `top/planner/decompress_plan.*`.
Package allocation/movement/free belongs to `top/package/buffers.*`, while
generic memory mechanisms remain in common.

Representation changes have explicit owners: `split_merge/cluster_packing.cuh`
owns field packing and bounded tails; `top/planner/representation.h` owns mode,
raw-span and DIRECT input-type decisions; `top/planner/execution_plan.*`
owns complete tensor groups, ordered batches, bounded input prefetch admission and peak estimates.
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
Scalar packages use metadata version 6 and the same per-dtype packing rules
as other tensor ranks.

Scalar acceptance is covered by `python/tests/test_scalar_tensors.py` and
`tests/test_scalar_split_merge.cpp`; its GoogleTest target links the split/merge
library and CUDA runtime without linking the core or nvCOMP. Optional ATen tests
are built when `TLRC_BUILD_ATEN_ADAPTER=ON` and use that environment's Torch.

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
modes and the LOW_LEVEL codec backend. `NONE` and `DIRECT` bypass split/merge.
Each thread independently packs fields in 32-bit register words. The full-group
execution width is 8 elements for BF16, 4 for FP32, 8 for FP16 and FP8 E5M2,
and 16 for FP8 E4M3FN; these widths may cover several storage clusters.
Complete fields select naturally aligned access widths that divide their
per-thread byte stride, keeping the width consistent across regular warp lanes.
The 5/11/3-byte FP16/E5M2 fields use byte accesses; an 8-byte field may use
8/4/2/1-byte accesses, while the 12-byte FP32 SM field uses at most 4 bytes.
Tensor accesses also account for layout strides. Complete groups within a
contiguous inner row can use wide accesses without crossing row gaps; other
strides and tails use bounded scalar accesses with the same bitstream. No float
conversion or quantization is performed, including for NaNs and signed zero. FP8 support
refers to E5M2 and E4M3FN, not FNUZ variants. Quantization scales belong to the
caller and must be preserved along with the encoded tensors where applicable.

Each precision uses one split and one merge kernel family, with vector access
and scalar fallback selected inside the kernel. Single-tensor and batched
launches share the per-thread transform implementation. BF16 and FP32 retain
specialized pack8/pack4 arithmetic. Their complete groups can select field and
tensor access widths independently; irregular views and tails respect the
declared strides and storage offset. Tensor widths are conservatively bounded
by the whole layout's alignment, even when an individual row could use wider
accesses. Boundary handling may still diverge; field packing remains local to
each thread, while descriptor lookup broadcasts the tensor index within a warp.
Batched descriptors are grouped by precision, with tiles of 256 thread groups;
the final tile and thread group may be partial. Each tensor records its block
range, and kernels derive tile offsets from their block index. Empty tensors
occupy no block range. Small groups pass descriptors in a launch parameter pack
bounded by 4 KiB; larger groups share a stream-ordered descriptor slab across
precision launches. Host upload sources remain alive until a stream callback
releases them after the descriptor consumers finish. Neither path constructs a
per-tile descriptor array. EXP/SM field sizes and storage cluster boundaries are
independent of execution tiling.

Signed `INT8` is a separate tensor precision (wire ID 5, one byte per element).
It supports `NONE` and `DIRECT`, preserving all signed values and layout bits.
`EXP`, `SM`, `BOTH` and split/merge primitives require floating-point types and
reject INT8. INT8 DIRECT uses `CHAR`: signed byte input for Bitcomp/Cascaded and
byte input for ANS and byte codecs, subject to each algorithm's capabilities.
Quantization scales, zero points and their granularity remain caller-owned;
TLRC does not quantize, dequantize, or infer them.

Package metadata and its binary format use version **6**. The 8-byte magic
values are `TLRPK001` for the container and `TLRMTA01` for its binary metadata.
The container header is 64 bytes. Readers validate both magic values and
metadata version 6. FP16 field packing is determined by its precision descriptor.

### Compression Modes

Set `EncodeRequest.compression_mode` (or
`AtenEncodeRequest.compression_mode`). It is independent of algorithm,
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
LOW_LEVEL sessions end with their owning operation; reusable device and pinned
control storage can remain in bounded pools. Caller-provided `PackageBufferAllocator` callbacks
own final payload allocation; CUDA Python packages are PyTorch-owned. Without an
external allocator, a matching native codec slab can transfer ownership out of
the workspace pool into a DEVICE package. Otherwise DEVICE assembly gathers or
copies sections into measured-size payloads. HOST encoded fields are copied from
batch slabs directly into the final CPU layout. Packing and assembly initialize
padding without clearing bytes that are supplied by the copy operation.
Each batch validates codec status and obtains compressed sizes before its results are consumed.

All encoded modes use one ordered compute chain. BOTH's fields stay paired,
with one normal split/merge per tensor. Storage clusters are layouts, not tasks.
Codec runs group effective configuration/input types; DIRECT can have multiple
runs, but never multiple compute workers.

Only SEQUENTIAL and MULTI_STREAM are supported. SEQUENTIAL processes one complete
tensor per batch. MULTI_STREAM (default) uses byte-budget batches and, for CPU
inputs, one nonblocking transfer stream to prefetch at most the next batch while
the current batch computes. Runtime admission creates that stream only when
a useful lookahead batch exists; a single admitted batch uploads on the compute
stream. Later runtime splits can still activate prefetch. GPU-resident tensor inputs
and aligned encoded fields are borrowed on the compute stream. Restoration stages
misaligned compressed DEVICE fields in a budgeted GPU arena, using backend-owned
alignment requirements; RAW fields stay borrowed. DEVICE-only alignment copies
do not allocate pinned windows or activate a transfer stream. Reports distinguish
`input_d2d_calls` / `input_d2d_bytes` and `device_to_device_stage_ms` from HOST
input transfers. Execution mode IDs are
SEQUENTIAL=0 and MULTI_STREAM=2. A single compute stream preserves the ordered
tensor-group execution chain.

Same-stream input readiness uses submission order rather than a redundant CUDA
event/wait. Retry leases retain a separate CPU generation token, and cross-stream
producer/consumer dependencies still use events. CPU reuse of pinned windows,
codec preflight/status checks, allocation-failure drains and terminal completion
keep their required waits.

Planning queries CPU memory for HOST input staging or explicit reports; pure
DEVICE work without reports skips that query. DMA engine counts are immutable
device properties cached by device ordinal. Free GPU memory remains dynamic and
is refreshed at admission/allocation boundaries and after reclamation. Selected
metadata is built without first copying the unselected descriptor/sidecar arrays.

Compression stages source tensors; restoration stages only selected stored fields.
`input_staging_window_bytes` selects a fixed 64/128/256/512 MiB CPU pinned window
(default 128 MiB), with two reusable windows and no automatic performance selection.
The 90% CPU-memory fraction remains a safety ceiling, including visible cgroup
limits. Small tasks and memory pressure may reduce actual capacity; requested,
planned and effective sizes and limitation reasons are reported. Allocation failure
retries a smaller pair during initialization, never growing with each batch.
Already-pinned inputs copy directly; GPU tensor inputs and aligned encoded fields
remain borrowed.

Small pageable tensors are packed whole, in execution order. If the next tensor
will not fit, submit the partially filled window without splitting that tensor.
Large tensors use dedicated fragments, including their tail. Transfer only valid
data plus required internal alignment gaps, not unused window capacity. Pageable
bytes receive one CPU memcpy and no extra GPU scatter. Window fragmentation does
not split a tensor's codec/transform task or reduce its full GPU-input requirement.

EXP/SM/BOTH reuse one physical GPU input slot: record the last-input-reader event
after split, then let transfer overwrite the slot with the next batch while compute
encodes independent fields. DIRECT and restore can use two slots when admitted;
DIRECT retains its input through finalize/retry. Restore releases after successful
decode/finalize/retry when no staged RAW field remains, or after merge otherwise. Resident
suffix leases from an OOM split prohibit overwriting the entire slot. Capacity stays
charged while reusable and is retired explicitly before assembly. Input-slot capacity
is independent of the CPU window size. Current compression finalization is pumped
between window submissions, rather than waiting for the entire next batch upload.
This is not disk prefetch and does not pin an entire checkpoint.

Current execution reservations plus any additional physical input slot must fit both the
soft budget and current free memory before prefetch is submitted. There is at
most one lookahead batch, not a queue of future codec workspaces. If lookahead
does not fit, it is deferred; optional prefetch OOM retires its partial allocations
and the next batch follows normal admission/retry. No mode or representation is
silently changed. Single indivisible groups can exceed the soft target, never
knowingly the physical free space. Final output assembly still accounts for
retained compressed results plus the final payload.

Allocation retry splits only at complete tensor-group boundaries. NONE bypasses
codec and prefetch resources and makes independent copies. Per-tensor output
order, metadata v6, cluster packing and synchronous completion are API contracts.
Reports use stream index 0 for all compute batches; stream_count is 2 only when
a CPU-input transfer stream exists. Existing round report fields describe serial
compute steps, not simultaneous workers. prefetched_batch_count,
prefetch_deferred_count and pinned_staging_peak_bytes expose the bounded pipeline.

Public functional suites (no models, datasets or serving workloads):

```bash
cmake -S src/tlrc -B build/core -DTLRC_BUILD_TESTS=ON
cmake --build build/core -j2
ctest --test-dir build/core --output-on-failure
# Python package functional suite:
python -m pytest src/tlrc/python/tests --require-cuda -q
```

The C++ suite uses GoogleTest 1.18.0 and CTest; see [test configuration and coverage](tests/README.md).
Set `TLRC_TESTS_REQUIRE_CUDA=ON` for GPU acceptance that fails without a usable GPU.
Tests are optional and do not add runtime dependencies to TLRC. Framework caches
and logs follow the selected CMake build directory and pytest configuration.
Developer-only implementation probes and performance diagnostics remain local
under `.tmp/`; `benchmarks/` and `BM_results/` are reserved for paper runs.

The main public entry points are:

- `tlrc::encode`
- `tlrc::decode`
- `tlrc::load_tlr_package_from_file`
- `tlrc::save_tlr_package_to_file`
- `tlrc::serialize_tlr_package_meta_binary`
- `tlrc::deserialize_tlr_package_meta_binary`
- `tlrc::serialize_tlr_package_container_prefix`
- `tlrc::tlr_package_container_declared_size`
- `tlrc::inspect_tlr_package_container`

At a high level, the default `EXP` workflow is:

1. `encode` accepts tensor views
   - host or device input views are supported
   - the library stages to device only when needed
2. The library splits each tensor into `EXP` and `SM`
   - `EXP` is compressed with nvCOMP
   - `SM` is stored raw
3. `decode` takes the `TlrPackage`
   - decompresses `EXP`
   - merges `EXP + SM`
   - writes directly into caller-owned output tensor views

The public C++ API is intentionally centered on the tensor-view workflow:

- `encode`
  - accepts host or device input views
  - stages to device only when needed
  - avoids first packing a synthetic `merge_payload`
  - returns a `TlrPackage`
- `decode`
  - takes a `TlrPackage` plus caller-owned output views
  - accepts host or device package payloads
  - accepts host or device output views
  - stages only when needed
  - merges directly into the provided output tensors
  - does not materialize an intermediate merged-payload package
- `load_tlr_package_from_file`
  - rebuilds a full `TlrPackage` from the single-file TLR package container
  - supports the same `DEVICE_STAGED` and `HOST_MMAP` targets
- `save_tlr_package_to_file`
  - writes a full `TlrPackage` as one single-file TLR package container
  - accepts HOST or DEVICE payloads; DEVICE payloads are staged through a bounded pinned buffer

Format/tooling work uses the tensor-view API and `TlrPackage`
metadata serialization.

## Public Configuration

### `CodecOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `algorithm` | `ANS`, `BITCOMP`, `CASCADED`, `GDEFLATE`, `DEFLATE`, `LZ4`, `SNAPPY`, `ZSTD` | `ANS` | Selects the codec for the encoded fields of EXP/SM/BOTH/DIRECT. NONE does not invoke a codec. |
| `data_type` | `CHAR`, `UCHAR`, `SHORT`, `USHORT`, `INT`, `UINT`, `LONGLONG`, `ULONGLONG`, `FLOAT16`, `FLOAT8_E4M3` | `CHAR` | Explicit type for byte-buffer codec primitives. Tensor-view modes derive the type as described above. |
| `chunk_size` | Positive integer byte count (`> 0`) | `65536` | Uncompressed byte limit for each nvCOMP codec chunk. |
| `cascaded_internal_chunk_bytes` | Fixed `4096` for CASCADED | `4096` | nvCOMP 5.3 ignores this vendor field; other values are rejected rather than advertised as tuning. |
| `cascaded_rles` | Non-negative integer count (`>= 0`) | `4` | Number of RLE stages in the cascaded pipeline. |
| `cascaded_deltas` | Non-negative integer count (`>= 0`) | `2` | Number of delta stages in the cascaded pipeline. |
| `cascaded_use_bp` | `0`, `1` | `1` | Enables or disables final bitpacking in cascaded compression. |
| `bitcomp_algorithm` | `BitcompAlgorithm.DEFAULT`, `.SPARSE` | `DEFAULT` | Strongly typed mode; wire IDs are 0 and 1. |
| `deflate_algorithm` | `DeflateAlgorithm` members | `LOW_COMPRESSION` | `ENTROPY_ONLY=0`, `LOW_COMPRESSION=1`, `MEDIUM_COMPRESSION=2`, `RESERVED_MEDIUM=3`, `HIGH_COMPRESSION=4`, `MAX_COMPRESSION=5`. |
| `gdeflate_algorithm` | `DeflateAlgorithm` members | `LOW_COMPRESSION` | Same enum as Deflate; nvCOMP 5.3 maps reserved ID 3 to its medium algorithm. |
| `ans_scheme` | `AUTO`, `RANS` | `RANS` | Selects the ANS scheme when `algorithm=ANS`. |
| `checksum_mode` | `NO_CHECKSUM`, `COMPUTE_AND_VERIFY` | `NO_CHECKSUM` | Reserved codec contract; current LOW_LEVEL accepts only NO_CHECKSUM. |
| `bitstream_mode` | `NVCOMP_NATIVE`, `RAW` | `NVCOMP_NATIVE` | LOW_LEVEL accepts only NVCOMP_NATIVE; payloads use explicit subchunk sidecars. |
| `decompress_backend` | `default`, `cuda`, `gpu`, `hardware`, `hw`, `de` | `"cuda"` | `cuda`/`gpu` explicitly select CUDA SM execution; `default` allows nvCOMP to choose; `hardware`/`hw`/`de` require a supported algorithm and decompression engine. |
| `sort_before_hw_decompress` | `0`, `1` | `0` | Enables pre-sort optimization for hardware decompression paths where supported. |

The three algorithm fields require enum values, not raw integer assignments in C++
or Python. For example, Python uses `codec.bitcomp_algorithm =
tlrc.BitcompAlgorithm.SPARSE`; C++ uses `BitcompAlgorithm::SPARSE`.
The benchmark CLI accepts numeric IDs and converts them at its boundary.
Metadata v6 encodes the algorithm IDs as integer fields. Backend strings retain
their configured spelling in metadata and cache fingerprints: parsing is shared by
validation and vendor conversion; `cpu` and `hybrid` are rejected. A recognized
hardware backend name does not guarantee support on the current GPU/algorithm.

### nvCOMP 5.3 capability contracts

The default codec chunk remains 65,536 bytes. Vendor compression-input and
decompression-input/output limits are separate from that default and from TLRC's
format limits. Deflate/GDeflate compression can accept up to 2 GiB chunks and Zstd
up to 2 GiB minus one byte, subject to workspace and the metadata v6 uint32
compressed-subchunk-size representation. Larger defaults are not selected
implicitly. Admission uses the requested chunk size and available memory; the
vendor maximum is not an allocation target.

Input, output and scratch alignments are queried and checked independently.
The persisted packed layout uses 8-byte alignment; incompatible codec
requirements are rejected, not silently repacked. No extra data copies or stream
waits are required by these host-side checks. The planner uses asynchronous
scratch queries. Hardware-DE allocation is outside the current memory policy.

When reports are enabled for an encoded mode, `codec_runtime_info.nvcomp_version`
and `nvcomp_cudart_version` describe the loaded vendor library (queried once per
process). The latter is the CUDA runtime version used to build nvCOMP, not the
project's nvcc version. Both are zero for NONE, which does not query a codec.
Errors include the stage, numeric nvCOMP status and the vendor's description.

CASCADED requests and metadata with a non-4096 `cascaded_internal_chunk_bytes`
are rejected. The metadata field records the configured value. ANS uses
`max_sub_chunk_count=0` for vendor-selected internal partitioning; LZ4 bitshuffle
is disabled.

### `SchedulerOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `execution_mode` | `SEQUENTIAL`, `MULTI_STREAM` | `MULTI_STREAM` | Chooses per-tensor or greedy batched execution. |
| `enable_input_prefetch` | `0`, `1` | `1` | In MULTI_STREAM, disables/enables one-batch lookahead; 0 retains greedy batching and the same pinned staging path on the compute stream. |
| `pinned_memory_fraction` | Floating-point value in `(0, 1]` | `0.90` | CPU available-memory fraction reserved for the two pinned staging windows; not a final CPU output size limit. |
| `input_staging_window_bytes` | 64/128/256/512 MiB in bytes | `134217728` | Per CPU pinned window; manual selection, independent of GPU input-slot capacity. |
| `batch_memory_fraction` | Floating-point value in `(0, 1]` | `0.90` | Fraction of current free GPU memory considered usable for automatic byte-aware batching. |
| `batched_codec_backend` | `LOW_LEVEL` | `LOW_LEVEL` | LOW_LEVEL uses nvCOMP C batched APIs with explicit subchunk sidecars; it is the supported backend value. |
| `workspace_reuse` | `0`, `1` | `1` | Reuses internal stream-ordered workspaces across batches. Final package payloads never enter the workspace pool. |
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
planning and retry observability for `SEQUENTIAL` and `MULTI_STREAM`.
It includes budget provenance (`budget_source`, CUDA free/total memory,
fraction, and usable bytes), planned and executed batch lists,
per-batch timing, estimated memory breakdown, real EXP/SM/stored byte totals,
task indices, public tensor indices, names, layer names, and multistream
compute-step planned-load summaries. Retry observability includes
`oom_retry_count`, `oom_retry_split_count`, and `oom_retry_max_depth` for group-allocation and codec
retries, plus `split_merge_oom_retry_count`,
`split_merge_oom_retry_split_count`, and `split_merge_oom_retry_max_depth` for
batched split/merge retries. Both execution modes expose these counters when
reports are enabled; disabling reports does not disable recovery.

OOM recovery is part of the ordinary operations and has no enable flag.
`split_tensors_cuda_batched` and `merge_tensors_cuda_batched` accept an optional
`SplitMergeRetryStats*` and automatically bisect descriptor batches when allocation
fails before kernel submission. They preserve stream-ordered asynchronous execution.
The codec pending operation owns bounded buffer-batch recovery across launch,
progress and finalization. A progress poll never waits for an unfinished stage;
failed work is drained before its resources or session controls can be reused.
Only a preserved CUDA `cudaErrorMemoryAllocation` status permits recovery;
exception text and CUDA's unrelated last-error state do not determine eligibility.
An indivisible batch propagates the failure. Recovery preserves algorithms, codec
chunk sizes, input order, sidecars and output ownership.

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

`TlrPackageMeta` is produced by the core compression path and can be
serialized independently of `exp_payload` / `sm_payload`.

The public C++ API exposes:

- `tlrc::serialize_tlr_package_meta_binary(...)`
- `tlrc::deserialize_tlr_package_meta_binary(...)`
- `tlrc::load_tlr_package_from_file(...)`
- `tlrc::save_tlr_package_to_file(...)`
- `tlrc::serialize_tlr_package_container_prefix(...)`
- `tlrc::tlr_package_container_declared_size(...)`
- `tlrc::inspect_tlr_package_container(...)`

The metadata helpers only encode/decode metadata. They do not serialize payload
buffers by themselves. `load_tlr_package_from_file(...)` is the full
package loader: it reads binary metadata, validates payload sizes, and returns a
host-mapped or device-staged `TlrPackage` without changing package
format. `save_tlr_package_to_file(...)` is the matching package writer:
it stores a fixed container header, binary metadata, EXP payload, and SM payload
in one file.

`TLRPK001` is the single physical container format for both file-backed
packages and in-memory cache objects. The layout is always `[64-byte
header][binary metadata][EXP payload][SM payload]`.
`serialize_tlr_package_container_prefix(...)` returns the canonical
header and metadata prefix without copying either payload.
`tlr_package_container_declared_size(...)` validates only the fixed
header and canonical section layout, allowing cache compaction to discover the
used byte count without deserializing tensor metadata.
`inspect_tlr_package_container(...)` validates a host-resident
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

- `TlrPackageMeta` in memory
- compact binary metadata bytes for storage or transport
- `TlrPackageMeta` restored from those bytes

The runtime package-file path and the LMCache integration store these metadata
bytes inside the same single-file TLR container. LMCache keeps one
independently evictable `TLRPK001` package per cache key; this changes object
granularity, not the physical format. Optional debug metadata dumps are not part
of the default package layout.

## Optional ATen Adapter

If your downstream C++ project uses ATen/libtorch tensors, you can include:

- [`include/tlrc/aten.h`](include/tlrc/aten.h)

Build the compiled adapter with `-DTLRC_BUILD_ATEN_ADAPTER=ON` and the selected
Torch CMake prefix. Its implementation lives in `src/aten/aten.cpp` and uses
the core's selection and metadata validators through private headers. The
default build leaves it disabled; plain `tlrc::core` consumers do not need Torch.

The adapter provides:

- `tlrc::AtenTensorEntry`
- `tlrc::AtenEncodeRequest`
- `tlrc::AtenDecodeRequest`
- `tlrc::AtenDecodeResult`
- ATen-friendly overloads of:
  - `tlrc::encode(...)`
  - `tlrc::decode(...)`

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
find_package(tlrc CONFIG REQUIRED COMPONENTS aten)
target_link_libraries(my_target PRIVATE tlrc::aten)
```

Only the requested `aten` component resolves Torch. The adapter and downstream
consumer must use ABI-compatible Torch installations. Without that component,
the package config loads only the core and split/merge targets.

Minimal shape:

```cpp
#include <tlrc/aten.h>

std::vector<tlrc::AtenTensorEntry> entries;
entries.push_back({"w1", some_aten_tensor, "layer0", 0});

auto compressed = tlrc::encode(entries);
tlrc::TlrPackageOwner package(std::move(compressed.package));
auto restored = tlrc::decode(package.get());
```

## Compression Package Layout

`TlrPackage` is descriptor-driven. Downstream readers must treat
`TlrPackageMeta.tensors[*].exp_payload_offset` and
`TlrPackageMeta.tensors[*].sm_payload_offset` as authoritative.

In particular:

- `SM` payload is currently stored tightly
- `EXP` payload may include alignment padding between tensor parts
- `TlrPackageMeta.payload_holes` indicates whether such padding is present
- `TlrPackageMeta.payload_alignment` records the alignment used for `EXP`
- LOW_LEVEL packages also store
  `TensorPartDescriptor.exp_low_level_subchunk_compressed_sizes` so decompression
  can build nvCOMP sub-chunk tables directly from metadata

That means low-level consumers must not assume:

- `exp_payload_bytes == sum(exp_stored_bytes)`
- the next `EXP` block starts immediately after the previous one

Always slice payloads through the recorded descriptor offsets and sizes.

## Workspace Reuse Notes

`SchedulerOptions.workspace_reuse` is enabled by default and controls reuse of
`tlrc`-managed device temporaries, pinned input windows and codec control buffers. It does not control
nvCOMP/backend-internal scratch allocation; report-enabled scratch
observability records those allocations separately where the backend exposes
them.
This includes input slots and RAW split-field temporaries used by HOST output.
Their entire physical capacity is charged while live; event-ordered returns make
them reusable across calls. Final HOST/DEVICE package payloads retain independent
ownership. TLRC does not change the process-global CUDA memory-pool release threshold.
Cold input-slot/RAW-temporary pool misses allocate in stream order, preserving
the next-batch transfer's independence from in-flight compute.
Input slots, RAW temporaries and transform/output arenas may borrow a larger cached
block only within a planner-approved capacity limit: at most the requested bytes
plus 50% (integer rounding down), clipped by remaining operation budget. Current
batch necessities, admitted input prefetch and its future compute reservations
take priority. All temporary acquisitions in the round share one surplus allowance;
each consumes only its actual excess. Cached bytes are already reflected in device
free memory and are not charged again as a fresh allocation. Runtime live accounting
still uses full physical capacity. Cache misses allocate exactly the requested size.
Arena misses also allocate in stream order. Codec workspace sizing remains codec-owned.
Completed pinned input windows have a separate exact-size, device-scoped cache,
limited process-wide to two idle windows at the latest effective window size.
The byte limit is twice that size, including planner clipping or allocation-failure
shrinkage. Checked-out windows remain operation-owned and subject to CPU memory
admission. A geometry/device change evicts incompatible idle windows; generation
checks reject late returns from older geometry or a prior shutdown. No in-flight
DMA source enters this cache. This is an idle-cache limit, not a global concurrent
pinned-allocation quota.
`shutdown_workspace_pool()` releases both pinned caches and cached device workspaces.

All supported codecs use one contiguous device control slab. Compression uploads
input descriptors in one copy and downloads sizes/statuses in one copy;
decompression uploads descriptors and failure statuses together. Array views do
not own allocations. Planner bounds include odd-count alignment, and runtime
accounting charges each slab's physical capacity once.
With workspace reuse enabled, pinned controls are cached up to 8 MiB and 32 slabs
process-wide, with device affinity. A host slab is reusable only after its DMA
has completed; normal finalize/progress completion supplies that evidence, while outstanding
transfers use a completion event. Without reuse, controls remain operation-owned.
Final payloads and user KV storage never enter this cache.

Every nonempty encoded batch uses its algorithm's synchronous nvCOMP input
preflight before decoding. Statuses start as failure; preflight and final
per-chunk statuses must both be Success, regardless of reporting. The synchronous
scratch query must fit the planned upper bound. NONE and empty inputs bypass it.
The pending decoder owns a completion event and progresses through preflight,
decode and checked completion. Input staging polls it without a host wait; only
successful preflight permits decoder submission. Finalization waits for unfinished
stages when necessary, and the public operation still returns synchronously ready.
The shared codec-layer query implementation owns all eight algorithm dispatches
and option conversions. Planning uses its pointer-free asynchronous upper-bound
queries and keeps its own budget/cache policy; it does not inspect device payloads.
Execution keeps the admitted upper-bound allocation rather than resizing scratch
after preflight. This preserves memory admission and the stored representation.
Preflight is not a checksum or a guarantee that every malformed vendor bitstream
can be safely diagnosed; callers still need valid codec input.

Core correctness matrices enumerate the registered algorithm domain, covering
shared execution modes, all tensor precisions, HOST/DEVICE and segmented I/O.
`python/tests/test_codec_capability_matrix.py` also covers every E4M3 single-byte
encoding and a one-byte ANS chunk tail under repeated allocation reuse.
The native preflight test verifies dispatch, fail-closed initialization, the last
field's error status, missing status writes, workspace-bound failures and recovery
for every algorithm. Algorithm-specific dtype/option and boundary tests complement
that shared matrix rather than substituting for it.
Fault injection belongs to the native test executables (linker-wrapped CUDA or
vendor calls), not to production environment switches. Benchmarks use installed
packages; temporary allocation/transfer probes are not part of the library API.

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

Host/device staging copies owned by `tlrc` are stream-ordered with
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

`pinned_host_outputs` is independent of `workspace_reuse`: it selects the memory
type of final library-owned HOST payloads, not temporary input staging or caching.
For segmented output through `destination_allocator`, the caller's allocator
determines whether the supplied memory is pinned. This option does not register
or replace caller-owned storage. The LMCache codec uses DEVICE output; its host
performs cache payload D2H/H2D using LMCache transfer helpers.

## Requirements

- CMake 3.24+
- A compiler toolchain with C++17 support and CUDA language support
- CUDA Toolkit 13.x; the CMake package requires CUDA Toolkit 13 or newer and the supported deployment uses CUDA 13.
- NVIDIA nvCOMP for CUDA 13 (`*_cuda13-archive.tar.xz`), installed with the CMake package files available to `find_package(nvcomp REQUIRED)`
- NVIDIA driver compatible with CUDA 13; see the [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/).

### GPU Compatibility

TLRC defaults to all architectures supported by the selected CUDA 13 compiler,
using the native nvcc `-arch=all` policy. CUDA 13 supports offline compilation for
Turing (SM 75) and newer; Maxwell, Pascal and Volta are not CUDA 13 build targets.
The exact set comes from the compiler, rather than a hand-maintained project list
or the GPUs visible on the build host. See the [nvcc architecture documentation](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch).

This is code-generation coverage, not a claim that every GPU supports every
nvCOMP algorithm or serving engine. Runtime capability checks and the supplied
vendor binaries still apply. All-target builds take more time and produce larger
binaries; explicit subsets are supported below.

## Installation

`tlrc` supports two deployment paths. Pick whichever matches the
environment you are working in:

- **Local install** - build the C++ core directly on the host and install the
  PyTorch bindings into the active Python environment. Best for development on
  a single workstation. The CUDA Toolkit and PyTorch are assumed to be
  preinstalled by you, and **nvCOMP must also be installed manually before
  cmake is invoked** - there is no auto-install step on this path. See
  [Install nvCOMP (prerequisite)](#install-nvcomp-prerequisite) for the
  recommended way to get it onto the host.
- **Standalone Docker install** - build a self-contained image for isolated
  `tlrc` development and smoke testing. It bakes in the CUDA Toolkit,
  nvCOMP, PyTorch, and a prebuilt copy of `tlrc`, but it is not the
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

`tlrc` consumes nvCOMP through `find_package(nvcomp REQUIRED)`, so a
matching nvCOMP must be present on the host before `cmake` is invoked.
Download the official CUDA 13 tarball from NVIDIA:

[https://developer.nvidia.com/nvcomp-downloads](https://developer.nvidia.com/nvcomp-downloads)

Pick the `*_cuda13-archive.tar.xz` artifact for your platform, follow the
extraction instructions on that page, and remember the install prefix you
extracted it under (for example `/opt/nvcomp`). You will pass that prefix to
cmake in the next step.

#### Build the C++ core

Both native C++ and Python builds default to `TLRC_CUDA_ARCHITECTURES=all`.
No GPU must be visible at build time, including Docker and CI builds:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/nvcomp
cmake --build build -j
```

To build only selected architectures, use SM numbers separated by semicolons:

```bash
cmake -S . -B build-selected -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/nvcomp -DTLRC_CUDA_ARCHITECTURES="86;90"
cmake --build build-selected -j
```

The equivalent Python override is:

```bash
pip install --no-build-isolation --no-deps \
  --config-settings=cmake.define.TLRC_CUDA_ARCHITECTURES="86;90" ./python
```

Use `all` to restore complete compiler-supported coverage. Existing CMake build
directories retain their cached choice; reconfigure with
`-DTLRC_CUDA_ARCHITECTURES=all` or use a fresh build directory.
TLRC's option controls its kernels only. Imported Torch metadata is prevented
from substituting GPU auto-detection or its own architecture list; prebuilt Torch,
nvCOMP and engine binaries are not rebuilt by this option.

#### Install the C++ core

Install into a prefix:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix /path/to/tlrc_install
```

This exports a CMake package config so downstream projects can use:

```cmake
find_package(tlrc CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE tlrc::core)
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
cmake --install build --prefix /path/to/tlrc_install
```

Then uninstall by removing that install directory.

If you installed into a shared prefix, CMake's build directory also records the installed file list in `install_manifest.txt`. You can use that manifest to see exactly which files were installed and remove them manually.

To remove the Python bindings:

```bash
pip uninstall tlrc
```

### Standalone Docker Install

The repository ships a [`Dockerfile`](Dockerfile) that builds the C++ core
library, links against the official nvCOMP CUDA 13 tarball/archive, and installs
the PyTorch bindings on top of NVIDIA's NGC PyTorch container. This image is a
standalone `tlrc` environment for core-library development, smoke
tests, and small reproductions.

It is intentionally **not** the vLLM/SGLang/LMCache deployment image. The NGC
PyTorch base used here currently provides a different Torch stack from the
serving environments in this workspace. For integrated serving images, build
from the workspace-level [`../../docker/README.md`](../../docker/README.md)
instructions so `tlrc` links against the exact PyTorch used by vLLM or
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
environments, so `tlrc` must be built inside the corresponding serving
environment instead.

If you only need the C++ library and want a slimmer image, you can swap the base for `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` and remove the Python build step from the Dockerfile.

#### Building the image

From the workspace root, build the standalone image with `src/tlrc/`
as the Docker build context:

```bash
docker build \
    -t tlrc:cu13 \
    -f src/tlrc/Dockerfile \
    src/tlrc
```

Useful build arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `NGC_PYTORCH_TAG` | `25.11-py3` | Pin a specific NGC PyTorch container tag. |
| `NVIDIA_DOWNLOAD_BASE_URL` | `https://developer.download.nvidia.com` | Base URL for downloading the nvCOMP tarball. Use `https://developer.download.nvidia.cn` on networks where the China endpoint is faster. |
| `TLRC_CUDA_ARCHS` | `all` | All nvcc-supported targets by default; use e.g. `"86;90"` to narrow only TLRC. |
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

For example, to narrow the standalone image to SM 86 and SM 90 only:

```bash
docker build \
    --build-arg TLRC_CUDA_ARCHS="86;90" \
    -t tlrc:cu13 \
    -f src/tlrc/Dockerfile \
    src/tlrc
```

The default `all` and explicit subsets both work without GPUs during image
construction. Use `docker run --gpus all` when later running CUDA workloads.
ATen and CTest programs are required build artifacts in the image; no functional
tests execute during image construction.

#### Running the container

```bash
docker run --rm -it --gpus all tlrc:cu13
```

For a development workflow, mount the repository in for in-place edits:

```bash
docker run --rm -it --gpus all \
    -v "$PWD":/workspace \
    -w /workspace \
    tlrc:cu13 bash
```

If you also want to run the sibling `benchmarks/` against compressed model artifacts, mount your model and benchmark directories as well:

```bash
docker run --rm -it --gpus all \
    -v "$PWD/src/tlrc":/opt/tlrc_src \
    -v "$PWD/benchmarks":/workspace/benchmarks \
    -v "$PWD/model":/workspace/model \
    -w /workspace \
    tlrc:cu13 bash
```

#### Smoke test

Once inside the container, confirm the C++ core, the nvCOMP runtime, and the Python bindings all load:

```bash
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import tlrc as t; \
    import torch; \
    out = t.encode({'w': torch.arange(16, dtype=torch.float16, device='cuda')}); \
    rec = t.decode(out.package).to_dict(strict_unique_names=True); \
    print('roundtrip ok:', torch.equal(rec['w'], torch.arange(16, dtype=torch.float16, device='cuda')))"
```

For a fuller test, run the bundled pytest suite:

```bash
cd /opt/tlrc_src/python
pytest -q
```

#### Moving the standalone image to multiple servers

Because the image already contains a build of the C++ library and the Python
bindings against CUDA 13, you do not need a separate compile step on hosts where
you only want to run standalone `tlrc` checks. A typical workflow:

1. Build once on a build host (or your laptop):

   ```bash
   docker build -t tlrc:cu13 -f src/tlrc/Dockerfile src/tlrc
   ```

2. Push to a registry your servers can reach (`docker push your-registry/tlrc:cu13`), or `docker save | docker load` if you only need offline transport.

3. On each server, pull and run:

   ```bash
   docker pull your-registry/tlrc:cu13
   docker run --rm -it --gpus all your-registry/tlrc:cu13
   ```

Both servers share the same Ampere SM_86 binary, so a single standalone image is
sufficient for isolated `tlrc` checks on both targets.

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
project(tlrc_demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(tlrc CONFIG REQUIRED)

add_executable(demo main.cpp)
target_link_libraries(demo PRIVATE tlrc::core)
```

`main.cpp`

```cpp
#include <tlrc/tlrc.h>

#include <iostream>
#include <utility>
#include <vector>

int main() {
  using namespace tlrc;

  std::vector<uint16_t> bf16_values = {0x3f80, 0x4000, 0x4040, 0x4080};
  TensorInputView input;
  input.ptr = bf16_values.data();
  input.storage_byte_size = bf16_values.size() * sizeof(uint16_t);
  input.precision = TensorPrecision::BF16;
  input.layout = make_contiguous_layout(bf16_values.size());
  input.name = "demo";
  input.layer_name = "layer0";
  input.tensor_index = 0;

  EncodeRequest compress_req;
  compress_req.tensors.push_back(input);
  compress_req.output_location = MemoryLocation::HOST;

  auto compressed = encode(compress_req);
  TlrPackageOwner package(std::move(compressed.package));

  std::vector<uint16_t> restored_values(bf16_values.size(), 0);
  TensorOutputView output;
  output.ptr = restored_values.data();
  output.storage_byte_size = restored_values.size() * sizeof(uint16_t);
  output.precision = TensorPrecision::BF16;
  output.layout = make_contiguous_layout(restored_values.size());
  output.name = "demo";
  output.layer_name = "layer0";
  output.tensor_index = 0;

  DecodeRequest decompress_req;
  decompress_req.package = package.get();
  decompress_req.outputs.push_back(output);
  decompress_req.selection.decompress_all = 1;

  auto restored = decode(decompress_req);

  std::cout << "exp bytes: " << package->exp_payload.bytes << "\n";
  std::cout << "sm bytes: " << package->sm_payload.bytes << "\n";
  std::cout << "restored elems: " << restored_values.size() << "\n";

  return 0;
}
```

## Notes

- The top-level API auto-detects whether input payload pointers are on host or device.
- `output_location` controls where returned compressed payload buffers live.
- The public tensor API accepts views and returns packages with explicit metadata and payload ownership.
- For the direct-view API, `TensorInputView.ptr` and `TensorOutputView.ptr` must point to the backing storage base that matches `TensorLayout.storage_offset`, not merely the first logical element pointer of a view tensor.
- `TlrPackage` consumers must respect `exp_payload_offset`, `sm_payload_offset`, `payload_holes`, and `payload_alignment`; newer packages may include aligned holes in `EXP`.
- `decode` writes directly into caller-provided `TensorOutputView`s; automatic decompression-output allocation is provided by higher-level adapters such as the ATen adapter and Python bindings.
- Prefer `TlrPackageOwner` for scope-bound C++ ownership. Plain
  `TlrPackage` values that cross FFI or otherwise require explicit
  lifetime control can still be released with `free_tlr_package`.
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

- `tlrc.encode(...)`
- `tlrc.decode(...)`
- `tlrc.load_tlr_package_from_file(...)`
- `tlrc.save_tlr_package_to_file(...)`
- `tlrc.serialize_tlr_package_meta_binary(...)`
- `tlrc.deserialize_tlr_package_meta_binary(...)`
- `tlrc.serialize_tlr_package_container_prefix(...)`
- `tlrc.tlr_package_container_declared_size(...)`
- `tlrc.inspect_tlr_package_container(...)`

On the Python side, `decode(...)` supports both:

- automatic CUDA output allocation
- explicit output reuse through `outputs=...`

### Borrowed segmented restore

The two tensor operations are `encode` and
`decode`, in both native and Python APIs. Restore takes a
`TlrPackage` with contiguous buffers or borrowed segments. Each
`tlrc.PayloadSegment(buffer, offset, host_registration_offset=0,
host_registration_bytes=0)` describes a contiguous uint8 tensor at a logical
offset in its EXP or SM section. Segments are ordered and nonoverlapping;
each selected tensor's complete stored field must fit within one segment.
Different segments may reside on CPU or on the selected GPU. Empty sections
use an empty segment list. Gaps are allowed where no selected field is stored.

Both native and Python `TlrPackage` expose `exp_segments` and
`sm_segments`. Each optional section uses its flat payload when unset
(`std::nullopt` / Python `None`); an explicit empty list denotes an empty
segmented source. A section must not provide both a nonempty flat payload and
segments. The two sections may use different representations. These are in-memory views, not a new serialized format. Metadata v6
offsets, sidecars and the `TLRPK001` container retain their usual meaning.

PayloadSegment retains Python tensor storage; native callers can retain storage
through `OwnedBuffer.owner`. External allocator read locks remain the caller's
responsibility until the synchronous operation returns or throws. Host registration
offset/granularity describe separately registered regions so no DMA crosses a
registration boundary. Pageable sources use the existing bounded pinned windows;
registered sources transfer directly. The core stages admitted fields rather than
assembling an entire logical section on GPU.

### Caller-allocated segmented compression

`encode(entries, output_location="cpu", destination_allocator=..., ...)` supports
EXP/SM/BOTH/DIRECT. Once actual sizes and sidecars are known, the synchronous
allocator callback receives metadata and returns `PayloadDestinations`: ordered
HOST `exp_segments`, `sm_segments`, and explicit `discarded_tensor_indices`.
Every non-discarded stored field must fit in one destination segment. Destination
ranges must not physically overlap. Unused alignment gaps are zeroed; registered
host boundaries constrain DMA submissions. The caller owns allocation/admission
and must retain its objects until success or exception. The native call drains
submitted work before returning or propagating an error.

The result always has `package` and optional `report`. The segmented package
retains destination owners and explicit `discarded_tensor_indices`; it does not
allocate contiguous final payloads. Codec slabs write directly into the supplied
CPU destinations. Raw split fields may retain a GPU temporary. One terminal wait
protects all sources/destinations. Native callers set
`EncodeRequest.destination_allocator` (also available on
`AtenEncodeRequest`) with HOST output, an encoded mode and no flat
package allocator.

Full restore rejects any discarded tensor, including empty tensors; an explicit
selection can restore available tensors. Saving requires a complete package and
validates coverage before opening the target file. Complete segmented sections
are streamed directly into the canonical container, with zeros for gaps;
device segments use bounded D2H staging. No full contiguous intermediate package
is created. The discard markers and segment representation are in-memory
properties, not metadata v6 or container format changes.

## Benchmarks

Benchmark scripts that use this library live in
[`benchmarks/pythonAPI/`](../../benchmarks/pythonAPI/) in the surrounding
workspace. The current benchmark flow is documented in the
[benchmark overview](../../benchmarks/README.md).

That benchmark README covers:

- paired raw/TLR full-model package restore
- real LongBench-v2 KV-cache restore from GPU, CPU memory, and SSD tiers
- separation of offline encode/write costs from online restore latency
- required runtime workspace, model, dataset, and output locations

## Codec buffer APIs and memory admission

The supported nvCOMP backend is `LOW_LEVEL`, with persisted numeric ID 1.
Backend and algorithm selection have separate contracts. The native single-buffer
compressor returns `CompressedBuffer`; decoding accepts `const CompressedBuffer&`,
which supplies the device buffer, compressed byte count and subchunk sidecars.
Release that owning buffer with `free_compressed_buffer()`. Runtime diagnostics
are returned as `LibraryRunReport.codec_runtime_info`; callers need not construct
report metadata through separate factories.
Tensor packages use the `TLRPK001` container and metadata version 6.

Compression planning precedes owned CPU-input staging. CPU inputs are staged
only for admitted complete tensor groups, then retired after their last reader.
GPU tensor inputs remain borrowed; misaligned compressed inputs use admitted
GPU staging. Admission uses current free memory and actual retained
allocation capacities; BOTH views sharing an owning slab are charged once.
A single group may exceed the soft memory fraction, but is rejected before data
allocation if its reservation cannot fit physical free memory after safe recovery.

Before final payload allocation, execution enqueues device workspace/staging
retirement on the owning streams and checks actual field sizes plus assembly
scratch. Host descriptor owners remain alive through terminal completion. A host
wait before assembly is needed only under memory pressure, to complete retirement
and safely reclaim unused capacity; the normal path uses stream dependencies.
Only inactive caches may be reclaimed; returning a buffer to a pool is not treated
as driver-free memory. Report collection is independent of these checks.
Caller-provided package allocators may return preallocated buffers already reflected
in free memory: their allocation contract remains authoritative, while failures
are annotated with phase and requested byte counts instead of silently falling back.
Metadata stays on CPU. DEVICE output assembles GPU payloads. HOST output copies
encoded batch results directly into their final CPU layout, without a final encoded
GPU gather/allocation. Raw split fields still use a GPU temporary until their D2H.
All paths retain their sources through one terminal completion wait.
Allocation failure is reported without CPU spill, re-encoding or input aliasing.

`staging_peak_bytes`, `staging_bytes_at_assembly`, `retired_session_bytes`,
`retained_output_capacity_bytes`, `assembly_required_additional_bytes` and
`memory_admission_replans` describe the runtime lifecycle when reports are enabled.
`staging_bytes_at_assembly` conservatively includes enqueued frees whose completion
events are not ready; it does not imply an active staging owner. Allocation totals
are maintained incrementally, retirement events are reused within the operation,
and each admission decision shares one free-memory snapshot (not cached across
rounds). Original planned batches and executed batches may differ after admission.
A bound-only estimated assembly peak does not prove actual allocation feasibility.

### Joint-budget planning and ablation

The planner queries GPU free memory, available CPU RAM and DMA engine capability.
Pinned RAM is not inferred from GPU free bytes. Existing input residency is already
reflected in the resource snapshots; CPU final outputs are checked at their own
allocation phase, after input staging has retired. Opaque caller allocators remain
authoritative for preallocated outputs.

Greedy admission uses binary search over complete tensor-group prefixes, with
actual retained capacities and mode-specific persistent input-slot accounting. Static forecasts use
codec bounds; runtime may merge forecast batches when real outputs are smaller.
Before prefetch, the next batch is also checked against a forecast of the next
execution phase. If an already-staged batch must be split, its GPU allocation
owners and readiness event are partitioned/shared, not re-uploaded. Hard physical
pressure can still cancel lookahead safely. Minimum-group infeasibility short-circuits
larger-prefix searches; retries never merge previously bisected OOM batches.

Reports include CPU headroom, planned window/budget, DMA engine count, H2D call
count, pageable copy bytes, pin allocation/retry counts, and runtime planning/query
time. GPU interval timings may overlap and include host submission gaps; do not
sum them to infer end-to-end latency. Bound-only peak estimates are not measured
GPU allocation peaks.

Python exposes the existing native `shutdown_workspace_pool()` operation for
explicit cleanup of cached device workspaces, pinned input windows and codec controls at a
quiescent boundary. Normal tensor operations do not
call it implicitly. The local-checkpoint ablation runner uses it outside timing
for both variants; it must not be called concurrently with application work.

The transfer stream inherits prior producer work on the supplied compute stream
through a device event. This includes asynchronous D2H into already-pinned CPU
inputs. Pageable CPU inputs must be ready for host access before the call, since
the bounce path reads them with CPU memcpy.

Packed input arenas use 256-byte-aligned per-span offsets. Admission includes
alignment padding; only padding is zero-filled during CPU packing. Valid input
bytes are copied once, without an extra GPU scatter. Prefetch slices share the
arena owner and ready event; its full physical capacity remains charged until
the allocation is actually retired (not merely made reusable). input_h2d_bytes and input_staging_padding_bytes distinguish
transferred padding from pageable_staging_copy_bytes (valid source bytes).
The 90% CPU setting is a ceiling, not an eager allocation or a throughput promise.

### Execution and output behavior

- DIRECT budgets only actual alignment arenas; already-aligned inputs/outputs do
  not reserve an unused split arena. HOST restore output staging is charged per
  admitted complete-group batch, not allocated for the entire selection up front.
- Pinned-window reuse waits for its own H2D only. Codec finalization is checked
  without blocking between transfers; the window pump never waits for codec readiness.
- Final GPU gather divides large outputs into 64 KiB byte tiles, with guarded
  16-byte/8-byte vector copies and scalar tails, following the stored alignment.
- A single native codec slab may become the DEVICE package payload when its full
  layout matches and no external allocator is supplied. Its ownership leaves the
  workspace pool; it never aliases user input. PyTorch DEVICE allocation callbacks
  and other external allocators remain authoritative and bypass this fast path.
- CPU restore copies only written ranges (or the raw span for DIRECT), preserving
  caller-owned prefixes, holes and excess capacity without a preservation H2D.
- Per-operation indexed statistics and cached range estimates support repeated
  admission queries. Prepared-decompression plans use a fingerprint-keyed LRU cache.
- `adopted_payload_bytes`, `assembly_device_copy_bytes`, and
  `output_staging_peak_bytes` expose these paths. HOST assembly timing includes
  terminal D2H completion; phase timings can overlap and are not additive.

Restore uses the same per-window progress mechanism as compression: while the
next input is uploading, query current decode/status readiness without blocking,
then submit finalize, merge and output copies exactly once. BOTH/DIRECT input
leases can retire before merge/output D2H; EXP/SM retain staged raw fields through
merge. Raw fields already on DEVICE remain borrowed and need not hold the CPU
input slot. Codec retry completes before release, and resident suffix leases still
prevent overwriting a slot. Completion failures propagate rather than becoming
optional-prefetch failures. `restore_progress_completions`,
`restore_decode_lease_release_count` and `restore_merge_lease_release_count` report
batch progress and lease-release phases (not a guarantee of hardware overlap).
