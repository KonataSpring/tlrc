# TLRC Python Package

This package provides PyTorch bindings for the C++ `tlrc` core library. It keeps the same top-level workflow as the C++ API, but exposes a Python-friendly interface that directly accepts and returns `torch.Tensor`.

TLRC means Tensor Lossless Representation Codec. `encode()` produces a TLR
(Tensor Lossless Representation) package; `decode()` restores its tensors.

The distribution is `tlrc` (version 0.3.0); import it as
`tlrc`. The extension is installed as `tlrc._C` and requires nvCOMP 5.3.0
(`5.3.0.16`). Build the extension against the Torch installation in the
Python environment where it will run.

The Python package is built from the [`python/`](./) subdirectory only. The
TLRC core directory is not a Python packaging entry point.

Supported tensor dtypes are `torch.float32`, `torch.float16`, `torch.bfloat16`,
`torch.float8_e5m2`, and `torch.float8_e4m3fn`. The corresponding FP8 precision
enum members are `TensorPrecision.FP8_E5M2` and `TensorPrecision.FP8_E4M3FN`.
`torch.int8` / `TensorPrecision.INT8` supports `compression_mode="none"` and
`"direct"`; floating-field modes (`"exp"`, `"sm"`, `"both"`) reject it.
The default mode is still EXP, so INT8 callers select their mode explicitly.
INT8 values, strides, offsets and dtype are preserved without numeric conversion.
This supports ordinary signed-byte tensors holding quantized values; quantization
scales/zero points remain caller-owned, and PyTorch `torch.qint8` wrapper tensors
are not an accepted input type.
FP16 automatically packs eight elements into 5 EXP + 11 SM bytes; E5M2 packs
eight into 5 + 3 bytes, and E4M3FN packs two into 1 + 1 bytes. Partial clusters
occupy only the bytes needed for their valid bits. The split modes use this
representation with the LOW_LEVEL codec backend. BF16 stores 1 EXP + 1 SM byte
per element; FP32 stores 1 EXP + 3 SM bytes per element.

Packages use metadata version 6; readers validate that version before restoration.
The API preserves the input bit patterns and dtype, without converting FP8 to
another precision. FP8 quantization scales remain the caller's responsibility.

<!-- ------------------for lmcache+tlrc------------------ -->
## LMCache Integration

`tlrc.integrations.lmcache.codec` provides the compact blob codec used by
LMCache compressed-at-rest objects. When TLRC mode is enabled, LMCache
MP mode gathers and restores through GPU staging slots so raw KV stays on the
GPU side of the integration boundary while LMCache stores compact, lossless CPU
blobs. Every blob is a canonical `TLRPK001` package, identical in physical
layout to the package accepted by the file loader; LMCache merely uses a
per-cache-key object granularity and an in-memory transport.
<!-- ------------------for lmcache+tlrc------------------ -->

## Integration Development Boundaries

`torch_api.py` normalizes the public Python API, `types.py` owns Python result
types, `__init__.py` exposes supported names, and `csrc/binding/` converts
arguments and ownership to native calls. Optional host glue belongs in
`src/tlrc/integrations/<framework>.py` or a package of that name.
Importing the base package must not import LMCache, vLLM or SGLang.

An adapter owns option translation, tensor grouping, canonical package views,
public TLRC calls and report conversion. It must define dtype/layout,
device, stream ordering, copy-versus-view behavior, lifetimes and readiness.
The host owns cache keys, admission, allocation, pin/refcounts, publication,
eviction, rollback and shutdown. Its transfer/connector layer owns physical KV
layout discovery and gather/scatter. Storage and metrics exporters remain in
their host subsystems. Experiment drivers only configure and measure that
production path.

Use supported factories/connectors first and keep required host modifications
as small named hooks. Preserve the raw/disabled path and reject unsupported
enabled configurations before allocating resources. Do not integrate through
global monkeypatches, edits to installed packages or benchmark-only behavior.
Adapters call the public API and canonical format helpers, not `_C` or private
native headers. An adapter must not add another container parser or encoding.

The LMCache adapter has three owners: `options` parses codec-only parameters,
`package` assembles/inspects canonical containers, and `codec` exposes one-object
GPU encode/decode. Its factory is
`tlrc.integrations.lmcache.codec.create_tlrc_blob_codec`.
LMCache unwraps ordinary byte MemoryObjs, performs payload H2D/D2H using its native
helpers, and owns batching, staging and storage. The codec does not import host
objects, perform cache payload DMA, or maintain an independent key/geometry cache.
The factory accepts the keyword-only host switch `policy_optimizations=False`,
separate from codec options. The basic restore path copies container sections
into independent device payloads. Enabling the switch aligns the receive view
and borrows its sections instead; the core's alignment and completion checks
remain active. The LMCache bridge uses the same switch for metadata caching and
other optional host optimizations; it does not change standalone TLRC defaults.

Adapter regressions live under `tests/integrations/`. CPU tests cover options,
container metadata and ownership; CUDA tests exercise real group round-trips,
stream completion. Host lifecycle tests live in the
LMCache fork. Test commands require a working installed native extension;
GPU acceptance uses `--require-cuda` and cannot pass by deselecting every GPU test.

Mode-aware adapters must preserve the package mode, both fields' backend and
subchunk descriptors, and DIRECT datatype/fallback metadata across per-key
storage and restore. LMCache NONE uses its disabled/native raw
path. Field sizes come from the descriptors; do not assume one exponent byte
per FP16/FP8 element or reinterpret opaque engine byte pools as typed FP8.

## What It Exposes

`compression_mode` accepts `"none"`, `"exp"` (default), `"sm"`, `"both"`,
`"direct"`, or the matching `tlrc.CompressionMode` enum. NONE preserves bytes
without split, compression or reorder; DIRECT compresses original tensor bytes
without split. Other modes independently encode the selected packed fields.
Restoration reads the mode from metadata; there is no restore-side mode flag.

```python
codec = tlrc.CodecOptions()
codec.algorithm = tlrc.CodecAlgorithm.ANS
codec.chunk_size = 65536
scheduler = tlrc.SchedulerOptions()
scheduler.workspace_reuse = 1
result = tlrc.encode(
    {"kv": kv}, codec=codec, scheduler=scheduler,
    compression_mode="direct", generate_report=True,
)
restored = tlrc.decode(result.package, scheduler=scheduler)
print(result.report.codec_data_types, result.report.direct_byte_fallbacks)
```

DIRECT resolves the actual nvCOMP input type per algorithm and tensor precision,
without casting values. ANS uses its native 16-bit mode for BF16/FP16 and E4M3
mode for FP8 E4M3FN; FP32/E5M2 fall back to bytes and are flagged in the report.
Bitcomp/Cascaded use same-width integer bit patterns; LZ4, Snappy, Deflate,
GDeflate and Zstd consume generic bytes. See the
[complete input-type and memory-management contract](../README.md#compression-modes).
Contiguous views exclude unrelated prefix storage; noncontiguous NONE/DIRECT
views preserve their declared span and require compatible restore storage.

LMCache accepts `compression_mode` in its TLRC JSON configuration for
`exp/sm/both/direct`. NONE is the native raw LMCache path: disable `tlrc_mode`.
Do not wrap uncompressed objects in TLR containers, as the existing admission
policy rejects containers larger than their raw KV objects. Restore preserves
mode, per-part sidecars and native dtype choices when merging multiple blobs.

High-level functions:

- `encode(entries_or_tensor_dict, *, layer_names=None, codec=None, scheduler=None, output_location="cuda", generate_report=False, compression_mode="exp", destination_allocator=None)`
- `decode(package, *, selection=None, outputs=None, scheduler=None, generate_report=False)`
- `load_tlr_package_from_file(package_path, *, target="device_staged", gpu=0, staging_chunk_bytes=536870912, staging_memory="pinned", use_default_stream=False, collect_io_metrics=False, return_result=False)`
- `save_tlr_package_to_file(package, package_path, *, staging_chunk_bytes=536870912, use_default_stream=False, collect_io_metrics=False, return_result=False)`
- `serialize_tlr_package_meta_binary(meta)`
- `deserialize_tlr_package_meta_binary(payload)`
- `serialize_tlr_package_container_prefix(meta)`
- `tlr_package_container_declared_size(container)`
- `inspect_tlr_package_container(container)`

Compression returns `EncodeResult(package, report)` for both storage forms.
A section is contiguous when its segment list is `None`; an explicit list
(including `[]`) selects segmented storage, with no nonempty flat payload for
that section. Build a borrowed source using
`TlrPackage(meta, exp_segments=exp, sm_segments=sm)`, or mix a flat
section with a segmented one. `PayloadSegment` retains tensor storage.

For actual-size HOST allocation, pass `output_location="cpu"` and a callable
`destination_allocator(meta)` returning `PayloadDestinations`. It provides
ordered, nonoverlapping EXP/SM segments and optional discarded tensor indices.
EXP/SM/BOTH/DIRECT are supported; each retained stored field must fit in one
segment. Compression writes directly into these destinations. The returned
package retains the destinations and discard markers; external allocator locks
and publication remain the caller's responsibility.

Restore uses the same `decode(package, ...)` entry for either
representation. Selecting discarded tensors is an error. Complete packages can
be saved directly from segments; partial packages are rejected before opening
the file. See the [segmented storage contract](../README.md#borrowed-segmented-restore).

High-level input/output helpers:

- `TensorEntry`
- `EncodeResult`
- `DecodeResult`

Low-level package object kept public:

- `TlrPackage`
  - `exp_payload: torch.Tensor`
  - `sm_payload: torch.Tensor`
  - `meta: TlrPackageMeta`
  - `exp_segments / sm_segments: list[PayloadSegment] | None`
  - `discarded_tensor_indices: list[int]`
- `TlrPackageContainerInfo`
  - parsed `meta`
  - `meta_offset / meta_bytes`
  - `exp_offset / exp_bytes`
  - `sm_offset / sm_bytes`
  - `total_bytes`
- `PackageLoadResult`
  - `package: TlrPackage`
  - `total_wall_ms`
  - `meta_read_ms`
  - `payload_read_ms`
  - `host_to_device_ms`
  - `device_alloc_ms`
  - `staging_alloc_ms / staging_free_ms`
  - `event_create_ms / event_destroy_ms`
  - `payload_open_ms`
  - `exp_payload_read_ms / sm_payload_read_ms`
  - `exp_host_to_device_ms / sm_host_to_device_ms`
  - `exp_bytes / sm_bytes / meta_bytes`
  - `effective_staging_chunk_bytes`
  - `staging_slot_count`
  - `payload_chunk_count`
  - `exp_payload_chunk_count / sm_payload_chunk_count`
- `PackageSaveResult`
  - `total_wall_ms`
  - `meta_write_ms`
  - `payload_write_ms`
  - `device_to_host_ms`
  - `file_bytes / exp_bytes / sm_bytes / meta_bytes`
  - `payload_chunk_count`

The low-level package metadata includes:

- per-tensor `exp_payload_offset` and `sm_payload_offset`
- per-tensor `exp_codec_backend`
- per-tensor `exp_low_level_subchunk_compressed_sizes` for
  `LOW_LEVEL` packages
- `TlrPackageMeta.payload_holes`
- `TlrPackageMeta.payload_alignment`

## Public Configuration

### `encode(...)`

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `entries_or_tensor_dict` | Sequence of `TensorEntry`, sequence of dict-like entries, or `dict[str, torch.Tensor]` | Required | Supplies the tensors to split and compress. |
| `layer_names` | `dict[str, str]` or `None` | `None` | Provides per-tensor layer labels when the input is a plain tensor dict. |
| `codec` | `tlrc.CodecOptions` or `None` | Fresh default `CodecOptions()` | Controls nvCOMP codec settings for the `EXP` stream. |
| `scheduler` | `tlrc.SchedulerOptions` or `None` | Fresh default `SchedulerOptions()` | Controls scheduling, batching, stream use, and workspace reuse. |
| `output_location` | `cpu`, `host`, `cuda`, `device`, `gpu` | `cuda` | Chooses where the returned compression package payload tensors are allocated. |
| `generate_report` | `True`, `False` | `False` | Enables or disables the returned timing/statistics report. |

### `decode(...)`

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package` | `TlrPackage` | Required | Supplies the compressed package to decode. |
| `selection` | `DecompressSelection`, selector dict, or `None` | `None` | Chooses which tensors or layers to reconstruct. |
| `outputs` | Reusable outputs as `TensorEntry` sequence, dict-like sequence, `dict[name, tensor]`, or `None` | `None` | Reuses caller-owned outputs instead of allocating fresh tensors. |
| `scheduler` | `tlrc.SchedulerOptions` or `None` | Fresh default `SchedulerOptions()` | Controls scheduling, batching, stream use, and workspace reuse. |
| `generate_report` | `True`, `False` | `False` | Enables or disables the returned timing/statistics report. |

When `outputs` is not supplied, reconstructed tensors are allocated on CUDA.
CPU output is only available by passing caller-owned CPU tensors through
`outputs=...`.

### In-memory `TLRPK001` containers

`serialize_tlr_package_container_prefix(meta)` returns the canonical
64-byte header plus binary metadata. The EXP and SM payload tensors can then be
copied immediately after that prefix without materializing one giant Python
`bytes` object.

`inspect_tlr_package_container(container)` accepts a contiguous CPU
`torch.uint8` tensor and returns `TlrPackageContainerInfo`. It validates
the header, canonical section ordering, metadata, payload lengths, and declared
total size without copying EXP or SM. A capacity buffer may contain trailing
unused bytes; consumers should use `total_bytes` and the returned offsets when
forming payload views.

`tlr_package_container_declared_size(container)` is the header-only
counterpart used by capacity-buffer compaction. It validates the magic,
version, canonical offsets, and declared total size without deserializing
tensor metadata; retrieve paths should still call the full inspector before
using payload views.

### `load_tlr_package_from_file(...)`

Loads the single-file TLR package container. The container stores a
fixed header plus binary metadata, EXP payload, and SM payload sections. It is
the preferred package-file API for new tooling.

Options:

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package_path` | Path-like string | Required | Path to the single-file TLR package container. |
| `target` | `device_staged`, `host_mmap` | `device_staged` | `device_staged` reads payloads through bounded host staging buffers and returns CUDA payload tensors; `host_mmap` returns CPU tensors backed by private mmap/file-mapping views. |
| `gpu` | Integer GPU index `>= 0` | `0` | CUDA device used by `device_staged`. |
| `staging_chunk_bytes` | Positive integer byte count | `536870912` | Per-buffer CPU staging size for `device_staged`; large payloads use two ping-pong buffers, so peak staging memory can be about `2 * staging_chunk_bytes`. |
| `staging_memory` | `pinned`, `pageable` | `pinned` | Host staging allocation mode for `device_staged`. `pinned` uses CUDA pinned host memory for better async H2D behavior; `pageable` uses ordinary host memory to avoid expensive pinned allocation/free cost in experiments. |
| `use_default_stream` | `True`, `False` | `False` | Uses the CUDA default stream instead of an internal nonblocking stream. |
| `collect_io_metrics` | `True`, `False` | `False` | Keeps package loader I/O timing fields populated in the returned result. |
| `return_result` | `True`, `False` | `False` | Returns `PackageLoadResult` when true; otherwise returns only `TlrPackage`. |

When `collect_io_metrics=True`, `payload_read_ms` is host read time and
`host_to_device_ms` is CUDA-event-measured H2D copy time for `device_staged`.
The two can overlap in the double-buffered loader, so their sum is not intended
to equal total loader wall time. `total_wall_ms` is the C++ loader wall time;
callers may still record a slightly larger Python-side wall time around the
binding call. `exp_*` and `sm_*` fields split payload read/H2D by payload file,
while allocation/event fields expose loader overhead that is outside the raw
read and copy spans.

### `save_tlr_package_to_file(...)`

Writes the matching single-file TLR package container. The container
stores a fixed header plus binary metadata, EXP payload, and SM payload
sections. HOST payload tensors are written directly. CUDA payload tensors are
copied through a bounded pinned staging buffer before being written.

Options:

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package` | `TlrPackage` | Required | Package returned by `encode` or loaded by `load_tlr_package_from_file`. |
| `package_path` | Path-like string | Required | Output path for the single-file TLR package container. |
| `staging_chunk_bytes` | Positive integer byte count | `536870912` | Per-chunk pinned CPU staging size used when package payloads live on CUDA. |
| `use_default_stream` | `True`, `False` | `False` | Uses the CUDA default stream for device-to-host staging. |
| `collect_io_metrics` | `True`, `False` | `False` | Keeps package save I/O timing fields populated in the returned result. |
| `return_result` | `True`, `False` | `False` | Returns `PackageSaveResult` when true; otherwise returns `None`. |

### `CodecOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `algorithm` | `ANS`, `BITCOMP`, `CASCADED`, `GDEFLATE`, `DEFLATE`, `LZ4`, `SNAPPY`, `ZSTD` | `ANS` | Selects the nvCOMP codec family used for the `EXP` stream. |
| `data_type` | `CHAR`, `UCHAR`, `SHORT`, `USHORT`, `INT`, `UINT`, `LONGLONG`, `ULONGLONG`, `FLOAT16` | `CHAR` | Selects the low-level codec data type for the compressed `EXP` stream. |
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
Every codec combines the 8-byte packed-layout alignment with its vendor
requirement for compressed output and compressed input. Misaligned borrowed
tensor payloads use the ordinary budgeted GPU staging path; aligned fields stay
borrowed and no container bytes change. Raw input, restored output and scratch
retain their independent requirements.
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

`SchedulerOptions.supported_input_staging_window_bytes` is a read-only tuple
of the core-supported requested windows. Adapters should consume it rather than
maintaining a second whitelist; the default remains 128 MiB.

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
| `external_stream` | CUDA stream handle or `None` | `None` | Lets callers bind work to a non-default CUDA stream. |

When reports are enabled, `LibraryRunReport.batch_planner` records byte-aware
planning and retry observability for `SEQUENTIAL` and `MULTI_STREAM`.
It includes budget provenance (`budget_source`, CUDA free/total memory,
fraction, and usable bytes), planned and executed batch lists,
per-batch timing, estimated memory breakdown (`estimated_split_phase_bytes`,
`estimated_codec_phase_bytes`, `estimated_variable_bytes`,
`estimated_total_bytes`, and `estimated_bound_source`), Actual scratch
allocator observability (`actual_scratch_*`) for report-enabled batched
nvCOMP codec work, compression global-peak estimates
(`estimated_retained_exp_output_bytes`, `estimated_final_exp_payload_bytes`,
`estimated_final_sm_payload_bytes`, `estimated_package_assembly_peak_bytes`,
`max_estimated_round_global_bytes`, `max_estimated_global_memory_bytes`, and
`estimated_global_peak_exceeds_budget`), real EXP/SM/stored byte totals, task indices, public tensor
indices, names, layer names, and compute-step planned-load
summaries. Internal nvCOMP workspace estimates still participate in byte-aware
batch planning, while public reports describe Actual scratch
observability when reports are enabled.
For decompression, `estimated_exp_stored_bytes` is the referenced compressed
input size, not an unconditional scratch allocation. HOST input staging is
budgeted for admitted batches. Aligned DEVICE codec inputs and RAW fields are
borrowed from the package; misaligned compressed fields use a budgeted GPU arena.
`input_d2d_calls` / `input_d2d_bytes` report these alignment copies separately
from `input_h2d_calls` / `input_h2d_bytes`. DEVICE-only alignment does not allocate
pinned windows or activate input prefetch. `summary.device_to_device_stage_ms`
measures alignment staging separately from `summary.host_to_device_stage_ms`;
`summary.read_ms` includes both kinds of input staging.
Staging and workspace capacities are accounted separately.
Decode preparation resolves selection, output ordering and payload locations
once per call and passes those validated results into execution. Selected
metadata does not copy the unselected descriptor arrays. Validation, selection
and planning timings account for this shared preparation without counting it
twice in `total_ms`. With reports disabled, pure DEVICE work skips CPU staging
resource queries; dynamic GPU admission checks still run. Same-stream staging
uses stream order, while cross-stream transfers and CPU pinned-memory reuse
retain their required event ordering and waits.
Retry observability includes
`oom_retry_count`, `oom_retry_split_count`, and `oom_retry_max_depth` for group-allocation and codec
retries, plus `split_merge_oom_retry_count`,
`split_merge_oom_retry_split_count`, and `split_merge_oom_retry_max_depth` for
batched split/merge retries. Both execution modes expose these counters when
reports are enabled; disabling reports does not disable recovery.

`encode` and `decode` automatically perform bounded recovery for CUDA allocation
failures where the affected batch can be subdivided. There is no retry option or
separate Python entry point. Group preparation, codec buffer batches and batched
split/merge each preserve their own allocation and completion boundaries. Recovery
uses the returned CUDA error code, preserves the selected algorithm and codec chunk
size, and propagates failures when a batch cannot be subdivided further.

### `DecompressSelection`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `tensor_names` | List of tensor names | Empty | Select specific tensors by name. |
| `layer_names` | List of layer names | Empty | Select specific layers by layer label. |
| `tensor_indices` | List of non-negative tensor indices | Empty | Select specific tensors by recorded tensor index. |
| `decompress_all` | `0`, `1` | `1` | `1` decompresses everything; `0` requires one or more selectors above. |

If you serialize or manually consume `TlrPackage` outside the high-level
helpers, you must respect those offsets. Newer packages may insert alignment
padding into `EXP`, so low-level readers must not assume `EXP` is always tightly
packed.

## Supported Tensor Types

Supported storage dtypes are:

- `torch.float32`
- `torch.float16`
- `torch.bfloat16`
- `torch.float8_e5m2`
- `torch.float8_e4m3fn`
- `torch.int8` with NONE/DIRECT

`encode(...)` accepts CPU tensors, CUDA tensors, and mixed CPU/CUDA inputs as long as all CUDA tensors belong to the same device.

## Build Requirements

Before installing this package, preinstall all required build and runtime dependencies yourself.

At build time you need:

- Python 3.10+
- PyTorch installed in the build environment
- `pybind11`
- `scikit-build-core`
- `cmake`
- `ninja`
- CUDA Toolkit
- NVIDIA nvCOMP available to CMake

The package builds a native extension and links the adjacent TLRC C++
core.

This package is intentionally set up so that you choose and install your own PyTorch build first. In particular:

- do not rely on `pip install .` to choose a torch build for you
- preinstall the exact `torch` variant you want for your CUDA/runtime environment
- install this package with `--no-build-isolation --no-deps`

## Install

Install from the `python/` subdirectory:

```bash
cd python
pip install --no-build-isolation --no-deps .
```

The default compiles all targets supported by the installed CUDA 13 nvcc;
it does not detect the build host's GPU. To compile only selected SMs:

```bash
pip install --no-build-isolation --no-deps \
  --config-settings=cmake.define.TLRC_CUDA_ARCHITECTURES="86;90" .
```

Omit this override or use `all` for complete compiler-supported coverage. The
option applies only to TLRC, not to the prebuilt Torch/nvCOMP/engine libraries.
An existing scikit-build CMake directory retains its cached selection; explicitly
set `TLRC_CUDA_ARCHITECTURES=all` in the config settings or use a fresh build tree
when changing a previously restricted build back to the default.

For editable development installs:

```bash
cd python
pip install --no-build-isolation --no-deps -e .
```

If you want to run tests, preinstall `pytest` yourself as well.

### Docker

If you would rather not manage CUDA Toolkit / nvCOMP / PyTorch installs on the
host, use the unified [project Docker image](../../../docker/README.md).
It provides separate vLLM/SGLang environments and prebuilt C++/ATen SDKs with
CTest programs. Mount this repository at `/workspace`, then explicitly run
`tlrc-build-projects vllm`, `tlrc-build-projects sglang`, or
`tlrc-build-projects all` to install the Python package and project LMCache
against each selected environment's Torch. Container startup does not build
projects or run tests.

## Uninstall

Uninstall the Python package with:

```bash
pip uninstall tlrc
```

If you are replacing it with a newer local build, a simple workflow is:

```bash
pip uninstall tlrc
cd python
pip install --no-build-isolation --no-deps .
```

## Run Tests

Core tests use only small synthetic tensors and locally generated temporary
containers. They do not import benchmark runners, load model weights/datasets,
or start inference services. No `model/`, `dataset/`, or snapshot directory is
required. The largest source fixture is approximately 256 KiB; the explicit
allocator-churn buffer is 1 MiB. Native codec scratch/context memory is separate.
Docker builds do not run pytest; runtime validation is user-invoked.

In the project Docker image, first install the package with
`tlrc-build-projects vllm`, then use the uv-managed vLLM environment and stop on
the first failure. Do not run this suite alongside serving/benchmark GPU jobs:

```bash
cd /workspace/src/tlrc/python
/opt/venvs/vllm/bin/python -m pytest -q -x -ra --require-cuda tests
```

This is the maintained user-runnable Python functional suite. pytest and user
configuration determine cache and temporary-file locations; fixtures clean up
their generated files. Developer scripts and validation logs belong in `.tmp/`,
not `BM_results/`. Public C++ tests use the separate GoogleTest + CTest suite in
`../tests/`.

The tests require the current compiled TLRC extension. GPU tests require CUDA;
the cross-device lifetime test additionally requires two visible GPUs and is
skipped on a single-card system. CPU assertion/default-option tests do not
launch GPU work, but still import the installed extension and its runtime libraries.

The project Docker image installs pytest, native C++/ATen SDKs and compiled
CTest programs. The Python package is built manually from the mounted repository;
tests are never executed automatically. Users can run pytest after installation
as the default functional check of the Python API and its native core.
The `cuda` marker identifies GPU cases;
`--require-cuda` rejects a missing GPU or a selection with no GPU tests.
See [optional runtime validation](../../../docker/README.md#optional-python-and-dependency-validation)
for commands using either serving environment. C++/ATen CTest validation is
separately available and is not required by the Python workflow. The image's
CTest programs validate its build-time source snapshot, not later edits to the
mounted repository or a freshly rebuilt Python extension.

Coverage includes:

- default options and bytewise assertion checks (NaN payloads, signed zero,
  missing/duplicate outputs);
- NONE/DIRECT/EXP/SM/BOTH across SEQUENTIAL and MULTI_STREAM and the LOW_LEVEL backend,
  CPU/CUDA packages, mixed precision, and algorithm-specific DIRECT datatypes;
- FP16/FP8 cluster tails, unaligned views and noncontiguous layouts, including
  independent CPU bit-packing references and exhaustive 8/16-bit encodings;
- v6 metadata fields, EXP/SM sidecars, file/mmap round trips, unsupported-version and
  malformed-descriptor rejection before codec launch;
- input/package/result destruction, external-stream ordering, workspace reuse
  on/off, allocator churn, and mapped-storage ownership;
- canonical container size arithmetic, and rejection of prefix-only buffers by
  the full backing-storage inspection API.

The dtype benchmark is not a substitute for these regression tests.
Use `--require-cuda` for GPU acceptance and report each run's environment and results separately.

To keep the tree clean after ad hoc syntax checks, you can also remove generated `__pycache__` directories if needed:

```bash
Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
```

## Preinstall Workflow

A typical manual setup looks like:

1. Install the exact PyTorch build you want from the official PyTorch instructions.
2. Install build helpers into the same environment:

```bash
pip install scikit-build-core cmake ninja pybind11 pytest
```

3. Install this package:

```bash
cd python
pip install --no-build-isolation --no-deps .
```

## Minimal Example

```python
import torch
import tlrc

tensors = {
    "w1": torch.arange(8, dtype=torch.float16, device="cuda").reshape(2, 4),
    "w2": torch.arange(6, dtype=torch.bfloat16, device="cuda"),
}

compressed = tlrc.encode(
    tensors,
)

restored = tlrc.decode(
    compressed.package,
).to_dict(strict_unique_names=True)

assert torch.equal(restored["w1"], tensors["w1"])
assert torch.equal(restored["w2"], tensors["w2"])
```

## API Shape

### `encode`

Accepts a sequence of `TensorEntry`:

```python
from tlrc import TensorEntry

entries = [
    TensorEntry(name="a", tensor=torch.randn(4, 4, device="cuda", dtype=torch.float32)),
    TensorEntry(name="b", tensor=torch.randn(8, device="cuda", dtype=torch.float16), layer_name="layer0"),
]
```

The binding layer:

- derives storage-base views from each tensor
- preserves `shape`, `stride`, and `storage_offset`
- calls the generic C++ tensor-view API directly
- stages to device only when the underlying execution path requires it

### `decode`

Returns `DecodeResult(entries=[...], report=...)`, where each returned `TensorEntry.tensor` is reconstructed directly into an independently owned output tensor by default.

If `outputs=` is provided, `decode(...)` reuses those tensors instead of allocating new ones. Reusable outputs may be passed as:

- a sequence of `TensorEntry`
- a sequence of dict entries with `name`, `tensor`, and optional `tensor_index`
- a dict of `name -> tensor`

The safe Python layer prioritizes correctness and clear ownership semantics:

- it allocates fresh outputs on CUDA
- it can reuse caller-owned CPU or CUDA tensors through `outputs=...`
- it does not return views into a shared hidden byte blob
- each returned tensor is independently owned
- it calls the tensor-view C++ workflow directly, without routing through an intermediate merged package representation

## Fine-Grained Report Metrics

When `generate_report=True`, `report.summary` exposes both the codec-side
timings and the safe-path management overheads. In addition to the existing
`split_ms`, `compress_ms`, `decompress_ms`, `merge_ms`, `read_ms`, `write_ms`,
and `total_ms`, the report may include:

- `validation_ms`
- `selection_ms`
- `plan_ms`
- `host_to_device_stage_ms`
- `device_to_host_stage_ms`
- `output_alloc_ms`
- `python_marshal_ms`
- `package_assembly_ms`
- `codec_finalize_sync_ms`

These are especially useful when you want to separate CUDA kernel/codec cost
from Python binding overhead, host/device staging overhead, package assembly,
and existing codec-finalize synchronization waits.

## Compression Package Layout Notes

The Python package preserves the underlying C++ package layout semantics:

- `SM` is tightly packed
- `EXP` may contain alignment padding between tensor parts
- `meta.payload_holes` indicates whether the payload contains such holes
- `meta.payload_alignment` records the alignment used for `EXP`

High-level Python APIs already handle this correctly. This matters only if you:

- consume package bytes outside the canonical file/in-memory container APIs
- rebuild a `TlrPackage` manually
- or consume package payloads outside `tlrc`

## Selection

`decode` accepts either:

- an existing `DecompressSelection`
- or a dict like:

```python
selection = {
    "decompress_all": 0,
    "tensor_names": ["w1"],
}
```

Supported selectors:

- `tensor_names`
- `layer_names`
- `tensor_indices`

## Useful Defaults

- `encode(..., output_location="cuda")`
- `decode(...)` allocates CUDA outputs unless `outputs=...` is supplied
- `generate_report=False`

### Byte-Aware Batching Examples

Default adaptive behavior: derive a byte budget from current free GPU memory.

```python
import tlrc

scheduler = tlrc.SchedulerOptions()
scheduler.execution_mode = tlrc.ExecutionMode.MULTI_STREAM
scheduler.batch_memory_fraction = 0.90
```

Per-mode behavior:

```python
import tlrc

scheduler = tlrc.SchedulerOptions()
scheduler.execution_mode = tlrc.ExecutionMode.MULTI_STREAM
# SEQUENTIAL: per-tensor split/merge path
# MULTI_STREAM: one compute stream plus bounded CPU-input prefetch
```

## Advanced Options

The Python package re-exports the C++ option types so you can pass them directly:

- `CodecOptions`
- `SchedulerOptions`
- `PackageLoadOptions`
- `DecompressSelection`

It also re-exports key enums such as:

- `ExecutionMode`
- `PackageLoadTarget`
- `CodecAlgorithm`
- `BatchedCodecBackend`

For report control, the high-level Python API intentionally keeps a single
boolean switch:

- `generate_report=True` or `False`

It does not accept a separate `ReportOptions` object.

### Interpreting Byte-Aware Scheduling

Byte-aware scheduling changes internal batch grouping and retry behavior for
`SEQUENTIAL` and `MULTI_STREAM`. It does **not** change package format,
tensor metadata layout, serialized metadata schema, or output correctness.

Use `result.report.batch_planner` / `restored.report.batch_planner` to inspect:

- resolved byte budget and budget provenance
- planned vs executed batch lists and counts
- per-batch timing, estimated split/codec phase memory breakdown, bound source, and real byte totals
- compression global-peak estimates for retained compressed chunks, final package payloads, and package assembly overlap
- task indices, public tensor indices, tensor names, and layer names
- compute-step planned-load summaries
- OOM retry counters (`oom_retry_count`, `oom_retry_split_count`, `oom_retry_max_depth`)

Host/device staging in the C++ core uses stream-ordered async copies while the
high-level Python API remains synchronous. For HOST compression package payloads
allocated by the library, enable:

```python
scheduler.pinned_host_outputs = 1
```

This only affects CPU compression payload tensors returned by an explicit
`encode(..., output_location="cpu")` call. It does not register
or replace tensors supplied via `outputs=...`, and decompression auto-allocates
CUDA outputs by default.

Example:

```python
import tlrc

scheduler = tlrc.SchedulerOptions()
scheduler.execution_mode = tlrc.ExecutionMode.SEQUENTIAL
scheduler.workspace_reuse = 1
scheduler.pinned_host_outputs = 1

codec = tlrc.CodecOptions()
codec.algorithm = tlrc.CodecAlgorithm.ANS

result = tlrc.encode(
    {"x": torch.arange(16, dtype=torch.float32, device="cuda")},
    scheduler=scheduler,
    codec=codec,
)
```

Workspace reuse is enabled by default (`scheduler.workspace_reuse = 1`). The C++ core reuses
`tlrc`-managed device temporaries through a per-device pool, plus pinned codec
control slabs through a bounded cache (8 MiB and 32 cached slabs process-wide).
Pinned slabs have device affinity and cannot be reused before their DMA completes.
Completed input staging windows use a separate exact-size, device-scoped cache
bounded process-wide to two windows at the latest effective window size (after
planner clipping or allocation-failure shrinkage). Geometry/device changes evict
idle incompatible windows and reject late returns. `shutdown_workspace_pool()` clears
both caches. No final package payload is cached or aliased to an input window.
`pinned_host_outputs` remains a separate, default-off choice for final
library-owned CPU package payloads. It does not control pinned input staging.
The native package allocator applies this policy in both NONE and encoded modes;
external buffers keep their allocator-provided memory type.
When `destination_allocator` supplies output segments, that allocator owns their
memory type; LMCache's pinned blob allocation does not require this flag.
Task arenas, input slots and RAW temporaries may reuse up to 50% larger cached
blocks only within planner-approved headroom shared across the round. Necessary
batch/prefetch work is reserved first; physical capacity remains fully accounted.
Cache misses allocate the requested size, not the maximum reuse capacity.
Decoder progress checks preflight before submitting decode and checks final statuses
before merge; polling during input staging does not block on unfinished GPU work.
All codecs share the same control layout and batched descriptor transfers.
The current soft cache limit is adaptive:

- static cap = `clamp(totalGlobalMem * 0.10, 256 MiB, 2 GiB)`
- dynamic cap = `freeMem * 0.25`
- effective limit = `min(static cap, dynamic cap)`

The `freeMem` value is refreshed with throttling: after `64` returned buffers,
or immediately when a returned buffer is at least `128 MiB`.

This policy is currently internal rather than a Python option. If you need to
change it, update the constants in:

- [`src/common/workspace_pool.cpp`](../src/common/workspace_pool.cpp)

Specifically:

- `kWorkspaceReuseSoftLimitRatio`
- `kWorkspaceReuseSoftLimitMinBytes`
- `kWorkspaceReuseSoftLimitMaxBytes`
- `kWorkspaceReuseFreeMemLimitRatio`
- `kWorkspaceReuseFreeMemRefreshReleaseCount`
- `kWorkspaceReuseFreeMemRefreshLargeBufferBytes`

## Relationship to the C++ Library

This package is a thin wrapper around the C++ top-level API declared in [`include/tlrc/tlrc.h`](../include/tlrc/tlrc.h). It does not replace the core C++ implementation; it reuses it.

If you want to use the project directly from C++, see the
[core README](../README.md).

## Rank-0 scalars

Scalar tensors retain `shape=[]`, an empty stride tuple, dtype, storage offset,
and exact bits through all compression modes and package/file round-trips.
They contain one element, not zero elements. A scalar does not become a
one-element vector in metadata or returned tensors. Native layouts accept ranks
0 through 8, including scalar descriptors in metadata version 6.

## Codec buffer APIs and memory admission

The supported nvCOMP backend is `LOW_LEVEL`, with persisted numeric ID 1.
Backend and algorithm selection have separate contracts. The native single-buffer
compressor returns `CompressedBuffer`; decoding accepts `const CompressedBuffer&`,
which supplies the device buffer, compressed byte count and subchunk sidecars.
Native callers release that buffer with `free_compressed_buffer()`. These
single-buffer functions are C++ APIs; the Python tensor/package entry points
retain their existing result objects and automatic storage lifetime management.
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

## Bounded input-prefetch scheduler

All encoded modes use one ordered compute chain. BOTH's fields stay paired,
with one normal split/merge per tensor. Storage clusters are layouts, not tasks.
Codec runs group effective configuration/input types; DIRECT can have multiple
runs, but never multiple compute workers.

Only SEQUENTIAL and MULTI_STREAM are supported. SEQUENTIAL processes one complete
tensor per batch. MULTI_STREAM (default) uses byte-budget batches and, for CPU
inputs, one nonblocking transfer stream to prefetch at most the next batch while
the current batch computes. GPU tensor inputs and aligned compressed inputs are
borrowed on the compute stream. Misaligned compressed DEVICE fields use the core's
budgeted alignment staging; RAW fields remain borrowed. Execution mode IDs are
SEQUENTIAL=0 and MULTI_STREAM=2. A single compute stream preserves the ordered
tensor-group execution chain.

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
Python package sections are converted independently and may reside on CPU or on
the selected CUDA device. A DEVICE raw field stays borrowed while the HOST encoded
field uses bounded input staging; the package retains its payload tensor owners.
Mixed-location restore preserves the same bit-exact and synchronous-return contract.
