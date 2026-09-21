# bitfaith-tensor-compress Python Package

This package provides PyTorch bindings for the C++ `bftc` core library. It keeps the same top-level workflow as the C++ API, but exposes a Python-friendly interface that directly accepts and returns `torch.Tensor`.

The distribution is `bitfaith-tensor-compress` (version 0.2.0); import it as
`bftc`. The extension is installed as `bftc._C` and requires nvCOMP 5.3.0
(`5.3.0.16`). Existing environments must remove the previous distribution and
rebuild against the new source; no legacy import alias is installed.

The Python package is built from the [`python/`](./) subdirectory only. The
BFTC core directory is not a Python packaging entry point.

Supported tensor dtypes are `torch.float32`, `torch.float16`, `torch.bfloat16`,
`torch.float8_e5m2`, and `torch.float8_e4m3fn`. The corresponding new precision
enum members are `TensorPrecision.FP8_E5M2` and `TensorPrecision.FP8_E4M3FN`.
FP16 automatically packs eight elements into 5 EXP + 11 SM bytes; E5M2 packs
eight into 5 + 3 bytes, and E4M3FN packs two into 1 + 1 bytes. Partial clusters
occupy only the bytes needed for their valid bits. The split modes use this
representation on either codec backend. BF16 and FP32 field layouts are unchanged.

This is a breaking package-format upgrade to metadata version 6. Rebuild the
extension and regenerate old packages/blobs; the reader rejects older metadata.
The API preserves the input bit patterns and dtype, without converting FP8 to
another precision. FP8 quantization scales remain the caller's responsibility.

<!-- ------------------for lmcache+bftc------------------ -->
## LMCache Integration

`bftc.integrations.lmcache.codec` provides the compact blob codec used by
LMCache compressed-at-rest objects. When BFTC mode is enabled, LMCache
MP mode gathers and restores through GPU staging slots so raw KV stays on the
GPU side of the integration boundary while LMCache stores compact, lossless CPU
blobs. Every blob is a canonical `BFTCPK01` package, identical in physical
layout to the package accepted by the file loader; LMCache merely uses a
per-cache-key object granularity and an in-memory transport.
<!-- ------------------for lmcache+bftc------------------ -->

## Integration Development Boundaries

`torch_api.py` normalizes the public Python API, `types.py` owns Python result
types, `__init__.py` exposes supported names, and `csrc/binding/` converts
arguments and ownership to native calls. Optional host glue belongs in
`src/bftc/integrations/<framework>.py` or a package of that name.
Importing the base package must not import LMCache, vLLM or SGLang.

An adapter owns option translation, tensor grouping, canonical package views,
public BFTC calls and report conversion. It must define dtype/layout,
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

The LMCache adapter is a package with separate `options`, `package`, `io`,
`reports` and `codec` modules. Its factory is
`bftc.integrations.lmcache.codec.create_bftc_blob_codec`; parts are defined in
`bftc.integrations.lmcache.package`. Old package-root exports are removed.
Tensor/package helpers do not import LMCache objects; `MemoryObj` is unwrapped
at the codec boundary.

Adapter regressions live under `tests/integrations/`. CPU tests cover options,
container metadata and ownership; CUDA tests exercise real group round-trips,
stream completion and report-off behavior. Host lifecycle tests live in the
LMCache fork. Test commands require a working installed native extension;
GPU acceptance uses `--require-cuda` and cannot pass by deselecting every GPU test.

Mode-aware adapters must preserve the package mode, both fields' backend and
subchunk descriptors, and DIRECT datatype/fallback metadata across per-key
partitioning and batched restore. LMCache NONE uses its disabled/native raw
path. Field sizes come from the descriptors; do not assume one exponent byte
per FP16/FP8 element or reinterpret opaque engine byte pools as typed FP8.

## What It Exposes

`compression_mode` accepts `"none"`, `"exp"` (default), `"sm"`, `"both"`,
`"direct"`, or the matching `bftc.CompressionMode` enum. NONE preserves bytes
without split, compression or reorder; DIRECT compresses original tensor bytes
without split. Other modes independently encode the selected packed fields.
Restoration reads the mode from metadata; there is no restore-side mode flag.

```python
codec = bftc.CodecOptions()
codec.algorithm = bftc.CodecAlgorithm.ANS
codec.chunk_size = 65536
scheduler = bftc.SchedulerOptions()
scheduler.workspace_reuse = 1
result = bftc.tensors_split_compress(
    {"kv": kv}, codec=codec, scheduler=scheduler,
    compression_mode="direct", generate_report=True,
)
restored = bftc.tensors_decompress_merge(result.package, scheduler=scheduler)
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

LMCache accepts `compression_mode` in its BFTC JSON configuration for
`exp/sm/both/direct`. NONE is the native raw LMCache path: disable `bftc_mode`.
Do not wrap uncompressed objects in BFTC containers, as the existing admission
policy rejects containers larger than their raw KV objects. Restore preserves
mode, per-part sidecars and native dtype choices when merging multiple blobs.

High-level functions:

- `tensors_split_compress(entries_or_tensor_dict, *, layer_names=None, codec=None, scheduler=None, output_location="cuda", generate_report=False, compression_mode="exp")`
- `tensors_decompress_merge(package, *, selection=None, outputs=None, scheduler=None, generate_report=False)`
- `load_compression_package_from_file(package_path, *, target="device_staged", gpu=0, staging_chunk_bytes=536870912, staging_memory="pinned", use_default_stream=False, collect_io_metrics=False, return_result=False)`
- `save_compression_package_to_file(package, package_path, *, staging_chunk_bytes=536870912, use_default_stream=False, collect_io_metrics=False, return_result=False)`
- `serialize_compression_package_meta_binary(meta)`
- `deserialize_compression_package_meta_binary(payload)`
- `serialize_compression_package_container_prefix(meta)`
- `compression_package_container_declared_size(container)`
- `inspect_compression_package_container(container)`

High-level input/output helpers:

- `TensorEntry`
- `CompressionResult`
- `DecompressionResult`

Low-level package object kept public:

- `CompressionPackage`
  - `exp_payload: torch.Tensor`
  - `sm_payload: torch.Tensor`
  - `meta: CompressionPackageMeta`
- `CompressionPackageContainerInfo`
  - parsed `meta`
  - `meta_offset / meta_bytes`
  - `exp_offset / exp_bytes`
  - `sm_offset / sm_bytes`
  - `total_bytes`
- `PackageLoadResult`
  - `package: CompressionPackage`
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
- `CompressionPackageMeta.payload_holes`
- `CompressionPackageMeta.payload_alignment`

## Public Configuration

### `tensors_split_compress(...)`

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `entries_or_tensor_dict` | Sequence of `TensorEntry`, sequence of dict-like entries, or `dict[str, torch.Tensor]` | Required | Supplies the tensors to split and compress. |
| `layer_names` | `dict[str, str]` or `None` | `None` | Provides per-tensor layer labels when the input is a plain tensor dict. |
| `codec` | `bftc.CodecOptions` or `None` | Fresh default `CodecOptions()` | Controls nvCOMP codec settings for the `EXP` stream. |
| `scheduler` | `bftc.SchedulerOptions` or `None` | Fresh default `SchedulerOptions()` | Controls scheduling, batching, stream use, and workspace reuse. |
| `output_location` | `cpu`, `host`, `cuda`, `device`, `gpu` | `cuda` | Chooses where the returned compression package payload tensors are allocated. |
| `generate_report` | `True`, `False` | `False` | Enables or disables the returned timing/statistics report. |

### `tensors_decompress_merge(...)`

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package` | `CompressionPackage` | Required | Supplies the compressed package to decode. |
| `selection` | `DecompressSelection`, selector dict, or `None` | `None` | Chooses which tensors or layers to reconstruct. |
| `outputs` | Reusable outputs as `TensorEntry` sequence, dict-like sequence, `dict[name, tensor]`, or `None` | `None` | Reuses caller-owned outputs instead of allocating fresh tensors. |
| `scheduler` | `bftc.SchedulerOptions` or `None` | Fresh default `SchedulerOptions()` | Controls scheduling, batching, stream use, and workspace reuse. |
| `generate_report` | `True`, `False` | `False` | Enables or disables the returned timing/statistics report. |

When `outputs` is not supplied, reconstructed tensors are allocated on CUDA.
CPU output is only available by passing caller-owned CPU tensors through
`outputs=...`.

### In-memory `BFTCPK01` containers

`serialize_compression_package_container_prefix(meta)` returns the canonical
64-byte header plus binary metadata. The EXP and SM payload tensors can then be
copied immediately after that prefix without materializing one giant Python
`bytes` object.

`inspect_compression_package_container(container)` accepts a contiguous CPU
`torch.uint8` tensor and returns `CompressionPackageContainerInfo`. It validates
the header, canonical section ordering, metadata, payload lengths, and declared
total size without copying EXP or SM. A capacity buffer may contain trailing
unused bytes; consumers should use `total_bytes` and the returned offsets when
forming payload views.

`compression_package_container_declared_size(container)` is the header-only
counterpart used by capacity-buffer compaction. It validates the magic,
version, canonical offsets, and declared total size without deserializing
tensor metadata; retrieve paths should still call the full inspector before
using payload views.

### `load_compression_package_from_file(...)`

Loads the single-file BFTC package container. The container stores a
fixed header plus binary metadata, EXP payload, and SM payload sections. It is
the preferred package-file API for new tooling.

Options:

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package_path` | Path-like string | Required | Path to the single-file BFTC package container. |
| `target` | `device_staged`, `host_mmap` | `device_staged` | `device_staged` reads payloads through bounded host staging buffers and returns CUDA payload tensors; `host_mmap` returns CPU tensors backed by private mmap/file-mapping views. |
| `gpu` | Integer GPU index `>= 0` | `0` | CUDA device used by `device_staged`. |
| `staging_chunk_bytes` | Positive integer byte count | `536870912` | Per-buffer CPU staging size for `device_staged`; large payloads use two ping-pong buffers, so peak staging memory can be about `2 * staging_chunk_bytes`. |
| `staging_memory` | `pinned`, `pageable` | `pinned` | Host staging allocation mode for `device_staged`. `pinned` uses CUDA pinned host memory for better async H2D behavior; `pageable` uses ordinary host memory to avoid expensive pinned allocation/free cost in experiments. |
| `use_default_stream` | `True`, `False` | `False` | Uses the CUDA default stream instead of an internal nonblocking stream. |
| `collect_io_metrics` | `True`, `False` | `False` | Keeps package loader I/O timing fields populated in the returned result. |
| `return_result` | `True`, `False` | `False` | Returns `PackageLoadResult` when true; otherwise returns only `CompressionPackage`. |

When `collect_io_metrics=True`, `payload_read_ms` is host read time and
`host_to_device_ms` is CUDA-event-measured H2D copy time for `device_staged`.
The two can overlap in the double-buffered loader, so their sum is not intended
to equal total loader wall time. `total_wall_ms` is the C++ loader wall time;
callers may still record a slightly larger Python-side wall time around the
binding call. `exp_*` and `sm_*` fields split payload read/H2D by payload file,
while allocation/event fields expose loader overhead that is outside the raw
read and copy spans.

### `save_compression_package_to_file(...)`

Writes the matching single-file BFTC package container. The container
stores a fixed header plus binary metadata, EXP payload, and SM payload
sections. HOST payload tensors are written directly. CUDA payload tensors are
copied through a bounded pinned staging buffer before being written.

Options:

| Parameter | Values | Default | Purpose |
| --- | --- | --- | --- |
| `package` | `CompressionPackage` | Required | Package returned by `tensors_split_compress` or loaded by `load_compression_package_from_file`. |
| `package_path` | Path-like string | Required | Output path for the single-file BFTC package container. |
| `staging_chunk_bytes` | Positive integer byte count | `536870912` | Per-chunk pinned CPU staging size used when package payloads live on CUDA. |
| `use_default_stream` | `True`, `False` | `False` | Uses the CUDA default stream for device-to-host staging. |
| `collect_io_metrics` | `True`, `False` | `False` | Keeps package save I/O timing fields populated in the returned result. |
| `return_result` | `True`, `False` | `False` | Returns `PackageSaveResult` when true; otherwise returns `None`. |

### `CodecOptions`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `algorithm` | `ANS`, `BITCOMP`, `CASCADED`, `GDEFLATE`, `DEFLATE`, `LZ4`, `SNAPPY`, `ZSTD` | `ANS` | Selects the nvCOMP codec family used for the `EXP` stream. |
| `data_type` | `CHAR`, `UCHAR`, `SHORT`, `USHORT`, `INT`, `UINT`, `LONGLONG`, `ULONGLONG`, `FLOAT16` | `CHAR` | Selects the low-level codec data type for the compressed `EXP` stream. |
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
| `external_stream` | CUDA stream handle or `None` | `None` | Lets callers bind work to a non-default CUDA stream. |

When reports are enabled, `LibraryRunReport.batch_planner` records byte-aware
planning and retry observability for `SINGLE_STREAM` and `MULTI_STREAM`.
It includes budget provenance (`budget_source`, CUDA free/total memory,
fraction, and usable bytes), planned and executed batch lists,
per-batch timing, estimated memory breakdown (`estimated_split_phase_bytes`,
`estimated_codec_phase_bytes`, `estimated_variable_bytes`,
`estimated_total_bytes`, and `estimated_bound_source`), Actual scratch
allocator observability (`actual_scratch_*`) for report-enabled batched
nvCOMP manager work, compression global-peak estimates
(`estimated_retained_exp_output_bytes`, `estimated_final_exp_payload_bytes`,
`estimated_final_sm_payload_bytes`, `estimated_package_assembly_peak_bytes`,
`max_estimated_round_global_bytes`, `max_estimated_global_memory_bytes`, and
`estimated_global_peak_exceeds_budget`), real EXP/SM/stored byte totals, task indices, public tensor
indices, names, layer names, and multistream stream/round planned-load
summaries. Internal nvCOMP workspace estimates still participate in byte-aware
batch planning, while public reports now prioritize Actual scratch
observability when reports are enabled.
For decompression, `estimated_exp_stored_bytes` is the referenced compressed
input size; it is reported for context but not counted as temporary variable
memory because package payloads have already been staged or are long-lived
inputs by the time the decompression planner runs.
Retry observability includes
`oom_retry_count`, `oom_retry_split_count`, and `oom_retry_max_depth` for codec
retries, plus `split_merge_oom_retry_count`,
`split_merge_oom_retry_split_count`, and `split_merge_oom_retry_max_depth` for
batched split/merge retries. `SEQUENTIAL` keeps this report disabled because it does
not use the batched planner.

### `DecompressSelection`

| Field | Values | Default | Purpose |
| --- | --- | --- | --- |
| `tensor_names` | List of tensor names | Empty | Select specific tensors by name. |
| `layer_names` | List of layer names | Empty | Select specific layers by layer label. |
| `tensor_indices` | List of non-negative tensor indices | Empty | Select specific tensors by recorded tensor index. |
| `decompress_all` | `0`, `1` | `1` | `1` decompresses everything; `0` requires one or more selectors above. |

If you serialize or manually consume `CompressionPackage` outside the high-level
helpers, you must respect those offsets. Newer packages may insert alignment
padding into `EXP`, so low-level readers must not assume `EXP` is always tightly
packed.

## Supported Tensor Types

The first Python release supports only:

- `torch.float32`
- `torch.float16`
- `torch.bfloat16`

`tensors_split_compress(...)` accepts CPU tensors, CUDA tensors, and mixed CPU/CUDA inputs as long as all CUDA tensors belong to the same device.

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

The package builds a native extension and links the adjacent BFTC C++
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

For editable development installs:

```bash
cd python
pip install --no-build-isolation --no-deps -e .
```

If you want to run tests, preinstall `pytest` yourself as well.

### Docker

If you would rather not manage CUDA Toolkit / nvCOMP / PyTorch installs on the
host, the BFTC core directory provides a
[`Dockerfile`](../Dockerfile) that builds the C++ core and these Python bindings
on top of NVIDIA's NGC PyTorch container. See the **Docker Install** section in
the [core README](../README.md) for build arguments, the GPU-enabled run
command, and a smoke test.

## Uninstall

Uninstall the Python package with:

```bash
pip uninstall bitfaith-tensor-compress
```

If you are replacing it with a newer local build, a simple workflow is:

```bash
pip uninstall bitfaith-tensor-compress
cd python
pip install --no-build-isolation --no-deps .
```

## Run Tests

Core tests use only small synthetic tensors and locally generated temporary
containers. They do not import benchmark runners, load model weights/datasets,
or start inference services. No `model/`, `dataset/`, or snapshot directory is
required. The largest source fixture is approximately 256 KiB; the explicit
allocator-churn buffer is 1 MiB. Native codec scratch/context memory is separate.
Docker's pytest execution stages are network-disabled.

In the project Docker image, use the uv-managed vLLM environment and stop on the
first failure. Do not run this suite alongside serving/benchmark GPU jobs:

```bash
cd /workspace/src/bftc/python
/opt/venvs/vllm/bin/python -m pytest -q -x -ra --require-cuda tests
```

The tests require the current compiled BFTC extension. GPU tests require CUDA;
the cross-device lifetime test additionally requires two visible GPUs and is
skipped on a single-card system. CPU assertion/default-option tests do not
launch GPU work, but still import the installed extension and its runtime libraries.

Docker image builds run `pytest -m "not cuda"` automatically (both uv environments
in the deployment image). That is CPU validation only. The `cuda` marker identifies
GPU cases; `--require-cuda` rejects a missing GPU or a selection with no GPU tests.
For GPU-backed image-build validation, see
[Core Pytest Validation](../../../docker/README.md#core-pytest-validation).

Coverage includes:

- default options and bytewise assertion checks (NaN payloads, signed zero,
  missing/duplicate outputs);
- NONE/DIRECT/EXP/SM/BOTH across all three execution modes and both backends,
  CPU/CUDA packages, mixed precision, and algorithm-specific DIRECT datatypes;
- FP16/FP8 cluster tails, unaligned views and noncontiguous layouts, including
  independent CPU bit-packing references and exhaustive 8/16-bit encodings;
- v6 metadata fields, EXP/SM sidecars, file/mmap round trips, old-version and
  malformed-descriptor rejection before codec launch;
- input/package/result destruction, external-stream ordering, workspace reuse
  on/off, allocator churn, and mapped-storage ownership;
- canonical container size arithmetic, and rejection of prefix-only buffers by
  the full backing-storage inspection API.

The dtype benchmark is not a substitute for these regression tests. Tests added
in this upgrade were statically checked locally, not executed on CUDA hardware.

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
import bftc

tensors = {
    "w1": torch.arange(8, dtype=torch.float16, device="cuda").reshape(2, 4),
    "w2": torch.arange(6, dtype=torch.bfloat16, device="cuda"),
}

compressed = bftc.tensors_split_compress(
    tensors,
)

restored = bftc.tensors_decompress_merge(
    compressed.package,
).to_dict(strict_unique_names=True)

assert torch.equal(restored["w1"], tensors["w1"])
assert torch.equal(restored["w2"], tensors["w2"])
```

## API Shape

### `tensors_split_compress`

Accepts a sequence of `TensorEntry`:

```python
from bftc import TensorEntry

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

### `tensors_decompress_merge`

Returns `DecompressionResult(entries=[...], report=...)`, where each returned `TensorEntry.tensor` is reconstructed directly into an independently owned output tensor by default.

If `outputs=` is provided, `tensors_decompress_merge(...)` reuses those tensors instead of allocating new ones. Reusable outputs may be passed as:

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

When `generate_report=True`, `report.summary` now exposes both the codec-side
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
- rebuild a `CompressionPackage` manually
- or consume package payloads outside `bftc`

## Selection

`tensors_decompress_merge` accepts either:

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

- `tensors_split_compress(..., output_location="cuda")`
- `tensors_decompress_merge(...)` allocates CUDA outputs unless `outputs=...` is supplied
- `generate_report=False`

### Byte-Aware Batching Examples

Default adaptive behavior: derive a byte budget from current free GPU memory.

```python
import bftc

scheduler = bftc.SchedulerOptions()
scheduler.execution_mode = bftc.ExecutionMode.MULTI_STREAM
scheduler.batch_memory_fraction = 0.90
```

Per-mode behavior:

```python
import bftc

scheduler = bftc.SchedulerOptions()
scheduler.execution_mode = bftc.ExecutionMode.SINGLE_STREAM
# SEQUENTIAL: per-tensor split/merge path
# SINGLE_STREAM and MULTI_STREAM: byte-budget batched path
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
`SINGLE_STREAM` and `MULTI_STREAM`. It does **not** change package format,
tensor metadata layout, serialized metadata schema, or output correctness.

Use `result.report.batch_planner` / `restored.report.batch_planner` to inspect:

- resolved byte budget and budget provenance
- planned vs executed batch lists and counts
- per-batch timing, estimated split/codec phase memory breakdown, bound source, and real byte totals
- compression global-peak estimates for retained compressed chunks, final package payloads, and package assembly overlap
- task indices, public tensor indices, tensor names, and layer names
- multistream stream/round planned-load summaries
- OOM retry counters (`oom_retry_count`, `oom_retry_split_count`, `oom_retry_max_depth`)

Host/device staging in the C++ core uses stream-ordered async copies while the
high-level Python API remains synchronous. For HOST compression package payloads
allocated by the library, enable:

```python
scheduler.pinned_host_outputs = 1
```

This only affects CPU compression payload tensors returned by an explicit
`tensors_split_compress(..., output_location="cpu")` call. It does not register
or replace tensors supplied via `outputs=...`, and decompression auto-allocates
CUDA outputs by default.

Example:

```python
import bftc

scheduler = bftc.SchedulerOptions()
scheduler.execution_mode = bftc.ExecutionMode.SEQUENTIAL
scheduler.workspace_reuse = 1
scheduler.pinned_host_outputs = 1

codec = bftc.CodecOptions()
codec.algorithm = bftc.CodecAlgorithm.ANS

result = bftc.tensors_split_compress(
    {"x": torch.arange(16, dtype=torch.float32, device="cuda")},
    scheduler=scheduler,
    codec=codec,
)
```

When `scheduler.workspace_reuse = 1`, the underlying C++ core reuses
`bftc`-managed device-side temporary buffers through a per-device pool.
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

This package is a thin wrapper around the C++ top-level API declared in [`include/bftc/bftc.h`](../include/bftc/bftc.h). It does not replace the core C++ implementation; it reuses it.

If you want to use the project directly from C++, see the
[core README](../README.md).

## Rank-0 scalars

Scalar tensors retain `shape=[]`, an empty stride tuple, dtype, storage offset,
and exact bits through all compression modes and package/file round-trips.
They contain one element, not zero elements. A scalar does not become a
one-element vector in metadata or returned tensors. Native layouts accept ranks
0..8; old BFTC builds that reject rank 0 must be upgraded before reading packages
containing scalars.
