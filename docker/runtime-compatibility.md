# Runtime Compatibility Audit

Audit date: 2026-09-19. This is a source/interface and dependency-resolution
audit, not a CUDA or end-to-end validation result.

## Pinned Sources

| Component | Release | Reference commit |
| --- | --- | --- |
| LMCache runtime | [v0.5.5](https://github.com/LMCache/LMCache/releases/tag/v0.5.5) | `05a013b29da78cf2321b9b46ec5039dde2fb0bb0` |
| vLLM | [v0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0) | `98dff2a81d747d1dba01a47f939f48c3526d4206` |
| SGLang | [v0.5.20](https://github.com/sgl-project/sglang/releases/tag/v0.5.20) | `94602c9c2b7cbdb8efd5c52802dac6a1c180089e` |

The fork is `src/LMCache-v0.5.5`, built as `0.5.5+tlrc.local`.
The Kubernetes Operator is a separate release track and is not installed.
The TLRC core API, container format and nvCOMP 5.3.0.16 pin are unchanged by
this rebase. Both native extensions must be rebuilt against each serving
environment's Torch; do not reuse extension binaries from the older stack.

## Dependency Findings

Dependency metadata was resolved with uv 0.11.28 (the Docker version at audit time), Python
3.12 and the `x86_64-manylinux_2_35` target matching Ubuntu 22.04's glibc.
`--no-build` prevented source builds during the audit. No serving packages
were installed into the local workstation. Both resolutions included the
local LMCache build/common/CUDA-13 manifests, datasets 4.8.5, fsspec 2026.2.0,
and FlashInfer cubins 0.6.18.

| Resolved dependency | vLLM environment | SGLang environment |
| --- | --- | --- |
| Torch | 2.13.0+cu130 | 2.13.0+cu130 |
| torchvision | 0.28.0+cu130 | 0.28.0+cu130 |
| torchaudio | 2.11.0+cu130 | 2.11.0+cu130 |
| Numba | 0.65.0 | 0.65.1 |
| NumPy | 2.2.6 | 2.2.6 |
| Transformers | 5.17.0 | 5.12.1 |
| grpcio / grpcio-tools | 1.81.1 / 1.81.1 | 1.81.1 / 1.81.1 |
| Protobuf | 6.33.6 | 6.33.6 |
| CuPy CUDA 13 | 14.2.0 | 14.2.0 |
| FlashInfer Python / cubins | 0.6.18 / 0.6.18 | 0.6.18 / 0.6.18 |

These are an audit snapshot, not a complete lockfile. Dependencies with ranges
can resolve differently on a later build; `uv pip check` is available as an
optional post-installation diagnostic. ARM64 dependency resolution and native ABI execution were not
validated in this audit.

Issues fixed during resolution:

- Upstream LMCache pins its build-time gRPC packages to 1.78.0, while SGLang's
  `smg-grpc-servicer>=0.9.0` needs `grpcio>=1.81.1`. The fork pins the generator
  and build runtime to 1.81.1 in both build manifests and raises the runtime
  floors to `grpcio>=1.81.1` and `protobuf>=6.33.5,<7`. Schemas are unchanged.
- SGLang requires `flash-attn-4>=4.0.0b18` and `cuda-tile==1.6.0rc5`. Direct
  requirements opt in to those prereleases without a global prerelease policy.
  The audit selected FlashAttention 4.0.0b19.
- cuda-tile's PyPI sdist is a wheel downloader, not its binary distribution.
  NVIDIA's `https://pypi.nvidia.com` index is required for the prebuilt wheel.
- FlashInfer cubins are distributed through `https://flashinfer.ai/whl`.
  Both environments install them explicitly rather than downloading at first use.
- Frameworks and LMCache requirements are resolved together before compiling
  TLRC and LMCache. Separate environments preserve the distinct Numba and
  Transformers requirements. All GPU indexes remain command-local; venv seeds
  still use ordinary PyPI. The BuildKit uv cache survives failed build steps.

## Interface Migration

- **vLLM:** use `vllm serve` and the explicit external module
  `lmcache.integration.vllm.lmcache_mp_connector`. Its overridden connector
  signatures were compared with the 0.29.0 base interface. No legacy vLLM shim
  or framework source patch is installed. Model Runner V2 is the new upstream
  default; its actual operation with this fork still requires server validation.
- **SGLang:** `--enable-lmcache --lmcache-config-file` still reaches the MP
  radix-cache adapter. YAML contains the daemon address; chunk size is queried
  from the daemon. Old in-process CPU/serde settings were removed from the
  generated MP configuration. The current integration boundary remains typed
  floating-point KV tensors, not opaque quantized byte pools and scale metadata.
- **Transfer:** use 0.5.5 `device_ops`, `lmcache_native.TransferDirection`,
  per-kernel-group formats and the event IPC backend. Preserve null-block
  filtering and upstream window handling. Raw objects retain the native
  object-group transfer fast path. TLRC objects restore into the existing
  staging views and skip raw H2D copies.
- **Ownership:** only completed compressed containers are published to L1;
  rollback frees unpublished allocations. Wrappers return allocator-owned
  objects. Context teardown uses upstream's single stream drain before dropping
  dedicated TLRC staging and imported mappings.
- **Prefetch:** retain the new L1/L2-union/window/lock state machine. Exact
  stored sizes are filtered before plan selection, reserved per key with the
  correct object-group raw layout, and validated before publication. Invalid
  loads are discarded without a write-finished notification. No new eviction
  policy, global byte budget or forced serial prefetch was introduced.
- **Observability:** compressed publication includes upstream object metadata.
  Existing `/status` key counters and control high-watermarks remain available;
  upstream token-level hit metrics are not substituted into key-count columns.
- **E2E HTTP:** `/healthcheck` and `/status` remain; post-warmup L1 cleanup now
  uses `/cache/clear`. The runner still waits for storage quiescence before
  invoking this force-clear endpoint. Result roots and sweep semantics remain
  unchanged under `BM_results`.

## Validation Boundary

Performed: source comparison against the pinned upstream tree, Python AST and
undefined-name checks, shell syntax checks, Docker COPY/build-manifest checks,
and Linux dependency resolution. Upstream files outside the documented fork
extensions are retained from v0.5.5 rather than copied from v0.5.0.

Not performed: Docker build, C++/CUDA compilation, pytest, serving startup,
GPU correctness, performance, or E2E experiments. No claim of runtime or
performance equivalence follows from static checks. The remaining server-side
acceptance is baseline plus TLRC retain-off/retain-on store/retrieve, including
an actual L2 hit after eviction and clean shutdown.

This follows LMCache's distinction between dependency/ABI, connector loading
and model/feature compatibility in its
[official compatibility guide](https://github.com/LMCache/LMCache/blob/v0.5.5/docs/source/getting_started/compatibility.rst).
