# Focused TLRC fork regression tests

Upstream source: LMCache v0.5.5, commit
`05a013b29da78cf2321b9b46ec5039dde2fb0bb0`.
The two engine MP adapter suites, four distributed manager/prefetch suites and
distributed utilities derive from that revision and retain their SPDX notices.

The local harness uses relative support imports, explicit CUDA markers and minimal
fixtures. Shared-client tests patch definitions in `client_lifecycle.py`.
Tests exercise the installed native extensions and allocator contracts; the
reference checkout is not a runtime dependency.
The TLRC host boundary is covered by `test_tlrc_contracts.py`,
`test_tlrc_restore_lifecycle.py`, `test_tlrc_transfer_batching.py` and
`test_tlrc_fs_roundtrip.py` under `v1/distributed/`. These are ongoing correctness
regressions, including raw/disabled behavior, not performance probes.

Run from outside the source package in each serving environment:
`python -m pytest -c /path/to/tests/pytest.ini /path/to/tests -m "not cuda"`.
CUDA acceptance adds `--require-cuda` and selects the CUDA suites. Missing
native extensions or required CUDA must not be treated as successful validation.
TLRC-specific tests cover configuration, object ownership and publication.

Use at least 1 GiB of container shared memory for the real allocator suites
(`docker run --shm-size=1g`); Docker's default 64 MiB is insufficient.
The CPU suite does not start a model server. CUDA tests include real TLRC
round-trips through CPU L1 and FS L2 after eligible L1 eviction, in addition to
controlled boundary doubles used by CPU failure-injection tests.

`test_tlrc_restore_lifecycle.py` checks segmented-call validation failure,
single host read-lock release, successful retry, and blobs spanning lazy pinned-memory
registration boundaries. Partial native-upload failure/drain/retry is covered by
TLRC's `test_input_prefetch.cpp`. Source allocations and CUDA operations are real;
only the selected failure point is injected. `test_tlrc_transfer_batching.py`
uses real paged CUDA kernels to check contiguous gather runs, skipped keys,
independent codec/scatter batch widths, mixed raw objects, prefix protection,
bounded shared staging and failure-before-scatter. Codec-boundary doubles isolate
transfer geometry; real codec/L1 lifecycle checks remain in their own suites.
The benchmark harness's `test_adapter_workload.py` checks its experiment driver.
