# Focused BFTC fork regression tests

Upstream source: LMCache v0.5.5, commit
`05a013b29da78cf2321b9b46ec5039dde2fb0bb0`.
The two engine MP adapter suites, four distributed manager/prefetch suites and
distributed utilities were copied from that revision with their SPDX notices.

Local changes: relative support imports, explicit CUDA markers, minimal fixtures,
and updated helper patch targets for the client lifecycle extraction.
The upstream global allocator/Redis fixtures and fake native-module fallback
are intentionally not imported. Tests exercise the installed fork, not the
reference checkout.

Run from outside the source package in each serving environment:
`python -m pytest -c /path/to/tests/pytest.ini /path/to/tests -m "not cuda"`.
CUDA acceptance adds `--require-cuda` and selects the CUDA suites. Missing
native extensions or required CUDA must not be treated as successful validation.
New BFTC-specific tests cover configuration, object ownership and publication.

Use at least 1 GiB of container shared memory for the real allocator suites
(`docker run --shm-size=1g`); Docker's default 64 MiB is insufficient.
The CPU suite does not start a model server. CUDA tests include real BFTC
round-trips through CPU L1 and FS L2 after eligible L1 eviction, in addition to
controlled boundary doubles used by CPU failure-injection tests.
