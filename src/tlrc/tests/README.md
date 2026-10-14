# C++ functional tests

This is the user-runnable GoogleTest + CTest suite for the public TLRC C++ API.
It uses small synthetic inputs and generated temporary files. It does not load
models, start serving engines or measure paper-run performance.

## Build and run

```bash
cmake -S src/tlrc -B build/core \
  -DTLRC_BUILD_TESTS=ON
cmake --build build/core -j2
ctest --test-dir build/core --output-on-failure --no-tests=error
ctest --test-dir build/core -L cpu --output-on-failure --no-tests=error
ctest --test-dir build/core -L cuda --output-on-failure --no-tests=error
```

CUDA compilation defaults to all nvcc-supported targets. Add
`-DTLRC_CUDA_ARCHITECTURES="86;90"` only to request a smaller build.
GoogleTest 1.18.0 is a test-only dependency: CMake first searches for that installed version, then uses a
SHA-256-verified release archive through FetchContent. An offline build can set
`FETCHCONTENT_SOURCE_DIR_GOOGLETEST` to an already provisioned release source
directory. Library builds with `TLRC_BUILD_TESTS=OFF` do not resolve GoogleTest.

CPU-labeled cases do not require a GPU, but building TLRC still requires its CUDA
toolkit and nvCOMP dependencies. CUDA fixtures skip explicitly when no GPU is
usable. For required GPU acceptance configure `TLRC_TESTS_REQUIRE_CUDA=ON` and run
the `cuda` label. The executables also accept `--require-cuda`; this fails if CUDA
is unavailable or no CUDA cases are selected. Test discovery does not initialize
CUDA. CUDA cases share a CTest resource lock so parallel CTest invocations within
one run do not compete for the GPU.
The `multi_gpu` label selects cases requiring two devices; those cases report a
separate skip on a single-GPU host, including during otherwise required GPU runs.

Enable `TLRC_BUILD_ATEN_ADAPTER=ON` and provide the chosen Torch CMake prefix to
include `aten`-labeled tests. The unified project Docker image builds separate
C++/ATen SDKs and the full CTest suite for each engine environment without
executing tests. SDKs are installed at `/opt/tlrc/native/<engine>` and CTest
build trees are retained at `/opt/tlrc/build/<engine>/native`. These programs
validate the image's source snapshot at `/opt/tlrc/native-src`; they do not
validate later changes to the mounted repository. Rebuild a native test tree
from that repository to test those changes. See the
[Docker SDK/test locations](../../../docker/README.md#installed-c-packages-and-optional-tests).
The core and split/merge suites do not depend on Torch unless the optional adapter
is enabled for the build.

## Coverage and ownership

| Boundary | Maintained cases |
| --- | --- |
| Defaults and public value types | Option defaults, wire IDs, codec names, unknown values |
| Layout and split/merge | Scalar/empty distinction, offsets, invalid extents, five precisions, scalar and batched bit-exact reconstruction |
| Tensor operations | Five modes by five precisions, packed tails, scalar/strided/empty views, reports, CPU/GPU placement, both execution modes, selected output reuse |
| Byte codec | All eight algorithms through public buffer operations and sidecars |
| Package | Binary metadata/container inspection, magic/version rejection, segmented output, file save/mmap load, incomplete-package rejection |
| Optional ATen | Scalar metadata/output reuse, selection union/order/rejection and segmented packages |
| Multiple GPUs | Package-owner teardown preserves the caller's current device |

This table describes maintained coverage, not a claim of exhaustive validation.
The Python pytest suite additionally covers binding normalization, ownership and
adapter contracts. Tests that exercise private schedulers, allocator internals,
linker wrapping or one-off performance probes are developer tools under `.tmp/`
and are not dependencies of this suite.

CMake build products and dependency downloads live in the selected build tree;
CTest manages its `Testing/` records there. GoogleTest has no project-wide pytest
cache equivalent. File fixtures create unique OS-temporary directories and remove
their own files with RAII. Neither suite writes validation artifacts to BM_results.
