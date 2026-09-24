# syntax=docker/dockerfile:1.7
#
# Dockerfile for tlrc: builds the C++ core library and the PyTorch
# Python bindings on top of NVIDIA's NGC PyTorch container.
#
# Default base image bundles:
#   - Ubuntu 24.04
#   - CUDA Toolkit 13.0.2 (nvcc, headers, libraries)
#   - PyTorch 2.10 (matched against the CUDA toolkit)
#   - Python 3.12, GCC 13, CMake, Ninja
#
# nvCOMP is fetched as the official NVIDIA tarball from the public
# redistributable index at
# https://developer.download.nvidia.com/compute/nvcomp/redist/. The tarball
# is verified by SHA-256 and extracted to /opt/nvcomp so that
# `find_package(nvcomp 5.3.0.16 EXACT CONFIG REQUIRED)` finds it through CMAKE_PREFIX_PATH.
#
# Only nvCOMP for CUDA 13 is supported by this image. CUDA 12 builds are
# explicitly out of scope; if you need a CUDA 12 build you must edit this
# Dockerfile yourself (different base image + different tarball variant).
#
# Bumping nvCOMP requires updating NVCOMP_VERSION and both architecture-specific
# SHA-256 values below. The latest version label and hashes are listed in the
# `redistrib_<version>.json` index at
# https://developer.download.nvidia.com/compute/nvcomp/redist/.
#
# Build:
#   docker build -t tlrc:cu13 -f src/tlrc/Dockerfile src/tlrc
#
# Run (with GPU access):
#   docker run --rm -it --gpus all tlrc:cu13

ARG NGC_PYTORCH_TAG=25.11-py3
FROM nvcr.io/nvidia/pytorch:${NGC_PYTORCH_TAG}

ARG TARGETARCH
ARG NVIDIA_DOWNLOAD_BASE_URL=https://developer.download.nvidia.com

# CUDA architectures to compile for. RTX 3090 and RTX A6000 are both Ampere
# GA102 (CC 8.6), so a single arch is enough by default. Override on
# `docker build` with `--build-arg TLRC_CUDA_ARCHS="80;86;89;90"` to
# widen coverage. Avoid `native` for normal Docker builds: the standard build
# path does not expose GPUs to the build container, and `native` would then
# resolve against zero GPUs and fall back to nvcc's baseline sm_75.
ARG TLRC_CUDA_ARCHS="86"
ARG PYTEST_VERSION=8.4.2

# nvCOMP CUDA 13 tarball pinned to a known-good release. Bump these values
# together when upgrading nvCOMP. The SHA-256 values must match the entries in
# https://developer.download.nvidia.com/compute/nvcomp/redist/redistrib_<version>.json
# Release label 5.3.0 maps to these archives in redistrib_5.3.0.json.
ARG NVCOMP_VERSION=5.3.0.16
ARG NVCOMP_SHA256_AMD64=2c36f5af63c37e4afe13d14f912e84130e6a05f07b066547b3e028c4ca54c866
ARG NVCOMP_SHA256_ARM64=d0b42d81db2eed6725058359e6eb287b5d4748dcccc95c93f337bce15fc8c3bf

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# 1) Make sure the tools we need to fetch and unpack the nvCOMP tarball are
#    present. The NGC PyTorch base usually has curl already, but xz-utils is
#    not always installed.
RUN apt-get update \
        -o Acquire::Retries=2 \
        -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 \
    && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
    && rm -rf /var/lib/apt/lists/*

# 2) Download the official nvCOMP CUDA 13 tarball, verify it, and extract to
#    /opt/nvcomp so that include/, lib/, and lib/cmake/nvcomp/ live directly
#    under that prefix (--strip-components=1 drops the version-named top dir).
RUN set -eux \
    && case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
        amd64|x86_64) \
            NVCOMP_PLATFORM="linux-x86_64"; \
            NVCOMP_SHA256="${NVCOMP_SHA256_AMD64}"; \
            ;; \
        arm64|aarch64) \
            NVCOMP_PLATFORM="linux-sbsa"; \
            NVCOMP_SHA256="${NVCOMP_SHA256_ARM64}"; \
            ;; \
        *) \
            echo "Unsupported Docker TARGETARCH for nvCOMP: ${TARGETARCH:-unknown}" >&2; \
            exit 1; \
            ;; \
    esac \
    && NVCOMP_URL="${NVIDIA_DOWNLOAD_BASE_URL}/compute/nvcomp/redist/nvcomp/${NVCOMP_PLATFORM}/nvcomp-${NVCOMP_PLATFORM}-${NVCOMP_VERSION}_cuda13-archive.tar.xz" \
    && curl --retry 2 --retry-delay 2 --connect-timeout 30 -fsSL "${NVCOMP_URL}" -o /tmp/nvcomp.tar.xz \
    && echo "${NVCOMP_SHA256}  /tmp/nvcomp.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/nvcomp \
    && tar -xJf /tmp/nvcomp.tar.xz -C /opt/nvcomp --strip-components=1 \
    && rm /tmp/nvcomp.tar.xz \
    && test -d /opt/nvcomp/include -a -d /opt/nvcomp/lib \
    && test -f /opt/nvcomp/lib/cmake/nvcomp/nvcomp-config.cmake \
    && echo "/opt/nvcomp/lib" > /etc/ld.so.conf.d/nvcomp.conf \
    && ldconfig

# 3) Expose nvCOMP to CMake (find_package) and the dynamic linker.
ENV nvcomp_DIR=/opt/nvcomp/lib/cmake/nvcomp
ENV CMAKE_PREFIX_PATH=/opt/nvcomp:${CMAKE_PREFIX_PATH}
ENV LD_LIBRARY_PATH=/opt/nvcomp/lib:${LD_LIBRARY_PATH}

# 4) Python build helpers required by tlrc's scikit-build-core setup.
#    The PyTorch in the NGC image is preinstalled and intentionally not touched.
RUN pip install scikit-build-core "cmake>=3.24" ninja "pybind11>=2.12" "pytest==${PYTEST_VERSION}"

# 5) Copy the source tree. Build context is the tlrc/ directory.
WORKDIR /opt/tlrc_src
COPY . /opt/tlrc_src

# 6) Build & install the C++ core into /usr/local so downstream
#    `find_package(tlrc CONFIG REQUIRED)` works out of the box.
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DTLRC_CUDA_ARCHITECTURES="${TLRC_CUDA_ARCHS}" \
    && cmake --build build -j"$(nproc)" \
    && cmake --install build --prefix /usr/local \
    && rm -rf build

# 7) Build & install the PyTorch bindings against the preinstalled torch.
RUN cd python \
    && pip install --no-build-isolation --no-deps \
        --config-settings=cmake.define.TLRC_CUDA_ARCHITECTURES="${TLRC_CUDA_ARCHS}" . \
    && cd .. \
    && rm -rf python/build

# 8) CPU-only regression checks against the installed extension. GPU validation
# must run in a GPU-enabled container, with pytest --require-cuda.
RUN --network=none mkdir -p /opt/tlrc/test-results \
    && CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
        -q -x -ra --strict-markers -m "not cuda" \
        -c /opt/tlrc_src/python/pyproject.toml \
        --junitxml=/opt/tlrc/test-results/cpu-core.xml /opt/tlrc_src/python/tests \
    && echo "TLRC CPU pytest passed; CUDA tests were not run."

# 9) Default to /workspace so users can mount their benchmark / model dirs there.
WORKDIR /workspace
CMD ["/bin/bash"]
