#include "nvcomp_codec/common/alloc_internal.h"

#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_error.h"

namespace tensor_cucomp::nvcomp_codec {

CodecDeviceBufferOwner::CodecDeviceBufferOwner(
    std::size_t bytes,
    cudaStream_t alloc_stream,
    bool use_async_alloc)
    : stream(alloc_stream), async_alloc(use_async_alloc) {
  if (bytes > 0) {
    buf.bytes = bytes;
    if (async_alloc) {
      check_cuda(cudaMallocAsync(&buf.ptr, bytes, stream), "cudaMallocAsync failed");
    } else {
      check_cuda(cudaMalloc(&buf.ptr, bytes), "cudaMalloc failed");
    }
  }
}

CodecDeviceBufferOwner::~CodecDeviceBufferOwner() {
  reset();
}

CodecDeviceBufferOwner::CodecDeviceBufferOwner(CodecDeviceBufferOwner&& o) noexcept
    : buf(o.buf), stream(o.stream), async_alloc(o.async_alloc) {
  o.buf = {};
  o.stream = nullptr;
  o.async_alloc = false;
}

CodecDeviceBufferOwner& CodecDeviceBufferOwner::operator=(
    CodecDeviceBufferOwner&& o) noexcept {
  if (this != &o) {
    reset();
    buf = o.buf;
    stream = o.stream;
    async_alloc = o.async_alloc;
    o.buf = {};
    o.stream = nullptr;
    o.async_alloc = false;
  }
  return *this;
}

void CodecDeviceBufferOwner::reset() noexcept {
  common::free_raw_device_buffer_noexcept(buf, stream, async_alloc);
  stream = nullptr;
  async_alloc = false;
}

DeviceBuffer CodecDeviceBufferOwner::release() noexcept {
  DeviceBuffer out = buf;
  buf = {};
  stream = nullptr;
  async_alloc = false;
  return out;
}

PinnedSizeBuffer::PinnedSizeBuffer(std::size_t n) : count(n) {
  if (count > 0) {
    check_cuda(
        cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(std::size_t)),
        "cudaMallocHost failed for pinned size buffer");
  }
}

PinnedSizeBuffer::~PinnedSizeBuffer() {
  if (ptr != nullptr) {
    cudaFreeHost(ptr);
  }
}

PinnedSizeBuffer::PinnedSizeBuffer(PinnedSizeBuffer&& other) noexcept
    : ptr(other.ptr), count(other.count) {
  other.ptr = nullptr;
  other.count = 0;
}

PinnedSizeBuffer& PinnedSizeBuffer::operator=(PinnedSizeBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr != nullptr) {
      cudaFreeHost(ptr);
    }
    ptr = other.ptr;
    count = other.count;
    other.ptr = nullptr;
    other.count = 0;
  }
  return *this;
}

PinnedByteBuffer::PinnedByteBuffer(std::size_t nbytes) : bytes(nbytes) {
  if (bytes > 0) {
    check_cuda(
        cudaMallocHost(&ptr, bytes),
        "cudaMallocHost failed for pinned byte buffer");
  }
}

PinnedByteBuffer::~PinnedByteBuffer() {
  if (ptr != nullptr) {
    cudaFreeHost(ptr);
  }
}

PinnedByteBuffer::PinnedByteBuffer(PinnedByteBuffer&& other) noexcept
    : ptr(other.ptr), bytes(other.bytes) {
  other.ptr = nullptr;
  other.bytes = 0;
}

PinnedByteBuffer& PinnedByteBuffer::operator=(PinnedByteBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr != nullptr) {
      cudaFreeHost(ptr);
    }
    ptr = other.ptr;
    bytes = other.bytes;
    other.ptr = nullptr;
    other.bytes = 0;
  }
  return *this;
}

} // namespace tensor_cucomp::nvcomp_codec
