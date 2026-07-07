#pragma once

#include "nvcomp_codec.h"

#include <cstddef>

#include <cuda_runtime.h>

namespace tensor_nvcomp::nvcomp_codec {

struct CodecDeviceBufferOwner {
  DeviceBuffer buf{};
  cudaStream_t stream = nullptr;
  bool async_alloc = false;

  CodecDeviceBufferOwner() = default;
  CodecDeviceBufferOwner(std::size_t bytes, cudaStream_t alloc_stream, bool use_async_alloc);
  ~CodecDeviceBufferOwner();
  CodecDeviceBufferOwner(const CodecDeviceBufferOwner&) = delete;
  CodecDeviceBufferOwner& operator=(const CodecDeviceBufferOwner&) = delete;
  CodecDeviceBufferOwner(CodecDeviceBufferOwner&& o) noexcept;
  CodecDeviceBufferOwner& operator=(CodecDeviceBufferOwner&& o) noexcept;

  void reset() noexcept;
  DeviceBuffer release() noexcept;
};

struct PinnedSizeBuffer {
  std::size_t* ptr = nullptr;
  std::size_t count = 0;

  PinnedSizeBuffer() = default;
  explicit PinnedSizeBuffer(std::size_t n);
  ~PinnedSizeBuffer();
  PinnedSizeBuffer(const PinnedSizeBuffer&) = delete;
  PinnedSizeBuffer& operator=(const PinnedSizeBuffer&) = delete;
  PinnedSizeBuffer(PinnedSizeBuffer&& other) noexcept;
  PinnedSizeBuffer& operator=(PinnedSizeBuffer&& other) noexcept;
};

struct PinnedByteBuffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;

  PinnedByteBuffer() = default;
  explicit PinnedByteBuffer(std::size_t nbytes);
  ~PinnedByteBuffer();
  PinnedByteBuffer(const PinnedByteBuffer&) = delete;
  PinnedByteBuffer& operator=(const PinnedByteBuffer&) = delete;
  PinnedByteBuffer(PinnedByteBuffer&& other) noexcept;
  PinnedByteBuffer& operator=(PinnedByteBuffer&& other) noexcept;
};

} // namespace tensor_nvcomp::nvcomp_codec
