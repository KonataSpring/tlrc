#pragma once

#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec.h"

#include <vector>

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec {

class BatchedCompressedBufferCleanupGuard {
 public:
  BatchedCompressedBufferCleanupGuard(
      BatchedCompressedBuffer& buffer,
      cudaStream_t stream)
      : buffer_(&buffer), stream_(stream) {}

  ~BatchedCompressedBufferCleanupGuard() {
    if (!active_ || buffer_ == nullptr) {
      return;
    }
    try {
      if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        cudaGetLastError();
      }
      free_batched_compressed_buffer(*buffer_, stream_);
    } catch (...) {
    }
  }

  BatchedCompressedBufferCleanupGuard(const BatchedCompressedBufferCleanupGuard&) = delete;
  BatchedCompressedBufferCleanupGuard& operator=(const BatchedCompressedBufferCleanupGuard&) = delete;

  void dismiss() { active_ = false; }

 private:
  BatchedCompressedBuffer* buffer_ = nullptr;
  cudaStream_t stream_ = nullptr;
  bool active_ = true;
};

void free_device_buffers(std::vector<DeviceBuffer>& bufs, int device = -1) noexcept;

} // namespace tensor_cucomp::nvcomp_codec
