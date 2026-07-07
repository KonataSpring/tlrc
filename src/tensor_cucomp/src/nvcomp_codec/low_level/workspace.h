#pragma once

#include "common/workspace_pool.h"
#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/low_level/utils.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec::low_level {

inline void release_low_level_slab_noexcept(
    DeviceBuffer& slab,
    bool reusable,
    int device,
    cudaStream_t stream,
    bool synchronize_before_free) noexcept {
  if (slab.ptr == nullptr) {
    return;
  }

  if (reusable) {
    try {
      common::release_workspace_reuse_buffer(slab, device, stream);
    } catch (...) {
    }
    return;
  }

  if (device >= 0) {
    const cudaError_t set_device_status = cudaSetDevice(device);
    if (set_device_status != cudaSuccess) {
      cudaGetLastError();
    }
  }
  if (synchronize_before_free) {
    const cudaError_t sync_status =
        (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    if (sync_status != cudaSuccess) {
      cudaGetLastError();
    }
  }
  const cudaError_t free_status = cudaFree(slab.ptr);
  if (free_status != cudaSuccess) {
    cudaGetLastError();
  }
  slab.ptr = nullptr;
  slab.bytes = 0;
}

inline DeviceBuffer allocate_low_level_slab(
    std::size_t bytes,
    bool reusable,
    int device,
    cudaStream_t stream) {
  DeviceBuffer slab;
  if (bytes == 0) {
    return slab;
  }
  if (reusable) {
    return common::acquire_workspace_reuse_buffer(device, bytes, stream);
  }
  slab.bytes = bytes;
  check_cuda(cudaMalloc(&slab.ptr, bytes), "cudaMalloc failed for LOW_LEVEL chunk output slab");
  return slab;
}

inline void rebuild_uniform_slab_views(
    const DeviceBuffer& slab,
    std::size_t count,
    std::size_t stride_bytes,
    std::size_t bound_bytes,
    std::vector<DeviceBuffer>& views) {
  views.resize(count);
  auto* base = static_cast<std::uint8_t*>(slab.ptr);
  for (std::size_t i = 0; i < count; ++i) {
    views[i].ptr = (base == nullptr) ? nullptr : base + checked_size_mul(i, stride_bytes, "LOW_LEVEL slab view offset");
    views[i].bytes = bound_bytes;
  }
}

inline void rebuild_exact_slab_views(
    const DeviceBuffer& slab,
    const std::vector<std::size_t>& offsets,
    const std::vector<std::size_t>& bounds,
    std::vector<DeviceBuffer>& views) {
  if (offsets.size() != bounds.size()) {
    throw_runtime("internal error: LOW_LEVEL slab view metadata size mismatch");
  }
  views.resize(offsets.size());
  auto* base = static_cast<std::uint8_t*>(slab.ptr);
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    views[i].ptr = (base == nullptr) ? nullptr : base + offsets[i];
    views[i].bytes = bounds[i];
  }
}

struct LowLevelHostDescriptorViews {
  const void** input_ptrs = nullptr;
  std::size_t* input_sizes = nullptr;
  void** output_ptrs = nullptr;
  std::size_t* output_sizes = nullptr;
};

template <typename T>
inline std::size_t append_descriptor_array(
    std::size_t offset,
    std::size_t count,
    T** out,
    std::uint8_t* base) {
  offset = align_up(offset, alignof(T));
  if (out != nullptr) {
    *out = (base == nullptr) ? nullptr : reinterpret_cast<T*>(base + offset);
  }
  return checked_size_add(
      offset,
      checked_size_mul(count, sizeof(T), "LOW_LEVEL descriptor array bytes"),
      "LOW_LEVEL descriptor slab bytes");
}

inline std::size_t low_level_descriptor_slab_bytes(std::size_t count) {
  std::size_t offset = 0;
  offset = append_descriptor_array<const void*>(offset, count, nullptr, nullptr);
  offset = append_descriptor_array<std::size_t>(offset, count, nullptr, nullptr);
  offset = append_descriptor_array<void*>(offset, count, nullptr, nullptr);
  offset = append_descriptor_array<std::size_t>(offset, count, nullptr, nullptr);
  return offset;
}

inline void bind_low_level_descriptor_views(
    PinnedByteBuffer& slab,
    std::size_t count,
    LowLevelHostDescriptorViews& views) {
  std::uint8_t* base = static_cast<std::uint8_t*>(slab.ptr);
  std::size_t offset = 0;
  offset = append_descriptor_array<const void*>(
      offset,
      count,
      &views.input_ptrs,
      base);
  offset = append_descriptor_array<std::size_t>(
      offset,
      count,
      &views.input_sizes,
      base);
  offset = append_descriptor_array<void*>(
      offset,
      count,
      &views.output_ptrs,
      base);
  offset = append_descriptor_array<std::size_t>(
      offset,
      count,
      &views.output_sizes,
      base);
  static_cast<void>(offset);
}

inline LowLevelHostDescriptorViews bind_low_level_descriptor_views(
    PinnedByteBuffer& slab,
    std::size_t count) {
  LowLevelHostDescriptorViews views;
  bind_low_level_descriptor_views(slab, count, views);
  return views;
}

class DeviceBufferCleanupGuard {
 public:
  DeviceBufferCleanupGuard() = default;

  DeviceBufferCleanupGuard(
      DeviceBuffer& buffer,
      bool reusable,
      int device,
      cudaStream_t stream) {
    reset(buffer, reusable, device, stream);
  }

  ~DeviceBufferCleanupGuard() {
    if (!active_ || buffer_ == nullptr || buffer_->ptr == nullptr) {
      return;
    }
    if (reusable_) {
      try {
        common::release_workspace_reuse_buffer(*buffer_, device_, stream_);
      } catch (...) {
      }
    } else {
      const cudaError_t sync_status = cudaStreamSynchronize(stream_);
      if (sync_status != cudaSuccess) {
        cudaGetLastError();
      }
      const cudaError_t free_status = cudaFree(buffer_->ptr);
      if (free_status != cudaSuccess) {
        cudaGetLastError();
      }
      buffer_->ptr = nullptr;
      buffer_->bytes = 0;
    }
  }

  DeviceBufferCleanupGuard(const DeviceBufferCleanupGuard&) = delete;
  DeviceBufferCleanupGuard& operator=(const DeviceBufferCleanupGuard&) = delete;

  void reset(
      DeviceBuffer& buffer,
      bool reusable,
      int device,
      cudaStream_t stream) {
    buffer_ = &buffer;
    reusable_ = reusable;
    device_ = device;
    stream_ = stream;
    active_ = true;
  }

  void dismiss() { active_ = false; }

 private:
  DeviceBuffer* buffer_ = nullptr;
  bool reusable_ = false;
  int device_ = -1;
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

} // namespace tensor_cucomp::nvcomp_codec::low_level
