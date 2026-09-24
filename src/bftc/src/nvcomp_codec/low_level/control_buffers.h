#pragma once

#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_internal.h"
#include <nvcomp.h>

namespace bftc::nvcomp_codec::low_level {

struct LowLevelHostDescriptorViews {
  const void** input_ptrs = nullptr;
  std::size_t* input_sizes = nullptr;
  void** output_ptrs = nullptr;
  std::size_t* output_sizes = nullptr;
};

// One layout for every codec. Compression downloads [output sizes, statuses];
// decompression uploads [descriptors, failure statuses]. Actual decode sizes
// are device-only output and are never included in a host transfer.
struct ControlLayout {
  std::size_t count = 0;
  std::size_t input_sizes = 0, output_ptrs = 0, output_sizes = 0;
  std::size_t statuses = 0, actual_sizes = 0;
  std::size_t host_bytes = 0, device_bytes = 0;
  explicit ControlLayout(std::size_t chunks);
};

class ControlBuffers {
 public:
  ControlBuffers() = default;
  ~ControlBuffers();
  ControlBuffers(const ControlBuffers&) = delete;
  ControlBuffers& operator=(const ControlBuffers&) = delete;
  void ensure(std::size_t count, int device, cudaStream_t stream, bool reuse,
              ScratchStats* stats);
  void retire_device() noexcept;
  std::size_t device_capacity() const { return device_.bytes; }
  LowLevelHostDescriptorViews host_views() const;
  std::size_t* host_output_sizes() const;
  nvcompStatus_t* host_statuses() const;
  DeviceBuffer input_ptrs() const;
  DeviceBuffer input_sizes() const;
  DeviceBuffer output_ptrs() const;
  DeviceBuffer output_sizes() const;
  DeviceBuffer actual_sizes() const;
  DeviceBuffer statuses() const;
  void upload_compress();
  void download_compress();
  void upload_decompress();
  void download_statuses();
  // Caller has already observed completion of the owning stream's transfers.
  void complete_host_transfer() noexcept { host_in_flight_ = false; }

 private:
  ControlLayout layout_{0};
  common::DeviceBufferOwner device_;
  void* host_ = nullptr;
  std::size_t host_capacity_ = 0;
  cudaEvent_t ready_ = nullptr;
  cudaStream_t stream_ = nullptr;
  int gpu_ = -1;
  bool reuse_ = false;
  bool host_in_flight_ = false;
  void release_host() noexcept;
  DeviceBuffer slice(std::size_t offset, std::size_t bytes) const;
};

// Frees cached (not checked-out) pinned control buffers while CUDA is alive.
void shutdown_control_buffer_pool();
struct ControlPoolStats { std::size_t cached_bytes, cached_count; };
ControlPoolStats control_buffer_pool_stats();

}  // namespace bftc::nvcomp_codec::low_level
