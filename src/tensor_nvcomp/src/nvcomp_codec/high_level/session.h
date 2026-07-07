#pragma once

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/high_level/manager_types.h"
#include "nvcomp_codec/high_level/scratch_tracker.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

namespace tensor_nvcomp::nvcomp_codec::high_level {

std::shared_ptr<nvcomp::nvcompManagerBase> make_high_level_manager_for_batched_codec(
    const BatchedCodecOptions& opts,
    cudaStream_t stream);
bool high_level_manager_session_needed(const BatchedCodecOptions& opts);
void check_high_level_compress_statuses(const std::vector<nvcomp::CompressionConfig>& configs);
void check_high_level_decompress_statuses(const std::vector<nvcomp::DecompressionConfig>& configs);

class HighLevelManagerSession {
 public:
  HighLevelManagerSession(
      const BatchedCodecOptions& opts,
      cudaStream_t stream,
      int device);
  ~HighLevelManagerSession();

  HighLevelManagerSession(const HighLevelManagerSession&) = delete;
  HighLevelManagerSession& operator=(const HighLevelManagerSession&) = delete;

  bool valid() const { return manager_ != nullptr; }
  std::shared_ptr<nvcomp::nvcompManagerBase> manager() const { return manager_; }
  const std::shared_ptr<HighLevelScratchTracker>& scratch_tracker() const {
    return scratch_tracker_;
  }
  bool reuse_staging() const { return reuse_staging_; }
  void begin_staging();
  void end_staging() noexcept;
  std::vector<const uint8_t*>& host_input_ptrs() { return host_input_ptrs_; }
  std::vector<uint8_t*>& host_output_ptrs() { return host_output_ptrs_; }
  PinnedSizeBuffer& ensure_pinned_size_buffer(std::size_t count);
  CodecDeviceBufferOwner& ensure_device_size_buffer(std::size_t bytes);

 private:
  cudaStream_t stream_ = nullptr;
  bool reuse_staging_ = false;
  bool staging_active_ = false;
  std::shared_ptr<nvcomp::nvcompManagerBase> manager_;
  std::shared_ptr<HighLevelScratchTracker> scratch_tracker_;
  std::vector<const uint8_t*> host_input_ptrs_;
  std::vector<uint8_t*> host_output_ptrs_;
  PinnedSizeBuffer h_comp_sizes_{};
  CodecDeviceBufferOwner d_comp_sizes_{};
};

} // namespace tensor_nvcomp::nvcomp_codec::high_level

namespace tensor_nvcomp::nvcomp_codec {

using high_level::HighLevelManagerSession;
using high_level::check_high_level_compress_statuses;
using high_level::check_high_level_decompress_statuses;
using high_level::high_level_manager_session_needed;
using high_level::make_high_level_manager_for_batched_codec;

} // namespace tensor_nvcomp::nvcomp_codec
