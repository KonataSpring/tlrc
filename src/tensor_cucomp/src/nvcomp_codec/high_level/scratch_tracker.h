#pragma once

#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/high_level/manager_types.h"

#include <cstddef>
#include <memory>
#include <mutex>

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec::high_level {

class HighLevelScratchTracker {
 public:
  explicit HighLevelScratchTracker(cudaStream_t stream);

  void* allocate(std::size_t bytes);
  void deallocate(void* ptr, std::size_t bytes) noexcept;
  ScratchStats snapshot() const;
  void reset_interval();
  ScratchStats interval_snapshot() const;

  HighLevelScratchTracker(const HighLevelScratchTracker&) = delete;
  HighLevelScratchTracker& operator=(const HighLevelScratchTracker&) = delete;

 private:
  cudaStream_t stream_ = nullptr;
  mutable std::mutex mutex_;
  ScratchStats stats_{};
  ScratchStats interval_stats_{};
};

void install_high_level_scratch_tracker(
    nvcomp::nvcompManagerBase& manager,
    const std::shared_ptr<HighLevelScratchTracker>& tracker);
ScratchStats finalize_high_level_scratch_tracker(
    nvcomp::nvcompManagerBase* manager,
    const std::shared_ptr<HighLevelScratchTracker>& tracker);

} // namespace tensor_cucomp::nvcomp_codec::high_level

namespace tensor_cucomp::nvcomp_codec {

using high_level::HighLevelScratchTracker;
using high_level::finalize_high_level_scratch_tracker;
using high_level::install_high_level_scratch_tracker;

} // namespace tensor_cucomp::nvcomp_codec
