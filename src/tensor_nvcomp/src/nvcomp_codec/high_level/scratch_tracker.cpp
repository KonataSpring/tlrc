#include "nvcomp_codec/high_level/scratch_tracker.h"

#include "nvcomp_codec/common/batched_error.h"

#include <algorithm>
#include <limits>
#include <string>

namespace tensor_nvcomp::nvcomp_codec::high_level {

namespace {

std::size_t checked_scratch_add(
    std::size_t a,
    std::size_t b,
    const char* field_name) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    throw_runtime(std::string("HIGH_LEVEL scratch tracker overflow in ") + field_name);
  }
  return a + b;
}

} // namespace

HighLevelScratchTracker::HighLevelScratchTracker(cudaStream_t stream)
    : stream_(stream) {}

void* HighLevelScratchTracker::allocate(std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  void* ptr = nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  const std::size_t next_current = checked_scratch_add(
      stats_.current_bytes,
      bytes,
      "current bytes");
  const std::size_t next_total = checked_scratch_add(
      stats_.total_allocated_bytes,
      bytes,
      "total allocated bytes");
  const std::size_t next_alloc_count = checked_scratch_add(
      stats_.allocation_count,
      1,
      "allocation count");
  check_cuda(cudaMallocAsync(&ptr, bytes, stream_), "cudaMallocAsync failed for HIGH_LEVEL scratch");
  stats_.current_bytes = next_current;
  stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.current_bytes);
  stats_.total_allocated_bytes = next_total;
  stats_.allocation_count = next_alloc_count;
  stats_.max_single_allocation_bytes =
      std::max(stats_.max_single_allocation_bytes, bytes);
  interval_stats_.current_bytes = checked_scratch_add(
      interval_stats_.current_bytes,
      bytes,
      "interval current bytes");
  interval_stats_.peak_bytes = std::max(
      interval_stats_.peak_bytes,
      interval_stats_.current_bytes);
  interval_stats_.total_allocated_bytes = checked_scratch_add(
      interval_stats_.total_allocated_bytes,
      bytes,
      "interval total allocated bytes");
  interval_stats_.allocation_count = checked_scratch_add(
      interval_stats_.allocation_count,
      1,
      "interval allocation count");
  interval_stats_.max_single_allocation_bytes =
      std::max(interval_stats_.max_single_allocation_bytes, bytes);
  return ptr;
}

void HighLevelScratchTracker::deallocate(void* ptr, std::size_t bytes) noexcept {
  if (ptr == nullptr) {
    return;
  }
  if (cudaFreeAsync(ptr, stream_) != cudaSuccess) {
    cudaGetLastError();
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.current_bytes =
      (stats_.current_bytes >= bytes) ? (stats_.current_bytes - bytes) : 0;
  stats_.free_count += 1;
  interval_stats_.current_bytes =
      (interval_stats_.current_bytes >= bytes) ? (interval_stats_.current_bytes - bytes) : 0;
  interval_stats_.free_count += 1;
}

ScratchStats HighLevelScratchTracker::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void HighLevelScratchTracker::reset_interval() {
  std::lock_guard<std::mutex> lock(mutex_);
  interval_stats_ = ScratchStats{};
  interval_stats_.current_bytes = stats_.current_bytes;
  interval_stats_.peak_bytes = stats_.current_bytes;
}

ScratchStats HighLevelScratchTracker::interval_snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return interval_stats_;
}

void install_high_level_scratch_tracker(
    nvcomp::nvcompManagerBase& manager,
    const std::shared_ptr<HighLevelScratchTracker>& tracker) {
  if (!tracker) {
    return;
  }
  manager.set_scratch_allocators(
      [tracker](std::size_t bytes) -> void* {
        return tracker->allocate(bytes);
      },
      [tracker](void* ptr, std::size_t bytes) {
        tracker->deallocate(ptr, bytes);
      });
}

ScratchStats finalize_high_level_scratch_tracker(
    nvcomp::nvcompManagerBase* manager,
    const std::shared_ptr<HighLevelScratchTracker>& tracker) {
  if (!tracker) {
    return {};
  }
  if (manager != nullptr) {
    manager->deallocate_gpu_mem();
  }
  return tracker->interval_snapshot();
}

} // namespace tensor_nvcomp::nvcomp_codec::high_level
