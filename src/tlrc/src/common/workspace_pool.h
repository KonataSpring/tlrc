#pragma once

#include "tlrc/nvcomp_codec.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>

namespace tlrc::common {

// Process-wide stream-ordered reuse pool for raw CUDA workspace byte buffers.
// This is intentionally a buffer pool rather than a typed object pool or a
// suballocating allocator: callers acquire a whole DeviceBuffer, use it on a
// stream, and release the same buffer back to the pool when the stream work has
// been ordered.
struct WorkspaceReusePoolStats {
  std::size_t cached_bytes = 0;
  std::size_t live_bytes = 0;
  std::size_t peak_cached_bytes = 0;
  std::size_t peak_live_bytes = 0;
  std::size_t cached_buffer_count = 0;
  std::size_t live_buffer_count = 0;
  std::size_t acquire_count = 0;
  std::size_t reuse_hit_count = 0;
  std::size_t evict_count = 0;
  std::size_t evicted_bytes = 0;
  std::size_t static_soft_limit_bytes = 0;
  std::size_t soft_limit_bytes = 0;
  std::size_t cached_free_mem_bytes = 0;
  std::size_t limit_refresh_count = 0;
};

DeviceBuffer acquire_workspace_reuse_buffer(
    int device,
    std::size_t min_bytes,
    cudaStream_t stream = nullptr,
    bool stream_ordered_miss = false,
    std::size_t max_bytes = std::numeric_limits<std::size_t>::max());
void register_workspace_reuse_buffer(const DeviceBuffer& buf, int device);
void release_workspace_reuse_buffer(
    DeviceBuffer& buf,
    int device,
    cudaStream_t stream = nullptr) noexcept;
bool try_release_workspace_reuse_buffer(
    DeviceBuffer& buf,
    cudaStream_t stream = nullptr) noexcept;
std::size_t workspace_allocation_capacity(int device, const void* ptr, std::size_t fallback);
// Transfer a live allocation out of the reuse pool without copying or waiting.
// The caller becomes its sole long-lived owner and must eventually cudaFree it.
DeviceBuffer detach_workspace_reuse_buffer(DeviceBuffer buffer, int device);
WorkspaceReusePoolStats get_workspace_reuse_pool_stats(int device = -1);
void trim_workspace_reuse_pool(int device = -1);
void trim_workspace_reuse_pool_for_allocation(
    int device,
    std::size_t required_free_bytes);

// Explicitly drain and free all cached workspace buffers. Calls into the CUDA
// driver, so it must run while the CUDA context is still alive. Recommended
// usage: register an atexit() callback that invokes this before the CUDA
// runtime is torn down. The library's static pool destructor intentionally
// does NOT call CUDA APIs, so any uncalled buffers will be reclaimed by the
// driver on context teardown.
void shutdown_workspace_reuse_pool();

} // namespace tlrc::common
