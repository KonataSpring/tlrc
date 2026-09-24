#include "common/workspace_pool.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bftc::common {
namespace {

constexpr double kWorkspaceReuseSoftLimitRatio = 0.10;
constexpr double kWorkspaceReuseFreeMemLimitRatio = 0.25;
constexpr std::size_t kWorkspaceReuseSoftLimitMinBytes = 256ull * 1024ull * 1024ull;
constexpr std::size_t kWorkspaceReuseSoftLimitMaxBytes = 2ull * 1024ull * 1024ull * 1024ull;
constexpr std::size_t kWorkspaceReuseFreeMemRefreshReleaseCount = 64;
constexpr std::size_t kWorkspaceReuseFreeMemRefreshLargeBufferBytes = 128ull * 1024ull * 1024ull;

struct ReusableWorkspaceBuffer {
  DeviceBuffer buf{};
  int device = -1;
  // Recorded on the release stream; acquire waits before reusing the buffer.
  cudaEvent_t ready_event = nullptr;
  // Once a query observes ready_event has fired (or the entry never had an
  // event in the first place), we record that fact here. CUDA events do not
  // un-fire, so subsequent acquires can skip the cudaEventQuery driver call
  // entirely. Protected by the pool mutex; not atomic since all access is
  // serialized through it.
  bool ready_sticky = false;
};

struct DeviceWorkspaceState {
  std::vector<ReusableWorkspaceBuffer> free_list;
  std::unordered_map<void*, ReusableWorkspaceBuffer> live_buffers;

  std::size_t cached_bytes = 0;
  std::size_t checked_out_bytes = 0;
  std::size_t peak_cached_bytes = 0;
  std::size_t peak_checked_out_bytes = 0;
  std::size_t checked_out_buffer_count = 0;
  std::size_t acquire_count = 0;
  std::size_t reuse_hit_count = 0;
  std::size_t evict_count = 0;
  std::size_t evicted_bytes = 0;
  std::size_t total_mem_bytes = 0;
  std::size_t static_soft_limit_bytes = 0;
  std::size_t cached_free_mem_bytes = 0;
  std::size_t soft_limit_bytes = 0;
  std::size_t releases_since_limit_refresh = 0;
  std::size_t limit_refresh_count = 0;
};

std::size_t clamp_workspace_static_limit_bytes(std::size_t total_global_mem) {
  const std::size_t scaled_limit =
      static_cast<std::size_t>(static_cast<double>(total_global_mem) * kWorkspaceReuseSoftLimitRatio);
  return std::clamp(
      scaled_limit,
      kWorkspaceReuseSoftLimitMinBytes,
      kWorkspaceReuseSoftLimitMaxBytes);
}

bool query_device_memory_info_noexcept(
    int device,
    std::size_t& free_bytes,
    std::size_t& total_bytes) noexcept {
  int restore_device = -1;
  bool restore = false;
  if (device >= 0) {
    if (cudaGetDevice(&restore_device) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (restore_device != device) {
      if (cudaSetDevice(device) != cudaSuccess) {
        cudaGetLastError();
        return false;
      }
      restore = true;
    }
  }

  const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (restore) {
    cudaSetDevice(restore_device);
  }
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool select_device_noexcept(
    int target_device,
    int& restore_device,
    bool& switched) noexcept {
  restore_device = -1;
  switched = false;
  if (target_device < 0) {
    return true;
  }

  if (cudaGetDevice(&restore_device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (restore_device == target_device) {
    return true;
  }
  if (cudaSetDevice(target_device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  switched = true;
  return true;
}

void restore_device_noexcept(int restore_device, bool switched) noexcept {
  if (!switched) {
    return;
  }
  if (cudaSetDevice(restore_device) != cudaSuccess) {
    cudaGetLastError();
  }
}

void destroy_event_noexcept(cudaEvent_t& event) noexcept {
  if (event == nullptr) {
    return;
  }
  if (cudaEventDestroy(event) != cudaSuccess) {
    cudaGetLastError();
  }
  event = nullptr;
}

void destroy_event_on_device_noexcept(int device, cudaEvent_t& event) noexcept {
  if (event == nullptr) {
    return;
  }

  int restore_device = -1;
  bool switched = false;
  if (!select_device_noexcept(device, restore_device, switched)) {
    return;
  }
  destroy_event_noexcept(event);
  restore_device_noexcept(restore_device, switched);
}

bool record_ready_event_noexcept(cudaStream_t stream, cudaEvent_t& event) noexcept {
  event = nullptr;
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
    cudaGetLastError();
    event = nullptr;
    return false;
  }
  if (cudaEventRecord(event, stream) != cudaSuccess) {
    cudaGetLastError();
    destroy_event_noexcept(event);
    return false;
  }
  return true;
}

bool record_ready_event_on_device_noexcept(
    int device,
    cudaStream_t stream,
    cudaEvent_t& event) noexcept {
  int restore_device = -1;
  bool switched = false;
  if (!select_device_noexcept(device, restore_device, switched)) {
    event = nullptr;
    return false;
  }
  const bool ok = record_ready_event_noexcept(stream, event);
  restore_device_noexcept(restore_device, switched);
  return ok;
}

bool event_ready_noexcept(cudaEvent_t event) noexcept {
  if (event == nullptr) {
    return true;
  }
  const cudaError_t err = cudaEventQuery(event);
  if (err == cudaSuccess) {
    return true;
  }
  if (err != cudaErrorNotReady) {
    cudaGetLastError();
  }
  return false;
}

bool event_ready_on_device_noexcept(int device, cudaEvent_t event) noexcept {
  int restore_device = -1;
  bool switched = false;
  if (!select_device_noexcept(device, restore_device, switched)) {
    return false;
  }
  const bool ready = event_ready_noexcept(event);
  restore_device_noexcept(restore_device, switched);
  return ready;
}

void synchronize_stream_noexcept(cudaStream_t stream) noexcept {
  // cudaStream_t{} denotes the default stream and is a valid argument here.
  // Draining the whole device would unnecessarily wait for unrelated work.
  const cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    cudaGetLastError();
  }
}

void synchronize_stream_on_device_noexcept(int device, cudaStream_t stream) noexcept {
  int restore_device = -1;
  bool switched = false;
  if (!select_device_noexcept(device, restore_device, switched)) {
    return;
  }
  synchronize_stream_noexcept(stream);
  restore_device_noexcept(restore_device, switched);
}

void free_entry_noexcept(const ReusableWorkspaceBuffer& entry) noexcept {
  if (entry.buf.ptr == nullptr) {
    return;
  }

  int restore_device = -1;
  bool switched = false;
  if (!select_device_noexcept(entry.device, restore_device, switched)) {
    return;
  }

  if (entry.ready_event != nullptr) {
    if (cudaEventSynchronize(entry.ready_event) != cudaSuccess) {
      cudaGetLastError();
    }
    cudaEvent_t event = entry.ready_event;
    destroy_event_noexcept(event);
  }

  if (cudaFree(entry.buf.ptr) != cudaSuccess) {
    cudaGetLastError();
  }

  restore_device_noexcept(restore_device, switched);
}

void free_entries_noexcept(
    const std::vector<ReusableWorkspaceBuffer>& entries) noexcept {
  for (const auto& entry : entries) {
    free_entry_noexcept(entry);
  }
}

std::size_t dynamic_workspace_soft_limit_bytes(
    std::size_t static_limit_bytes,
    std::size_t free_mem_bytes) {
  const std::size_t free_mem_limit =
      static_cast<std::size_t>(static_cast<double>(free_mem_bytes) * kWorkspaceReuseFreeMemLimitRatio);
  return std::min(static_limit_bytes, free_mem_limit);
}

class WorkspaceBufferPool {
 public:
  ~WorkspaceBufferPool() noexcept {
    // The CUDA driver may already be torn down by the time this static
    // destructor runs (especially on Windows). Calling cudaFree /
    // cudaEventSynchronize / cudaSetDevice during driver teardown is
    // undefined behavior and has been observed to crash on shutdown.
    //
    // We deliberately do NOT touch CUDA here. Cached device memory will be
    // reclaimed automatically when the CUDA primary context is destroyed.
    // Users that want an explicit drain while CUDA is still alive should
    // call shutdown_workspace_reuse_pool() (e.g., from std::atexit).
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [_, state] : devices_) {
      state.free_list.clear();
      state.live_buffers.clear();
    }
    devices_.clear();
  }

  void shutdown() {
    std::vector<ReusableWorkspaceBuffer> pending_free;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto& [_, state] : devices_) {
        for (auto& entry : state.free_list) {
          if (entry.buf.ptr != nullptr) {
            pending_free.push_back(entry);
          }
        }
        state.free_list.clear();
        state.cached_bytes = 0;
      }
    }
    free_entries_noexcept(pending_free);
  }

  DeviceWorkspaceState& state_for_device_locked(int device) {
    auto& state = devices_[device];
    if (state.static_soft_limit_bytes == 0) {
      cudaDeviceProp prop{};
      {
        ScopedDevice scoped(device);
        check_cuda(
            cudaGetDeviceProperties(&prop, device),
            "cudaGetDeviceProperties failed in workspace buffer pool");
      }
      state.total_mem_bytes = static_cast<std::size_t>(prop.totalGlobalMem);
      state.static_soft_limit_bytes = clamp_workspace_static_limit_bytes(state.total_mem_bytes);
      std::size_t free_bytes = 0;
      std::size_t total_bytes = 0;
      if (query_device_memory_info_noexcept(device, free_bytes, total_bytes)) {
        state.cached_free_mem_bytes = free_bytes;
        state.soft_limit_bytes =
            dynamic_workspace_soft_limit_bytes(state.static_soft_limit_bytes, free_bytes);
        state.limit_refresh_count += 1;
      } else {
        state.soft_limit_bytes = state.static_soft_limit_bytes;
      }
    }
    return state;
  }

  DeviceBuffer acquire(int device, std::size_t min_bytes, cudaStream_t stream,
                       bool stream_ordered_miss, std::size_t max_bytes) {
    if (max_bytes < min_bytes) throw_invalid("workspace capacity bound is smaller than requested bytes");
    if (min_bytes == 0) {
      return DeviceBuffer{};
    }
    if (device < 0) {
      check_cuda(cudaGetDevice(&device), "cudaGetDevice failed in workspace buffer pool acquire");
    }

    {
      std::lock_guard<std::mutex> lock(mu_);
      auto& state = state_for_device_locked(device);
      state.acquire_count += 1;
      std::size_t best_ready = state.free_list.size();
      std::size_t best_ready_bytes = 0;
      std::size_t best_pending = state.free_list.size();
      std::size_t best_pending_bytes = 0;
      for (std::size_t i = 0; i < state.free_list.size(); ++i) {
        auto& entry = state.free_list[i];
        if (entry.buf.ptr == nullptr || entry.buf.bytes < min_bytes || entry.buf.bytes > max_bytes) {
          continue;
        }
        // Sticky bit: once an event was observed ready, we destroy it and
        // never query the driver again for this entry.
        bool is_ready = entry.ready_sticky;
        if (!is_ready &&
            event_ready_on_device_noexcept(device, entry.ready_event)) {
          entry.ready_sticky = true;
          destroy_event_on_device_noexcept(device, entry.ready_event);
          is_ready = true;
        }
        if (is_ready) {
          if (best_ready == state.free_list.size() ||
              entry.buf.bytes < best_ready_bytes) {
            best_ready = i;
            best_ready_bytes = entry.buf.bytes;
          }
        } else if (best_pending == state.free_list.size() ||
                   entry.buf.bytes < best_pending_bytes) {
          best_pending = i;
          best_pending_bytes = entry.buf.bytes;
        }
      }

      const std::size_t best =
          (best_ready != state.free_list.size()) ? best_ready : best_pending;
      if (best != state.free_list.size()) {
        ReusableWorkspaceBuffer entry = state.free_list[best];
        // If the chosen entry came from the pending side, its event is still
        // live and we need a stream-side wait. If from the ready side, the
        // sticky path already destroyed the event (entry.ready_event is null
        // here) and no wait is needed.
        if (entry.ready_event != nullptr && !entry.ready_sticky) {
          ScopedDevice scoped(device);
          check_cuda(
              cudaStreamWaitEvent(stream, entry.ready_event, 0),
              "cudaStreamWaitEvent failed in workspace buffer pool acquire");
        }
        destroy_event_on_device_noexcept(device, entry.ready_event);
        DeviceBuffer out = entry.buf;
        state.free_list.erase(state.free_list.begin() + static_cast<std::ptrdiff_t>(best));
        state.cached_bytes -= out.bytes;
        state.checked_out_bytes += out.bytes;
        state.checked_out_buffer_count += 1;
        state.reuse_hit_count += 1;
        state.peak_checked_out_bytes =
            std::max(state.peak_checked_out_bytes, state.checked_out_bytes);
        return out;
      }
    }

    DeviceBuffer out;
    out.bytes = min_bytes;
    {
      ScopedDevice scoped(device);
      // Input prefetch must not introduce a device-wide allocation barrier on
      // a cold miss. Cache hits retain the same release-event ordering.
      check_cuda(stream_ordered_miss ? cudaMallocAsync(&out.ptr, min_bytes, stream)
                                    : cudaMalloc(&out.ptr, min_bytes),
                 "device allocation failed in workspace buffer pool acquire");
    }

    {
      std::lock_guard<std::mutex> lock(mu_);
      auto& state = state_for_device_locked(device);
      state.checked_out_bytes += out.bytes;
      state.checked_out_buffer_count += 1;
      state.peak_checked_out_bytes =
          std::max(state.peak_checked_out_bytes, state.checked_out_bytes);
    }
    return out;
  }

  void register_live(const DeviceBuffer& buf, int device) noexcept {
    if (buf.ptr == nullptr) {
      return;
    }
    try {
      if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
          device = -1;
        }
      }
      std::lock_guard<std::mutex> lock(mu_);
      auto it = devices_.find(device);
      if (it == devices_.end()) {
        return;
      }
      auto& state = it->second;
      try {
        state.live_buffers[buf.ptr] = ReusableWorkspaceBuffer{buf, device};
      } catch (...) {
        // The output remains valid and will fall back to cudaFree when its
        // owner releases it. Stop accounting it as pool-owned now so a host
        // allocation failure cannot permanently inflate checked-out stats.
        state.checked_out_bytes = (state.checked_out_bytes >= buf.bytes)
                                      ? (state.checked_out_bytes - buf.bytes)
                                      : 0;
        state.checked_out_buffer_count =
            (state.checked_out_buffer_count > 0) ? (state.checked_out_buffer_count - 1) : 0;
      }
    } catch (...) {
    }
  }

  void release_owned(DeviceBuffer& buf, int device, cudaStream_t stream) noexcept {
    if (buf.ptr == nullptr) {
      return;
    }
    if (device < 0) {
      if (cudaGetDevice(&device) != cudaSuccess) {
        device = -1;
      }
    }

    cudaEvent_t ready_event = nullptr;
    bool have_ready_event =
        record_ready_event_on_device_noexcept(device, stream, ready_event);
    std::vector<ReusableWorkspaceBuffer> pending_free;
    ReusableWorkspaceBuffer direct_free{};
    try {
      std::lock_guard<std::mutex> lock(mu_);
      auto& state = state_for_device_locked(device);
      if (have_ready_event) {
        try {
          const std::size_t free_count_after_return = state.free_list.size() + 1;
          state.free_list.reserve(free_count_after_return);
          pending_free.reserve(free_count_after_return);
        } catch (...) {
          destroy_event_on_device_noexcept(device, ready_event);
          have_ready_event = false;
        }
      }
      state.live_buffers.erase(buf.ptr);
      state.checked_out_bytes = (state.checked_out_bytes >= buf.bytes)
                                    ? (state.checked_out_bytes - buf.bytes)
                                    : 0;
      state.checked_out_buffer_count =
          (state.checked_out_buffer_count > 0) ? (state.checked_out_buffer_count - 1) : 0;
      if (have_ready_event) {
        state.free_list.push_back(ReusableWorkspaceBuffer{buf, device, ready_event});
        ready_event = nullptr;
        state.cached_bytes += buf.bytes;
        state.peak_cached_bytes = std::max(state.peak_cached_bytes, state.cached_bytes);
        refresh_dynamic_limit_for_release_locked(state, device, buf.bytes);
        trim_state_to_limit_locked(state, device, pending_free);
      } else {
        direct_free = ReusableWorkspaceBuffer{buf, device, nullptr};
      }
      buf.ptr = nullptr;
      buf.bytes = 0;
    } catch (...) {
      destroy_event_on_device_noexcept(device, ready_event);
      synchronize_stream_on_device_noexcept(device, stream);
      free_entry_noexcept(ReusableWorkspaceBuffer{buf, device});
      buf.ptr = nullptr;
      buf.bytes = 0;
      return;
    }

    if (direct_free.buf.ptr != nullptr) {
      synchronize_stream_on_device_noexcept(device, stream);
      free_entry_noexcept(direct_free);
    }
    free_entries(pending_free);
  }

  bool recycle(DeviceBuffer& buf, cudaStream_t stream) {
    if (buf.ptr == nullptr) {
      return false;
    }

    cudaEvent_t ready_event = nullptr;
    bool have_ready_event = false;
    std::vector<ReusableWorkspaceBuffer> pending_free;
    ReusableWorkspaceBuffer direct_free{};
    int device = -1;
    try {
      std::lock_guard<std::mutex> lock(mu_);
      auto* state = find_state_for_live_buffer_locked(buf.ptr, &device);
      if (state == nullptr) {
        destroy_event_noexcept(ready_event);
        return false;
      }
      auto it = state->live_buffers.find(buf.ptr);
      if (it == state->live_buffers.end()) {
        return false;
      }
      const ReusableWorkspaceBuffer entry = it->second;
      have_ready_event =
          record_ready_event_on_device_noexcept(device, stream, ready_event);
      if (have_ready_event) {
        try {
          const std::size_t free_count_after_return = state->free_list.size() + 1;
          state->free_list.reserve(free_count_after_return);
          pending_free.reserve(free_count_after_return);
        } catch (...) {
          destroy_event_on_device_noexcept(device, ready_event);
          have_ready_event = false;
        }
      }
      state->live_buffers.erase(it);
      state->checked_out_bytes = (state->checked_out_bytes >= entry.buf.bytes)
                                     ? (state->checked_out_bytes - entry.buf.bytes)
                                     : 0;
      state->checked_out_buffer_count =
          (state->checked_out_buffer_count > 0) ? (state->checked_out_buffer_count - 1) : 0;
      if (have_ready_event) {
        ReusableWorkspaceBuffer returned = entry;
        returned.ready_event = ready_event;
        state->free_list.push_back(returned);
        ready_event = nullptr;
        state->cached_bytes += entry.buf.bytes;
        state->peak_cached_bytes = std::max(state->peak_cached_bytes, state->cached_bytes);
        refresh_dynamic_limit_for_release_locked(*state, device, entry.buf.bytes);
        trim_state_to_limit_locked(*state, device, pending_free);
      } else {
        direct_free = entry;
        direct_free.ready_event = nullptr;
      }
      buf.ptr = nullptr;
      buf.bytes = 0;
    } catch (...) {
      destroy_event_on_device_noexcept(device, ready_event);
      return false;
    }

    if (direct_free.buf.ptr != nullptr) {
      synchronize_stream_on_device_noexcept(device, stream);
      free_entry_noexcept(direct_free);
    }
    free_entries(pending_free);
    return true;
  }

  std::size_t capacity(int device, const void* ptr, std::size_t fallback) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto state = devices_.find(device);
    if (state == devices_.end()) return fallback;
    const auto allocation = state->second.live_buffers.find(const_cast<void*>(ptr));
    return allocation == state->second.live_buffers.end() ? fallback : allocation->second.buf.bytes;
  }

  DeviceBuffer detach(DeviceBuffer buffer, int device) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto state = devices_.find(device);
    if (state == devices_.end()) return buffer;
    auto& entry = state->second;
    const auto found = entry.live_buffers.find(buffer.ptr);
    if (found == entry.live_buffers.end()) return buffer;
    buffer = found->second.buf;
    entry.checked_out_bytes -= buffer.bytes;
    --entry.checked_out_buffer_count;
    entry.live_buffers.erase(found);
    return buffer;
  }

  WorkspaceReusePoolStats stats(int device) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (device >= 0) {
      auto it = devices_.find(device);
      if (it == devices_.end()) {
        return WorkspaceReusePoolStats{};
      }
      return snapshot_locked(it->second);
    }

    WorkspaceReusePoolStats out;
    for (const auto& [_, state] : devices_) {
      const auto one = snapshot_locked(state);
      out.cached_bytes += one.cached_bytes;
      out.live_bytes += one.live_bytes;
      out.peak_cached_bytes += one.peak_cached_bytes;
      out.peak_live_bytes += one.peak_live_bytes;
      out.cached_buffer_count += one.cached_buffer_count;
      out.live_buffer_count += one.live_buffer_count;
      out.acquire_count += one.acquire_count;
      out.reuse_hit_count += one.reuse_hit_count;
      out.evict_count += one.evict_count;
      out.evicted_bytes += one.evicted_bytes;
      out.static_soft_limit_bytes += one.static_soft_limit_bytes;
      out.soft_limit_bytes += one.soft_limit_bytes;
      out.cached_free_mem_bytes += one.cached_free_mem_bytes;
      out.limit_refresh_count += one.limit_refresh_count;
    }
    return out;
  }

  void trim(int device) {
    std::vector<ReusableWorkspaceBuffer> pending_free;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (device >= 0) {
        auto it = devices_.find(device);
        if (it != devices_.end()) {
          flush_free_list_locked(it->second, pending_free);
        }
      } else {
        for (auto& [_, state] : devices_) {
          flush_free_list_locked(state, pending_free);
        }
      }
    }
    free_entries(pending_free);
  }

  void trim_for_allocation(int device, std::size_t required_free_bytes) {
    if (required_free_bytes == 0) {
      return;
    }
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
      cudaGetLastError();
      return;
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (!query_device_memory_info_noexcept(device, free_bytes, total_bytes) ||
        free_bytes >= required_free_bytes) {
      return;
    }
    static_cast<void>(total_bytes);
    const std::size_t bytes_needed = required_free_bytes - free_bytes;

    std::vector<ReusableWorkspaceBuffer> pending_free;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = devices_.find(device);
      if (it == devices_.end()) {
        return;
      }
      auto& state = it->second;
      std::size_t selected_bytes = 0;
      while (selected_bytes < bytes_needed && !state.free_list.empty()) {
        std::size_t victim_index =
            find_largest_ready_free_buffer_index(state, device);
        if (victim_index == state.free_list.size()) {
          victim_index = find_largest_free_buffer_index(state);
        }
        if (victim_index == state.free_list.size()) {
          break;
        }
        ReusableWorkspaceBuffer victim = state.free_list[victim_index];
        pending_free.push_back(victim);
        state.free_list.erase(
            state.free_list.begin() +
            static_cast<std::ptrdiff_t>(victim_index));
        state.cached_bytes =
            (state.cached_bytes >= victim.buf.bytes)
                ? (state.cached_bytes - victim.buf.bytes)
                : 0;
        const std::size_t remaining = bytes_needed - selected_bytes;
        selected_bytes =
            (victim.buf.bytes >= remaining)
                ? bytes_needed
                : selected_bytes + victim.buf.bytes;
        state.evict_count += 1;
        state.evicted_bytes += victim.buf.bytes;
      }
    }
    free_entries(pending_free);
  }

 private:
  static WorkspaceReusePoolStats snapshot_locked(const DeviceWorkspaceState& state) {
    WorkspaceReusePoolStats out;
    out.cached_bytes = state.cached_bytes;
    out.live_bytes = state.checked_out_bytes;
    out.peak_cached_bytes = state.peak_cached_bytes;
    out.peak_live_bytes = state.peak_checked_out_bytes;
    out.cached_buffer_count = state.free_list.size();
    out.live_buffer_count = state.checked_out_buffer_count;
    out.acquire_count = state.acquire_count;
    out.reuse_hit_count = state.reuse_hit_count;
    out.evict_count = state.evict_count;
    out.evicted_bytes = state.evicted_bytes;
    out.static_soft_limit_bytes = state.static_soft_limit_bytes;
    out.soft_limit_bytes = state.soft_limit_bytes;
    out.cached_free_mem_bytes = state.cached_free_mem_bytes;
    out.limit_refresh_count = state.limit_refresh_count;
    return out;
  }

  static void flush_free_list_locked(
      DeviceWorkspaceState& state,
      std::vector<ReusableWorkspaceBuffer>& pending_free) {
    for (auto& entry : state.free_list) {
      if (entry.buf.ptr == nullptr) {
        continue;
      }
      pending_free.push_back(entry);
    }
    state.free_list.clear();
    state.cached_bytes = 0;
  }

  static std::size_t find_largest_ready_free_buffer_index(
      const DeviceWorkspaceState& state,
      int device) {
    std::size_t best = state.free_list.size();
    std::size_t best_bytes = 0;
    for (std::size_t i = 0; i < state.free_list.size(); ++i) {
      const auto& entry = state.free_list[i];
      if (entry.buf.ptr == nullptr) {
        continue;
      }
      if (!event_ready_on_device_noexcept(device, entry.ready_event)) {
        continue;
      }
      if (best == state.free_list.size() || entry.buf.bytes > best_bytes) {
        best = i;
        best_bytes = entry.buf.bytes;
      }
    }
    return best;
  }

  static std::size_t find_largest_free_buffer_index(
      const DeviceWorkspaceState& state) {
    std::size_t best = state.free_list.size();
    std::size_t best_bytes = 0;
    for (std::size_t i = 0; i < state.free_list.size(); ++i) {
      const auto& entry = state.free_list[i];
      if (entry.buf.ptr != nullptr &&
          (best == state.free_list.size() || entry.buf.bytes > best_bytes)) {
        best = i;
        best_bytes = entry.buf.bytes;
      }
    }
    return best;
  }

  static void trim_state_to_limit_locked(
      DeviceWorkspaceState& state,
      int device,
      std::vector<ReusableWorkspaceBuffer>& pending_free) {
    while (state.cached_bytes > state.soft_limit_bytes && !state.free_list.empty()) {
      const std::size_t victim_index = find_largest_ready_free_buffer_index(state, device);
      if (victim_index == state.free_list.size()) {
        break;
      }
      auto victim = state.free_list[victim_index];
      pending_free.push_back(victim);
      state.free_list.erase(state.free_list.begin() + static_cast<std::ptrdiff_t>(victim_index));
      state.cached_bytes = (state.cached_bytes >= victim.buf.bytes)
                               ? (state.cached_bytes - victim.buf.bytes)
                               : 0;
      state.evict_count += 1;
      state.evicted_bytes += victim.buf.bytes;
    }
  }

  static void refresh_dynamic_limit_for_release_locked(
      DeviceWorkspaceState& state,
      int device,
      std::size_t returned_bytes) noexcept {
    state.releases_since_limit_refresh += 1;
    const bool should_refresh =
        state.soft_limit_bytes == 0 ||
        state.releases_since_limit_refresh >= kWorkspaceReuseFreeMemRefreshReleaseCount ||
        returned_bytes >= kWorkspaceReuseFreeMemRefreshLargeBufferBytes;
    if (!should_refresh) {
      return;
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (!query_device_memory_info_noexcept(device, free_bytes, total_bytes)) {
      return;
    }
    if (state.static_soft_limit_bytes == 0) {
      state.total_mem_bytes = total_bytes;
      state.static_soft_limit_bytes = clamp_workspace_static_limit_bytes(total_bytes);
    }
    state.cached_free_mem_bytes = free_bytes;
    state.soft_limit_bytes =
        dynamic_workspace_soft_limit_bytes(state.static_soft_limit_bytes, free_bytes);
    state.limit_refresh_count += 1;
    state.releases_since_limit_refresh = 0;
  }

  DeviceWorkspaceState* find_state_for_live_buffer_locked(void* ptr, int* device_out) {
    for (auto& [device, state] : devices_) {
      if (state.live_buffers.find(ptr) != state.live_buffers.end()) {
        if (device_out != nullptr) {
          *device_out = device;
        }
        return &state;
      }
    }
    return nullptr;
  }

  static void free_entries(const std::vector<ReusableWorkspaceBuffer>& entries) {
    for (const auto& entry : entries) {
      free_entry_noexcept(entry);
    }
  }

  mutable std::mutex mu_;
  std::unordered_map<int, DeviceWorkspaceState> devices_;
};

WorkspaceBufferPool g_workspace_buffer_pool;

} // namespace

DeviceBuffer acquire_workspace_reuse_buffer(
    int device,
    std::size_t min_bytes,
    cudaStream_t stream,
    bool stream_ordered_miss,
    std::size_t max_bytes) {
  return g_workspace_buffer_pool.acquire(device, min_bytes, stream, stream_ordered_miss, max_bytes);
}

void register_workspace_reuse_buffer(const DeviceBuffer& buf, int device) {
  g_workspace_buffer_pool.register_live(buf, device);
}

void release_workspace_reuse_buffer(
    DeviceBuffer& buf,
    int device,
    cudaStream_t stream) noexcept {
  g_workspace_buffer_pool.release_owned(buf, device, stream);
}

bool try_release_workspace_reuse_buffer(DeviceBuffer& buf, cudaStream_t stream) noexcept {
  return g_workspace_buffer_pool.recycle(buf, stream);
}

std::size_t workspace_allocation_capacity(int device, const void* ptr, std::size_t fallback) {
  return g_workspace_buffer_pool.capacity(device, ptr, fallback);
}

DeviceBuffer detach_workspace_reuse_buffer(DeviceBuffer buffer, int device) {
  return g_workspace_buffer_pool.detach(buffer, device);
}

WorkspaceReusePoolStats get_workspace_reuse_pool_stats(int device) {
  return g_workspace_buffer_pool.stats(device);
}

void trim_workspace_reuse_pool(int device) {
  g_workspace_buffer_pool.trim(device);
}

void trim_workspace_reuse_pool_for_allocation(
    int device,
    std::size_t required_free_bytes) {
  g_workspace_buffer_pool.trim_for_allocation(
      device,
      required_free_bytes);
}

void shutdown_workspace_reuse_pool() {
  g_workspace_buffer_pool.shutdown();
}

} // namespace bftc::common
