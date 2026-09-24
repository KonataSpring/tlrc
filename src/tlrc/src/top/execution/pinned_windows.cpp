#include "top/execution/pinned_windows.h"
#include "common/cuda_utils.h"
#include <array>
#include <mutex>
#include <utility>

namespace tlrc::top::execution {
namespace {
struct Entry { OwnedBuffer buffer; int device = -1; };
struct WindowCache {
  std::mutex mutex;
  std::array<Entry, 2> entries{};
  std::size_t bytes = 0;
  std::size_t window_bytes = 0, limit_bytes = 0;
  int device = -1;
  std::uint64_t generation = 0;
  // OwnedBuffer is a value descriptor: no CUDA calls during static teardown.
};
WindowCache& cache() { static WindowCache value; return value; }
void free_entries(std::array<Entry, 2>& entries) noexcept {
  for (auto& entry : entries) {
    common::ScopedDeviceNoThrow device(entry.device);
    free_owned_buffer(entry.buffer);
  }
}
}

std::uint64_t configure_pinned_input_windows(std::size_t window_bytes) {
  if (!window_bytes) common::throw_invalid("pinned window size must be nonzero");
  const auto limit = common::checked_mul(window_bytes, std::size_t{2}, "pinned window cache limit");
  int device = -1;
  common::check_cuda(cudaGetDevice(&device), "query pinned-window device");
  auto& state = cache();
  std::array<Entry, 2> stale;
  std::uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.window_bytes != window_bytes || state.device != device) {
      stale.swap(state.entries);
      state.bytes = 0;
      state.window_bytes = window_bytes;
      state.limit_bytes = limit;
      state.device = device;
      ++state.generation;
    }
    generation = state.generation;
  }
  free_entries(stale);
  return generation;
}

OwnedBuffer take_pinned_input_window(std::size_t bytes, std::uint64_t generation) {
  auto& state = cache();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (generation != state.generation || bytes != state.window_bytes) return {};
  for (auto& entry : state.entries) {
    if (!entry.buffer.ptr) continue;
    state.bytes -= bytes;
    return std::exchange(entry.buffer, OwnedBuffer{});
  }
  return {};
}

void cache_pinned_input_window(OwnedBuffer& buffer, std::uint64_t generation) noexcept {
  if (!buffer.ptr) return;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) { cudaGetLastError(); return; }
  auto& state = cache();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (generation != state.generation || device != state.device ||
      buffer.bytes != state.window_bytes || buffer.bytes > state.limit_bytes - state.bytes) return;
  for (auto& entry : state.entries) {
    if (entry.buffer.ptr) continue;
    state.bytes += buffer.bytes;
    entry.device = device;
    entry.buffer = std::exchange(buffer, OwnedBuffer{});
    return;
  }
}

void shutdown_pinned_input_windows() {
  std::array<Entry, 2> entries;
  {
    auto& state = cache();
    std::lock_guard<std::mutex> lock(state.mutex);
    entries.swap(state.entries);
    state.bytes = 0;
    state.window_bytes = state.limit_bytes = 0;
    state.device = -1;
    ++state.generation;
  }
  free_entries(entries);
}

std::size_t cached_pinned_input_window_bytes() {
  auto& state = cache();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.bytes;
}
}  // namespace tlrc::top::execution
