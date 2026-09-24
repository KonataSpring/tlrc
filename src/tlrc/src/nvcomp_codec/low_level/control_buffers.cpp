#include "nvcomp_codec/low_level/control_buffers.h"
#include "nvcomp_codec/low_level/utils.h"
#include "common/host_memory.h"
#include <algorithm>
#include <mutex>
#include <vector>

namespace tlrc::nvcomp_codec::low_level {
namespace {
constexpr std::size_t kCachedPinnedBytes = 8 * 1024 * 1024;
constexpr std::size_t kCachedPinnedCount = 32;
struct PinnedEntry { void* ptr; std::size_t bytes; cudaEvent_t ready; int device; bool pending = false; };
struct Pool {
  std::mutex mutex;
  std::vector<PinnedEntry> entries;
  std::size_t bytes = 0;
};
// CUDA teardown is explicit; process exit must not call a destroyed context.
Pool& pool() { static auto* instance = new Pool; return *instance; }
void free_entry(PinnedEntry e) noexcept {
  common::ScopedDeviceNoThrow guard(e.device);
  if (!guard.ready()) return;
  if (e.pending && cudaEventSynchronize(e.ready) != cudaSuccess) {
    cudaGetLastError();
    return; // A context/fence failure cannot establish safe release.
  }
  cudaEventDestroy(e.ready);
  cudaFreeHost(e.ptr);
}
PinnedEntry acquire_host(std::size_t bytes, int gpu, bool reuse) {
  if (reuse) {
    auto& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    auto best = p.entries.end();
    for (auto it = p.entries.begin(); it != p.entries.end(); ++it) {
      if (it->device != gpu || it->bytes < bytes ||
          (best != p.entries.end() && it->bytes >= best->bytes)) continue;
      const auto status = it->pending ? cudaEventQuery(it->ready) : cudaSuccess;
      if (status == cudaSuccess) best = it;
      else if (status != cudaErrorNotReady) common::check_cuda(status, "query pinned control readiness");
    }
    if (best != p.entries.end()) {
      const auto result = *best;
      p.bytes -= result.bytes;
      p.entries.erase(best);
      return result;
    }
  }
  common::require_host_memory(bytes, "codec pinned control allocation");
  PinnedEntry out{nullptr, bytes, nullptr, gpu};
  common::check_cuda(cudaMallocHost(&out.ptr, bytes), "allocate pinned codec controls");
  try {
    common::check_cuda(cudaEventCreateWithFlags(&out.ready, cudaEventDisableTiming), "create codec control fence");
  } catch (...) { cudaFreeHost(out.ptr); throw; }
  return out;
}
}

ControlLayout::ControlLayout(std::size_t chunks) : count(chunks) {
  const auto pointers = common::checked_mul(chunks, sizeof(void*), "codec control pointers");
  const auto sizes = common::checked_mul(chunks, sizeof(std::size_t), "codec control sizes");
  input_sizes = pointers;
  output_ptrs = common::checked_add(input_sizes, sizes, "codec control layout");
  output_sizes = common::checked_add(output_ptrs, pointers, "codec control layout");
  statuses = common::checked_add(output_sizes, sizes, "codec control layout");
  host_bytes = common::checked_add(statuses, common::checked_mul(chunks, sizeof(nvcompStatus_t),
                                  "codec control statuses"), "codec control host bytes");
  actual_sizes = align_up(host_bytes, alignof(std::size_t));
  device_bytes = common::checked_add(actual_sizes, sizes, "codec control device bytes");
}

ControlBuffers::~ControlBuffers() { release_host(); }
void ControlBuffers::release_host() noexcept {
  if (!host_) return;
  PinnedEntry entry{host_, host_capacity_, ready_, gpu_, host_in_flight_};
  host_ = nullptr; host_capacity_ = 0; ready_ = nullptr;
  host_in_flight_ = false;
  common::ScopedDeviceNoThrow guard(gpu_);
  if (!guard.ready()) return;
  if (!entry.pending || cudaEventRecord(entry.ready, stream_) == cudaSuccess) {
    if (reuse_ && entry.bytes <= kCachedPinnedBytes) {
      try {
        auto& p = pool();
        std::lock_guard<std::mutex> lock(p.mutex);
        if (p.entries.size() < kCachedPinnedCount && entry.bytes <= kCachedPinnedBytes - p.bytes) {
          p.entries.push_back(entry); p.bytes += entry.bytes; return;
        }
      } catch (...) {}
    }
    free_entry(entry);
  } else {
    cudaGetLastError();
    // A failed fence is not proof of readiness; drain before releasing storage.
    if (cudaStreamSynchronize(stream_) == cudaSuccess) {
      cudaEventDestroy(entry.ready); cudaFreeHost(entry.ptr);
    } else { cudaGetLastError(); } // Context failure: never recycle uncertain data.
  }
}

void ControlBuffers::ensure(std::size_t count, int gpu, cudaStream_t stream, bool reuse,
                            ScratchStats* stats) {
  const ControlLayout next(count);
  if (!count) return;
  if (host_ && (gpu_ != gpu || stream_ != stream || reuse_ != reuse))
    common::throw_invalid("codec control owner cannot change device, stream or reuse policy");
  gpu_ = gpu; stream_ = stream; reuse_ = reuse;
  if (host_capacity_ < next.host_bytes) {
    release_host();
    auto host = acquire_host(next.host_bytes, gpu, reuse);
    host_ = host.ptr; host_capacity_ = host.bytes; ready_ = host.ready;
  }
  if (device_.bytes < next.device_bytes) {
    auto replacement = reuse
        ? common::DeviceBufferOwner::make_reusable_stream_allocation(next.device_bytes, gpu, stream)
        : common::DeviceBufferOwner(next.device_bytes, stream, true);
    record_scratch_allocation(stats, replacement.bytes);
    record_scratch_free(stats, device_.bytes);
    device_ = std::move(replacement);
  }
  layout_ = next;
}
void ControlBuffers::retire_device() noexcept { device_.reset(); }
LowLevelHostDescriptorViews ControlBuffers::host_views() const {
  auto* base = static_cast<std::uint8_t*>(host_);
  return {reinterpret_cast<const void**>(base), reinterpret_cast<std::size_t*>(base + layout_.input_sizes),
          reinterpret_cast<void**>(base + layout_.output_ptrs), reinterpret_cast<std::size_t*>(base + layout_.output_sizes)};
}
std::size_t* ControlBuffers::host_output_sizes() const { return host_views().output_sizes; }
nvcompStatus_t* ControlBuffers::host_statuses() const {
  return reinterpret_cast<nvcompStatus_t*>(static_cast<std::uint8_t*>(host_) + layout_.statuses);
}
DeviceBuffer ControlBuffers::slice(std::size_t offset, std::size_t bytes) const {
  return {static_cast<std::uint8_t*>(device_.ptr) + offset, bytes};
}
DeviceBuffer ControlBuffers::input_ptrs() const { return slice(0, layout_.count * sizeof(void*)); }
DeviceBuffer ControlBuffers::input_sizes() const { return slice(layout_.input_sizes, layout_.count * sizeof(std::size_t)); }
DeviceBuffer ControlBuffers::output_ptrs() const { return slice(layout_.output_ptrs, layout_.count * sizeof(void*)); }
DeviceBuffer ControlBuffers::output_sizes() const { return slice(layout_.output_sizes, layout_.count * sizeof(std::size_t)); }
DeviceBuffer ControlBuffers::actual_sizes() const { return slice(layout_.actual_sizes, layout_.count * sizeof(std::size_t)); }
DeviceBuffer ControlBuffers::statuses() const { return slice(layout_.statuses, layout_.count * sizeof(nvcompStatus_t)); }
void ControlBuffers::upload_compress() {
  host_in_flight_ = true;
  common::check_cuda(cudaMemcpyAsync(device_.ptr, host_, layout_.output_sizes, cudaMemcpyHostToDevice, stream_),
                     "upload codec compression controls");
}
void ControlBuffers::download_compress() {
  host_in_flight_ = true;
  common::check_cuda(cudaMemcpyAsync(host_output_sizes(), output_sizes().ptr,
      layout_.host_bytes - layout_.output_sizes, cudaMemcpyDeviceToHost, stream_), "download codec sizes and statuses");
}
void ControlBuffers::upload_decompress() {
  host_in_flight_ = true;
  std::fill_n(host_statuses(), layout_.count, nvcompErrorCannotDecompress);
  common::check_cuda(cudaMemcpyAsync(device_.ptr, host_, layout_.host_bytes, cudaMemcpyHostToDevice, stream_),
                     "upload codec decompression controls and failure statuses");
}
void ControlBuffers::download_statuses() {
  host_in_flight_ = true;
  common::check_cuda(cudaMemcpyAsync(host_statuses(), statuses().ptr, statuses().bytes,
                                    cudaMemcpyDeviceToHost, stream_), "download codec statuses");
}
void shutdown_control_buffer_pool() {
  std::vector<PinnedEntry> entries;
  { auto& p = pool(); std::lock_guard<std::mutex> lock(p.mutex); entries.swap(p.entries); p.bytes = 0; }
  for (auto e : entries) free_entry(e);
}
ControlPoolStats control_buffer_pool_stats() {
  auto& p = pool(); std::lock_guard<std::mutex> lock(p.mutex);
  return {p.bytes, p.entries.size()};
}
}  // namespace tlrc::nvcomp_codec::low_level
