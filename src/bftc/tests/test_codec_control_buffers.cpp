#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/low_level/control_buffers.h"
#include <atomic>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace bftc;
namespace ll = bftc::nvcomp_codec::low_level;
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
void CUDART_CB gate(void* p) {
  auto* released = static_cast<std::atomic<bool>*>(p);
  while (!released->load(std::memory_order_acquire)) std::this_thread::yield();
}
void transfers() {
  common::StreamHandle stream(nullptr, false);
  for (bool reuse : {false, true}) {
    ll::ControlBuffers controls;
    for (std::size_t n : {1u, 7u, 3u, 64u, 1u}) {
      controls.ensure(n, 0, stream.stream, reuse, nullptr);
      auto host = controls.host_views();
      for (std::size_t i = 0; i < n; ++i) {
        host.input_ptrs[i] = nullptr;
        host.input_sizes[i] = i + 10;
        host.output_ptrs[i] = nullptr;
        host.output_sizes[i] = i + 100;
      }
      controls.upload_decompress();
      std::vector<nvcompStatus_t> statuses(n);
      common::check_cuda(cudaMemcpyAsync(statuses.data(), controls.statuses().ptr,
          n*sizeof(nvcompStatus_t), cudaMemcpyDeviceToHost, stream.stream), "read initialized status");
      common::check_cuda(cudaStreamSynchronize(stream.stream), "uploaded descriptors");
      for (auto status : statuses) require(status == nvcompErrorCannotDecompress, "missing failure initialization");
      std::fill(statuses.begin(), statuses.end(), nvcompSuccess);
      statuses.back() = nvcompErrorCannotDecompress;
      common::check_cuda(cudaMemcpyAsync(controls.statuses().ptr, statuses.data(),
          n*sizeof(nvcompStatus_t), cudaMemcpyHostToDevice, stream.stream), "write statuses");
      std::fill_n(host.output_sizes, n, 0);
      controls.download_compress();
      common::check_cuda(cudaStreamSynchronize(stream.stream), "download combined result");
      for (std::size_t i = 0; i < n; ++i) {
        require(host.output_sizes[i] == i+100, "size array layout");
        require(controls.host_statuses()[i] == statuses[i], "status array layout");
      }
      const ll::ControlLayout layout(n);
      require(layout.actual_sizes % alignof(std::size_t) == 0, "unaligned odd-count actual sizes");
      require(controls.device_capacity() >= layout.device_bytes, "physical capacity too small");
    }
  }
}
void reuse_fence() {
  shutdown_workspace_pool();
  common::StreamHandle a(nullptr, false), b(nullptr, false);
  auto first = std::make_unique<ll::ControlBuffers>();
  first->ensure(3, 0, a.stream, true, nullptr);
  void* original = first->host_views().input_ptrs;
  // Prepare another slab before blocking a stream: cudaMallocHost itself may
  // synchronize CUDA work, which would deadlock a synthetic blocked callback.
  { ll::ControlBuffers spare; spare.ensure(3, 0, b.stream, true, nullptr); }
  common::check_cuda(cudaStreamSynchronize(b.stream), "prepare spare pinned slab");
  std::atomic<bool> released{false};
  // Always unblock the host function on exceptional paths before stream teardown.
  struct Release {
    std::atomic<bool>& flag;
    cudaStream_t stream;
    ~Release() { flag.store(true); cudaStreamSynchronize(stream); }
  } release{released, a.stream};
  common::check_cuda(cudaLaunchHostFunc(a.stream, gate, &released), "delay control fence");
  auto views = first->host_views();
  for (std::size_t i=0; i<3; ++i) {
    views.input_ptrs[i] = views.output_ptrs[i] = nullptr;
    views.input_sizes[i] = views.output_sizes[i] = 0;
  }
  first->upload_decompress();
  first.reset();
  ll::ControlBuffers second;
  try {
    second.ensure(3, 0, b.stream, true, nullptr);
    require(second.host_views().input_ptrs != original, "reused a host slab while DMA may still read it");
    released.store(true);
    common::check_cuda(cudaStreamSynchronize(a.stream), "complete delayed fence");
    ll::ControlBuffers third;
    third.ensure(3, 0, b.stream, true, nullptr);
    require(third.host_views().input_ptrs == original, "ready slab was not reused across streams");
  } catch (...) { released.store(true); throw; }
}
void bounded_cache() {
  shutdown_workspace_pool();
  common::StreamHandle stream(nullptr, false);
  {
    std::vector<std::unique_ptr<ll::ControlBuffers>> owners;
    for (int i=0; i<40; ++i) {
      auto p = std::make_unique<ll::ControlBuffers>();
      p->ensure(8192, 0, stream.stream, true, nullptr);
      owners.push_back(std::move(p));
    }
  }
  const auto stats = ll::control_buffer_pool_stats();
  require(stats.cached_bytes <= 8*1024*1024 && stats.cached_count <= 32, "unbounded pinned control cache");
  shutdown_workspace_pool();
  require(ll::control_buffer_pool_stats().cached_count == 0, "shutdown retained pinned controls");
}
int main() {
  try {
    bool rejected=false;
    try { ll::ControlLayout bad(std::numeric_limits<std::size_t>::max()); }
    catch (const std::exception&) { rejected=true; }
    require(rejected, "layout overflow accepted");
    transfers(); reuse_fence(); bounded_cache();
    std::cout << "control layout, resize, non-reuse, cross-stream fence, bounded cache and shutdown passed\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
