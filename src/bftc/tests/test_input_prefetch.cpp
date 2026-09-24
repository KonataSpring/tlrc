#include "top/execution/input_prefetch.h"
#include "top/execution/pinned_windows.h"
#include "top/execution/batch_arena.h"
#include "common/memory.h"
#include "top/planner/input_staging_layout.h"
#include "bftc/split_merge.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include <atomic>
#include <algorithm>
#include <iostream>
#include <thread>
#include <vector>

using namespace bftc;
namespace ex = bftc::top::execution;
std::size_t injected_pin_failures = 0;
extern "C" cudaError_t __real_cudaMallocHost(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMallocHost(void** ptr, std::size_t bytes) {
  if (!injected_pin_failures && bytes == 8 * 1024 * 1024) {
    ++injected_pin_failures;
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return __real_cudaMallocHost(ptr, bytes);
}
void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void CUDART_CB hold_compute(void* user) {
  auto& release = *static_cast<std::atomic<bool>*>(user);
  while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
}
void check_window_layout() {
  namespace pl = top::planner;
  auto windows = pl::plan_input_windows({24 * 1024, 24 * 1024, 24 * 1024}, 64 * 1024);
  check(windows.size() == 2 && windows[0].bytes == 48 * 1024 && windows[1].bytes == 24 * 1024,
        "small tensors are not cut to fill a window");
  windows = pl::plan_input_windows({0, 137, 137, 1024, 1300, 137}, 1024);
  check(windows.size() == 5 && windows[0].bytes == 393 && windows[1].bytes == 1024 &&
        windows[2].bytes == 1024 && windows[3].bytes == 276 && windows[4].bytes == 137,
        "empty, exact, large-tail and alignment boundaries");
  check(windows[0].pieces[1].window_offset == 256 && windows[3].pieces[0].source_offset == 1024,
        "window source and destination offsets are explicit");
}
void check_split_slot() {
  common::StreamHandle compute(nullptr, false);
  ex::MemoryBudget memory(0);
  ex::InputPrefetch prefetch(true, compute.stream, 1024 * 1024, 1);
  std::vector<std::uint32_t> a(65537, 0x7fa51234), b(a.size(), 0x76543210), actual(a.size());
  const auto layout = make_tensor_layout({static_cast<std::int64_t>(a.size())}, {1}, 0);
  const auto encoding = split_encoding_for_precision(TensorPrecision::FP32);
  common::DeviceBufferOwner exp(encoding.exp_bytes(a.size())), sm(encoding.sm_bytes(a.size()));
  common::DeviceBufferOwner restored(a.size() * 4);
  std::atomic<bool> allow_split{false}, allow_codec{false};
  auto first = prefetch.stage({{0, a.data(), a.size() * 4, true}}, memory, false);
  auto* address = first->bases.at(0);
  first->consume(compute.stream);
  // Resolve CUDA lazy module loading before the deliberately blocked stream;
  // module initialization may synchronize and is not the dependency under test.
  split_tensor_cuda(address, static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                    TensorPrecision::FP32, layout, compute.stream);
  merge_tensor_cuda(static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                    restored.ptr, TensorPrecision::FP32, layout, compute.stream);
  common::check_cuda(cudaStreamSynchronize(compute.stream), "initialize test split kernels");
  std::unique_ptr<ex::StagedInputs> second;
  try {
    common::check_cuda(cudaLaunchHostFunc(compute.stream, hold_compute, &allow_split), "hold before split");
    split_tensor_cuda(address, static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                      TensorPrecision::FP32, layout, compute.stream);
    first->mark_consumed(compute.stream);
    common::check_cuda(cudaLaunchHostFunc(compute.stream, hold_compute, &allow_codec), "hold after split");
    second = prefetch.stage({{1, b.data(), b.size() * 4, true}}, memory, false);
    check(second->bases.at(1) == address, "split reuses the identical physical input slot");
    check(cudaEventQuery(second->ready) == cudaErrorNotReady, "overwrite waits for split input consumption");
    allow_split.store(true, std::memory_order_release);
    common::check_cuda(cudaEventSynchronize(second->ready), "B transfer overlaps held A codec");
    check(!allow_codec.load(), "B must not wait for the A codec phase");
  } catch (...) {
    allow_split.store(true); allow_codec.store(true);
    cudaStreamSynchronize(compute.stream);
    throw;
  }
  allow_codec.store(true, std::memory_order_release);
  merge_tensor_cuda(static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                    restored.ptr, TensorPrecision::FP32, layout, compute.stream);
  second->consume(compute.stream);
  common::check_cuda(cudaStreamSynchronize(compute.stream), "complete single-slot test");
  common::check_cuda(cudaMemcpy(actual.data(), restored.ptr, a.size() * 4, cudaMemcpyDeviceToHost), "read A fields");
  check(actual == a, "A fields survive overwrite of its original input");
  second->mark_consumed(compute.stream);
  for (int generation = 0; generation < 4; ++generation) {
    auto next = prefetch.stage({{2, a.data(), a.size() * 4, true}}, memory, false);
    check(next->bases.at(2) == address, "later generations keep the same slot");
    next->consume(compute.stream);
    next->mark_consumed(compute.stream);
  }
  prefetch.retire_slots(memory, compute.stream);
  common::check_cuda(cudaStreamSynchronize(compute.stream), "retire reused slot");
  memory.collect();
  check(memory.bytes() == 0 && prefetch.slot_reuses == 5, "single slot physically retired once");
  prefetch.complete();
}
void check_decode_slot() {
  namespace nc = nvcomp_codec;
  common::StreamHandle compute(nullptr, false);
  ex::MemoryBudget memory(0);
  ex::InputPrefetch prefetch(true, compute.stream, 1024 * 1024, 1);
  std::vector<std::uint32_t> expected(65537), actual(expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = 0x7f800001u + i * 1664525u;
  const auto layout = make_contiguous_layout(expected.size());
  const auto encoding = split_encoding_for_precision(TensorPrecision::FP32);
  common::DeviceBufferOwner original(expected.size() * 4), restored(expected.size() * 4);
  common::DeviceBufferOwner exp(encoding.exp_bytes(expected.size())), sm(encoding.sm_bytes(expected.size()));
  common::check_cuda(cudaMemcpy(original.ptr, expected.data(), original.bytes, cudaMemcpyHostToDevice), "decode test input");
  split_tensor_cuda(original.ptr, static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                    TensorPrecision::FP32, layout, compute.stream);
  nc::BatchedCodecOptions options;
  options.aggregate_compressed_outputs = 1;
  auto encoded = nc::compress_device_buffers_batched_with_oom_retry(
      {{static_cast<std::uint8_t*>(exp.ptr), exp.bytes}, {static_cast<std::uint8_t*>(sm.ptr), sm.bytes}},
      options, compute.stream, nullptr);
  nc::BatchedCompressedBufferCleanupGuard encoded_owner(encoded.compressed, compute.stream);
  std::vector<std::uint8_t> host_exp(encoded.compressed.compressed_bytes.at(0));
  std::vector<std::uint8_t> host_sm(encoded.compressed.compressed_bytes.at(1));
  common::check_cuda(cudaMemcpy(host_exp.data(), encoded.compressed.device_chunks[0].ptr, host_exp.size(),
                                cudaMemcpyDeviceToHost), "encoded EXP to host");
  common::check_cuda(cudaMemcpy(host_sm.data(), encoded.compressed.device_chunks[1].ptr, host_sm.size(),
                                cudaMemcpyDeviceToHost), "encoded SM to host");
  auto first = prefetch.stage({{0, host_exp.data(), host_exp.size(), true},
                               {1, host_sm.data(), host_sm.size(), true}}, memory, false);
  const auto* address = first->bases.at(0);
  first->consume(compute.stream);
  common::check_cuda(cudaMemsetAsync(exp.ptr, 0, exp.bytes, compute.stream), "poison EXP decode output");
  common::check_cuda(cudaMemsetAsync(sm.ptr, 0, sm.bytes, compute.stream), "poison SM decode output");
  auto borrowed = encoded.compressed;
  borrowed.owned_device_allocations.clear();
  borrowed.device_chunks[0].ptr = const_cast<std::uint8_t*>(first->bases.at(0));
  borrowed.device_chunks[1].ptr = const_cast<std::uint8_t*>(first->bases.at(1));
  auto pending = nc::launch_decompress_device_buffers_batched(borrowed,
      {{static_cast<std::uint8_t*>(exp.ptr), exp.bytes}, {static_cast<std::uint8_t*>(sm.ptr), sm.bytes}},
      {exp.bytes, sm.bytes}, options, compute.stream);
  nc::finalize_decompress_device_buffers_batched(pending, compute.stream);
  first->mark_consumed(compute.stream);
  std::fill(host_exp.begin(), host_exp.end(), 0xa5);
  std::fill(host_sm.begin(), host_sm.end(), 0x37);
  std::atomic<bool> allow_merge{false};
  std::unique_ptr<ex::StagedInputs> next;
  try {
    common::check_cuda(cudaLaunchHostFunc(compute.stream, hold_compute, &allow_merge), "hold before merge");
    next = prefetch.stage({{2, host_exp.data(), host_exp.size(), true},
                           {3, host_sm.data(), host_sm.size(), true}}, memory, false);
    check(next->bases.at(2) == address, "successful decode permits identical input-slot reuse");
    common::check_cuda(cudaEventSynchronize(next->ready), "next input ready before A merge");
    check(!allow_merge.load(), "decode input reuse must not wait for merge or output copy");
  } catch (...) {
    allow_merge.store(true);
    cudaStreamSynchronize(compute.stream);
    throw;
  }
  allow_merge.store(true);
  merge_tensor_cuda(static_cast<std::uint8_t*>(exp.ptr), static_cast<std::uint8_t*>(sm.ptr),
                    restored.ptr, TensorPrecision::FP32, layout, compute.stream);
  next->consume(compute.stream);
  next->mark_consumed(compute.stream);
  prefetch.retire_slots(memory, compute.stream);
  common::check_cuda(cudaStreamSynchronize(compute.stream), "decode/merge completion");
  common::check_cuda(cudaMemcpy(actual.data(), restored.ptr, restored.bytes, cudaMemcpyDeviceToHost), "decoded bits");
  check(actual == expected, "decoded fields survive overwrite of their compressed input");
  prefetch.complete();
}
void check_partial_pinned_failure() {
  // Synchronous staging uses the caller stream, so readiness can be checked
  // without adding a production stream accessor or failure-injection option.
  common::StreamHandle compute(nullptr, false);
  ex::MemoryBudget memory(0);
  ex::InputPrefetch prefetch(false, compute.stream, 1024 * 1024);
  void* source = nullptr;
  common::check_cuda(cudaMallocHost(&source, 2 * 1024 * 1024), "pinned failure source");
  try {
    std::fill_n(static_cast<std::uint8_t*>(source), 2 * 1024 * 1024, 0x71);
    std::size_t callbacks = 0;
    bool failed = false;
    try {
      prefetch.stage({{0, source, 2 * 1024 * 1024, true}}, memory, false, [&] {
        if (++callbacks == 2) throw std::runtime_error("controlled partial upload failure");
      });
    } catch (const std::runtime_error&) { failed = true; }
    check(failed && prefetch.h2d_calls == 1, "failure follows exactly one submitted DMA");
    common::check_cuda(cudaStreamQuery(compute.stream), "failure drains partial input before return");
    auto retry = prefetch.stage({{0, source, 2 * 1024 * 1024, true}}, memory, false);
    retry->consume(compute.stream);
    std::vector<std::uint8_t> actual(2 * 1024 * 1024);
    common::check_cuda(cudaMemcpyAsync(actual.data(), retry->bases.at(0), actual.size(),
                                     cudaMemcpyDeviceToHost, compute.stream), "read retry");
    common::check_cuda(cudaStreamSynchronize(compute.stream), "retry ready");
    check(std::all_of(actual.begin(), actual.end(), [](auto byte) { return byte == 0x71; }),
          "retry retains complete pinned input");
    retry->mark_consumed(compute.stream);
    prefetch.retire_slots(memory, compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "failure slots retired");
    memory.collect();
    check(memory.bytes() == 0, "failure and retry retire allocations once");
    prefetch.complete();
  } catch (...) {
    prefetch.drain();
    cudaFreeHost(source);
    throw;
  }
  common::check_cuda(cudaFreeHost(source), "release pinned failure source");
}
void check_pinned_coalescing() {
  common::StreamHandle compute(nullptr, false);
  ex::MemoryBudget memory(0);
  ex::InputPrefetch prefetch(true, compute.stream, 1024 * 1024);
  void* source = nullptr;
  common::check_cuda(cudaMallocHost(&source, 512), "coalesced pinned source");
  try {
    auto* bytes = static_cast<std::uint8_t*>(source);
    for (std::size_t i = 0; i < 512; ++i) bytes[i] = static_cast<std::uint8_t>(i);
    auto staged = prefetch.stage({{0, source, 131, true, 0, 0, source, 8},
                                 {1, bytes + 136, 131, true, 136, 0, source, 8}}, memory, false);
    check(prefetch.h2d_calls == 1 && prefetch.h2d_bytes == 267,
          "adjacent registered fields share one DMA including their bounded gap");
    staged->consume(compute.stream);
    std::vector<std::uint8_t> actual(131);
    common::check_cuda(cudaMemcpyAsync(actual.data(), staged->bases.at(1), 131, cudaMemcpyDeviceToHost,
                                     compute.stream), "coalesced second field");
    common::check_cuda(cudaStreamSynchronize(compute.stream), "coalesced field ready");
    check(std::equal(actual.begin(), actual.end(), bytes + 136), "coalesced field displacement");
    staged->mark_consumed(compute.stream);
    prefetch.retire_slots(memory, compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "coalesced pinned retirement");
    prefetch.complete();
  } catch (...) {
    prefetch.drain();
    cudaFreeHost(source);
    throw;
  }
  common::check_cuda(cudaFreeHost(source), "release coalesced source");
}
void check_pooled_slot_capacity() {
  shutdown_workspace_pool();
  common::StreamHandle compute(nullptr, false);
  {
    common::DeviceBufferOwner seed(4096, 0, compute.stream, true);
  }
  common::check_cuda(cudaStreamSynchronize(compute.stream), "seed cached capacity");
  std::vector<std::uint8_t> source(137, 0x37);
  const void* previous = nullptr;
  const auto before = common::get_workspace_reuse_pool_stats(0);
  for (int iteration = 0; iteration < 2; ++iteration) {
    ex::MemoryBudget memory(0);
    ex::InputPrefetch prefetch(false, compute.stream, 1024, 1, true);
    auto staged = prefetch.stage({{0, source.data(), source.size(), true}}, memory, false);
    const auto admitted_bytes = top::planner::input_staging_bytes(source.size());
    check(staged->physical_capacity() == admitted_bytes, "oversized cached block cannot exceed slot admission");
    check(memory.bytes(ex::MemoryRole::STAGING) == admitted_bytes, "physical slot capacity is charged exactly once");
    check(prefetch.pinned_allocations == (iteration == 0 ? 2u : 0u),
          "completed pinned windows are reused across calls");
    if (previous) check(staged->bases.at(0) == previous, "subsequent operation reuses cached slot");
    previous = staged->bases.at(0);
    staged->consume(compute.stream);
    staged->mark_consumed(compute.stream);
    prefetch.retire_slots(memory, compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "pooled input completion");
    memory.collect();
    check(memory.bytes() == 0, "completed cache return retires operation charge");
    BatchPlannerReport report;
    prefetch.report(report);
    check(report.stream_count == 1, "single batch creates no transfer stream");
    prefetch.complete();
  }
  const auto after = common::get_workspace_reuse_pool_stats(0);
  check(after.reuse_hit_count == before.reuse_hit_count + 1, "equal-size slot is reused, oversized seed is not");
  check(after.live_bytes == 0, "no live workspace lease remains");
  check(ex::cached_pinned_input_window_bytes() == 2048, "two bounded pinned windows cached");
  const auto larger = ex::configure_pinned_input_windows((std::size_t{256} << 20) + 1);
  auto oversized_window = ex::take_pinned_input_window((std::size_t{256} << 20) + 1, larger);
  check(!oversized_window.ptr && ex::cached_pinned_input_window_bytes() == 0,
        "new window geometry retires all idle incompatible windows without allocating");
  bool invalid_bound = false;
  try { common::acquire_workspace_reuse_buffer(0, 128, compute.stream, true, 64); }
  catch (const std::invalid_argument&) { invalid_bound = true; }
  check(invalid_bound, "invalid capacity interval is rejected before allocation");
  {
    const auto layout = ex::build_batch_arena_layout({32}, 8, "small arena");
    auto arena = ex::allocate_batch_arena(layout, 0, compute.stream, true);
    check(arena.bytes == 32, "transform arena cannot borrow the oversized cached slot");
  }
  shutdown_workspace_pool();
  check(common::get_workspace_reuse_pool_stats(0).cached_bytes == 0, "cached slots can be reclaimed");
  check(ex::cached_pinned_input_window_bytes() == 0, "public shutdown frees pinned input windows");
}
void check_window_cache_generation() {
  shutdown_workspace_pool();
  auto generation = ex::configure_pinned_input_windows(1024);
  auto first = common::allocate_host_buffer(1024, true);
  const auto ptr = first.ptr;
  ex::cache_pinned_input_window(first, generation);
  auto leased = ex::take_pinned_input_window(1024, generation);
  check(leased.ptr == ptr, "matching generation returns the idle window");
  const auto next = ex::configure_pinned_input_windows(2048);
  ex::cache_pinned_input_window(leased, generation);
  check(leased.ptr == ptr && ex::cached_pinned_input_window_bytes() == 0,
        "late return cannot repopulate incompatible geometry");
  free_owned_buffer(leased);
  auto second = common::allocate_host_buffer(2048, true);
  shutdown_workspace_pool();
  ex::cache_pinned_input_window(second, next);
  check(second.ptr && ex::cached_pinned_input_window_bytes() == 0,
        "shutdown invalidates checked-out window returns");
  free_owned_buffer(second);
  for (auto mib : {64u, 128u, 256u, 512u}) {
    const std::size_t bytes = std::size_t{mib} << 20;
    generation = ex::configure_pinned_input_windows(bytes);
    auto a = common::allocate_host_buffer(bytes, true);
    auto b = common::allocate_host_buffer(bytes, true);
    ex::cache_pinned_input_window(a, generation);
    ex::cache_pinned_input_window(b, generation);
    check(!a.ptr && !b.ptr && ex::cached_pinned_input_window_bytes() == 2 * bytes,
          "all supported window sizes retain their full pair");
  }
  shutdown_workspace_pool();
}
void check_approved_capacity() {
  shutdown_workspace_pool();
  common::StreamHandle stream(nullptr, false);
  void* small_ptr = nullptr;
  {
    common::DeviceBufferOwner small(128, 0, stream.stream, true);
    small_ptr = small.ptr;
  }
  common::check_cuda(cudaStreamSynchronize(stream.stream), "seed surplus candidate");
  ex::MemoryBudget memory(0);
  memory.set_reuse_surplus(10);
  auto borrowed = memory.allocate_temporary(120, stream.stream, true);
  check(borrowed.ptr == small_ptr && borrowed.bytes == 128 && memory.reuse_surplus() == 2,
        "actual surplus is charged once against the round allowance");
  memory.observe(borrowed.ptr, borrowed.bytes, ex::MemoryRole::ARENA);
  check(memory.bytes() == 128, "ledger records physical capacity not logical request");
  {
    common::DeviceBufferOwner another(128, 0, stream.stream, true);
  }
  auto exact = memory.allocate_temporary(120, stream.stream, true);
  check(exact.bytes == 120 && memory.reuse_surplus() == 2,
        "remaining allowance cannot be reused by a second oversized candidate");
  {
    common::DeviceBufferOwner too_large(181, 0, stream.stream, true);
  }
  memory.set_reuse_surplus(1000);
  auto limited = memory.allocate_temporary(121, stream.stream, true);
  check(limited.bytes <= 181, "per-allocation surplus obeys integer 50 percent cap");
  auto beyond_cap = memory.allocate_temporary(120, stream.stream, true);
  check(beyond_cap.bytes == 120, "181-byte candidate is rejected for a 120-byte request");
  auto no_reuse = memory.allocate_temporary(32, stream.stream, false);
  check(no_reuse.bytes == 32, "reuse disabled never inflates allocations");
  common::check_cuda(cudaStreamSynchronize(stream.stream), "capacity test completion");
}
int main() {
  try {
    check_window_layout();
    check_pooled_slot_capacity();
    check_window_cache_generation();
    check_approved_capacity();
    check_split_slot();
    check_decode_slot();
    check_partial_pinned_failure();
    check_pinned_coalescing();
    common::StreamHandle compute(nullptr, false);
    ex::MemoryBudget memory(0);
    // A second cold pooled slot must allocate in stream order while compute
    // is held below, not introduce a device-wide cudaMalloc barrier.
    ex::InputPrefetch prefetch(true, compute.stream, 8 * 1024 * 1024, 2, true);
    std::vector<std::uint8_t> a(9 * 1024 * 1024, 0x37), b(9 * 1024 * 1024, 0xa5);
    auto first = prefetch.stage({{0, a.data(), a.size(), true}}, memory, false);
    check(injected_pin_failures == 1 && prefetch.pinned_retries == 1,
          "pin allocation failure shrinks the window without failing the input");
    first->consume(compute.stream);
    std::atomic<bool> release{false};
    common::check_cuda(cudaLaunchHostFunc(compute.stream, hold_compute, &release), "hold compute");
    std::unique_ptr<ex::StagedInputs> second;
    std::size_t progress_calls = 0;
    // Always release the callback on failure; never destroy its stack state early.
    try {
      second = prefetch.stage({{1, b.data(), b.size(), true}}, memory, false,
                              [&] { ++progress_calls; });
      common::check_cuda(cudaEventSynchronize(second->ready), "next input ready while compute held");
      check(!release.load(), "prefetch must not depend on current compute completion");
      check(progress_calls >= 3, "multi-window progress never waits for the held compute phase");
    } catch (...) {
      release.store(true, std::memory_order_release);
      cudaStreamSynchronize(compute.stream);
      throw;
    }
    release.store(true, std::memory_order_release);
    second->consume(compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "complete input consumers");
    std::vector<std::uint8_t> actual(a.size());
    common::check_cuda(cudaMemcpy(actual.data(), first->bases.at(0), actual.size(),
                                  cudaMemcpyDeviceToHost), "read first staged input");
    check(actual == a, "prefetch must not overwrite current input");
    common::check_cuda(cudaMemcpy(actual.data(), second->bases.at(1), actual.size(),
                                  cudaMemcpyDeviceToHost), "read next staged input");
    check(actual == b, "pageable bounce preserves next input");
    check(prefetch.pinned_bytes() <= 16 * 1024 * 1024, "bounded pinned windows");
    check(memory.bytes(ex::MemoryRole::STAGING) == a.size() + b.size(), "both slots accounted");
    first->mark_consumed(compute.stream);
    second->mark_consumed(compute.stream);
    check(memory.bytes(ex::MemoryRole::STAGING) == a.size() + b.size(),
          "reusable slots remain physically charged");
    prefetch.retire_slots(memory, compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "retire input slots");
    memory.collect();
    check(memory.bytes() == 0, "input slots retired");
    auto bundle = prefetch.stage({{0, a.data(), a.size(), true},
                                  {1, b.data(), b.size(), true}}, memory, false);
    const auto calls = prefetch.h2d_calls;
    auto prefix = bundle->take({0});
    check(prefix->bytes == a.size() && bundle->bytes == b.size(), "partitioned staging ownership");
    check(prefix->ready == bundle->ready && prefetch.h2d_calls == calls,
          "partition shares readiness without another transfer");
    prefix->consume(compute.stream);
    prefix->mark_consumed(compute.stream);
    check(prefetch.available_capacity() == 0, "resident suffix prevents slot overwrite");
    common::check_cuda(cudaStreamSynchronize(compute.stream), "prefix retirement boundary");
    memory.collect();
    check(memory.bytes(ex::MemoryRole::STAGING) == a.size() + b.size(),
          "shared arena must remain fully charged while suffix is alive");
    bundle->consume(compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "partition consumers complete");
    common::check_cuda(cudaMemcpy(actual.data(), bundle->bases.at(1), actual.size(),
                                  cudaMemcpyDeviceToHost), "read retained suffix");
    check(actual == b, "retiring prefix must preserve suffix");
    bundle->mark_consumed(compute.stream);
    prefetch.retire_slots(memory, compute.stream);
    common::check_cuda(cudaStreamSynchronize(compute.stream), "partition retirement");
    memory.collect();
    check(memory.bytes() == 0, "partition capacities retired exactly once");
    {
      std::vector<std::uint8_t> value(137, 0x61);
      std::vector<ex::InputSpan> spans;
      for (std::size_t i = 0; i < 100; ++i) spans.push_back({i, value.data(), value.size(), true});
      const auto copies = prefetch.h2d_calls;
      const auto data_bytes = prefetch.pageable_copy_bytes;
      auto packed = prefetch.stage(spans, memory, false);
      packed->consume(compute.stream);
      common::check_cuda(cudaStreamSynchronize(compute.stream), "coalesced inputs ready");
      check(prefetch.h2d_calls == copies + 1, "100 pageable tensors share one H2D");
      check(prefetch.pageable_copy_bytes == data_bytes + 100 * value.size(),
            "coalescing must not duplicate valid CPU bytes");
      const auto stride = top::planner::input_staging_bytes(value.size());
      std::vector<std::uint8_t> raw(100 * stride);
      common::check_cuda(cudaMemcpy(raw.data(), packed->bases.at(0), raw.size(), cudaMemcpyDeviceToHost),
                        "read coalesced arena padding");
      for (std::size_t i = 0; i < 100; ++i) {
        check(packed->bases.at(i) == packed->bases.at(0) + i * stride, "aligned arena offsets");
        for (std::size_t j = 0; j < (i == 99 ? value.size() : stride); ++j)
          check(raw[i * stride + j] == (j < value.size() ? 0x61 : 0), "data and zero padding");
      }
      packed->mark_consumed(compute.stream);
      prefetch.retire_slots(memory, compute.stream);
      common::check_cuda(cudaStreamSynchronize(compute.stream), "coalesced arena retirement");
      memory.collect();
      check(memory.bytes() == 0, "coalesced allocation retired once");
    }
    prefetch.complete();
    std::cout << "Independent transfer, bounded pinned windows and slot lifetimes passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
