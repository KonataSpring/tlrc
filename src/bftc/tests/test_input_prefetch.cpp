#include "top/execution/input_prefetch.h"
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
int main() {
  try {
    check_window_layout();
    check_split_slot();
    check_decode_slot();
    common::StreamHandle compute(nullptr, false);
    ex::MemoryBudget memory(0);
    ex::InputPrefetch prefetch(true, compute.stream, 8 * 1024 * 1024);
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
