#pragma once
#include "common/cuda_utils.h"
#include "top/execution/memory_budget.h"
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace tlrc::top::execution {
struct InputSpan {
  std::size_t key;
  const void* ptr;
  std::size_t bytes;
  bool host;
  std::size_t registration_offset = 0;
  std::size_t registration_bytes = 0;
  // Validated readable region shared by adjacent fields. nullptr disables
  // coalescing. The displacement of every field must preserve its alignment.
  const void* source_region = nullptr;
  std::size_t alignment = 1;
  // DEVICE payloads normally remain borrowed. Codec inputs with insufficient
  // alignment use the same admitted slot lifetime, but never CPU bounce windows.
  bool device_copy = false;
};

// A lease is a view, not the physical slot owner. Splitting a lease preserves
// resident suffixes; only its last reader can publish slot reuse.
struct StagedInputs {
  struct ReadyEvent {
    cudaEvent_t event = nullptr;
    ~ReadyEvent() { if (event) cudaEventDestroy(event); }
  };
  struct Allocation {
    Allocation(std::size_t bytes, cudaStream_t stream, bool workspace_reuse, std::size_t max_bytes);
    ~Allocation();
    common::DeviceBufferOwner buffer;
    cudaEvent_t consumed = nullptr;
    bool consumed_recorded = false;
    cudaStream_t consumed_stream = nullptr;
    std::size_t generation = 0;
  };
  struct AllocationView {
    Allocation* allocation;
    std::size_t charged_bytes;
    std::size_t generation;
  };
  std::vector<std::shared_ptr<Allocation>> owners;
  std::unordered_map<std::size_t, AllocationView> allocation_views;
  std::unordered_map<std::size_t, const std::uint8_t*> bases;
  cudaEvent_t ready = nullptr;
  cudaStream_t ready_stream = nullptr;
  std::shared_ptr<ReadyEvent> ready_owner;
  std::optional<common::ScopedEventPair> timing;
  std::optional<common::ScopedEventPair> device_timing;
  std::size_t bytes = 0;
  std::size_t physical_capacity() const;
  ~StagedInputs();
  void consume(cudaStream_t compute);
  void mark_consumed(cudaStream_t compute);
  std::unique_ptr<StagedInputs> take(const std::vector<std::size_t>& keys);
  void restore(std::unique_ptr<StagedInputs> prefix);
};

class InputPrefetch {
 public:
  InputPrefetch(bool enabled, cudaStream_t compute, std::size_t window_bytes,
                std::size_t slot_limit = 2, bool workspace_reuse = false);
  ~InputPrefetch();
  // Activate only after admission has established a useful lookahead batch.
  // Must precede that round's first input upload/compute submission.
  void enable_transfer();
  std::unique_ptr<StagedInputs> stage(const std::vector<InputSpan>& inputs,
                                    MemoryBudget& memory, bool metrics,
                                    const std::function<void()>& progress = {});
  // Free leases become reusable through device events; freeing a lease does not
  // credit physical memory. Explicit retirement precedes final assembly.
  void retire_idle(MemoryBudget& memory, cudaStream_t compute);
  void retire_slots(MemoryBudget& memory, cudaStream_t compute);
  std::size_t available_capacity(std::size_t rank = 0) const;
  bool can_stage() const;
  void report(BatchPlannerReport&) const;
  void drain();
  void complete() { complete_ = true; }
  std::size_t pinned_bytes() const;
  std::size_t h2d_calls = 0;
  std::size_t h2d_bytes = 0;
  std::size_t d2d_calls = 0;
  std::size_t d2d_bytes = 0;
  std::size_t staging_padding_bytes = 0;
  std::size_t pageable_copy_bytes = 0;
  std::size_t pinned_allocations = 0;
  std::size_t pinned_retries = 0;
  std::size_t window_waits = 0;
  std::size_t slot_reuses = 0, slot_growths = 0, slot_fallbacks = 0;
  double fill_ms = 0.0, wait_ms = 0.0;
  std::string fallback_reason;
 private:
  struct Bounce;
  Bounce& acquire_window(const std::function<void()>& progress, bool metrics);
  void initialize_windows();
  std::shared_ptr<StagedInputs::Allocation> acquire_slot(std::size_t bytes, MemoryBudget&);
  void submit_copy(void* dst, const void* src, std::size_t bytes);
  bool enabled_;
  bool workspace_reuse_;
  bool complete_ = false;
  cudaStream_t compute_;
  cudaStream_t transfer_;
  cudaEvent_t initial_dependency_ = nullptr;
  struct Bounce {
    OwnedBuffer buffer;
    cudaEvent_t done = nullptr;
    bool busy = false;
  };
  // Pinned CPU staging is bounded independently of model/tensor size. Already
  // pinned sources bypass it. Ordinary CPU sources incur one CPU memcpy.
  std::size_t window_bytes_ = 0;
  std::uint64_t window_cache_generation_ = 0;
  std::array<Bounce, 2> bounce_{};
  std::size_t cursor_ = 0;
  std::size_t slot_limit_;
  std::vector<std::shared_ptr<StagedInputs::Allocation>> slots_;
  std::vector<std::size_t> peak_slot_capacities_;
};
}  // namespace tlrc::top::execution
