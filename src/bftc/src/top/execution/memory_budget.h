#pragma once
#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_internal.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bftc::top::execution {
enum class MemoryRole { STAGING, ARENA, RETAINED, PAYLOAD, OUTPUT };
struct AllocationRecord {
  std::size_t capacity = 0;
  MemoryRole role = MemoryRole::ARENA;
  std::uint64_t generation = 0;
  bool retiring = false;
};
// Observes ownership; actual buffers remain owned by execution/package RAII.
// Caller inputs are never registered. Aliased fields reference one allocation.
class MemoryBudget {
 public:
  explicit MemoryBudget(int device) : device_(device) {}
  ~MemoryBudget();
  void observe(void* ptr, std::size_t capacity, MemoryRole role);
  void observe(const nvcomp_codec::BatchedCompressedBuffer&);
  void retire(const std::vector<void*>& pointers, cudaStream_t stream);
  void collect();
  std::size_t bytes() const;
  std::size_t bytes(MemoryRole) const;
  std::size_t active_bytes(MemoryRole) const;
  std::size_t free_bytes() const;
  std::size_t reclaim(std::size_t required, std::size_t available);
  void require(std::size_t required, std::size_t available, const char* phase) const;
  std::string diagnostic(std::size_t required, const char* phase) const;
  std::size_t staging_peak() const { return staging_peak_; }
  std::size_t output_peak() const { return output_peak_; }
  void set_reuse_surplus(std::size_t bytes) { reuse_surplus_ = bytes; }
  std::size_t reuse_surplus() const { return reuse_surplus_; }
  std::size_t reusable_capacity_limit(std::size_t required) const;
  void charge_reuse_surplus(std::size_t required, std::size_t actual);
  common::DeviceBufferOwner allocate_temporary(std::size_t bytes, cudaStream_t, bool reuse);

 private:
  struct Retirement {
    cudaEvent_t event = nullptr;
    std::vector<std::pair<void*, std::uint64_t>> allocations;
  };
  int device_;
  std::uint64_t generation_ = 0;
  std::size_t staging_peak_ = 0;
  std::size_t output_peak_ = 0;
  std::size_t total_bytes_ = 0;
  std::size_t reuse_surplus_ = 0;
  std::array<std::size_t, 5> role_bytes_{};
  std::array<std::size_t, 5> retiring_bytes_{};
  std::unordered_map<void*, AllocationRecord> allocations_;
  std::vector<Retirement> retirements_;
  std::vector<cudaEvent_t> ready_events_;
};
}  // namespace bftc::top::execution
