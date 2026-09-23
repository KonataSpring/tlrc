#pragma once
#include "top/execution/memory_budget.h"
#include "common/cuda_utils.h"
#include <unordered_map>

namespace bftc::top::execution {
struct OutputTarget {
  std::uint8_t* pointer = nullptr;
  std::size_t staging_bytes = 0;
  std::size_t raw_bytes = 0;
  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout;
};

// Only HOST destinations need a per-batch GPU arena. Borrowed DEVICE outputs
// remain untouched. Completion/release is ordered after all D2H readers.
class OutputStaging {
 public:
  void allocate(const std::vector<OutputTarget>&, const std::vector<std::size_t>& groups,
                MemoryBudget&, int gpu, cudaStream_t, bool reuse);
  std::uint8_t* base(std::size_t tensor) const { return bases_.at(tensor); }
  bool has_staging() const { return buffer_.ptr != nullptr; }
  void copy_to_host(const std::vector<OutputTarget>&, const std::vector<std::size_t>&,
                    bool split, cudaStream_t);
  void retire(MemoryBudget&, cudaStream_t);
 private:
  common::DeviceBufferOwner buffer_;
  std::unordered_map<std::size_t, std::uint8_t*> bases_;
};
} // namespace bftc::top::execution
