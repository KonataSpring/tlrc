#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"

#include <vector>

namespace tlrc::top::planner {

struct PreparedDecompressTaskTemplate {
  // Structural snapshot only: names, layer names and tensor indices stay unbound.
  TensorPartDescriptor desc{};
  std::size_t compact_output_byte_offset = 0;
};

struct PreparedDecompressPlanTemplate {
  std::vector<PreparedDecompressTaskTemplate> tasks;
  std::size_t compact_output_bytes = 0;
};

struct TensorTask {
  TensorInfo info{};
  uint8_t* packed_output_base = nullptr;
  // Borrows the current decode request's immutable metadata, never a cache entry.
  const TensorPartDescriptor* package_desc = nullptr;
  std::size_t original_storage_byte_offset = 0;
  std::size_t compact_output_byte_offset = 0;
  std::size_t exp_logical_bytes = 0;
  std::size_t sm_logical_bytes = 0;
  std::size_t output_index = 0;
};

struct InternalSplitCompressPlan {
  std::vector<TensorTask> tasks;
  double plan_ms = 0.0;
};

struct InternalDecompressMergePlan {
  std::vector<TensorTask> tasks;
  std::size_t compact_output_bytes = 0;
  double selection_ms = 0.0;
  double plan_ms = 0.0;
};

} // namespace tlrc::top::planner
