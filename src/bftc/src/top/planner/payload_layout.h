#pragma once

#include "top/planner/plan_types.h"

#include <algorithm>
#include <vector>

namespace bftc::top::planner {


inline std::size_t canonical_storage_byte_size(const TensorInfo& info) {
  return (info.layout.numel() == 0) ? 0 : info.storage_byte_size;
}

inline std::size_t sum_exp_logical_bytes(const std::vector<TensorTask>& tasks) {
  std::size_t out = 0;
  for (const auto& t : tasks) out = common::checked_add(out, t.exp_logical_bytes, "aggregate exp logical bytes");
  return out;
}

inline std::size_t sum_sm_logical_bytes(const std::vector<TensorTask>& tasks) {
  std::size_t out = 0;
  for (const auto& t : tasks) out = common::checked_add(out, t.sm_logical_bytes, "aggregate sm logical bytes");
  return out;
}

inline std::size_t align_up_payload_offset(
    std::size_t cursor,
    std::size_t alignment,
    const char* what) {
  if (alignment <= 1) {
    return cursor;
  }
  const std::size_t remainder = cursor % alignment;
  if (remainder == 0) {
    return cursor;
  }
  return common::checked_add(cursor, alignment - remainder, what);
}

} // namespace bftc::top::planner
