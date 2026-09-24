#pragma once
#include "common/common_internal.h"
#include <algorithm>
#include <vector>

namespace tlrc::top::planner {
// Match the minimum alignment of independent CUDA allocations when packing
// multiple input views into one arena. Padding is part of admission, not data.
inline constexpr std::size_t kInputStagingAlignment = 256;
inline std::size_t input_staging_bytes(std::size_t bytes) {
  if (!bytes) return 0;
  const auto remainder = bytes % kInputStagingAlignment;
  return remainder ? common::checked_add(bytes, kInputStagingAlignment - remainder,
                                          "input staging alignment") : bytes;
}

struct InputTransferPiece {
  std::size_t input, source_offset, window_offset, bytes;
};
struct InputTransferWindow {
  std::size_t destination_offset = 0;
  std::size_t bytes = 0;
  std::vector<InputTransferPiece> pieces;
};

// Small inputs are indivisible. Large inputs occupy dedicated windows, including
// their tail. Only internal alignment gaps are transferred, never spare capacity.
std::vector<InputTransferWindow> plan_input_windows(
    const std::vector<std::size_t>& sizes, std::size_t capacity);
}  // namespace tlrc::top::planner
