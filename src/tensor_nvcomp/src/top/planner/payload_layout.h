#pragma once

#include "top/planner/plan_types.h"

#include <algorithm>
#include <vector>

namespace tensor_nvcomp::top::planner {

struct ExpPayloadLayout {
  std::vector<std::size_t> offsets;
  std::size_t payload_bytes = 0;
  bool payload_holes = false;
  int payload_alignment = 1;
};

inline std::size_t canonical_storage_byte_size(const TensorInfo& info) {
  return (info.layout.numel() == 0) ? 0 : info.storage_byte_size;
}

inline std::size_t canonical_storage_byte_offset(const TensorInfo& info) {
  return (info.layout.numel() == 0) ? 0 : info.storage_byte_offset;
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

inline std::vector<std::size_t> build_sm_payload_offsets(const std::vector<TensorTask>& tasks) {
  std::vector<std::size_t> offsets;
  offsets.reserve(tasks.size());
  std::size_t cursor = 0;
  for (const auto& t : tasks) {
    offsets.push_back(cursor);
    cursor = common::checked_add(cursor, t.sm_logical_bytes, "aggregate sm payload offsets");
  }
  return offsets;
}

inline std::size_t required_exp_payload_alignment(const CodecOptions& codec_opts) {
  static_cast<void>(codec_opts);
  return 8;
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

inline void build_exp_payload_layout_into(
    const std::vector<TensorTask>& tasks,
    const CodecOptions& codec_opts,
    ExpPayloadLayout& layout) {
  layout.offsets.clear();
  layout.payload_bytes = 0;
  layout.payload_holes = false;
  layout.payload_alignment = 1;
  layout.offsets.reserve(tasks.size());

  const std::size_t alignment = required_exp_payload_alignment(codec_opts);
  layout.payload_alignment = static_cast<int>(alignment);
  std::size_t cursor = 0;
  bool have_holes = false;

  for (const auto& task : tasks) {
    const std::size_t stored_bytes = task.exp_compressed.compressed_bytes;
    if (stored_bytes == 0) {
      layout.offsets.push_back(cursor);
      continue;
    }

    const std::size_t aligned_cursor = align_up_payload_offset(
        cursor,
        alignment,
        "aggregate exp payload alignment");
    if (aligned_cursor != cursor) {
      have_holes = true;
    }
    layout.offsets.push_back(aligned_cursor);
    cursor = common::checked_add(
        aligned_cursor,
        stored_bytes,
        "aggregate exp payload bytes");
  }

  layout.payload_bytes = cursor;
  layout.payload_holes = have_holes;
}

inline ExpPayloadLayout build_exp_payload_layout(
    const std::vector<TensorTask>& tasks,
    const CodecOptions& codec_opts) {
  ExpPayloadLayout layout;
  build_exp_payload_layout_into(tasks, codec_opts, layout);
  return layout;
}

} // namespace tensor_nvcomp::top::planner
