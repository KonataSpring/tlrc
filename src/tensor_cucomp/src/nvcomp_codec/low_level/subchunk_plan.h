#pragma once

#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tensor_cucomp::nvcomp_codec::low_level {

struct LowLevelSubchunkDesc {
  const uint8_t* input_ptr = nullptr;
  std::size_t input_bytes = 0;
  std::size_t tensor_index = 0;
};

struct LowLevelTensorChunkRange {
  std::size_t begin = 0;
  std::size_t end = 0;
};

inline void build_low_level_subchunk_plan(
    const std::vector<BatchedInputBufferView>& inputs,
    std::size_t chunk_size,
    std::vector<LowLevelSubchunkDesc>& subchunks,
    std::vector<LowLevelTensorChunkRange>& tensor_ranges) {
  if (chunk_size == 0) {
    throw_invalid("LOW_LEVEL subchunk plan requires chunk_size > 0");
  }
  std::size_t total_subchunks = 0;
  for (const auto& input : inputs) {
    if (input.bytes == 0) {
      continue;
    }
    const std::size_t count = 1 + ((input.bytes - 1) / chunk_size);
    if (total_subchunks >
        std::numeric_limits<std::size_t>::max() - count) {
      throw_runtime("LOW_LEVEL subchunk count overflow");
    }
    total_subchunks += count;
  }

  subchunks.clear();
  subchunks.reserve(total_subchunks);
  tensor_ranges.assign(inputs.size(), LowLevelTensorChunkRange{});
  for (std::size_t tensor_index = 0; tensor_index < inputs.size(); ++tensor_index) {
    const auto& input = inputs[tensor_index];
    auto& range = tensor_ranges[tensor_index];
    range.begin = subchunks.size();
    if (input.bytes == 0) {
      range.end = range.begin;
      continue;
    }
    std::size_t offset = 0;
    while (offset < input.bytes) {
      const std::size_t chunk_bytes = std::min(chunk_size, input.bytes - offset);
      subchunks.push_back(LowLevelSubchunkDesc{
          input.ptr + offset,
          chunk_bytes,
          tensor_index});
      offset += chunk_bytes;
    }
    range.end = subchunks.size();
  }
}

} // namespace tensor_cucomp::nvcomp_codec::low_level
