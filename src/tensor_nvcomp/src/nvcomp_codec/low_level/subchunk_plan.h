#pragma once

#include "nvcomp_codec/common/batched_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tensor_nvcomp::nvcomp_codec::low_level {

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
  tensor_ranges.assign(inputs.size(), LowLevelTensorChunkRange{});
  for (std::size_t tensor_index = 0; tensor_index < inputs.size(); ++tensor_index) {
    const auto& input = inputs[tensor_index];
    if (input.bytes == 0) {
      continue;
    }
    auto& range = tensor_ranges[tensor_index];
    range.begin = subchunks.size();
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

} // namespace tensor_nvcomp::nvcomp_codec::low_level
