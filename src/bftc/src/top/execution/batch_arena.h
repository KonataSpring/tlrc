#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace bftc::top::execution {

struct BatchArenaLayout {
  std::vector<std::size_t> offsets;
  std::size_t bytes = 0;
};

inline std::size_t align_up_batch_arena(
    std::size_t value,
    std::size_t alignment,
    const char* what) {
  if (alignment == 0) {
    common::throw_invalid(std::string(what) + " alignment must be non-zero");
  }
  const std::size_t remainder = value % alignment;
  return (remainder == 0)
             ? value
             : common::checked_add(value, alignment - remainder, what);
}

inline BatchArenaLayout build_batch_arena_layout(
    const std::vector<std::size_t>& sizes,
    std::size_t alignment,
    const char* what) {
  BatchArenaLayout layout;
  layout.offsets.reserve(sizes.size());
  std::size_t cursor = 0;
  for (const std::size_t bytes : sizes) {
    cursor = align_up_batch_arena(cursor, alignment, what);
    layout.offsets.push_back(cursor);
    cursor = common::checked_add(cursor, bytes, what);
  }
  layout.bytes = cursor;
  return layout;
}

inline common::DeviceBufferOwner allocate_batch_arena(
    const BatchArenaLayout& layout,
    int device,
    cudaStream_t stream,
    bool workspace_reuse, MemoryBudget* memory = nullptr) {
  if (memory) return memory->allocate_temporary(layout.bytes, stream, workspace_reuse);
  return workspace_reuse
             ? common::DeviceBufferOwner::make_reusable_stream_allocation(layout.bytes, device, stream, layout.bytes)
             : common::DeviceBufferOwner(layout.bytes, stream, true);
}

inline std::uint8_t* batch_arena_ptr(
    const common::DeviceBufferOwner& arena,
    const BatchArenaLayout& layout,
    std::size_t index) {
  if (index >= layout.offsets.size()) {
    common::throw_invalid("batch arena index is out of range");
  }
  return common::add_byte_offset(
      static_cast<std::uint8_t*>(arena.ptr),
      layout.offsets[index]);
}

} // namespace bftc::top::execution
