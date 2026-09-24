#include "top/execution/output_staging.h"
#include "top/execution/batch_arena.h"
#include "top/planner/input_staging_layout.h"
#include "top/planner/representation.h"
#include "common/memory.h"
#include <algorithm>

namespace tlrc::top::execution {
void OutputStaging::allocate(const std::vector<OutputTarget>& targets,
    const std::vector<std::size_t>& groups, MemoryBudget& memory, int gpu,
    cudaStream_t stream, bool reuse) {
  std::vector<std::size_t> sizes;
  for (auto group : groups) sizes.push_back(targets.at(group).staging_bytes);
  const auto layout = build_batch_arena_layout(sizes, planner::kInputStagingAlignment, "restore output staging");
  if (layout.bytes) {
    buffer_ = allocate_batch_arena(layout, gpu, stream, reuse, &memory);
    memory.observe(buffer_.ptr, buffer_.bytes, MemoryRole::OUTPUT);
  }
  for (std::size_t i = 0; i < groups.size(); ++i) {
    const auto& target = targets.at(groups[i]);
    bases_[groups[i]] = target.staging_bytes
        ? static_cast<std::uint8_t*>(buffer_.ptr) + layout.offsets[i] : target.pointer;
  }
}

void OutputStaging::copy_to_host(const std::vector<OutputTarget>& targets,
    const std::vector<std::size_t>& groups, bool split, cudaStream_t stream) {
  for (auto group : groups) {
    const auto& target = targets.at(group);
    if (!target.staging_bytes) continue;
    const auto* source = base(group);
    const auto copy = [&](std::size_t offset, std::size_t bytes) {
      if (bytes) common::copy_buffer_to_host_async(target.pointer + offset, source + offset,
                                                  bytes, stream, "restore batch output D2H");
    };
    if (!split) {
      copy(planner::raw_part_offset(target.precision, target.layout), target.raw_bytes);
      continue;
    }
    if (!target.layout.numel()) continue;
    // Copy only written storage ranges: no H2D preservation copy and no
    // overwriting caller-owned prefixes, holes or excess output capacity.
    // Sort axes by physical stride, so dense transposes also become one D2H.
    struct Axis { std::size_t size, stride; };
    std::vector<Axis> axes;
    for (int axis = 0; axis < target.layout.rank; ++axis)
      if (target.layout.sizes[axis] > 1 && target.layout.strides[axis] != 0)
        axes.push_back({static_cast<std::size_t>(target.layout.sizes[axis]),
                        static_cast<std::size_t>(target.layout.strides[axis])});
    std::sort(axes.begin(), axes.end(), [](auto a, auto b) { return a.stride < b.stride; });
    std::size_t dense = 1, first_outer = 0, runs = 1;
    while (first_outer < axes.size() && axes[first_outer].stride == dense) {
      dense = common::checked_mul(dense, axes[first_outer].size, "dense restore output");
      ++first_outer;
    }
    for (auto i = first_outer; i < axes.size(); ++i)
      runs = common::checked_mul(runs, axes[i].size, "strided restore output runs");
    const auto width = storage_element_size(target.precision);
    for (std::size_t run = 0; run < runs; ++run) {
      auto remainder = run;
      auto element = static_cast<std::size_t>(target.layout.storage_offset);
      for (auto i = first_outer; i < axes.size(); ++i) {
        element = common::checked_add(element, common::checked_mul(remainder % axes[i].size,
                    axes[i].stride, "restore output offset"), "restore output offset");
        remainder /= axes[i].size;
      }
      copy(common::checked_mul(element, width, "restore byte offset"),
           common::checked_mul(dense, width, "restore run bytes"));
    }
  }
}
void OutputStaging::retire(MemoryBudget& memory, cudaStream_t stream) {
  if (buffer_.ptr) {
    auto* pointer = buffer_.ptr;
    buffer_ = common::DeviceBufferOwner{};
    memory.retire({pointer}, stream);
  }
  bases_.clear();
}
} // namespace tlrc::top::execution
