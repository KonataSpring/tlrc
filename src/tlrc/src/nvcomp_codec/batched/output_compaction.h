#pragma once

#include "nvcomp_codec/common/alloc_internal.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace tlrc::nvcomp_codec::batched {

inline constexpr std::size_t kBatchOutputAlignment = 8;

struct BatchOutputLayout {
  std::vector<std::size_t> offsets;
  std::size_t bytes = 0;
  bool has_holes = false;
};

struct BatchCompactionWorkspace {
  PinnedByteBuffer host_descriptors{};
  CodecDeviceBufferOwner device_descriptors{};
  bool in_flight = false;
};

BatchOutputLayout build_batch_output_layout(
    const std::vector<std::size_t>& output_sizes);

std::size_t batch_compaction_device_workspace_bytes(
    std::size_t output_count);

// Compact byte streams into an exact-size slab, zeroing only layout gaps during
// the gather. Output ranges must not overlap; input order may be arbitrary.
// One nonempty input uses a direct asynchronous copy with no descriptor workspace.
// When reusable_workspace is non-null, descriptor staging remains alive until
// the owning manager session is destroyed. Without one, this function drains
// the descriptor copy and kernel before returning so local pinned memory cannot
// be released while CUDA still references it.
void compact_batch_outputs_async(
    const std::vector<const std::uint8_t*>& sources,
    const std::vector<std::size_t>& output_sizes,
    const BatchOutputLayout& layout,
    std::uint8_t* destination,
    BatchCompactionWorkspace* reusable_workspace,
    cudaStream_t stream);

} // namespace tlrc::nvcomp_codec::batched
