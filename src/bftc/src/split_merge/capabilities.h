#pragma once
#include <cstddef>

namespace bftc::split_merge {
// Conservative per-tensor bound for batched descriptor/tile uploads. This is a
// host-only query and does not launch kernels or allocate CUDA resources.
std::size_t batched_transform_workspace_bound(std::size_t numel);
}  // namespace bftc::split_merge
