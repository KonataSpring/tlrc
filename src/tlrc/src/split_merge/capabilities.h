#pragma once
#include <cstddef>

namespace tlrc::split_merge {
// Device descriptor storage for the largest nonempty dtype group in a batch.
// Small groups use kernel parameters and need no device allocation; larger
// groups share one stream-ordered slab. This host-only query allocates nothing.
std::size_t batched_transform_descriptor_bytes(std::size_t max_dtype_tensor_count);
}  // namespace tlrc::split_merge
