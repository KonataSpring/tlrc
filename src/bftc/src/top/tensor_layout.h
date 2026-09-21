#pragma once
#include "bftc/bftc.h"
#include "common/common_internal.h"
namespace bftc::top {
inline void validate_tensor_layout(const TensorInfo& info) {
  if (info.layout.rank < 0 || info.layout.rank > TensorLayout::kMaxRank) {
    common::throw_invalid("tensor '" + info.name + "' has invalid rank");
  }

  for (int i = 0; i < info.layout.rank; ++i) {
    if (info.layout.sizes[i] < 0) {
      common::throw_invalid("tensor '" + info.name + "' has negative size");
    }
    if (info.layout.strides[i] < 0) {
      common::throw_invalid("tensor '" + info.name + "' has negative stride");
    }
  }

  if (info.layout.storage_offset < 0) {
    common::throw_invalid("tensor '" + info.name + "' has negative storage_offset");
  }
}

} // namespace bftc::top
