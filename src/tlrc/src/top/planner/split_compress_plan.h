#pragma once

#include "top/planner/plan_types.h"

#include <vector>

namespace tlrc::top::planner {

std::size_t total_storage_bytes(const std::vector<TensorInputView>& tensors);

InternalSplitCompressPlan make_split_compress_plan(
    const std::vector<TensorInputView>& tensors,
    CompressionMode mode,
    bool collect_metrics = false);

} // namespace tlrc::top::planner
