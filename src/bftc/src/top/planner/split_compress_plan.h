#pragma once

#include "top/planner/plan_types.h"

#include <vector>

namespace bftc::top::planner {

InternalSplitCompressPlan make_split_compress_plan(
    const std::vector<TensorInputView>& tensors,
    bool collect_metrics = false);

} // namespace bftc::top::planner
