#pragma once

#include "top/planner/plan_types.h"

#include <vector>

namespace tensor_nvcomp::top::planner {

InternalSplitCompressPlan make_split_compress_plan(
    const std::vector<TensorInputView>& tensors,
    bool collect_metrics = false);

} // namespace tensor_nvcomp::top::planner
