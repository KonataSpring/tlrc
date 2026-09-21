#pragma once

#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_internal.h"

namespace bftc::top::planner {

inline bool effective_use_default_stream(const SchedulerOptions& sched, const SplitMergeOptions& split_merge) {
  return (sched.use_default_stream != 0) || (split_merge.use_default_stream != 0);
}

} // namespace bftc::top::planner
