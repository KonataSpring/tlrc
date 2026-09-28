#pragma once
#include "tlrc/tlrc.h"
#include "top/package/segments.h"
#include "top/planner/plan_types.h"
#include <array>
#include <vector>
namespace tlrc::top {
// Per-call preparation. Request buffers remain borrowed until synchronous
// completion; the plan retains its immutable descriptor template.
struct ValidatedDecodeRequest {
  planner::InternalDecompressMergePlan plan;
  std::vector<std::array<package::PayloadSpan, 2>> input_fields;
  std::vector<MemoryLocation> output_locations;
};
void validate_split_merge_options(const SplitMergeOptions& opts);
void validate_scheduler_options(const SchedulerOptions& opts);
void validate_compress_tensor_views_request(const EncodeRequest& req);
ValidatedDecodeRequest validate_decompress_into_tensor_views_request(const DecodeRequest& req);
}
