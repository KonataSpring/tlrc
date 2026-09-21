#pragma once
#include "top/planner/plan_types.h"
#include <memory>
namespace bftc::top::planner {
struct PreparedDecompressPlanHandle {
  std::shared_ptr<const PreparedDecompressPlanTemplate> plan;
  double selection_ms = 0.0;
};
PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const CompressionPackageMeta& meta, const DecompressSelection& selection,
    bool collect_metrics = false);
InternalDecompressMergePlan make_decompress_into_plan(
    const DecompressIntoTensorViewsRequest& req, bool collect_metrics = false);
}
