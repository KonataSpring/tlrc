#pragma once
#include "top/planner/plan_types.h"
#include <memory>
namespace tlrc::top::planner {
struct PreparedDecompressPlanHandle {
  std::shared_ptr<const PreparedDecompressPlanTemplate> plan;
  double selection_ms = 0.0;
};
PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const TlrPackageMeta& meta, const DecompressSelection& selection,
    bool collect_metrics = false);
InternalDecompressMergePlan make_decompress_into_plan(
    const DecodeRequest& req, PreparedDecompressPlanHandle prepared,
    bool collect_metrics = false);
}
