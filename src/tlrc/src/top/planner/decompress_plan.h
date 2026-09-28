#pragma once
#include "top/planner/plan_types.h"
#include <memory>
namespace tlrc::top::planner {
struct PreparedDecompressPlanHandle {
  std::shared_ptr<const PreparedDecompressPlanTemplate> plan;
  // Current selection/identity, never retained by the structural cache. The
  // request metadata stays immutable through binding and synchronous execution.
  std::vector<const TensorPartDescriptor*> selected_descs;
  double selection_ms = 0.0;
};
PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const TlrPackageMeta& meta, const DecompressSelection& selection,
    bool collect_metrics = false);
InternalDecompressMergePlan make_decompress_into_plan(
    const DecodeRequest& req, PreparedDecompressPlanHandle prepared,
    bool collect_metrics = false);
}
