#pragma once

#include "top/planner/batch_memory_planner.h"
#include "top/planner/plan_types.h"
#include "nvcomp_codec/common/batched_internal.h"

namespace bftc::top::planner {

enum class PartAction { COPY, CODEC };
struct PartPlan {
  std::size_t tensor = 0;
  PackagePayloadKind part = PackagePayloadKind::EXP;
  std::size_t logical = 0;
  std::size_t stored = 0;
  PartAction action = PartAction::COPY;
  DataType input_type = DataType::CHAR;
  std::size_t alignment = 1;
};

struct TensorGroup {
  TensorPartDescriptor descriptor;
  bool split = false;
  std::vector<PartPlan> parts;
  std::size_t worker = 0;
  std::size_t cost = 0;
};

// Each run has one effective codec configuration and one worker. The package
// contract gives BOTH the same CHAR codec on both fields, so a group never
// crosses runs. DIRECT groups may use different input types.
struct CodecRun {
  nvcomp_codec::BatchedCodecOptions options;
  std::vector<PartPlan> jobs;
  BatchMemoryPlanner planner;
  std::vector<std::size_t> indices;
  std::vector<std::size_t> group_ends;
  std::size_t worker = 0;
  std::size_t alignment = alignof(std::max_align_t);
  std::size_t io_alignment = 1;
};

struct BatchPlan {
  std::size_t run = 0;
  std::size_t worker = 0;
  BatchMemoryBatchEstimate range;
  std::vector<std::size_t> groups;
  std::size_t estimated_total_bytes = 0;
  std::size_t retry_depth = 0;
};

struct ExecutionRound {
  std::vector<BatchPlan> batches;
  std::size_t retained_before = 0;
  std::size_t workspace_before = 0;
  std::size_t retained_after = 0;
  std::size_t workspace_after = 0;
  std::size_t peak_bytes = 0;
};

// Pure descriptions and estimates: no streams, allocations, codec sessions,
// pending handles, or compressed-result owners.
struct ExecutionPlan {
  std::vector<TensorGroup> groups;
  std::vector<CodecRun> runs;
  std::vector<BatchPlan> batches;
  std::vector<ExecutionRound> rounds;
  std::size_t workers = 1;
  std::size_t budget = 0;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t raw_payload_bytes = 0;
  std::size_t retained_output_bound = 0;
  std::size_t final_payload_bound = 0;
  std::size_t final_section_bounds[2] = {0, 0};
  std::size_t retained_exp_output_bound = 0;
  std::size_t assembly_scratch_bytes = 0;
  std::size_t execution_peak_bytes = 0;
  std::size_t assembly_peak_bytes = 0;
};

InternalSplitCompressPlan make_tensor_plan(const CompressTensorViewsRequest&, bool metrics);
ExecutionPlan make_execution_plan(const CompressionPackageMeta&, const SchedulerOptions&,
                                  cudaStream_t, bool compress, bool metrics);

// Deterministic policy, also exercised with synthetic costs and estimates.
std::vector<std::size_t> assign_group_workers(const std::vector<std::size_t>& costs,
                                              std::size_t workers);
void schedule_execution_rounds(ExecutionPlan&, bool compress);
std::vector<BatchPlan> bisect_batch(const ExecutionPlan&, const BatchPlan&);
}  // namespace bftc::top::planner
