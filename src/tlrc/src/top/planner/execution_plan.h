#pragma once

#include "top/planner/batch_memory_planner.h"
#include <deque>
#include <array>
#include <map>
#include "top/planner/plan_types.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "common/host_memory.h"

namespace tlrc::top::planner {

enum class PartAction { COPY, CODEC };
struct PartPlan {
  std::size_t tensor = 0;
  PackagePayloadKind part = PackagePayloadKind::EXP;
  std::size_t logical = 0;
  std::size_t stored = 0;
  PartAction action = PartAction::COPY;
  DataType input_type = DataType::CHAR;
  std::size_t alignment = 1;
  bool stage_device_input = false;
  std::size_t input_alignment = 1;
};

struct TensorGroup {
  TensorPartDescriptor descriptor;
  bool split = false;
  std::vector<PartPlan> parts;
  std::size_t staging_bytes = 0;
  std::size_t output_staging_bytes = 0;
  std::size_t transform_workspace_bytes = 0;
};

// Each run has one effective codec configuration on the sole compute stream. The package
// contract gives BOTH the same CHAR codec on both fields, so a group never
// crosses runs. DIRECT groups may use different input types.
struct CodecRun {
  nvcomp_codec::BatchedCodecOptions options;
  std::vector<PartPlan> jobs;
  BatchMemoryPlanner planner;
  std::vector<std::size_t> indices;
  std::vector<std::size_t> group_ends;
  std::size_t alignment = alignof(std::max_align_t);
  std::size_t io_alignment = 1;
  std::size_t input_alignment = 1;
  mutable std::map<std::pair<std::size_t, std::size_t>, BatchMemoryEstimateBreakdown> range_estimates;
};

struct BatchPlan {
  std::size_t run = 0;
  BatchMemoryBatchEstimate range;
  std::vector<std::size_t> groups;
  std::size_t estimated_total_bytes = 0;
  std::size_t retry_depth = 0;
  std::size_t staging_bytes = 0;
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
  bool prefetch = false;
  bool reuse_split_input = false;
  bool host_compressed_output = false;
  bool one_group_per_batch = false;
  mutable std::size_t estimate_evaluations = 0;
  common::HostMemorySnapshot host_memory;
  std::size_t host_staging_budget = 0;
  std::size_t pinned_window_bytes = 0;
  std::size_t lookahead_reserve_bytes = 0;
  int dma_async_engine_count = 0;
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

InternalSplitCompressPlan make_tensor_plan(const EncodeRequest&, bool metrics);
ExecutionPlan make_execution_plan(const TlrPackageMeta&, const SchedulerOptions&,
                                  cudaStream_t, BatchMemoryOperation operation, bool metrics,
                                  const std::vector<std::size_t>& staging_bytes = {},
                                  const std::vector<std::uintptr_t>& direct_addresses = {},
                                  const std::vector<std::size_t>& output_staging_bytes = {},
                                  bool host_compressed_output = false,
                                  const std::vector<std::array<std::uintptr_t, 2>>& device_input_addresses = {});

// One compute batch per reported step; no concurrent compute workers.
void schedule_execution_rounds(ExecutionPlan&, BatchMemoryOperation operation);
struct RuntimeMemorySnapshot {
  std::size_t free_bytes = 0;
  std::size_t live_owned_bytes = 0;
  std::vector<BatchMemoryRetainedWorkspace> sessions;
  // Persistent physical capacity already charged in live_owned_bytes.
  std::size_t reusable_staging_bytes = 0;
  std::size_t spare_staging_bytes = 0;
};
struct BatchAdmission {
  std::vector<BatchPlan> batches;
  std::size_t additional_bytes = 0;
  std::size_t minimum_required_bytes = 0;
  std::size_t split_count = 0;
};
using PendingBatches = std::deque<BatchPlan>;
PendingBatches pending_batches(const ExecutionPlan&);
bool has_pending_batches(const PendingBatches&);
std::size_t batch_allocation_reservation(const BatchPlan&, const BatchMemoryRetainedWorkspace&);
BatchAdmission admit_batch(const ExecutionPlan&, PendingBatches&,
                                       const RuntimeMemorySnapshot&, std::size_t staged_credit = 0);
bool prepare_prefetch(const ExecutionPlan&, PendingBatches&, const RuntimeMemorySnapshot&,
                       const BatchPlan& current, std::size_t current_reservation,
                       std::size_t resident_capacity);
std::size_t assembly_allocation_reservation(std::size_t final_bytes, std::size_t scratch_bytes);
// Cached surplus consumes operation headroom, not fresh device memory. All
// allocations in a round share this allowance; it is not granted per buffer.
std::size_t reusable_capacity_limit(std::size_t required, std::size_t surplus);
std::size_t reuse_surplus_budget(std::size_t budget, std::size_t live, std::size_t reserved);
std::size_t round_reuse_surplus(const ExecutionPlan&, const RuntimeMemorySnapshot&,
                              const BatchAdmission&, std::size_t resident_capacity,
                              const BatchPlan* prefetched);
std::vector<BatchPlan> bisect_batch(const ExecutionPlan&, const BatchPlan&);
}  // namespace tlrc::top::planner
