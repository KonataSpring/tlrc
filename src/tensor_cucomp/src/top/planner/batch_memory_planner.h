#pragma once

#include "tensor_cucomp.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace tensor_cucomp::top::planner {

enum class BatchMemoryOperation {
  COMPRESS = 0,
  DECOMPRESS = 1
};

struct BatchMemoryTask {
  std::size_t exp_logical_bytes = 0;
  std::size_t sm_logical_bytes = 0;
  std::size_t exp_stored_bytes = 0;
};

struct BatchMemoryPlanner {
  BatchMemoryOperation operation = BatchMemoryOperation::COMPRESS;
  CodecOptions codec_opts{};
  SchedulerOptions scheduler_opts{};
  std::vector<BatchMemoryTask> tasks;
  std::vector<std::size_t> compress_output_bound_bytes;
  std::vector<std::uint8_t> compress_output_bound_sources;
  mutable std::unordered_map<std::string, std::size_t> workspace_cache;
};

struct BatchMemoryEstimateBreakdown {
  std::size_t exp_tmp_bytes = 0;
  std::size_t sm_tmp_bytes = 0;
  std::size_t exp_stored_bytes = 0;
  std::size_t compressed_output_bound_bytes = 0;
  std::size_t nvcomp_workspace_bytes = 0;
  std::size_t aux_bytes = 0;
  std::size_t retained_output_bytes = 0;
  std::size_t retained_workspace_bytes = 0;
  std::size_t non_workspace_variable_bytes = 0;
  std::size_t pack_phase_bytes = 0;
  std::size_t split_phase_bytes = 0;
  std::size_t codec_phase_bytes = 0;
  std::size_t variable_bytes = 0;
  std::string bound_source;
};

struct BatchMemoryBatchEstimate {
  std::size_t begin = 0;
  std::size_t end = 0;
  BatchMemoryEstimateBreakdown breakdown;
};

BatchMemoryPlanner make_batch_memory_planner(
    BatchMemoryOperation operation,
    const std::vector<BatchMemoryTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    cudaStream_t stream);

std::size_t batch_memory_fixed_cost_bytes(const BatchMemoryPlanner& planner);
std::size_t estimate_compress_retained_output_bound_bytes(
    const BatchMemoryPlanner& planner);
std::size_t estimate_compress_final_exp_payload_bound_bytes(
    const BatchMemoryPlanner& planner);
std::size_t estimate_compress_final_sm_payload_bytes(
    const BatchMemoryPlanner& planner);

BatchMemoryEstimateBreakdown estimate_batch_memory_breakdown(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end);

std::size_t estimate_batch_decision_variable_bytes(
    const BatchMemoryEstimateBreakdown& breakdown,
    std::size_t retained_workspace_before_this_stream);

std::vector<BatchMemoryBatchEstimate> build_byte_budget_batch_estimates(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t byte_budget);

std::vector<std::size_t> estimate_task_ordering_costs(
    const BatchMemoryPlanner& planner);

} // namespace tensor_cucomp::top::planner
