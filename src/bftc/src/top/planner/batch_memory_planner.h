#pragma once

#include "bftc/bftc.h"
#include "common/enum_domain.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <memory>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace bftc::top::planner {

enum class BatchMemoryOperation {
  COMPRESS = 0,
  DECOMPRESS = 1
};

inline constexpr std::pair<const char*, BatchMemoryOperation> kBatchMemoryOperations[] = {
    {"COMPRESS", BatchMemoryOperation::COMPRESS}, {"DECOMPRESS", BatchMemoryOperation::DECOMPRESS}};

inline bool is_compression_operation(BatchMemoryOperation operation) {
  common::require_enum(kBatchMemoryOperations, operation, "planner operation");
  return operation == BatchMemoryOperation::COMPRESS;
}

struct BatchMemoryTask {
  std::size_t exp_logical_bytes = 0;
  std::size_t sm_logical_bytes = 0;
  std::size_t exp_stored_bytes = 0;
  bool needs_arena = true;
};
struct BatchMemoryIndex;

struct BatchMemoryPlanner {
  BatchMemoryOperation operation = BatchMemoryOperation::COMPRESS;
  CodecOptions codec_opts{};
  SchedulerOptions scheduler_opts{};
  std::vector<BatchMemoryTask> tasks;
  std::vector<std::size_t> compress_output_bound_bytes;
  std::vector<std::uint8_t> compress_output_bound_sources;
  std::vector<std::size_t> intermediate_slab_bounds;
  mutable std::unordered_map<std::string, std::size_t> workspace_cache;
  std::size_t arena_alignment = alignof(std::max_align_t);
  std::shared_ptr<const BatchMemoryIndex> range_index;
};
// Build after tasks, ordering and alignment are finalized; indexed inputs remain
// immutable for the lifetime of this per-operation planner.
void prepare_batch_memory_index(BatchMemoryPlanner&, const std::vector<std::size_t>&);

struct BatchMemoryRetainedWorkspace {
  std::size_t codec_bytes = 0;
  std::size_t aux_bytes = 0;
  std::size_t intermediate_bytes = 0;
  std::size_t pack_tensor_bytes = 0;
  std::size_t pack_subchunk_bytes = 0;
  std::size_t compaction_bytes = 0;
  std::size_t bound_output_bytes = 0;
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
  BatchMemoryRetainedWorkspace retained_workspace;
  std::size_t non_workspace_variable_bytes = 0;
  std::size_t pack_phase_bytes = 0;
  std::size_t compact_phase_bytes = 0;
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


BatchMemoryEstimateBreakdown estimate_batch_memory_breakdown(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end);

std::size_t estimate_batch_decision_variable_bytes(
    const BatchMemoryEstimateBreakdown& breakdown,
    const BatchMemoryRetainedWorkspace& retained_workspace_before_this_stream);

BatchMemoryRetainedWorkspace merge_retained_workspace(
    const BatchMemoryRetainedWorkspace& retained,
    const BatchMemoryEstimateBreakdown& breakdown);

BatchMemoryRetainedWorkspace merge_retained_workspace(
    const BatchMemoryRetainedWorkspace& retained,
    const BatchMemoryRetainedWorkspace& required);

std::size_t retained_workspace_total_bytes(
    const BatchMemoryRetainedWorkspace& retained);



} // namespace bftc::top::planner
