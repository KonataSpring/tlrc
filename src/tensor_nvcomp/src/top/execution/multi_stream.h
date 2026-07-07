#pragma once

#include "tensor_nvcomp.h"
#include "top/planner/batch_memory_planner.h"
#include "common/cuda_utils.h"
#include "top/planner/plan_internal.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace tensor_nvcomp::top::execution {

struct StreamTaskBuckets {
  std::vector<std::vector<std::size_t>> buckets;
};

struct PerStreamBatchPlan {
  std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>> batches;
  std::size_t max_rounds = 0;
  std::size_t resolved_byte_budget = 0;
  std::size_t batch_byte_budget = 0;
};

StreamTaskBuckets assign_tasks_by_cost(
    const std::vector<std::size_t>& task_costs,
    std::size_t stream_count);

PerStreamBatchPlan build_per_stream_batches(
    const StreamTaskBuckets& task_buckets,
    const top::planner::BatchMemoryPlanner& memory_planner,
    const SchedulerOptions& scheduler_opts);

std::vector<common::ScopedEventPair> make_round_events(
    std::size_t stream_count,
    bool collect_metrics);

template <typename IndexFn, typename WeightFn>
void distribute_bucket_metric(
    std::size_t count,
    IndexFn index_at,
    double bucket_ms,
    WeightFn weight_for_idx,
    std::vector<double>& out_ms,
    const char* bucket_weight_what) {
  std::size_t bucket_weight = 0;
  for (std::size_t i = 0; i < count; ++i) {
    bucket_weight = common::checked_add(
        bucket_weight,
        weight_for_idx(index_at(i)),
        bucket_weight_what);
  }

  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t idx = index_at(i);
    const std::size_t task_weight = weight_for_idx(idx);
    out_ms[idx] +=
        (bucket_weight == 0)
            ? 0.0
            : bucket_ms *
                  (static_cast<double>(task_weight) /
                   static_cast<double>(bucket_weight));
  }
}

// Multi-stream split + batched compress for the EXP part.
//
// The caller owns `workers` and is responsible for any final synchronization
// and exception guarding. This function does NOT sync workers at exit; the
// caller is expected to enqueue subsequent stream-ordered operations
// (typically the assembly D2D copies into the final exp_payload) on the same
// workers and then perform a single final sync. This avoids creating a second
// disjoint set of streams for assembly and avoids re-waiting on
// scheduler_opts.external_stream a second time.
//
// Stream invariants on entry:
//   - `workers.streams.size()` must equal task_buckets.buckets.size().
//   - workers may have already issued a dependency wait on
//     scheduler_opts.external_stream (handled by common::WorkerStreams ctor).
//
// Stream invariants on exit:
//   - All compress kernels and the per-tensor sm-payload D2D copies are
//     queued on `workers.streams[s]` for s in [0, stream_count).
//   - The HIGH_LEVEL batched finalize per stream-round has already host-synced
//     each active stream as part of its size readback, so the streams are
//     "safe to read from" without further explicit sync. The caller may
//     enqueue further stream-ordered operations and is responsible for the
//     final sync.
void execute_multistream_split_and_batched_compress_exp(
    common::WorkerStreams& workers,
    const std::vector<TensorInfo>& tensors,
    const std::vector<const uint8_t*>& packed_input_ptrs,
    const std::vector<std::size_t>& exp_logical_bytes,
    const std::vector<std::size_t>& sm_logical_bytes,
    uint8_t* sm_payload_base,
    const std::vector<std::size_t>& sm_payload_offsets,
    const SplitMergeOptions& split_merge_opts,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    const StreamTaskBuckets& task_buckets,
    const top::planner::BatchMemoryPlanner& memory_planner,
    const PerStreamBatchPlan& batch_plan,
    std::vector<CompressedBuffer>& out_exp_compressed,
    std::vector<double>& out_split_ms,
    std::vector<double>& out_compress_ms,
    double& out_split_wall_ms,
    double& out_compress_wall_ms,
    double& out_codec_finalize_sync_ms,
    bool collect_metrics,
    BatchPlannerReport* batch_planner_report = nullptr);

void execute_multistream_batched_decompress_exp_and_merge(
    const std::vector<TensorInfo>& tensors,
    const std::vector<const uint8_t*>& d_exp_payload_ptrs,
    const std::vector<std::size_t>& exp_stored_bytes,
    const std::vector<std::size_t>& exp_logical_bytes,
    const std::vector<std::vector<std::uint32_t>>& exp_low_level_subchunk_sizes,
    const std::vector<const uint8_t*>& d_sm_payload_ptrs,
    const std::vector<uint8_t*>& packed_output_ptrs,
    const SplitMergeOptions& split_merge_opts,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    const StreamTaskBuckets& task_buckets,
    const top::planner::BatchMemoryPlanner& memory_planner,
    std::vector<double>& out_decompress_ms,
    std::vector<double>& out_merge_ms,
    double& out_decompress_wall_ms,
    double& out_merge_wall_ms,
    bool collect_metrics,
    BatchPlannerReport* batch_planner_report = nullptr);

} // namespace tensor_nvcomp::top::execution
