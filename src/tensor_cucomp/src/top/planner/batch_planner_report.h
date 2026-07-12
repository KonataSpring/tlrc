#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "top/planner/batch_memory_planner.h"
#include "top/planner/codec_options.h"
#include "top/planner/payload_layout.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace tensor_cucomp::top::planner {

inline std::size_t count_nonempty_batch_estimates(
    const std::vector<BatchMemoryBatchEstimate>& ranges) {
  std::size_t out = 0;
  for (const auto& range : ranges) {
    if (range.begin < range.end) {
      out += 1;
    }
  }
  return out;
}

inline std::size_t count_nonempty_batch_estimates(
    const std::vector<std::vector<BatchMemoryBatchEstimate>>& ranges) {
  std::size_t out = 0;
  for (const auto& stream_ranges : ranges) {
    out += count_nonempty_batch_estimates(stream_ranges);
  }
  return out;
}

inline std::vector<BatchMemoryTask> make_compress_batch_memory_tasks(
    const std::vector<TensorTask>& tasks) {
  std::vector<BatchMemoryTask> out;
  out.reserve(tasks.size());
  for (const auto& task : tasks) {
    out.push_back(BatchMemoryTask{
        task.exp_logical_bytes,
        task.sm_logical_bytes,
        0});
  }
  return out;
}

inline std::vector<BatchMemoryTask> make_decompress_batch_memory_tasks(
    const std::vector<TensorTask>& tasks) {
  std::vector<BatchMemoryTask> out;
  out.reserve(tasks.size());
  for (const auto& task : tasks) {
    const auto* desc = task.package_desc;
    const std::size_t exp_stored_bytes =
        (desc == nullptr) ? task.exp_compressed.compressed_bytes : desc->exp_stored_bytes;
    out.push_back(BatchMemoryTask{
        task.exp_logical_bytes,
        task.sm_logical_bytes,
        exp_stored_bytes});
  }
  return out;
}

inline BatchMemoryPlanner make_compress_batch_memory_planner(
    const std::vector<TensorTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& sched,
    cudaStream_t stream) {
  return make_batch_memory_planner(
      BatchMemoryOperation::COMPRESS,
      make_compress_batch_memory_tasks(tasks),
      codec_opts_for_exp_part(codec_opts),
      sched,
      stream);
}

inline BatchMemoryPlanner make_decompress_batch_memory_planner(
    const std::vector<TensorTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& sched,
    cudaStream_t stream) {
  return make_batch_memory_planner(
      BatchMemoryOperation::DECOMPRESS,
      make_decompress_batch_memory_tasks(tasks),
      codec_opts_for_exp_part(codec_opts),
      sched,
      stream);
}

inline std::vector<std::size_t> make_task_index_sequence(std::size_t task_count) {
  std::vector<std::size_t> indices(task_count);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  return indices;
}

inline std::vector<TensorInfo> make_task_infos(const std::vector<TensorTask>& tasks) {
  std::vector<TensorInfo> infos;
  infos.reserve(tasks.size());
  for (const auto& task : tasks) {
    infos.push_back(task.info);
  }
  return infos;
}

struct BatchBudgetSnapshot {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  double fraction = 0.0;
  std::size_t scaled_bytes = 0;
  std::size_t usable_bytes = 1;
  std::string source;
};

inline BatchBudgetSnapshot make_batch_budget_snapshot(
    const SchedulerOptions& sched,
    std::size_t resolved_byte_budget) {
  BatchBudgetSnapshot snapshot;
  snapshot.fraction = sched.batch_memory_fraction;
  snapshot.usable_bytes = resolved_byte_budget;
  snapshot.source = "auto_cuda_mem";

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (err == cudaSuccess) {
    snapshot.free_bytes = free_bytes;
    snapshot.total_bytes = total_bytes;
    const long double scaled =
        static_cast<long double>(free_bytes) *
        static_cast<long double>(sched.batch_memory_fraction);
    constexpr std::size_t kSizeTMax = std::numeric_limits<std::size_t>::max();
    snapshot.scaled_bytes =
        (scaled <= 0.0L)
            ? 0
            : (scaled >= static_cast<long double>(kSizeTMax))
                  ? kSizeTMax
                  : static_cast<std::size_t>(scaled);
  } else {
    cudaGetLastError();
  }
  return snapshot;
}

inline std::size_t resolve_auto_batch_byte_budget(const SchedulerOptions& sched) {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  common::check_cuda(
      cudaMemGetInfo(&free_bytes, &total_bytes),
      "cudaMemGetInfo failed while resolving byte-aware batch budget");
  static_cast<void>(total_bytes);

  const long double scaled =
      static_cast<long double>(free_bytes) *
      static_cast<long double>(sched.batch_memory_fraction);
  constexpr std::size_t kSizeTMax = std::numeric_limits<std::size_t>::max();
  const std::size_t scaled_bytes =
      (scaled <= 0.0L)
          ? 0
          : (scaled >= static_cast<long double>(kSizeTMax))
                ? kSizeTMax
                : static_cast<std::size_t>(scaled);
  return std::max<std::size_t>(1, scaled_bytes);
}

inline void initialize_batch_planner_report(
    BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const SchedulerOptions& sched,
    ExecutionMode execution_mode,
    std::size_t stream_count,
    std::size_t max_rounds,
    std::size_t planned_batch_count,
    std::size_t resolved_byte_budget) {
  report = BatchPlannerReport{};
  report.enabled = 1;
  report.execution_mode = execution_mode;
  report.task_count = planner.tasks.size();
  report.stream_count = stream_count;
  report.max_rounds = max_rounds;
  report.resolved_byte_budget = resolved_byte_budget;
  report.fixed_cost_bytes = batch_memory_fixed_cost_bytes(planner);
  const BatchBudgetSnapshot budget =
      make_batch_budget_snapshot(sched, resolved_byte_budget);
  report.budget_source = budget.source;
  report.cuda_free_mem_bytes = budget.free_bytes;
  report.cuda_total_mem_bytes = budget.total_bytes;
  report.batch_memory_fraction = budget.fraction;
  report.batch_memory_fraction_scaled_bytes = budget.scaled_bytes;
  report.usable_memory_bytes = budget.usable_bytes;
  report.planned_batch_count = planned_batch_count;
  report.stream_planned_batch_counts.assign(stream_count, 0);
  report.stream_planned_tensor_counts.assign(stream_count, 0);
  report.stream_planned_variable_bytes.assign(stream_count, 0);
  report.stream_planned_total_bytes.assign(stream_count, 0);
  report.round_planned_active_stream_counts.assign(max_rounds, 0);
  report.round_planned_variable_bytes.assign(max_rounds, 0);
  report.round_planned_total_bytes.assign(max_rounds, 0);
  report.round_planned_retained_output_before_bytes.assign(max_rounds, 0);
  report.round_planned_retained_output_after_bytes.assign(max_rounds, 0);
  report.round_planned_retained_workspace_before_bytes.assign(max_rounds, 0);
  report.round_planned_retained_workspace_after_bytes.assign(max_rounds, 0);
  report.round_planned_global_bytes.assign(max_rounds, 0);
  report.planned_batches.reserve(planned_batch_count);
  report.executed_batches.reserve(planned_batch_count);
}

inline void merge_batch_planner_retry_stats(
    BatchPlannerReport& report,
    const nvcomp_codec::BatchedCodecRetryStats& retry_stats) {
  report.oom_retry_count = common::checked_add(
      report.oom_retry_count,
      retry_stats.oom_retry_count,
      "batch planner oom retry count");
  report.oom_retry_split_count = common::checked_add(
      report.oom_retry_split_count,
      retry_stats.oom_retry_split_count,
      "batch planner oom retry split count");
  report.oom_retry_max_depth =
      std::max(report.oom_retry_max_depth, retry_stats.oom_retry_max_depth);
}

inline void merge_batch_planner_split_merge_retry_stats(
    BatchPlannerReport& report,
    const SplitMergeRetryStats& retry_stats) {
  report.split_merge_oom_retry_count = common::checked_add(
      report.split_merge_oom_retry_count,
      retry_stats.oom_retry_count,
      "batch planner split/merge oom retry count");
  report.split_merge_oom_retry_split_count = common::checked_add(
      report.split_merge_oom_retry_split_count,
      retry_stats.oom_retry_split_count,
      "batch planner split/merge oom retry split count");
  report.split_merge_oom_retry_max_depth =
      std::max(report.split_merge_oom_retry_max_depth, retry_stats.oom_retry_max_depth);
}

inline void mark_batched_codec_retry_after_outer_oom(nvcomp_codec::BatchedCodecRetryStats& retry_stats) {
  retry_stats.oom_retry_count = common::checked_add(
      retry_stats.oom_retry_count,
      1,
      "batched codec outer oom retry count");
  for (auto& leaf : retry_stats.leaves) {
    leaf.from_oom_retry = 1;
  }
}

inline BatchMemoryRetainedWorkspace batch_report_retained_workspace(
    const BatchPlannerBatchReport& batch) {
  BatchMemoryRetainedWorkspace retained;
  retained.codec_bytes = batch.estimated_retained_codec_workspace_bytes;
  retained.aux_bytes = batch.estimated_retained_aux_workspace_bytes;
  retained.intermediate_bytes =
      batch.estimated_retained_intermediate_workspace_bytes;
  retained.pack_tensor_bytes =
      batch.estimated_retained_pack_tensor_workspace_bytes;
  retained.pack_subchunk_bytes =
      batch.estimated_retained_pack_subchunk_workspace_bytes;
  retained.compaction_bytes =
      batch.estimated_retained_compaction_workspace_bytes;
  retained.bound_output_bytes =
      batch.estimated_retained_bound_output_workspace_bytes;
  return retained;
}

struct BatchPlannerRetainedWorkspaceContext {
  BatchMemoryRetainedWorkspace this_stream;
  std::size_t other_streams_bytes = 0;
};

inline BatchPlannerRetainedWorkspaceContext batch_planner_retained_workspace_context(
    const BatchPlannerReport& report,
    const BatchPlannerBatchReport& batch) {
  std::vector<BatchMemoryRetainedWorkspace> retained_by_stream(
      std::max(report.stream_count, batch.stream_index + 1));
  auto accumulate_prior = [&](const BatchPlannerBatchReport& prior) {
    const bool prior_round =
        prior.round_index < batch.round_index;
    const bool prior_same_stream_leaf =
        prior.round_index == batch.round_index &&
        prior.stream_index == batch.stream_index &&
        prior.batch_index < batch.batch_index;
    if (!prior_round && !prior_same_stream_leaf) {
      return;
    }
    if (prior.stream_index >= retained_by_stream.size()) {
      retained_by_stream.resize(prior.stream_index + 1);
    }
    retained_by_stream[prior.stream_index] = merge_retained_workspace(
        retained_by_stream[prior.stream_index],
        batch_report_retained_workspace(prior));
  };
  for (const auto& planned : report.planned_batches) {
    accumulate_prior(planned);
  }
  for (const auto& executed : report.executed_batches) {
    if (&executed == &batch) {
      continue;
    }
    accumulate_prior(executed);
  }

  std::size_t retained_total = 0;
  for (const auto& retained : retained_by_stream) {
    retained_total = common::checked_add(
        retained_total,
        retained_workspace_total_bytes(retained),
        "batch planner retained workspace context bytes");
  }
  BatchPlannerRetainedWorkspaceContext context;
  if (batch.stream_index < retained_by_stream.size()) {
    context.this_stream = retained_by_stream[batch.stream_index];
  }
  context.other_streams_bytes =
      retained_total - retained_workspace_total_bytes(context.this_stream);
  return context;
}

inline std::size_t batch_planner_decision_variable_bytes(
    const BatchPlannerBatchReport& batch,
    const BatchMemoryRetainedWorkspace& retained_workspace_before_this_stream) {
  if (batch.estimated_retained_workspace_bytes == 0 &&
      retained_workspace_total_bytes(
          retained_workspace_before_this_stream) == 0) {
    return batch.estimated_variable_bytes;
  }
  const BatchMemoryRetainedWorkspace active_workspace = merge_retained_workspace(
      retained_workspace_before_this_stream,
      batch_report_retained_workspace(batch));
  return common::checked_add(
      batch.estimated_non_workspace_variable_bytes,
      retained_workspace_total_bytes(active_workspace),
      "batch planner decision variable workspace bytes");
}

inline std::size_t batch_planner_decision_context_bytes(
    const BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const BatchPlannerBatchReport& batch,
    std::size_t retained_workspace_other_streams) {
  std::size_t out = 0;
  if (planner.operation == BatchMemoryOperation::COMPRESS) {
    out = common::checked_add(
        out,
        report.estimated_final_sm_payload_bytes,
        "batch planner decision final SM context bytes");
    if (batch.round_index < report.round_planned_retained_output_before_bytes.size()) {
      out = common::checked_add(
          out,
          report.round_planned_retained_output_before_bytes[batch.round_index],
          "batch planner decision retained context bytes");
    }
  }
  return common::checked_add(
      out,
      retained_workspace_other_streams,
      "batch planner decision retained other-stream workspace bytes");
}

inline std::size_t batch_planner_estimated_decision_total_bytes(
    const BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const BatchPlannerBatchReport& batch) {
  const auto workspace_context =
      batch_planner_retained_workspace_context(report, batch);
  const std::size_t decision_variable = batch_planner_decision_variable_bytes(
      batch,
      workspace_context.this_stream);
  const std::size_t fixed_plus_context = common::checked_add(
      report.fixed_cost_bytes,
      batch_planner_decision_context_bytes(
          report,
          planner,
          batch,
          workspace_context.other_streams_bytes),
      "batch planner fixed+decision context bytes");
  return common::checked_add(
      fixed_plus_context,
      decision_variable,
      "batch planner batch decision estimated bytes");
}

inline void populate_batch_planner_batch_report(
    BatchPlannerBatchReport& batch,
    const BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end,
    std::size_t stream_index,
    std::size_t round_index,
    std::size_t byte_budget,
    std::size_t retry_depth,
    int from_oom_retry,
    const std::vector<TensorInfo>* task_infos,
    const std::vector<std::size_t>* actual_exp_stored_bytes,
    const BatchMemoryEstimateBreakdown* cached_breakdown,
    const nvcomp_codec::ScratchStats* actual_scratch) {
  batch.round_index = round_index;
  batch.stream_index = stream_index;
  batch.begin = begin;
  batch.end = end;
  batch.tensor_count = end - begin;
  batch.byte_budget = byte_budget;
  batch.retry_depth = retry_depth;
  batch.from_oom_retry = from_oom_retry;

  const BatchMemoryEstimateBreakdown computed_breakdown =
      (cached_breakdown == nullptr)
          ? estimate_batch_memory_breakdown(planner, task_indices, begin, end)
          : BatchMemoryEstimateBreakdown{};
  const BatchMemoryEstimateBreakdown& breakdown =
      (cached_breakdown == nullptr) ? computed_breakdown : *cached_breakdown;
  batch.estimated_variable_bytes = breakdown.variable_bytes;
  batch.estimated_non_workspace_variable_bytes =
      breakdown.non_workspace_variable_bytes;
  batch.estimated_exp_tmp_bytes = breakdown.exp_tmp_bytes;
  batch.estimated_sm_tmp_bytes = breakdown.sm_tmp_bytes;
  batch.estimated_exp_stored_bytes = breakdown.exp_stored_bytes;
  batch.estimated_compressed_output_bound_bytes =
      breakdown.compressed_output_bound_bytes;
  batch.estimated_aux_bytes = breakdown.aux_bytes;
  batch.estimated_retained_output_bytes = breakdown.retained_output_bytes;
  batch.estimated_retained_workspace_bytes = breakdown.retained_workspace_bytes;
  batch.estimated_retained_codec_workspace_bytes =
      breakdown.retained_workspace.codec_bytes;
  batch.estimated_retained_aux_workspace_bytes =
      breakdown.retained_workspace.aux_bytes;
  batch.estimated_retained_intermediate_workspace_bytes =
      breakdown.retained_workspace.intermediate_bytes;
  batch.estimated_retained_pack_tensor_workspace_bytes =
      breakdown.retained_workspace.pack_tensor_bytes;
  batch.estimated_retained_pack_subchunk_workspace_bytes =
      breakdown.retained_workspace.pack_subchunk_bytes;
  batch.estimated_retained_pack_workspace_bytes = common::checked_add(
      batch.estimated_retained_pack_tensor_workspace_bytes,
      batch.estimated_retained_pack_subchunk_workspace_bytes,
      "batch report retained pack workspace bytes");
  batch.estimated_retained_compaction_workspace_bytes =
      breakdown.retained_workspace.compaction_bytes;
  batch.estimated_retained_bound_output_workspace_bytes =
      breakdown.retained_workspace.bound_output_bytes;
  batch.estimated_pack_phase_bytes = breakdown.pack_phase_bytes;
  batch.estimated_compact_phase_bytes = breakdown.compact_phase_bytes;
  batch.estimated_split_phase_bytes = breakdown.split_phase_bytes;
  batch.estimated_codec_phase_bytes = breakdown.codec_phase_bytes;
  batch.estimated_bound_source = breakdown.bound_source;
  batch.estimated_total_bytes =
      batch_planner_estimated_decision_total_bytes(report, planner, batch);
  if (actual_scratch != nullptr) {
    batch.actual_scratch_peak_bytes = actual_scratch->peak_bytes;
    batch.actual_scratch_total_allocated_bytes =
        actual_scratch->total_allocated_bytes;
    batch.actual_scratch_allocation_count =
        actual_scratch->allocation_count;
    batch.actual_scratch_free_count = actual_scratch->free_count;
    batch.actual_scratch_max_single_allocation_bytes =
        actual_scratch->max_single_allocation_bytes;
  }

  batch.task_indices.reserve(batch.tensor_count);
  batch.tensor_indices.reserve(batch.tensor_count);
  batch.tensor_names.reserve(batch.tensor_count);
  batch.layer_names.reserve(batch.tensor_count);
  for (std::size_t i = begin; i < end; ++i) {
    const std::size_t task_index = task_indices[i];
    if (task_index >= planner.tasks.size()) {
      common::throw_invalid("batch planner report task index exceeds task count");
    }
    batch.task_indices.push_back(task_index);
    const BatchMemoryTask& task = planner.tasks[task_index];
    batch.exp_logical_bytes = common::checked_add(
        batch.exp_logical_bytes,
        task.exp_logical_bytes,
        "batch report exp logical bytes");
    batch.sm_logical_bytes = common::checked_add(
        batch.sm_logical_bytes,
        task.sm_logical_bytes,
        "batch report sm logical bytes");
    const std::size_t actual_stored =
        (actual_exp_stored_bytes != nullptr &&
         task_index < actual_exp_stored_bytes->size())
            ? (*actual_exp_stored_bytes)[task_index]
            : task.exp_stored_bytes;
    batch.exp_stored_bytes = common::checked_add(
        batch.exp_stored_bytes,
        actual_stored,
        "batch report exp stored bytes");

    if (task_infos != nullptr && task_index < task_infos->size()) {
      const TensorInfo& info = (*task_infos)[task_index];
      batch.input_storage_bytes = common::checked_add(
          batch.input_storage_bytes,
          info.storage_byte_size,
          "batch report input storage bytes");
      batch.tensor_indices.push_back(info.tensor_index);
      batch.tensor_names.push_back(info.name);
      batch.layer_names.push_back(info.layer_name);
    } else {
      batch.tensor_indices.push_back(task_index);
      batch.tensor_names.push_back({});
      batch.layer_names.push_back({});
    }
  }
}

inline void add_planned_batch_aggregates(
    BatchPlannerReport& report,
    const BatchPlannerBatchReport& batch) {
  if (batch.stream_index >= report.stream_planned_batch_counts.size()) {
    report.stream_planned_batch_counts.resize(batch.stream_index + 1, 0);
    report.stream_planned_tensor_counts.resize(batch.stream_index + 1, 0);
    report.stream_planned_variable_bytes.resize(batch.stream_index + 1, 0);
    report.stream_planned_total_bytes.resize(batch.stream_index + 1, 0);
  }
  if (batch.round_index >= report.round_planned_active_stream_counts.size()) {
    report.round_planned_active_stream_counts.resize(batch.round_index + 1, 0);
    report.round_planned_variable_bytes.resize(batch.round_index + 1, 0);
    report.round_planned_total_bytes.resize(batch.round_index + 1, 0);
    report.round_planned_retained_workspace_before_bytes.resize(batch.round_index + 1, 0);
    report.round_planned_retained_workspace_after_bytes.resize(batch.round_index + 1, 0);
  }

  report.stream_planned_batch_counts[batch.stream_index] += 1;
  report.stream_planned_tensor_counts[batch.stream_index] = common::checked_add(
      report.stream_planned_tensor_counts[batch.stream_index],
      batch.tensor_count,
      "stream planned tensor count");
  report.stream_planned_variable_bytes[batch.stream_index] = common::checked_add(
      report.stream_planned_variable_bytes[batch.stream_index],
      batch.estimated_variable_bytes,
      "stream planned variable bytes");
  report.stream_planned_total_bytes[batch.stream_index] = common::checked_add(
      report.stream_planned_total_bytes[batch.stream_index],
      batch.estimated_total_bytes,
      "stream planned total bytes");

  const bool first_batch_in_round =
      report.round_planned_active_stream_counts[batch.round_index] == 0;
  report.round_planned_active_stream_counts[batch.round_index] += 1;
  report.round_planned_variable_bytes[batch.round_index] = common::checked_add(
      report.round_planned_variable_bytes[batch.round_index],
      batch.estimated_variable_bytes,
      "round planned variable bytes");
  const std::size_t round_total_without_fixed =
      first_batch_in_round
          ? report.fixed_cost_bytes
          : report.round_planned_total_bytes[batch.round_index];
  report.round_planned_total_bytes[batch.round_index] = common::checked_add(
      round_total_without_fixed,
      batch.estimated_variable_bytes,
      "round planned total bytes");
}

inline void append_batch_planner_planned_batch_report(
    BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    const BatchMemoryBatchEstimate& planned_batch,
    std::size_t stream_index,
    std::size_t round_index,
    std::size_t byte_budget,
    const std::vector<TensorInfo>* task_infos = nullptr) {
  if (planned_batch.begin >= planned_batch.end) {
    return;
  }

  BatchPlannerBatchReport batch;
  batch.batch_index = report.planned_batches.size();
  populate_batch_planner_batch_report(
      batch,
      report,
      planner,
      task_indices,
      planned_batch.begin,
      planned_batch.end,
      stream_index,
      round_index,
      byte_budget,
      0,
      0,
      task_infos,
      nullptr,
      &planned_batch.breakdown,
      nullptr);
  add_planned_batch_aggregates(report, batch);
  report.planned_batches.push_back(std::move(batch));
}

inline void finalize_batch_planner_global_estimates(
    BatchPlannerReport& report,
    const BatchMemoryPlanner& planner) {
  report.estimated_final_exp_payload_bytes =
      estimate_compress_final_exp_payload_bound_bytes(planner);
  report.estimated_final_sm_payload_bytes =
      estimate_compress_final_sm_payload_bytes(planner);
  report.estimated_retained_exp_output_bytes =
      estimate_compress_retained_output_bound_bytes(planner);

  if (report.round_planned_retained_output_before_bytes.size() < report.max_rounds) {
    report.round_planned_retained_output_before_bytes.resize(report.max_rounds, 0);
    report.round_planned_retained_output_after_bytes.resize(report.max_rounds, 0);
    report.round_planned_retained_workspace_before_bytes.resize(report.max_rounds, 0);
    report.round_planned_retained_workspace_after_bytes.resize(report.max_rounds, 0);
    report.round_planned_global_bytes.resize(report.max_rounds, 0);
  }

  std::vector<std::size_t> retained_by_round(report.max_rounds, 0);
  for (const auto& batch : report.planned_batches) {
    if (batch.round_index >= retained_by_round.size()) {
      retained_by_round.resize(batch.round_index + 1, 0);
      report.round_planned_retained_output_before_bytes.resize(batch.round_index + 1, 0);
      report.round_planned_retained_output_after_bytes.resize(batch.round_index + 1, 0);
      report.round_planned_retained_workspace_before_bytes.resize(batch.round_index + 1, 0);
      report.round_planned_retained_workspace_after_bytes.resize(batch.round_index + 1, 0);
      report.round_planned_global_bytes.resize(batch.round_index + 1, 0);
      report.max_rounds = std::max(report.max_rounds, batch.round_index + 1);
    }
    retained_by_round[batch.round_index] = common::checked_add(
        retained_by_round[batch.round_index],
        batch.estimated_retained_output_bytes,
        "batch planner retained output bytes by round");
  }

  std::size_t retained_before = 0;
  std::vector<BatchMemoryRetainedWorkspace> retained_workspace_by_stream(
      report.stream_count);
  report.max_estimated_round_global_bytes = 0;
  for (std::size_t round = 0; round < report.max_rounds; ++round) {
    std::size_t retained_workspace_before = 0;
    for (const auto& retained : retained_workspace_by_stream) {
      retained_workspace_before = common::checked_add(
          retained_workspace_before,
          retained_workspace_total_bytes(retained),
          "batch planner retained workspace before round");
    }
    report.round_planned_retained_output_before_bytes[round] = retained_before;
    report.round_planned_retained_workspace_before_bytes[round] =
        retained_workspace_before;
    const std::size_t retained_after = common::checked_add(
        retained_before,
        round < retained_by_round.size() ? retained_by_round[round] : 0,
        "batch planner retained output after round");
    report.round_planned_retained_output_after_bytes[round] = retained_after;

    std::size_t round_decision_variable_bytes = 0;
    std::size_t round_active_retained_workspace_before = 0;
    for (const auto& batch : report.planned_batches) {
      if (batch.round_index != round) {
        continue;
      }
      if (batch.stream_index >= retained_workspace_by_stream.size()) {
        retained_workspace_by_stream.resize(batch.stream_index + 1);
      }
      round_decision_variable_bytes = common::checked_add(
          round_decision_variable_bytes,
          batch_planner_decision_variable_bytes(
              batch,
              retained_workspace_by_stream[batch.stream_index]),
          "batch planner round decision variable bytes");
      round_active_retained_workspace_before = common::checked_add(
          round_active_retained_workspace_before,
          retained_workspace_total_bytes(
              retained_workspace_by_stream[batch.stream_index]),
          "batch planner round active retained workspace before bytes");
      retained_workspace_by_stream[batch.stream_index] = merge_retained_workspace(
          retained_workspace_by_stream[batch.stream_index],
          batch_report_retained_workspace(batch));
    }
    if (round_active_retained_workspace_before > retained_workspace_before) {
      common::throw_invalid("batch planner retained workspace accounting invariant failed");
    }
    const std::size_t round_inactive_retained_workspace =
        retained_workspace_before - round_active_retained_workspace_before;
    std::size_t retained_workspace_after = 0;
    for (const auto& retained : retained_workspace_by_stream) {
      retained_workspace_after = common::checked_add(
          retained_workspace_after,
          retained_workspace_total_bytes(retained),
          "batch planner retained workspace after round");
    }
    report.round_planned_retained_workspace_after_bytes[round] =
        retained_workspace_after;

    report.round_planned_variable_bytes[round] = round_decision_variable_bytes;
    report.round_planned_total_bytes[round] = common::checked_add(
        common::checked_add(
            report.fixed_cost_bytes,
            round_inactive_retained_workspace,
            "batch planner round fixed+inactive retained workspace bytes"),
        round_decision_variable_bytes,
        "batch planner round total bytes");
    const std::size_t round_with_sm = common::checked_add(
        report.estimated_final_sm_payload_bytes,
        retained_before,
        "batch planner round sm+retained bytes");
    const std::size_t round_global = common::checked_add(
        round_with_sm,
        report.round_planned_total_bytes[round],
        "batch planner round global bytes");
    report.round_planned_global_bytes[round] = round_global;
    report.max_estimated_round_global_bytes =
        std::max(report.max_estimated_round_global_bytes, round_global);
    retained_before = retained_after;
  }

  std::size_t final_retained_workspace = 0;
  for (const auto& retained : retained_workspace_by_stream) {
    final_retained_workspace = common::checked_add(
        final_retained_workspace,
        retained_workspace_total_bytes(retained),
        "batch planner final retained workspace bytes");
  }
  const std::size_t assembly_without_exp = common::checked_add(
      common::checked_add(
          report.estimated_final_sm_payload_bytes,
          report.estimated_retained_exp_output_bytes,
          "batch planner package assembly sm+retained bytes"),
      final_retained_workspace,
      "batch planner package assembly retained workspace bytes");
  report.estimated_package_assembly_peak_bytes = common::checked_add(
      assembly_without_exp,
      report.estimated_final_exp_payload_bytes,
      "batch planner package assembly peak bytes");

  std::fill(
      report.stream_planned_total_bytes.begin(),
      report.stream_planned_total_bytes.end(),
      0);
  report.max_estimated_batch_bytes = 0;
  for (auto& batch : report.planned_batches) {
    batch.estimated_total_bytes =
        batch_planner_estimated_decision_total_bytes(report, planner, batch);
    if (batch.stream_index >= report.stream_planned_total_bytes.size()) {
      report.stream_planned_total_bytes.resize(batch.stream_index + 1, 0);
    }
    report.stream_planned_total_bytes[batch.stream_index] = common::checked_add(
        report.stream_planned_total_bytes[batch.stream_index],
        batch.estimated_total_bytes,
        "stream planned decision total bytes");
    report.max_estimated_batch_bytes =
        std::max(report.max_estimated_batch_bytes, batch.estimated_total_bytes);
  }

  report.max_estimated_global_memory_bytes = std::max(
      report.max_estimated_round_global_bytes,
      report.estimated_package_assembly_peak_bytes);
  report.estimated_global_peak_exceeds_budget =
      (report.usable_memory_bytes != 0 &&
       report.max_estimated_global_memory_bytes > report.usable_memory_bytes)
          ? 1
          : 0;
}

inline void append_batch_planner_batch_report(
    BatchPlannerReport& report,
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end,
    std::size_t stream_index,
    std::size_t round_index,
    std::size_t byte_budget,
    std::size_t retry_depth,
    int from_oom_retry,
    const std::vector<TensorInfo>* task_infos = nullptr,
    const std::vector<std::size_t>* actual_exp_stored_bytes = nullptr,
    const BatchMemoryEstimateBreakdown* cached_breakdown = nullptr,
    const nvcomp_codec::ScratchStats* actual_scratch = nullptr) {
  if (begin >= end) {
    return;
  }

  BatchPlannerBatchReport batch;
  batch.batch_index = report.executed_batch_count;
  populate_batch_planner_batch_report(
      batch,
      report,
      planner,
      task_indices,
      begin,
      end,
      stream_index,
      round_index,
      byte_budget,
      retry_depth,
      from_oom_retry,
      task_infos,
      actual_exp_stored_bytes,
      cached_breakdown,
      actual_scratch);

  report.executed_batch_count += 1;
  report.max_estimated_batch_bytes =
      std::max(report.max_estimated_batch_bytes, batch.estimated_total_bytes);
  report.max_actual_scratch_peak_bytes = std::max(
      report.max_actual_scratch_peak_bytes,
      batch.actual_scratch_peak_bytes);
  report.total_actual_scratch_allocated_bytes = common::checked_add(
      report.total_actual_scratch_allocated_bytes,
      batch.actual_scratch_total_allocated_bytes,
      "batch planner actual scratch total allocated bytes");
  report.total_actual_scratch_allocation_count = common::checked_add(
      report.total_actual_scratch_allocation_count,
      batch.actual_scratch_allocation_count,
      "batch planner actual scratch allocation count");
  report.executed_batches.push_back(std::move(batch));
}

inline void apply_batch_planner_runtime_to_executed_batches(
    BatchPlannerReport& report,
    std::size_t stream_index,
    std::size_t round_index,
    double split_ms,
    double compress_ms,
    double decompress_ms,
    double merge_ms) {
  std::size_t total_weight = 0;
  std::size_t matching_count = 0;
  for (const auto& batch : report.executed_batches) {
    if (batch.stream_index != stream_index || batch.round_index != round_index) {
      continue;
    }
    ++matching_count;
    total_weight = common::checked_add(
        total_weight,
        std::max<std::size_t>(1, batch.estimated_variable_bytes),
        "batch runtime distribution weight");
  }
  if (matching_count == 0) {
    return;
  }

  auto apply_to = [&](std::vector<BatchPlannerBatchReport>& batches) {
    for (auto& batch : batches) {
      if (batch.stream_index != stream_index || batch.round_index != round_index) {
        continue;
      }
      const double share =
          (total_weight == 0)
              ? (1.0 / static_cast<double>(matching_count))
              : (static_cast<double>(std::max<std::size_t>(
                     1,
                     batch.estimated_variable_bytes)) /
                 static_cast<double>(total_weight));
      batch.split_ms += split_ms * share;
      batch.compress_ms += compress_ms * share;
      batch.decompress_ms += decompress_ms * share;
      batch.merge_ms += merge_ms * share;
      batch.total_ms =
          batch.split_ms + batch.compress_ms + batch.decompress_ms + batch.merge_ms;
    }
  };

  apply_to(report.executed_batches);
}

inline std::size_t resolve_stream_count(const SchedulerOptions& sched, std::size_t task_count) {
  if (task_count == 0) return 0;
  const std::size_t suggested = (sched.max_concurrent_streams == 0)
                                    ? std::min<std::size_t>(task_count, 4)
                                    : sched.max_concurrent_streams;
  return std::max<std::size_t>(1, std::min<std::size_t>(task_count, suggested));
}

} // namespace tensor_cucomp::top::planner

