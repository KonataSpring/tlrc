#include "top/planner/batch_memory_planner.h"

#include "nvcomp_codec/high_level/batch_output_compaction.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "common/common_internal.h"
#include "top/planner/backend_selection.h"
#include "top/planner/output_bounds.h"
#include "top/planner/workspace_queries.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bftc::top::planner {

namespace {

std::size_t ceil_div_nonzero(std::size_t bytes, std::size_t divisor) {
  if (bytes == 0) return 0;
  return 1 + ((bytes - 1) / divisor);
}

std::size_t chunk_count_for_bytes(std::size_t bytes, std::size_t chunk_size) {
  return ceil_div_nonzero(bytes, std::max<std::size_t>(1, chunk_size));
}

struct BatchStats {
  std::size_t active_count = 0;
  std::size_t exp_bytes = 0;
  std::size_t exp_arena_bytes = 0;
  std::size_t sm_bytes = 0;
  std::size_t stored_bytes = 0;
  std::size_t output_bound_bytes = 0;
  std::size_t output_bound_arena_bytes = 0;
  std::uint8_t output_bound_source_mask = kBoundSourceNone;
  std::size_t intermediate_chunk_slab_bound_bytes = 0;
  std::size_t chunk_count = 0;
  std::size_t max_chunk_bytes = 0;
};

std::size_t aligned_append(
    std::size_t cursor,
    std::size_t bytes,
    std::size_t alignment,
    const char* what) {
  if (bytes == 0) {
    return cursor;
  }
  const std::size_t remainder = cursor % alignment;
  if (remainder != 0) {
    cursor = common::checked_add(cursor, alignment - remainder, what);
  }
  return common::checked_add(cursor, bytes, what);
}

void add_task_to_batch_stats(
    const BatchMemoryPlanner& planner,
    std::size_t task_index,
    BatchStats& stats) {
  if (task_index >= planner.tasks.size()) {
    common::throw_invalid("batch memory task index exceeds task count");
  }

  const std::size_t chunk_size = std::max<std::size_t>(1, planner.codec_opts.chunk_size);
  const BatchMemoryTask& task = planner.tasks[task_index];
  stats.exp_bytes = common::checked_add(stats.exp_bytes, task.exp_logical_bytes, "batch exp bytes");
  stats.exp_arena_bytes = aligned_append(
      stats.exp_arena_bytes,
      task.exp_logical_bytes,
      planner.arena_alignment,
      "batch EXP arena bytes");
  stats.sm_bytes = common::checked_add(stats.sm_bytes, task.sm_logical_bytes, "batch sm bytes");
  stats.stored_bytes = common::checked_add(stats.stored_bytes, task.exp_stored_bytes, "batch stored bytes");
  if (task_index < planner.compress_output_bound_bytes.size()) {
    stats.output_bound_bytes = common::checked_add(
        stats.output_bound_bytes,
        planner.compress_output_bound_bytes[task_index],
        "batch output bound bytes");
    stats.output_bound_arena_bytes = aligned_append(
        stats.output_bound_arena_bytes,
        planner.compress_output_bound_bytes[task_index],
        8,
        "batch packed output arena bytes");
  }
  if (task_index < planner.compress_output_bound_sources.size()) {
    const std::uint8_t source_mask = planner.compress_output_bound_sources[task_index];
    stats.output_bound_source_mask |= source_mask;
    if ((source_mask & kBoundSourceLowLevel) != 0) {
      stats.intermediate_chunk_slab_bound_bytes = aligned_append(
          stats.intermediate_chunk_slab_bound_bytes,
          nvcomp_codec::low_level_intermediate_chunk_slab_bound_bytes(
              planner.codec_opts,
              task.exp_logical_bytes),
          8,
          "batch low-level intermediate chunk slab bound bytes");
    }
  }
  if (task.exp_logical_bytes == 0) {
    return;
  }
  stats.active_count += 1;
  stats.chunk_count = common::checked_add(
      stats.chunk_count,
      chunk_count_for_bytes(task.exp_logical_bytes, chunk_size),
      "batch nvCOMP chunk count");
  stats.max_chunk_bytes = std::max(
      stats.max_chunk_bytes,
      std::min(task.exp_logical_bytes, chunk_size));
}

BatchStats collect_batch_stats(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end) {
  if (begin > end || end > task_indices.size()) {
    common::throw_invalid("batch memory estimate range is invalid");
  }

  BatchStats stats;
  for (std::size_t local = begin; local < end; ++local) {
    add_task_to_batch_stats(planner, task_indices[local], stats);
  }
  return stats;
}

std::size_t high_level_aux_device_bytes(std::size_t active_count) {
  if (active_count == 0) return 0;
  return common::checked_mul(
      active_count,
      common::checked_add(sizeof(std::size_t), sizeof(nvcompStatus_t), "batch aux record bytes"),
      "batch aux device bytes");
}

std::size_t low_level_aux_device_bytes(std::size_t chunk_count) {
  if (chunk_count == 0) return 0;
  const std::size_t pointer_array_bytes =
      common::checked_mul(2, sizeof(void*), "LOW_LEVEL aux pointer arrays");
  const std::size_t size_array_bytes =
      common::checked_mul(3, sizeof(std::size_t), "LOW_LEVEL aux size arrays");
  const std::size_t bytes_per_chunk = common::checked_add(
      common::checked_add(
          pointer_array_bytes,
          size_array_bytes,
          "LOW_LEVEL aux pointer+size arrays"),
      sizeof(nvcompStatus_t),
      "LOW_LEVEL aux status array");
  return common::checked_mul(
      chunk_count,
      bytes_per_chunk,
      "LOW_LEVEL aux device bytes");
}

std::size_t compress_split_phase_bytes(
    std::size_t exp_tmp_bytes,
    std::size_t sm_tmp_bytes) {
  return common::checked_add(
      exp_tmp_bytes,
      sm_tmp_bytes,
      "compress split phase bytes");
}

std::size_t compress_codec_phase_bytes(
    std::size_t exp_tmp_bytes,
    std::size_t compressed_output_bound_bytes,
    std::size_t nvcomp_workspace_bytes,
    std::size_t aux_bytes) {
  return common::checked_add(
      common::checked_add(
          common::checked_add(
              exp_tmp_bytes,
              compressed_output_bound_bytes,
              "compress codec phase input+output bound"),
          nvcomp_workspace_bytes,
          "compress codec phase nvCOMP workspace"),
      aux_bytes,
      "compress codec phase aux");
}

BatchMemoryEstimateBreakdown make_compress_breakdown(
    const BatchMemoryPlanner& planner,
    const BatchStats& stats) {
  BatchMemoryEstimateBreakdown out;
  const bool uses_low_level =
      (stats.output_bound_source_mask & kBoundSourceLowLevel) != 0;
  const bool uses_single_stream_arena =
      planner.scheduler_opts.execution_mode == ExecutionMode::SINGLE_STREAM;
  out.exp_tmp_bytes =
      uses_single_stream_arena ? stats.exp_arena_bytes : stats.exp_bytes;
  // SERIAL and SINGLE_STREAM write SM directly into their already-accounted
  // final payload. MULTI_STREAM retains its per-task SM scratch path.
  out.sm_tmp_bytes =
      planner.scheduler_opts.execution_mode != ExecutionMode::MULTI_STREAM
          ? 0
          : stats.sm_bytes;
  out.compressed_output_bound_bytes =
      uses_single_stream_arena
          ? stats.output_bound_arena_bytes
          : stats.output_bound_bytes;
  out.retained_output_bytes = out.compressed_output_bound_bytes;
  out.nvcomp_workspace_bytes = query_planner_compress_temp_bytes_cached(
      planner,
      stats.chunk_count,
      stats.max_chunk_bytes,
      stats.exp_bytes);
  const std::size_t aux_record_count =
      uses_low_level
          ? stats.chunk_count
          : stats.active_count;
  out.aux_bytes = uses_low_level
      ? low_level_aux_device_bytes(aux_record_count)
      : high_level_aux_device_bytes(aux_record_count);
  out.split_phase_bytes = compress_split_phase_bytes(
      out.exp_tmp_bytes,
      out.sm_tmp_bytes);
  if (uses_low_level) {
    const std::size_t pack_workspace_bytes =
        nvcomp_codec::low_level_pack_workspace_bound_bytes(
            stats.active_count,
            stats.chunk_count);
    const std::size_t pack_tensor_workspace_bytes =
        nvcomp_codec::low_level_pack_tensor_workspace_bound_bytes(
            stats.active_count);
    const std::size_t pack_subchunk_workspace_bytes =
        nvcomp_codec::low_level_pack_subchunk_workspace_bound_bytes(
            stats.chunk_count);
    const std::size_t intermediate_slab_bytes =
        stats.intermediate_chunk_slab_bound_bytes;
    if (planner.scheduler_opts.workspace_reuse != 0) {
      out.retained_workspace.codec_bytes = out.nvcomp_workspace_bytes;
      out.retained_workspace.aux_bytes = out.aux_bytes;
      out.retained_workspace.intermediate_bytes = intermediate_slab_bytes;
      out.retained_workspace.pack_tensor_bytes =
          pack_tensor_workspace_bytes;
      out.retained_workspace.pack_subchunk_bytes =
          pack_subchunk_workspace_bytes;
      out.retained_workspace_bytes = retained_workspace_total_bytes(
          out.retained_workspace);
    }
    out.codec_phase_bytes = compress_codec_phase_bytes(
        out.exp_tmp_bytes,
        intermediate_slab_bytes,
        out.nvcomp_workspace_bytes,
        out.aux_bytes);
    out.pack_phase_bytes = common::checked_add(
        common::checked_add(
            common::checked_add(
                out.exp_tmp_bytes,
                intermediate_slab_bytes,
                "LOW_LEVEL pack phase input+intermediate"),
            common::checked_add(
                out.compressed_output_bound_bytes,
                pack_workspace_bytes,
                "LOW_LEVEL pack phase packed+workspace"),
            "LOW_LEVEL pack phase output workspace"),
          common::checked_add(
              out.nvcomp_workspace_bytes,
              out.aux_bytes,
              "LOW_LEVEL pack phase retained nvCOMP+aux"),
        "LOW_LEVEL pack phase bytes");
    if (planner.scheduler_opts.workspace_reuse != 0) {
      const std::size_t codec_non_workspace_bytes = out.exp_tmp_bytes;
      const std::size_t pack_non_workspace_bytes = common::checked_add(
          out.exp_tmp_bytes,
          out.compressed_output_bound_bytes,
          "LOW_LEVEL pack phase non-workspace bytes");
      out.non_workspace_variable_bytes = std::max(
          out.split_phase_bytes,
          std::max(codec_non_workspace_bytes, pack_non_workspace_bytes));
    }
    out.variable_bytes = std::max(
        out.split_phase_bytes,
        std::max(out.codec_phase_bytes, out.pack_phase_bytes));
    if (out.non_workspace_variable_bytes == 0) {
      out.non_workspace_variable_bytes = out.variable_bytes;
    }
    out.bound_source = bound_source_mask_to_string(stats.output_bound_source_mask);
    return out;
  }
  out.codec_phase_bytes = compress_codec_phase_bytes(
      out.exp_tmp_bytes,
      out.compressed_output_bound_bytes,
      out.nvcomp_workspace_bytes,
      out.aux_bytes);
  const bool reuse_high_level_staging =
      planner.scheduler_opts.workspace_reuse != 0;
  // nvCOMP managers retain their internal GPU scratch until
  // deallocate_gpu_mem() or manager destruction, independently of the
  // bftc workspace-reuse policy.
  out.retained_workspace.codec_bytes = out.nvcomp_workspace_bytes;
  if (reuse_high_level_staging) {
    out.retained_workspace.aux_bytes = out.aux_bytes;
  }
  if (uses_single_stream_arena) {
    const std::size_t descriptor_bytes =
        nvcomp_codec::high_level::high_level_batch_compaction_device_workspace_bytes(
            stats.active_count);
    out.compact_phase_bytes = common::checked_add(
        common::checked_add(
            common::checked_add(
                out.exp_tmp_bytes,
                out.compressed_output_bound_bytes,
                "HIGH_LEVEL compact phase input+bound arena"),
            out.compressed_output_bound_bytes,
            "HIGH_LEVEL compact phase exact output slab bound"),
        common::checked_add(
            common::checked_add(
                out.nvcomp_workspace_bytes,
                out.aux_bytes,
                "HIGH_LEVEL compact phase retained codec workspace"),
            descriptor_bytes,
            "HIGH_LEVEL compact phase descriptor workspace"),
        "HIGH_LEVEL compact phase bytes");
    if (reuse_high_level_staging) {
      out.retained_workspace.compaction_bytes = descriptor_bytes;
      out.retained_workspace.bound_output_bytes =
          out.compressed_output_bound_bytes;
      const std::size_t codec_non_workspace_bytes = out.exp_tmp_bytes;
      const std::size_t compact_non_workspace_bytes = common::checked_add(
          out.exp_tmp_bytes,
          out.compressed_output_bound_bytes,
          "HIGH_LEVEL compact non-workspace bytes");
      out.non_workspace_variable_bytes = std::max(
          out.split_phase_bytes,
          std::max(
              codec_non_workspace_bytes,
              compact_non_workspace_bytes));
    } else {
      const std::size_t codec_non_workspace_bytes = common::checked_add(
          common::checked_add(
              out.exp_tmp_bytes,
              out.compressed_output_bound_bytes,
              "HIGH_LEVEL codec non-workspace input+output"),
          out.aux_bytes,
          "HIGH_LEVEL codec non-workspace aux");
      const std::size_t compact_non_workspace_bytes = common::checked_add(
          common::checked_add(
              common::checked_add(
                  out.exp_tmp_bytes,
                  out.compressed_output_bound_bytes,
                  "HIGH_LEVEL compact non-workspace input+bound"),
              out.compressed_output_bound_bytes,
              "HIGH_LEVEL compact non-workspace exact output"),
          common::checked_add(
              out.aux_bytes,
              descriptor_bytes,
              "HIGH_LEVEL compact non-workspace aux+descriptor"),
          "HIGH_LEVEL compact non-workspace bytes");
      out.non_workspace_variable_bytes = std::max(
          out.split_phase_bytes,
          std::max(codec_non_workspace_bytes, compact_non_workspace_bytes));
    }
  } else {
    const std::size_t codec_non_workspace_bytes = common::checked_add(
        common::checked_add(
            out.exp_tmp_bytes,
            out.compressed_output_bound_bytes,
            "HIGH_LEVEL codec non-workspace input+output"),
        reuse_high_level_staging ? 0 : out.aux_bytes,
        "HIGH_LEVEL codec non-workspace aux");
    out.non_workspace_variable_bytes = std::max(
        out.split_phase_bytes,
        codec_non_workspace_bytes);
  }
  out.retained_workspace_bytes = retained_workspace_total_bytes(
      out.retained_workspace);
  out.variable_bytes = std::max(
      out.split_phase_bytes,
      std::max(out.codec_phase_bytes, out.compact_phase_bytes));
  if (out.non_workspace_variable_bytes == 0) {
    out.non_workspace_variable_bytes = out.variable_bytes;
  }
  out.bound_source = bound_source_mask_to_string(stats.output_bound_source_mask);
  return out;
}

BatchMemoryEstimateBreakdown make_decompress_breakdown(
    const BatchMemoryPlanner& planner,
    const BatchStats& stats) {
  BatchMemoryEstimateBreakdown out;
  out.exp_tmp_bytes =
      (planner.scheduler_opts.execution_mode == ExecutionMode::SINGLE_STREAM)
          ? stats.exp_arena_bytes
          : stats.exp_bytes;
  out.exp_stored_bytes = stats.stored_bytes;
  out.nvcomp_workspace_bytes = query_planner_decompress_temp_bytes_cached(
      planner,
      stats.chunk_count,
      stats.max_chunk_bytes,
      stats.exp_bytes);
  const bool uses_low_level =
      planner_uses_low_level_backend(planner.codec_opts, planner.scheduler_opts);
  out.aux_bytes = uses_low_level
      ? low_level_aux_device_bytes(stats.chunk_count)
      : high_level_aux_device_bytes(stats.active_count);
  if (uses_low_level && planner.scheduler_opts.workspace_reuse != 0) {
    out.retained_workspace.codec_bytes = out.nvcomp_workspace_bytes;
    out.retained_workspace.aux_bytes = out.aux_bytes;
  } else if (!uses_low_level) {
    out.retained_workspace.codec_bytes = out.nvcomp_workspace_bytes;
    if (planner.scheduler_opts.workspace_reuse != 0) {
      out.retained_workspace.aux_bytes = out.aux_bytes;
    }
  }
  out.retained_workspace_bytes = retained_workspace_total_bytes(
      out.retained_workspace);
  out.codec_phase_bytes = common::checked_add(
      common::checked_add(
          out.exp_tmp_bytes,
          out.nvcomp_workspace_bytes,
          "decompress breakdown exp+nvCOMP workspace"),
      out.aux_bytes,
      "decompress breakdown aux");
  out.variable_bytes = out.codec_phase_bytes;
  if (out.retained_workspace_bytes == 0) {
    out.non_workspace_variable_bytes = out.variable_bytes;
  } else {
    out.non_workspace_variable_bytes = common::checked_add(
        out.exp_tmp_bytes,
        (!uses_low_level && planner.scheduler_opts.workspace_reuse == 0)
            ? out.aux_bytes
            : 0,
        "decompress non-workspace variable bytes");
  }
  out.bound_source = "none";
  return out;
}

BatchMemoryEstimateBreakdown make_breakdown(
    const BatchMemoryPlanner& planner,
    const BatchStats& stats) {
  switch (planner.operation) {
    case BatchMemoryOperation::COMPRESS:
      return make_compress_breakdown(planner, stats);
    case BatchMemoryOperation::DECOMPRESS:
      return make_decompress_breakdown(planner, stats);
  }
  common::throw_invalid("unknown batch memory operation");
}

struct BatchCostAccumulator {
  BatchStats stats;
  std::size_t task_count = 0;

  void reset() {
    stats = BatchStats{};
    task_count = 0;
  }

  void add_task(
      const BatchMemoryPlanner& planner,
      const std::vector<std::size_t>& task_indices,
      std::size_t local_index) {
    if (local_index >= task_indices.size()) {
      common::throw_invalid("batch memory local task index exceeds task count");
    }
    add_task_index(planner, task_indices[local_index]);
  }

  void add_task_index(
      const BatchMemoryPlanner& planner,
      std::size_t task_index) {
    add_task_to_batch_stats(planner, task_index, stats);
    task_count += 1;
  }

  BatchMemoryEstimateBreakdown breakdown(const BatchMemoryPlanner& planner) const {
    return make_breakdown(planner, stats);
  }
};

} // namespace

BatchMemoryPlanner make_batch_memory_planner(
    BatchMemoryOperation operation,
    const std::vector<BatchMemoryTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    cudaStream_t stream) {
  BatchMemoryPlanner planner;
  planner.operation = operation;
  planner.codec_opts = codec_opts;
  planner.scheduler_opts = scheduler_opts;
  planner.tasks = tasks;
  if (operation == BatchMemoryOperation::COMPRESS) {
    const CompressOutputBoundEstimate output_bounds =
        estimate_compress_output_bound_details(
            tasks,
            codec_opts,
            scheduler_opts,
            stream);
    planner.compress_output_bound_bytes = output_bounds.bytes;
    planner.compress_output_bound_sources = output_bounds.sources;
  }
  return planner;
}

std::size_t batch_memory_fixed_cost_bytes(const BatchMemoryPlanner& planner) {
  static_cast<void>(planner);
  return 0;
}

std::size_t estimate_compress_retained_output_bound_bytes(
    const BatchMemoryPlanner& planner) {
  if (planner.operation != BatchMemoryOperation::COMPRESS) {
    return 0;
  }
  const bool aggregate_outputs =
      planner.scheduler_opts.execution_mode == ExecutionMode::SINGLE_STREAM;
  std::size_t total = 0;
  for (const std::size_t bytes : planner.compress_output_bound_bytes) {
    total = aggregate_outputs
                ? aligned_append(
                      total,
                      bytes,
                      8,
                      "estimated retained EXP output bytes")
                : common::checked_add(
                      total,
                      bytes,
                      "estimated retained EXP output bytes");
  }
  return total;
}

std::size_t estimate_compress_final_exp_payload_bound_bytes(
    const BatchMemoryPlanner& planner) {
  if (planner.operation != BatchMemoryOperation::COMPRESS) {
    return 0;
  }
  constexpr std::size_t kPayloadAlignment = 8;
  std::size_t cursor = 0;
  for (const std::size_t bytes : planner.compress_output_bound_bytes) {
    if (bytes == 0) {
      continue;
    }
    const std::size_t remainder = cursor % kPayloadAlignment;
    if (remainder != 0) {
      cursor = common::checked_add(
          cursor,
          kPayloadAlignment - remainder,
          "estimated final EXP payload alignment");
    }
    cursor = common::checked_add(cursor, bytes, "estimated final EXP payload bytes");
  }
  return cursor;
}

std::size_t estimate_compress_final_sm_payload_bytes(
    const BatchMemoryPlanner& planner) {
  if (planner.operation != BatchMemoryOperation::COMPRESS) {
    return 0;
  }
  std::size_t total = 0;
  for (const auto& task : planner.tasks) {
    total = common::checked_add(total, task.sm_logical_bytes, "estimated final SM payload bytes");
  }
  return total;
}

BatchMemoryEstimateBreakdown estimate_batch_memory_breakdown(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t begin,
    std::size_t end) {
  const BatchStats stats = collect_batch_stats(planner, task_indices, begin, end);
  return make_breakdown(planner, stats);
}

std::size_t estimate_batch_decision_variable_bytes(
    const BatchMemoryEstimateBreakdown& breakdown,
    const BatchMemoryRetainedWorkspace& retained_workspace_before_this_stream) {
  if (breakdown.retained_workspace_bytes == 0 &&
      retained_workspace_total_bytes(
          retained_workspace_before_this_stream) == 0) {
    return breakdown.variable_bytes;
  }
  const BatchMemoryRetainedWorkspace active_workspace =
      merge_retained_workspace(
          retained_workspace_before_this_stream,
          breakdown);
  return common::checked_add(
      breakdown.non_workspace_variable_bytes,
      retained_workspace_total_bytes(active_workspace),
      "batch memory decision non-workspace+workspace bytes");
}

BatchMemoryRetainedWorkspace merge_retained_workspace(
    const BatchMemoryRetainedWorkspace& retained,
    const BatchMemoryEstimateBreakdown& breakdown) {
  return merge_retained_workspace(retained, breakdown.retained_workspace);
}

BatchMemoryRetainedWorkspace merge_retained_workspace(
    const BatchMemoryRetainedWorkspace& retained,
    const BatchMemoryRetainedWorkspace& required) {
  BatchMemoryRetainedWorkspace merged = retained;
  merged.codec_bytes = std::max(
      merged.codec_bytes,
      required.codec_bytes);
  merged.aux_bytes = std::max(
      merged.aux_bytes,
      required.aux_bytes);
  merged.intermediate_bytes = std::max(
      merged.intermediate_bytes,
      required.intermediate_bytes);
  merged.pack_tensor_bytes = std::max(
      merged.pack_tensor_bytes,
      required.pack_tensor_bytes);
  merged.pack_subchunk_bytes = std::max(
      merged.pack_subchunk_bytes,
      required.pack_subchunk_bytes);
  merged.compaction_bytes = std::max(
      merged.compaction_bytes,
      required.compaction_bytes);
  merged.bound_output_bytes = std::max(
      merged.bound_output_bytes,
      required.bound_output_bytes);
  return merged;
}

std::size_t retained_workspace_total_bytes(
    const BatchMemoryRetainedWorkspace& retained) {
  std::size_t total = 0;
  total = common::checked_add(
      total,
      retained.codec_bytes,
      "retained codec workspace bytes");
  total = common::checked_add(
      total,
      retained.aux_bytes,
      "retained aux workspace bytes");
  total = common::checked_add(
      total,
      retained.intermediate_bytes,
      "retained intermediate workspace bytes");
  total = common::checked_add(
      total,
      retained.pack_tensor_bytes,
      "retained pack tensor workspace bytes");
  total = common::checked_add(
      total,
      retained.pack_subchunk_bytes,
      "retained pack subchunk workspace bytes");
  total = common::checked_add(
      total,
      retained.compaction_bytes,
      "retained compaction workspace bytes");
  return common::checked_add(
      total,
      retained.bound_output_bytes,
      "retained bound output workspace bytes");
}

std::vector<BatchMemoryBatchEstimate> build_byte_budget_batch_estimates(
    const BatchMemoryPlanner& planner,
    const std::vector<std::size_t>& task_indices,
    std::size_t byte_budget,
    const std::vector<std::size_t>& group_ends,
    bool one_group_per_batch) {
  std::vector<BatchMemoryBatchEstimate> out;
  if (task_indices.empty()) {
    return out;
  }

  byte_budget = std::max<std::size_t>(1, byte_budget);
  const std::size_t fixed_cost = batch_memory_fixed_cost_bytes(planner);
  const std::size_t long_lived_bytes =
      estimate_compress_final_sm_payload_bytes(planner);
  std::size_t retained_before = 0;
  BatchMemoryRetainedWorkspace retained_workspace_before;

  BatchCostAccumulator current;
  BatchMemoryEstimateBreakdown current_breakdown;
  std::size_t begin = 0;

  std::size_t previous = 0;
  for (auto end : group_ends) {
    if (end <= previous || end > task_indices.size()) common::throw_invalid("invalid codec job group boundary");
    previous = end;
  }
  if (!group_ends.empty() && previous != task_indices.size()) common::throw_invalid("codec job groups do not cover all tasks");
  std::size_t local = 0;
  const auto groups = group_ends.empty() ? task_indices.size() : group_ends.size();
  for (std::size_t group = 0; group < groups; ++group) {
    const auto group_end = group_ends.empty() ? group + 1 : group_ends[group];
    BatchCostAccumulator candidate = current;
    for (auto i = local; i < group_end; ++i) candidate.add_task(planner, task_indices, i);
    const BatchMemoryEstimateBreakdown candidate_breakdown =
        candidate.breakdown(planner);
    const std::size_t candidate_context_bytes = common::checked_add(
        common::checked_add(
            fixed_cost,
            long_lived_bytes,
            "batch memory fixed+long-lived bytes"),
        retained_before,
        "batch memory retained output before batch");
    const std::size_t candidate_decision_variable =
        estimate_batch_decision_variable_bytes(
            candidate_breakdown,
            retained_workspace_before);
    const std::size_t candidate_total = common::checked_add(
        candidate_context_bytes,
        candidate_decision_variable,
        "batch memory candidate total bytes");

    const bool exceeds_byte_budget = candidate_total > byte_budget;
    if (current.task_count != 0 && (exceeds_byte_budget || one_group_per_batch)) {
      out.push_back(BatchMemoryBatchEstimate{
          begin,
          local,
          current_breakdown});
      retained_before = planner.outputs_budgeted_externally ? 0 : common::checked_add(
          retained_before,
          current_breakdown.retained_output_bytes,
          "batch memory retained output after batch");
      retained_workspace_before = merge_retained_workspace(
          retained_workspace_before,
          current_breakdown);
      begin = local;
      current.reset();
      for (auto i = local; i < group_end; ++i) current.add_task(planner, task_indices, i);
      current_breakdown = current.breakdown(planner);
      local = group_end;
      continue;
    }

    current = candidate;
    current_breakdown = candidate_breakdown;
    local = group_end;
  }

  if (current.task_count != 0) {
    out.push_back(BatchMemoryBatchEstimate{
        begin,
        task_indices.size(),
        current_breakdown});
  }
  return out;
}

std::vector<std::size_t> estimate_task_ordering_costs(
    const BatchMemoryPlanner& planner) {
  struct OrderingCostCacheEntry {
    std::size_t exp_logical_bytes = 0;
    std::size_t sm_logical_bytes = 0;
    std::size_t exp_stored_bytes = 0;
    std::size_t compress_output_bound_bytes = 0;
    std::uint8_t compress_output_bound_source = kBoundSourceNone;
    std::size_t cost = 0;
  };

  std::vector<std::size_t> out;
  out.reserve(planner.tasks.size());
  std::vector<OrderingCostCacheEntry> cache;
  cache.reserve(planner.tasks.size());
  for (std::size_t i = 0; i < planner.tasks.size(); ++i) {
    const BatchMemoryTask& task = planner.tasks[i];
    OrderingCostCacheEntry key;
    key.exp_logical_bytes = task.exp_logical_bytes;
    key.sm_logical_bytes = task.sm_logical_bytes;
    key.exp_stored_bytes =
        (planner.operation == BatchMemoryOperation::DECOMPRESS) ? 0 : task.exp_stored_bytes;
    if (i < planner.compress_output_bound_bytes.size()) {
      key.compress_output_bound_bytes = planner.compress_output_bound_bytes[i];
    }
    if (i < planner.compress_output_bound_sources.size()) {
      key.compress_output_bound_source = planner.compress_output_bound_sources[i];
    }
    bool found = false;
    for (const auto& entry : cache) {
      if (entry.exp_logical_bytes == key.exp_logical_bytes &&
          entry.sm_logical_bytes == key.sm_logical_bytes &&
          entry.exp_stored_bytes == key.exp_stored_bytes &&
          entry.compress_output_bound_bytes == key.compress_output_bound_bytes &&
          entry.compress_output_bound_source == key.compress_output_bound_source) {
        out.push_back(entry.cost);
        found = true;
        break;
      }
    }
    if (found) {
      continue;
    }

    BatchCostAccumulator acc;
    acc.add_task_index(planner, i);
    key.cost = acc.breakdown(planner).variable_bytes;
    cache.push_back(key);
    out.push_back(key.cost);
  }
  return out;
}

} // namespace bftc::top::planner
