#include "top/planner/batch_memory_planner.h"

#include "nvcomp_codec/low_level/batched_state.h"
#include "common/common_internal.h"
#include "top/planner/backend_selection.h"
#include "top/planner/output_bounds.h"
#include "top/planner/workspace_queries.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <array>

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

} // namespace
struct BatchMemoryIndex {
  const std::size_t* order = nullptr;
  std::size_t count = 0, alignment = 1, tree_base = 1;
  std::vector<BatchStats> prefix;
  std::vector<std::size_t> last_arena, last_output, last_intermediate, max_tree;
  std::vector<std::array<std::size_t, 8>> source_counts;
};
namespace {

std::size_t rounded_bytes(std::size_t bytes, std::size_t alignment) {
  const auto remainder = bytes % alignment;
  return remainder ? common::checked_add(bytes, alignment - remainder, "indexed aligned bytes") : bytes;
}

BatchStats indexed_stats(const BatchMemoryIndex& index, std::size_t begin, std::size_t end) {
  BatchStats out;
  const auto& first = index.prefix[begin];
  const auto& last = index.prefix[end];
  for (auto member : {&BatchStats::active_count, &BatchStats::exp_bytes, &BatchStats::sm_bytes,
                     &BatchStats::stored_bytes, &BatchStats::output_bound_bytes,
                     &BatchStats::chunk_count})
    out.*member = last.*member - first.*member;
  const auto arena = [&](auto member, const auto& lengths, std::size_t alignment) {
    const auto padded = last.*member - first.*member;
    return padded ? padded - (rounded_bytes(lengths[end], alignment) - lengths[end]) : 0;
  };
  out.exp_arena_bytes = arena(&BatchStats::exp_arena_bytes, index.last_arena, index.alignment);
  out.output_bound_arena_bytes = arena(&BatchStats::output_bound_arena_bytes, index.last_output, 8);
  out.intermediate_chunk_slab_bound_bytes =
      arena(&BatchStats::intermediate_chunk_slab_bound_bytes, index.last_intermediate, 8);
  for (std::size_t bit = 0; bit < 8; ++bit)
    if (index.source_counts[end][bit] != index.source_counts[begin][bit])
      out.output_bound_source_mask |= static_cast<std::uint8_t>(1u << bit);
  for (auto lo = begin + index.tree_base, hi = end + index.tree_base; lo < hi; lo /= 2, hi /= 2) {
    if (lo & 1) out.max_chunk_bytes = std::max(out.max_chunk_bytes, index.max_tree[lo++]);
    if (hi & 1) out.max_chunk_bytes = std::max(out.max_chunk_bytes, index.max_tree[--hi]);
  }
  return out;
}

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
      task.needs_arena ? task.exp_logical_bytes : 0,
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
          planner.intermediate_slab_bounds.at(task_index),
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
  if (planner.range_index && planner.range_index->order == task_indices.data() &&
      planner.range_index->count == task_indices.size() &&
      planner.range_index->alignment == planner.arena_alignment)
    return indexed_stats(*planner.range_index, begin, end);

  BatchStats stats;
  for (std::size_t local = begin; local < end; ++local) {
    add_task_to_batch_stats(planner, task_indices[local], stats);
  }
  return stats;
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
  // Only actual transform/alignment arenas are charged, not borrowed DIRECT inputs.
  out.exp_tmp_bytes = stats.exp_arena_bytes;
  // Raw fields are written directly into final payloads; encoded fields each
  // enter this lower-level cost model as an independent byte input.
  out.sm_tmp_bytes = 0;
  out.compressed_output_bound_bytes = stats.output_bound_arena_bytes;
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
  out.aux_bytes = low_level_aux_device_bytes(aux_record_count);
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
  common::throw_invalid("unsupported codec bound source");
}

BatchMemoryEstimateBreakdown make_decompress_breakdown(
    const BatchMemoryPlanner& planner,
    const BatchStats& stats) {
  BatchMemoryEstimateBreakdown out;
  out.exp_tmp_bytes = stats.exp_arena_bytes;
  out.exp_stored_bytes = stats.stored_bytes;
  out.nvcomp_workspace_bytes = query_planner_decompress_temp_bytes_cached(
      planner,
      stats.chunk_count,
      stats.max_chunk_bytes,
      stats.exp_bytes);
  const bool uses_low_level =
      planner_uses_low_level_backend(planner.codec_opts, planner.scheduler_opts);
  out.aux_bytes = low_level_aux_device_bytes(stats.chunk_count);
  if (uses_low_level && planner.scheduler_opts.workspace_reuse != 0) {
    out.retained_workspace.codec_bytes = out.nvcomp_workspace_bytes;
    out.retained_workspace.aux_bytes = out.aux_bytes;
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
        0,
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


} // namespace

void prepare_batch_memory_index(BatchMemoryPlanner& planner, const std::vector<std::size_t>& order) {
  auto index = std::make_shared<BatchMemoryIndex>();
  index->order = order.data();
  index->count = order.size();
  index->alignment = planner.arena_alignment;
  while (index->tree_base < order.size())
    index->tree_base = common::checked_mul(index->tree_base, 2, "batch index tree size");
  index->max_tree.resize(common::checked_mul(index->tree_base, 2, "batch index tree size"));
  index->prefix.resize(order.size() + 1);
  index->last_arena.resize(order.size() + 1);
  index->last_output.resize(order.size() + 1);
  index->last_intermediate.resize(order.size() + 1);
  index->source_counts.resize(order.size() + 1);
  for (std::size_t i = 0; i < order.size(); ++i) {
    BatchStats one;
    add_task_to_batch_stats(planner, order[i], one);
    auto& sum = index->prefix[i + 1];
    sum = index->prefix[i];
    for (auto member : {&BatchStats::active_count, &BatchStats::exp_bytes, &BatchStats::sm_bytes,
                       &BatchStats::stored_bytes, &BatchStats::output_bound_bytes,
                       &BatchStats::chunk_count})
      sum.*member = common::checked_add(sum.*member, one.*member, "batch prefix statistic");
    const auto append = [&](auto member, auto& lengths, std::size_t alignment) {
      sum.*member = common::checked_add(sum.*member, rounded_bytes(one.*member, alignment), "batch aligned prefix");
      lengths[i + 1] = one.*member ? one.*member : lengths[i];
    };
    append(&BatchStats::exp_arena_bytes, index->last_arena, index->alignment);
    append(&BatchStats::output_bound_arena_bytes, index->last_output, 8);
    append(&BatchStats::intermediate_chunk_slab_bound_bytes, index->last_intermediate, 8);
    index->source_counts[i + 1] = index->source_counts[i];
    for (std::size_t bit = 0; bit < 8; ++bit)
      if (one.output_bound_source_mask & (1u << bit)) ++index->source_counts[i + 1][bit];
    index->max_tree[index->tree_base + i] = one.max_chunk_bytes;
  }
  for (auto i = index->tree_base; i-- > 1;)
    index->max_tree[i] = std::max(index->max_tree[i * 2], index->max_tree[i * 2 + 1]);
  planner.range_index = std::move(index);
}

BatchMemoryPlanner make_batch_memory_planner(
    BatchMemoryOperation operation,
    const std::vector<BatchMemoryTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    cudaStream_t stream) {
  BatchMemoryPlanner planner;
  const bool compress = is_compression_operation(operation);
  planner.operation = operation;
  planner.codec_opts = codec_opts;
  planner.scheduler_opts = scheduler_opts;
  planner.tasks = tasks;
  if (compress) {
    const CompressOutputBoundEstimate output_bounds =
        estimate_compress_output_bound_details(
            tasks,
            codec_opts,
            scheduler_opts,
            stream);
    planner.compress_output_bound_bytes = output_bounds.bytes;
    planner.compress_output_bound_sources = output_bounds.sources;
    planner.intermediate_slab_bounds.resize(tasks.size());
    std::unordered_map<std::size_t, std::size_t> per_size;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      if (!(output_bounds.sources[i] & kBoundSourceLowLevel)) continue;
      const auto bytes = tasks[i].exp_logical_bytes;
      auto entry = per_size.emplace(bytes, 0);
      if (entry.second)
        entry.first->second = nvcomp_codec::low_level_intermediate_chunk_slab_bound_bytes(codec_opts, bytes);
      planner.intermediate_slab_bounds[i] = entry.first->second;
    }
  }
  return planner;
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



} // namespace bftc::top::planner
