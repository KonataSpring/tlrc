#include "top/planner/representation.h"
#include "top/planner/payload_layout.h"
#include "common/common_internal.h"
#include "top/planner/summary_metrics.h"
#include "nvcomp_codec/common/diagnostics.h"

namespace tlrc::top::planner {

void populate_split_summary_metrics(LibraryRunReport& report, const ReportOptions& report_opts,
                                    const InternalSplitCompressPlan& plan,
                                    const TlrPackage& pkg, double total_ms) {
  if (!common::metrics_enabled(report_opts)) {
    return;
  }

  auto& m = report.summary;
  m.total_ms = total_ms;
  m.plan_ms += plan.plan_ms;
  m.uncompressed_size_bytes =
      common::checked_add(sum_exp_logical_bytes(plan.tasks), sum_sm_logical_bytes(plan.tasks),
                          "summary uncompressed bytes");
  m.compressed_size_bytes = common::checked_add(
      pkg.meta.exp_payload_bytes, pkg.meta.sm_payload_bytes, "summary compressed bytes");
  m.original_storage_bytes = pkg.meta.original_packed_storage_bytes;
  m.verify_status = VerifyStatus::NOT_RUN;

  if (m.compressed_size_bytes > 0) {
    m.compression_ratio = static_cast<double>(m.uncompressed_size_bytes) /
                          static_cast<double>(m.compressed_size_bytes);
    m.compression_ratio_vs_original = static_cast<double>(m.original_storage_bytes) /
                                      static_cast<double>(m.compressed_size_bytes);
  }

  if (m.compress_ms > 0.0) {
    m.compression_throughput_gbs =
        (static_cast<double>(m.uncompressed_size_bytes) / 1e9) / (m.compress_ms / 1e3);
    m.compression_throughput_gbs_vs_original =
        (static_cast<double>(m.original_storage_bytes) / 1e9) / (m.compress_ms / 1e3);
  }
}

void populate_decompress_summary_metrics(LibraryRunReport& report, const ReportOptions& report_opts,
                                         const InternalDecompressMergePlan& plan, double total_ms) {
  if (!common::metrics_enabled(report_opts)) {
    return;
  }

  auto& m = report.summary;
  m.total_ms = total_ms;
  m.selection_ms += plan.selection_ms;
  m.plan_ms += plan.plan_ms;
  std::size_t exp_logical = 0;
  std::size_t sm_logical = 0;
  std::size_t exp_stored = 0;
  std::size_t sm_stored = 0;
  for (const auto& task : plan.tasks) {
    const auto& desc = *task.package_desc;
    exp_logical = common::checked_add(exp_logical, desc.exp_logical_bytes,
                                      "decompress summary exp logical bytes");
    sm_logical = common::checked_add(sm_logical, desc.sm_logical_bytes,
                                     "decompress summary sm logical bytes");
    exp_stored = common::checked_add(exp_stored, desc.exp_stored_bytes,
                                     "decompress summary exp stored bytes");
    sm_stored =
        common::checked_add(sm_stored, desc.sm_stored_bytes, "decompress summary sm stored bytes");
  }

  m.uncompressed_size_bytes =
      common::checked_add(exp_logical, sm_logical, "decompress summary uncompressed bytes");
  m.compressed_size_bytes =
      common::checked_add(exp_stored, sm_stored, "decompress summary compressed bytes");
  m.original_storage_bytes = 0;
  for (const auto& task : plan.tasks) {
    m.original_storage_bytes =
        common::checked_add(m.original_storage_bytes, task.info.storage_byte_size,
                            "decompress summary original selected bytes");
  }
  m.verify_status = VerifyStatus::NOT_RUN;

  if (m.compressed_size_bytes > 0) {
    m.compression_ratio = static_cast<double>(m.uncompressed_size_bytes) /
                          static_cast<double>(m.compressed_size_bytes);
    m.compression_ratio_vs_original = static_cast<double>(m.original_storage_bytes) /
                                      static_cast<double>(m.compressed_size_bytes);
  }

  if (m.decompress_ms > 0.0) {
    m.decompression_throughput_gbs =
        (static_cast<double>(m.uncompressed_size_bytes) / 1e9) / (m.decompress_ms / 1e3);
    m.decompression_throughput_gbs_vs_original =
        (static_cast<double>(m.original_storage_bytes) / 1e9) / (m.decompress_ms / 1e3);
  }
}

LibraryRunReport make_empty_split_report(const ReportOptions& report_opts,
                                         const top::planner::InternalSplitCompressPlan& plan) {
  LibraryRunReport report;
  if (!common::per_tensor_metrics_enabled(report_opts)) {
    return report;
  }

  report.per_tensor.reserve(plan.tasks.size());
  for (const auto& task : plan.tasks) {
    TensorTaskMetrics metric;
    metric.tensor_index = task.info.tensor_index;
    metric.name = task.info.name;
    metric.source_storage_bytes = top::planner::canonical_storage_byte_size(task.info);
    report.per_tensor.push_back(std::move(metric));
  }
  return report;
}

LibraryRunReport make_empty_decompress_report(
    const ReportOptions& report_opts, const top::planner::InternalDecompressMergePlan& plan) {
  LibraryRunReport report;
  if (!common::per_tensor_metrics_enabled(report_opts)) {
    return report;
  }

  report.per_tensor.reserve(plan.tasks.size());
  for (const auto& task : plan.tasks) {
    const auto& desc = *task.package_desc;
    TensorTaskMetrics metric;
    metric.tensor_index = desc.tensor_index;
    metric.name = desc.name;
    metric.source_storage_bytes = desc.source_storage_byte_size;
    metric.exp_logical_bytes = desc.exp_logical_bytes;
    metric.exp_stored_bytes = desc.exp_stored_bytes;
    metric.sm_bytes = desc.sm_logical_bytes;
    report.per_tensor.push_back(std::move(metric));
  }
  return report;
}

namespace {
void merge_batch_planner_retry_stats(BatchPlannerReport& report,
                                     const nvcomp_codec::BatchedCodecRetryStats& retry_stats) {
  report.oom_retry_count = common::checked_add(report.oom_retry_count, retry_stats.oom_retry_count,
                                               "batch planner oom retry count");
  report.oom_retry_split_count =
      common::checked_add(report.oom_retry_split_count, retry_stats.oom_retry_split_count,
                          "batch planner oom retry split count");
  report.oom_retry_max_depth =
      std::max(report.oom_retry_max_depth, retry_stats.oom_retry_max_depth);
}

}  // namespace
namespace nc = tlrc::nvcomp_codec;
namespace pl = tlrc::top::planner;
namespace {
BatchPlannerBatchReport project_batch(const ExecutionPlan& plan, const BatchPlan& batch) {
  BatchPlannerBatchReport row;
  const auto& range = batch.range;
  const auto& m = range.breakdown;
  row.stream_index = 0;
  row.begin = range.begin;
  row.end = range.end;
  row.tensor_count = batch.groups.size();
  row.byte_budget = plan.budget;
  row.estimated_variable_bytes = m.variable_bytes;
  row.estimated_non_workspace_variable_bytes = m.non_workspace_variable_bytes;
  row.estimated_total_bytes = batch.estimated_total_bytes;
  row.estimated_bound_source = m.bound_source;
  row.estimated_exp_tmp_bytes = m.exp_tmp_bytes;
  row.estimated_sm_tmp_bytes = m.sm_tmp_bytes;
  row.estimated_exp_stored_bytes = m.exp_stored_bytes;
  row.estimated_compressed_output_bound_bytes = m.compressed_output_bound_bytes;
  row.estimated_aux_bytes = m.aux_bytes;
  row.estimated_retained_output_bytes = m.retained_output_bytes;
  row.estimated_retained_workspace_bytes = m.retained_workspace_bytes;
  row.estimated_retained_codec_workspace_bytes = m.retained_workspace.codec_bytes;
  row.estimated_retained_aux_workspace_bytes = m.retained_workspace.aux_bytes;
  row.estimated_retained_intermediate_workspace_bytes = m.retained_workspace.intermediate_bytes;
  row.estimated_retained_pack_tensor_workspace_bytes = m.retained_workspace.pack_tensor_bytes;
  row.estimated_retained_pack_subchunk_workspace_bytes = m.retained_workspace.pack_subchunk_bytes;
  row.estimated_retained_pack_workspace_bytes =
      common::checked_add(m.retained_workspace.pack_tensor_bytes,
                          m.retained_workspace.pack_subchunk_bytes, "pack workspace");
  row.estimated_retained_compaction_workspace_bytes = m.retained_workspace.compaction_bytes;
  row.estimated_retained_bound_output_workspace_bytes = m.retained_workspace.bound_output_bytes;
  row.estimated_pack_phase_bytes = m.pack_phase_bytes;
  row.estimated_compact_phase_bytes = m.compact_phase_bytes;
  row.estimated_split_phase_bytes = m.split_phase_bytes;
  row.estimated_codec_phase_bytes = m.codec_phase_bytes;
  row.retry_depth = batch.retry_depth;
  row.from_oom_retry = batch.retry_depth != 0;
  for (auto group : batch.groups) {
    const auto& d = plan.groups[group].descriptor;
    row.tensor_indices.push_back(d.tensor_index);
    row.tensor_names.push_back(d.name);
    row.layer_names.push_back(d.layer_name);
    row.input_storage_bytes =
        common::checked_add(row.input_storage_bytes, d.source_storage_byte_size, "batch storage");
    row.exp_logical_bytes =
        common::checked_add(row.exp_logical_bytes, d.exp_logical_bytes, "batch EXP");
    row.sm_logical_bytes =
        common::checked_add(row.sm_logical_bytes, d.sm_logical_bytes, "batch SM");
    row.exp_stored_bytes =
        common::checked_add(row.exp_stored_bytes, d.exp_stored_bytes, "batch stored EXP");
  }
  std::size_t task_base = 0;
  for (std::size_t r = 0; r < batch.run; ++r) task_base += plan.runs[r].jobs.size();
  for (auto j = range.begin; j < range.end; ++j) row.task_indices.push_back(task_base + j);
  return row;
}
}  // namespace
void record_execution_batch(LibraryRunReport* report, const ExecutionPlan& plan,
                            const BatchPlan& batch, const nc::ScratchStats& scratch,
                            const nc::BatchedCodecRetryStats& retries,
                            const std::vector<std::size_t>& actual_stored_bytes,
                            double finalize_sync_ms, double transform_ms, double codec_ms,
                            std::size_t round, BatchMemoryOperation operation) {
  const bool compress = is_compression_operation(operation);
  if (!report) return;
  merge_batch_planner_retry_stats(report->batch_planner, retries);
  const auto& run = plan.runs[batch.run];
  const auto& range = batch.range;
  auto row = project_batch(plan, batch);
  row.batch_index = report->batch_planner.executed_batches.size();
  row.round_index = round;
  row.actual_scratch_peak_bytes = scratch.peak_bytes;
  row.actual_scratch_total_allocated_bytes = scratch.total_allocated_bytes;
  row.actual_scratch_allocation_count = scratch.allocation_count;
  row.actual_scratch_free_count = scratch.free_count;
  row.actual_scratch_max_single_allocation_bytes = scratch.max_single_allocation_bytes;
  row.split_ms = compress ? transform_ms : 0;
  row.merge_ms = compress ? 0 : transform_ms;
  row.compress_ms = compress ? codec_ms : 0;
  row.decompress_ms = compress ? 0 : codec_ms;
  row.total_ms = transform_ms + codec_ms;
  if (compress) {
    for (auto j = range.begin; j < range.end; ++j)
      if (run.jobs[j].part == PackagePayloadKind::EXP)
        row.exp_stored_bytes = common::checked_add(
            row.exp_stored_bytes, actual_stored_bytes.at(j - range.begin), "actual stored EXP");
  }
  auto& r = report->batch_planner;
  r.executed_batches.push_back(row);
  ++r.executed_batch_count;
  r.max_actual_scratch_peak_bytes = std::max(r.max_actual_scratch_peak_bytes, scratch.peak_bytes);
  r.total_actual_scratch_allocated_bytes += scratch.total_allocated_bytes;
  r.total_actual_scratch_allocation_count += scratch.allocation_count;
  if (compress) {
    report->summary.split_ms += transform_ms;
    report->summary.compress_ms += codec_ms;
  } else {
    report->summary.merge_ms += transform_ms;
    report->summary.decompress_ms += codec_ms;
  }
  report->summary.codec_finalize_sync_ms += finalize_sync_ms;
  std::size_t bytes = 0;
  for (auto j = range.begin; j < range.end; ++j) bytes += run.jobs[j].logical;
  for (auto j = range.begin; j < range.end && !report->per_tensor.empty(); ++j) {
    auto& tm = report->per_tensor[run.jobs[j].tensor];
    const double weight = bytes ? static_cast<double>(run.jobs[j].logical) / bytes : 0;
    if (compress) {
      tm.split_ms += weight * transform_ms;
      tm.compress_ms += weight * codec_ms;
    } else {
      tm.merge_ms += weight * transform_ms;
      tm.decompress_ms += weight * codec_ms;
    }
    tm.total_ms += weight * (transform_ms + codec_ms);
  }
}

void describe_representation_report(LibraryRunReport& report, const TlrPackageMeta& meta,
                                    const SchedulerOptions& scheduler) {
  report.compression_mode = meta.compression_mode;
  if (!pl::uses_split(meta.compression_mode)) {
    // Original-storage offsets describe restore allocation geometry, not
    // unrelated prefix bytes copied by a raw contiguous tensor view.
    auto& summary = report.summary;
    summary.original_storage_bytes = summary.uncompressed_size_bytes;
    summary.compression_ratio_vs_original = summary.compression_ratio;
    summary.compression_throughput_gbs_vs_original = summary.compression_throughput_gbs;
    summary.decompression_throughput_gbs_vs_original = summary.decompression_throughput_gbs;
  }
  for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
    const auto& d = meta.tensors[i];
    report.codec_data_types.push_back(d.exp_codec_data_type);
    report.direct_byte_fallbacks.push_back(d.direct_byte_fallback);
    if (report.per_tensor.empty()) continue;
    report.per_tensor[i].exp_logical_bytes = d.exp_logical_bytes;
    report.per_tensor[i].exp_stored_bytes = d.exp_stored_bytes;
    report.per_tensor[i].sm_bytes = d.sm_logical_bytes;
    report.per_tensor[i].compression_ratio_exp =
        d.exp_stored_bytes ? static_cast<double>(d.exp_logical_bytes) / d.exp_stored_bytes : 0;
  }
  auto effective_backend = scheduler.batched_codec_backend;
  for (const auto& d : meta.tensors) {
    if (d.exp_storage_kind == StoredPartKind::COMPRESSED) {
      effective_backend = d.exp_codec_backend;
      break;
    }
    if (d.sm_storage_kind == StoredPartKind::COMPRESSED) {
      effective_backend = d.sm_codec_backend;
      break;
    }
  }
  auto& runtime = report.codec_runtime_info;
  runtime = {};
  runtime.algorithm = meta.codec_opts.algorithm;
  runtime.execution_kind = CodecExecutionKind::BATCHED;
  runtime.requested_batched_backend = scheduler.batched_codec_backend;
  runtime.effective_batched_backend = effective_backend;
  runtime.bitstream_mode = meta.codec_opts.bitstream_mode;
  runtime.decompress_backend = meta.codec_opts.decompress_backend;
  runtime.used_batched_codec = meta.compression_mode != CompressionMode::NONE;
  if (meta.compression_mode == CompressionMode::NONE) {
    report.codec_runtime_info.used_batched_codec = 0;
    report.codec_runtime_info.note = "NONE: no codec, split or merge; storage copies only";
  } else {
    nvcomp_codec::populate_runtime_properties(runtime);
    report.codec_runtime_info.note =
        "codec_data_types/direct_byte_fallbacks are per original tensor; planner tasks are encoded "
        "fields";
  }
}

void describe_execution_plan(LibraryRunReport& report, const ExecutionPlan& plan,
                             const SchedulerOptions& scheduler) {
  auto& r = report.batch_planner;
  r.enabled = 1;
  r.execution_mode = scheduler.execution_mode;
  r.stream_count = (plan.prefetch ? 2 : 1);
  r.resolved_byte_budget = r.usable_memory_bytes = plan.budget;
  r.batch_memory_fraction = scheduler.batch_memory_fraction;
  r.cuda_free_mem_bytes = plan.free_bytes;
  r.cuda_total_mem_bytes = plan.total_bytes;
  r.host_available_bytes = plan.host_memory.available_bytes;
  r.host_cgroup_limited = plan.host_memory.cgroup_limited;
  r.host_staging_budget_bytes = plan.host_staging_budget;
  r.planned_pinned_window_bytes = plan.pinned_window_bytes;
  r.requested_pinned_window_bytes = scheduler.input_staging_window_bytes;
  if (plan.pinned_window_bytes && plan.pinned_window_bytes < scheduler.input_staging_window_bytes)
    r.pinned_window_limit_reason = plan.host_staging_budget / 2 < scheduler.input_staging_window_bytes
                                      ? "host_budget" : "small_task";
  r.lookahead_reserve_bytes = plan.lookahead_reserve_bytes;
  r.dma_async_engine_count = plan.dma_async_engine_count;
  r.batch_memory_fraction_scaled_bytes = plan.budget;
  r.stream_planned_batch_counts.resize((plan.prefetch ? 2 : 1));
  r.stream_planned_tensor_counts.resize((plan.prefetch ? 2 : 1));
  r.stream_planned_variable_bytes.resize((plan.prefetch ? 2 : 1));
  r.stream_planned_total_bytes.resize((plan.prefetch ? 2 : 1));
  r.budget_source =
      "pre-staging free GPU bytes; one compute chain; bounded next-batch prefetch";
  r.max_rounds = plan.rounds.size();
  r.estimated_final_sm_payload_bytes = plan.final_section_bounds[1];
  r.estimated_final_exp_payload_bytes = plan.final_section_bounds[0];
  r.estimated_retained_exp_output_bytes = plan.retained_exp_output_bound;
  r.estimated_package_assembly_peak_bytes = plan.assembly_peak_bytes;
  r.max_estimated_round_global_bytes = plan.execution_peak_bytes;
  r.max_estimated_global_memory_bytes =
      std::max(plan.execution_peak_bytes, plan.assembly_peak_bytes);
  r.estimated_global_peak_exceeds_budget = r.max_estimated_global_memory_bytes > plan.budget;
  for (const auto& run : plan.runs) r.task_count += run.jobs.size();
  for (std::size_t i = 0; i < plan.rounds.size(); ++i) {
    const auto& round = plan.rounds[i];
    r.round_planned_active_stream_counts.push_back(round.batches.size());
    std::size_t variable = 0;
    for (const auto& batch : round.batches) variable += batch.range.breakdown.variable_bytes;
    r.round_planned_variable_bytes.push_back(variable);
    r.round_planned_total_bytes.push_back(round.peak_bytes);
    r.round_planned_global_bytes.push_back(round.peak_bytes);
    r.round_planned_retained_output_before_bytes.push_back(round.retained_before);
    r.round_planned_retained_output_after_bytes.push_back(round.retained_after);
    r.round_planned_retained_workspace_before_bytes.push_back(round.workspace_before);
    r.round_planned_retained_workspace_after_bytes.push_back(round.workspace_after);
    for (const auto& batch : round.batches) {
      auto row = project_batch(plan, batch);
      row.batch_index = r.planned_batches.size();
      row.round_index = i;
      ++r.stream_planned_batch_counts[0];
      r.stream_planned_tensor_counts[0] += batch.groups.size();
      r.stream_planned_variable_bytes[0] += batch.range.breakdown.variable_bytes;
      r.stream_planned_total_bytes[0] += row.estimated_total_bytes;
      r.max_estimated_batch_bytes =
          std::max(r.max_estimated_batch_bytes, row.estimated_total_bytes);
      r.planned_batches.push_back(row);
    }
  }
  r.planned_batch_count = r.planned_batches.size();
}
}  // namespace tlrc::top::planner
