#include "bftc/bftc.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/batch_arena.h"
#include "top/execution/multi_stream.h"
#include "top/package/staging_internal.h"
#include "top/tensor_view_internal.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace bftc::top::execution {

namespace {

bool package_contains_low_level_packed_exp(const CompressionPackageMeta& meta) {
  for (const auto& desc : meta.tensors) {
    if (desc.exp_codec_backend == BatchedCodecBackend::LOW_LEVEL) {
      return true;
    }
  }
  return false;
}

void resolve_decompress_backend_for_package(
    const CompressionPackageMeta& meta,
    SchedulerOptions& scheduler_opts) {
  if (!package_contains_low_level_packed_exp(meta)) {
    scheduler_opts.batched_codec_backend = BatchedCodecBackend::HIGH_LEVEL;
    return;
  }
  scheduler_opts.batched_codec_backend = BatchedCodecBackend::LOW_LEVEL;
}

} // namespace

DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_single_stream(
    const DecompressIntoTensorViewsRequest& req) {
  // Device already set by caller (tensors_decompress_merge) via common::ScopedDevice.

  SchedulerOptions scheduler_opts = req.scheduler_opts;
  common::StreamHandle stream_holder(
      scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(scheduler_opts, req.split_merge_opts));
  auto stream = stream_holder.stream;

  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto wall_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};

  top::planner::InternalDecompressMergePlan plan =
      make_decompress_into_plan(req, collect_metrics);
  resolve_decompress_backend_for_package(req.package.meta, scheduler_opts);
  LibraryRunReport report;
  if (collect_metrics) {
    report = make_empty_decompress_report(req.report_opts, plan);
  }

  const uint8_t* exp_payload_base =
      static_cast<const uint8_t*>(req.package.exp_payload.ptr);
  const uint8_t* sm_payload_base =
      static_cast<const uint8_t*>(req.package.sm_payload.ptr);

  nvcomp_codec::BatchedCodecOptions exp_batched_opts =
      top::planner::batched_codec_opts_for_exp_part(req.package.meta.codec_opts, scheduler_opts);
  exp_batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  const bool uses_low_level_backend =
      nvcomp_codec::resolve_batched_codec_backend_checked(exp_batched_opts) ==
      BatchedCodecBackend::LOW_LEVEL;
  const bool use_low_level_session =
      nvcomp_codec::low_level_manager_session_needed(exp_batched_opts);
  std::optional<nvcomp_codec::HighLevelManagerSession> high_level_session;
  if (nvcomp_codec::high_level_manager_session_needed(exp_batched_opts)) {
    high_level_session.emplace(exp_batched_opts, stream, req.split_merge_opts.gpu);
  }
  nvcomp_codec::HighLevelManagerSession* const high_level_session_ptr =
      high_level_session ? &*high_level_session : nullptr;
  std::optional<nvcomp_codec::LowLevelBatchedSession> low_level_session;
  if (use_low_level_session) {
    low_level_session.emplace(exp_batched_opts, stream, req.split_merge_opts.gpu);
  }
  nvcomp_codec::LowLevelBatchedSession* const low_level_session_ptr =
      low_level_session ? &*low_level_session : nullptr;
  const bool reuse_workspace = (scheduler_opts.workspace_reuse != 0);
  const auto batch_memory_planner = top::planner::make_decompress_batch_memory_planner(
      plan.tasks,
      req.package.meta.codec_opts,
      scheduler_opts,
      stream);
  const auto batch_task_indices = top::planner::make_task_index_sequence(plan.tasks.size());
  const auto batch_task_infos = top::planner::make_task_infos(plan.tasks);
  const std::size_t resolved_byte_budget = top::planner::resolve_auto_batch_byte_budget(scheduler_opts);
  const std::vector<top::planner::BatchMemoryBatchEstimate> batches = top::planner::build_byte_budget_batch_estimates(
      batch_memory_planner,
      batch_task_indices,
      resolved_byte_budget);
  std::vector<common::ScopedEventPair> batch_decompress_events;
  std::vector<common::ScopedEventPair> batch_merge_events;
  std::vector<int> batch_decompress_recorded(batches.size(), 0);
  std::vector<int> batch_merge_recorded(batches.size(), 0);
  std::vector<double> batch_decompress_ms_values(batches.size(), 0.0);
  std::vector<double> batch_merge_ms_values(batches.size(), 0.0);
  std::vector<std::size_t> batch_decompress_bytes_values(batches.size(), 0);
  std::vector<std::size_t> batch_merge_bytes_values(batches.size(), 0);
  if (collect_metrics) {
    batch_decompress_events.reserve(batches.size());
    batch_merge_events.reserve(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
      batch_decompress_events.emplace_back();
      batch_merge_events.emplace_back();
    }
  }
  if (collect_metrics) {
    top::planner::initialize_batch_planner_report(
        report.batch_planner,
        batch_memory_planner,
        scheduler_opts,
        ExecutionMode::SINGLE_STREAM,
        1,
        batches.size(),
        top::planner::count_nonempty_batch_estimates(batches),
        resolved_byte_budget);
    for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
      const auto& batch = batches[batch_index];
      top::planner::append_batch_planner_planned_batch_report(
          report.batch_planner,
          batch_memory_planner,
          batch_task_indices,
          batch,
          0,
          batch_index,
          resolved_byte_budget,
          &batch_task_infos);
    }
    top::planner::finalize_batch_planner_global_estimates(report.batch_planner, batch_memory_planner);
  }

  auto run_batch_merge =
      [&](std::size_t batch_index,
          common::DeviceBufferOwner& batch_exp_arena,
          const BatchArenaLayout& batch_exp_layout) {
        const auto& batch = batches[batch_index];
        if (collect_metrics) {
          common::check_cuda(
              cudaEventRecord(batch_merge_events[batch_index].start, stream),
              "record direct batch merge start failed");
        }
        std::vector<MergeTensorDescriptor> merge_batch;
        merge_batch.reserve(batch.end - batch.begin);
        for (std::size_t local = 0; local < batch_exp_layout.offsets.size(); ++local) {
          const std::size_t i = batch.begin + local;
          const auto& desc = *plan.tasks[i].package_desc;
          auto& task = plan.tasks[i];
          const uint8_t* d_sm_src = common::add_byte_offset(sm_payload_base, desc.sm_payload_offset);
          if (task.info.layout.numel() != 0) {
            merge_batch.push_back(MergeTensorDescriptor{
                batch_arena_ptr(batch_exp_arena, batch_exp_layout, local),
                d_sm_src,
                task.packed_output_base,
                task.info.precision,
                task.info.layout});
          }
        }
        if (!merge_batch.empty()) {
          SplitMergeRetryStats merge_retry_stats;
          merge_tensors_cuda_batched_with_oom_retry(
              merge_batch,
              stream,
              collect_metrics ? &merge_retry_stats : nullptr);
          if (collect_metrics) {
            top::planner::merge_batch_planner_split_merge_retry_stats(
                report.batch_planner,
                merge_retry_stats);
          }
        }
        if (collect_metrics) {
          common::check_cuda(
              cudaEventRecord(batch_merge_events[batch_index].stop, stream),
              "record direct batch merge stop failed");
          batch_merge_recorded[batch_index] = 1;
        }

        std::size_t batch_merge_bytes = 0;
        for (std::size_t i = batch.begin; i < batch.end; ++i) {
          const auto& task = plan.tasks[i];
          const std::size_t task_merge_bytes = common::checked_add(
              task.exp_logical_bytes,
              task.sm_logical_bytes,
              "direct batch merge task bytes");
          batch_merge_bytes = common::checked_add(
              batch_merge_bytes,
              task_merge_bytes,
              "direct batch merge bytes");
        }
        batch_merge_bytes_values[batch_index] = batch_merge_bytes;

        if (!report.per_tensor.empty()) {
          for (std::size_t i = batch.begin; i < batch.end; ++i) {
            const auto& desc = *plan.tasks[i].package_desc;
            auto& tm = report.per_tensor[i];
            if (desc.exp_stored_bytes > 0) {
              tm.compression_ratio_exp =
                  static_cast<double>(desc.exp_logical_bytes) /
                  static_cast<double>(desc.exp_stored_bytes);
            }
          }
        }
        // Queue one stream-ordered release after every merge that reads this
        // batch arena. The tensor views above never own their slices.
        batch_exp_arena = common::DeviceBufferOwner{};
      };

  for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
    const auto& batch = batches[batch_index];
    std::vector<std::size_t> batch_exp_sizes;
    batch_exp_sizes.reserve(batch.end - batch.begin);
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      batch_exp_sizes.push_back(plan.tasks[i].package_desc->exp_logical_bytes);
    }
    const BatchArenaLayout batch_exp_layout = build_batch_arena_layout(
        batch_exp_sizes,
        alignof(std::max_align_t),
        "single-stream restore arena bytes");
    common::DeviceBufferOwner batch_exp_arena = allocate_batch_arena(
        batch_exp_layout,
        req.split_merge_opts.gpu,
        stream,
        reuse_workspace);

    std::vector<nvcomp_codec::BatchedOutputBufferView> batch_outputs;
    batch_outputs.reserve(batch.end - batch.begin);

    nvcomp_codec::BatchedCompressedBuffer batch_compressed;
    batch_compressed.device_chunks.reserve(batch.end - batch.begin);
    batch_compressed.compressed_bytes.reserve(batch.end - batch.begin);
    if (uses_low_level_backend) {
      batch_compressed.low_level_subchunk_compressed_sizes.reserve(batch.end - batch.begin);
    }

    std::vector<std::size_t> batch_uncompressed_bytes;
    batch_uncompressed_bytes.reserve(batch.end - batch.begin);

    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      const auto& desc = *plan.tasks[i].package_desc;
      const std::size_t local = i - batch.begin;
      batch_outputs.push_back(nvcomp_codec::BatchedOutputBufferView{
          desc.exp_logical_bytes == 0
              ? nullptr
              : batch_arena_ptr(batch_exp_arena, batch_exp_layout, local),
          desc.exp_logical_bytes});

      // A zero-length package slice is an empty codec view, not a payload alias.
      batch_compressed.device_chunks.push_back(DeviceBuffer{
          desc.exp_stored_bytes == 0
              ? nullptr
              : const_cast<uint8_t*>(common::add_byte_offset(exp_payload_base, desc.exp_payload_offset)),
          desc.exp_stored_bytes});
      batch_compressed.compressed_bytes.push_back(desc.exp_stored_bytes);
      if (uses_low_level_backend) {
        batch_compressed.low_level_subchunk_compressed_sizes.push_back(
            desc.exp_low_level_subchunk_compressed_sizes);
      }
      batch_uncompressed_bytes.push_back(desc.exp_logical_bytes);
    }

    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_decompress_events[batch_index].start, stream),
          "record direct batch decompress start failed");
    }
    std::size_t batch_decompress_bytes = 0;
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      batch_decompress_bytes = common::checked_add(
          batch_decompress_bytes,
          plan.tasks[i].exp_logical_bytes,
          "direct batch decompress bytes");
    }
    batch_decompress_bytes_values[batch_index] = batch_decompress_bytes;

    nvcomp_codec::BatchedCodecRetryStats retry_stats;
    nvcomp_codec::decompress_device_buffers_batched_with_oom_retry(
        batch_compressed,
        batch_outputs,
        batch_uncompressed_bytes,
        exp_batched_opts,
        stream,
        collect_metrics ? &retry_stats : nullptr,
        high_level_session_ptr,
        low_level_session_ptr);
    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_decompress_events[batch_index].stop, stream),
          "record direct batch decompress stop failed");
      batch_decompress_recorded[batch_index] = 1;
      top::planner::merge_batch_planner_retry_stats(report.batch_planner, retry_stats);
      for (const auto& leaf : retry_stats.leaves) {
        top::planner::append_batch_planner_batch_report(
            report.batch_planner,
            batch_memory_planner,
            batch_task_indices,
            batch.begin + leaf.begin,
            batch.begin + leaf.end,
            0,
            batch_index,
            resolved_byte_budget,
            leaf.retry_depth,
            leaf.from_oom_retry,
            &batch_task_infos,
            nullptr,
            nullptr,
            &leaf.scratch);
      }
      if (retry_stats.leaves.empty()) {
        top::planner::append_batch_planner_batch_report(
            report.batch_planner,
            batch_memory_planner,
            batch_task_indices,
            batch.begin,
            batch.end,
            0,
            batch_index,
            resolved_byte_budget,
            0,
            0,
            &batch_task_infos,
            nullptr,
            &batch.breakdown);
      }
    }

    run_batch_merge(batch_index, batch_exp_arena, batch_exp_layout);
  }

  common::check_cuda(cudaStreamSynchronize(stream), "direct SINGLE_STREAM final merge sync failed");

  DecompressIntoTensorViewsResult result;
  if (collect_metrics) {
    for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
      if (batch_decompress_recorded[batch_index] != 0) {
        batch_decompress_ms_values[batch_index] = common::elapsed_ms(
            batch_decompress_events[batch_index].start,
            batch_decompress_events[batch_index].stop);
      }
      if (batch_merge_recorded[batch_index] != 0) {
        batch_merge_ms_values[batch_index] = common::elapsed_ms(
            batch_merge_events[batch_index].start,
            batch_merge_events[batch_index].stop);
      }
      report.summary.decompress_ms += batch_decompress_ms_values[batch_index];
      report.summary.merge_ms += batch_merge_ms_values[batch_index];
      top::planner::apply_batch_planner_runtime_to_executed_batches(
          report.batch_planner,
          0,
          batch_index,
          0.0,
          0.0,
          batch_decompress_ms_values[batch_index],
          batch_merge_ms_values[batch_index]);
    }
    if (!report.per_tensor.empty()) {
      for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
        const auto& batch = batches[batch_index];
        const double batch_decompress_ms = batch_decompress_ms_values[batch_index];
        const double batch_merge_ms = batch_merge_ms_values[batch_index];
        const std::size_t batch_decompress_bytes = batch_decompress_bytes_values[batch_index];
        const std::size_t batch_merge_bytes = batch_merge_bytes_values[batch_index];
        for (std::size_t i = batch.begin; i < batch.end; ++i) {
          const auto& desc = *plan.tasks[i].package_desc;
          auto& tm = report.per_tensor[i];
          const double decompress_share =
              (batch_decompress_bytes == 0)
                  ? 0.0
                  : batch_decompress_ms *
                        (static_cast<double>(desc.exp_logical_bytes) /
                         static_cast<double>(batch_decompress_bytes));
          const std::size_t tensor_merge_weight = common::checked_add(
              desc.exp_logical_bytes,
              desc.sm_logical_bytes,
              "tensor-view merge weight");
          const double merge_share =
              (batch_merge_bytes == 0)
                  ? 0.0
                  : batch_merge_ms *
                        (static_cast<double>(tensor_merge_weight) /
                         static_cast<double>(batch_merge_bytes));
          tm.decompress_ms += decompress_share;
          tm.merge_ms += merge_share;
          tm.total_ms = tm.decompress_ms + tm.merge_ms;
        }
      }
    }
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    report.summary.write_ms = 0.0;
    report.summary.read_ms = 0.0;
    top::planner::populate_decompress_summary_metrics(report, req.report_opts, plan, total_ms);
    result.report = std::move(report);
    result.report->codec_runtime_info = make_codec_runtime_info_for_batched(
        exp_batched_opts.codec_opts,
        exp_batched_opts.backend,
        nvcomp_codec::resolve_batched_codec_backend(exp_batched_opts));
  }

  return result;
}

DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_multi_stream(
    const DecompressIntoTensorViewsRequest& req) {
  // Device already set by caller (tensors_decompress_merge) via common::ScopedDevice.

  SchedulerOptions scheduler_opts = req.scheduler_opts;
  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto wall_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};

  top::planner::InternalDecompressMergePlan plan =
      make_decompress_into_plan(req, collect_metrics);
  resolve_decompress_backend_for_package(req.package.meta, scheduler_opts);
  LibraryRunReport report;
  if (collect_metrics) {
    report = make_empty_decompress_report(req.report_opts, plan);
  }

  const std::size_t worker_count =
      top::planner::resolve_stream_count(scheduler_opts, plan.tasks.size());
  const auto batch_memory_planner = top::planner::make_decompress_batch_memory_planner(
      plan.tasks,
      req.package.meta.codec_opts,
      scheduler_opts,
      nullptr);
  const auto task_costs = top::planner::estimate_task_ordering_costs(batch_memory_planner);
  const auto buckets = assign_tasks_by_cost(task_costs, worker_count);

  const uint8_t* exp_payload_base =
      static_cast<const uint8_t*>(req.package.exp_payload.ptr);
  const uint8_t* sm_payload_base =
      static_cast<const uint8_t*>(req.package.sm_payload.ptr);

  std::vector<const uint8_t*> d_exp_payload_ptrs;
  std::vector<std::size_t> exp_stored_bytes;
  std::vector<std::size_t> exp_logical_bytes;
  std::vector<std::vector<std::uint32_t>> exp_low_level_subchunk_sizes;
  std::vector<const uint8_t*> d_sm_payload_ptrs;
  std::vector<uint8_t*> packed_output_ptrs;
  std::vector<TensorInfo> infos;

  d_exp_payload_ptrs.reserve(plan.tasks.size());
  exp_stored_bytes.reserve(plan.tasks.size());
  exp_logical_bytes.reserve(plan.tasks.size());
  exp_low_level_subchunk_sizes.reserve(plan.tasks.size());
  d_sm_payload_ptrs.reserve(plan.tasks.size());
  packed_output_ptrs.reserve(plan.tasks.size());
  infos.reserve(plan.tasks.size());

  for (const auto& task : plan.tasks) {
    const auto& desc = *task.package_desc;
    d_exp_payload_ptrs.push_back(common::add_byte_offset(exp_payload_base, desc.exp_payload_offset));
    exp_stored_bytes.push_back(desc.exp_stored_bytes);
    exp_logical_bytes.push_back(desc.exp_logical_bytes);
    exp_low_level_subchunk_sizes.push_back(
        desc.exp_low_level_subchunk_compressed_sizes);
    d_sm_payload_ptrs.push_back(common::add_byte_offset(sm_payload_base, desc.sm_payload_offset));
    packed_output_ptrs.push_back(task.packed_output_base);
    infos.push_back(task.info);
  }

  std::vector<double> decompress_ms;
  std::vector<double> merge_ms;
  double decompress_wall_ms = 0.0;
  double merge_wall_ms = 0.0;

  execute_multistream_batched_decompress_exp_and_merge(
      infos,
      d_exp_payload_ptrs,
      exp_stored_bytes,
      exp_logical_bytes,
      exp_low_level_subchunk_sizes,
      d_sm_payload_ptrs,
      packed_output_ptrs,
      req.split_merge_opts,
      req.package.meta.codec_opts,
      scheduler_opts,
      buckets,
      batch_memory_planner,
      decompress_ms,
      merge_ms,
      decompress_wall_ms,
      merge_wall_ms,
      collect_metrics,
      collect_metrics ? &report.batch_planner : nullptr);

  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    if (!report.per_tensor.empty()) {
      auto& tm = report.per_tensor[i];
      tm.decompress_ms = decompress_ms[i];
      tm.merge_ms = merge_ms[i];
      tm.total_ms = decompress_ms[i] + merge_ms[i];
      const auto& desc = *plan.tasks[i].package_desc;
      if (desc.exp_stored_bytes > 0) {
        tm.compression_ratio_exp =
            static_cast<double>(desc.exp_logical_bytes) /
            static_cast<double>(desc.exp_stored_bytes);
      }
    }
  }

  DecompressIntoTensorViewsResult result;
  if (collect_metrics) {
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    report.summary.decompress_ms = decompress_wall_ms;
    report.summary.merge_ms = merge_wall_ms;
    report.summary.write_ms = 0.0;
    report.summary.read_ms = 0.0;
    top::planner::populate_decompress_summary_metrics(report, req.report_opts, plan, total_ms);
    result.report = std::move(report);
    const auto runtime_batched_opts =
        top::planner::batched_codec_opts_for_exp_part(req.package.meta.codec_opts, scheduler_opts);
    result.report->codec_runtime_info = make_codec_runtime_info_for_batched(
        runtime_batched_opts.codec_opts,
        runtime_batched_opts.backend,
        nvcomp_codec::resolve_batched_codec_backend(runtime_batched_opts));
  }

  return result;
}

} // namespace bftc::top::execution
