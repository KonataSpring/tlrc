#include "bftc/bftc.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/codec_internal.h"
#include "nvcomp_codec/high_level/single_buffer.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/multi_stream.h"
#include "top/package/staging_internal.h"
#include "top/tensor_view_internal.h"

#include <chrono>
#include <algorithm>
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

bool package_contains_high_level_exp(const CompressionPackageMeta& meta) {
  for (const auto& desc : meta.tensors) {
    if (desc.exp_codec_backend == BatchedCodecBackend::HIGH_LEVEL) {
      return true;
    }
  }
  return false;
}

} // namespace

DecompressIntoTensorViewsResult execute_decompress_into_tensor_views_serial(
    const DecompressIntoTensorViewsRequest& req) {
  // Device already set by caller (tensors_decompress_merge) via common::ScopedDevice.

  common::StreamHandle stream_holder(
      req.scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto stream = stream_holder.stream;

  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto wall_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};

  top::planner::InternalDecompressMergePlan plan =
      make_decompress_into_plan(req, collect_metrics);
  const bool has_low_level_exp = package_contains_low_level_packed_exp(req.package.meta);
  const bool has_high_level_exp = package_contains_high_level_exp(req.package.meta);
  LibraryRunReport report;
  if (collect_metrics) {
    report = make_empty_decompress_report(req.report_opts, plan);
  }

  std::vector<common::ScopedEventPair> decompress_events;
  std::vector<common::ScopedEventPair> merge_events;
  std::vector<int> decompress_recorded(plan.tasks.size(), 0);
  std::vector<int> merge_recorded(plan.tasks.size(), 0);
  std::vector<double> decompress_ms_by_tensor(plan.tasks.size(), 0.0);
  std::vector<double> merge_ms_by_tensor(plan.tasks.size(), 0.0);
  if (collect_metrics) {
    decompress_events.reserve(plan.tasks.size());
    merge_events.reserve(plan.tasks.size());
    for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
      decompress_events.emplace_back();
      merge_events.emplace_back();
    }
  }

  const uint8_t* exp_payload_base =
      static_cast<const uint8_t*>(req.package.exp_payload.ptr);
  const uint8_t* sm_payload_base =
      static_cast<const uint8_t*>(req.package.sm_payload.ptr);
  CodecOptions exp_codec = req.package.meta.codec_opts;
  SchedulerOptions low_level_scheduler_opts = req.scheduler_opts;
  low_level_scheduler_opts.batched_codec_backend = BatchedCodecBackend::LOW_LEVEL;
  nvcomp_codec::BatchedCodecOptions low_level_batched_opts =
      top::planner::batched_codec_opts_for_exp_part(req.package.meta.codec_opts, low_level_scheduler_opts);
  low_level_batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  const bool reuse_workspace = (req.scheduler_opts.workspace_reuse != 0);
  const bool use_low_level_session =
      has_low_level_exp &&
      nvcomp_codec::low_level_manager_session_needed(low_level_batched_opts);
  std::optional<nvcomp_codec::LowLevelBatchedSession> low_level_session;
  if (use_low_level_session) {
    low_level_session.emplace(
        low_level_batched_opts,
        stream,
        req.split_merge_opts.gpu);
  }
  nvcomp_codec::LowLevelBatchedSession* const low_level_session_ptr =
      low_level_session ? &*low_level_session : nullptr;
  std::unique_ptr<nvcomp::nvcompManagerBase> high_level_manager;
  if (has_high_level_exp) {
    high_level_manager = make_manager(exp_codec, stream);
  }
  std::vector<nvcomp::DecompressionConfig> high_level_decompression_configs;
  if (has_high_level_exp) {
    high_level_decompression_configs.reserve(plan.tasks.size());
  }
  // Declared after the config vector so exceptional unwinding drains the
  // stream before nvCOMP configuration/status storage is destroyed.
  common::StreamExceptionSyncGuard exception_sync_guard(stream);

  std::size_t serial_exp_workspace_bytes = 0;
  for (const auto& task : plan.tasks) {
    serial_exp_workspace_bytes = std::max(
        serial_exp_workspace_bytes,
        task.package_desc->exp_logical_bytes);
  }
  common::DeviceBufferOwner serial_exp_workspace =
      common::allocate_split_scratch(
          serial_exp_workspace_bytes,
          stream,
          req.split_merge_opts.gpu,
          reuse_workspace);

  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    const auto& desc = *plan.tasks[i].package_desc;
    auto& task = plan.tasks[i];

    // Empty tensors retain their metadata/output entry but have no codec work.
    // Their offsets may still point into a nonempty shared package payload.
    if (desc.exp_logical_bytes == 0) {
      continue;
    }

    const uint8_t* d_exp_src =
        common::add_byte_offset(exp_payload_base, desc.exp_payload_offset);
    const uint8_t* d_sm_src =
        common::add_byte_offset(sm_payload_base, desc.sm_payload_offset);

    uint8_t* packed_output_base = task.packed_output_base;

    if (collect_metrics && desc.exp_logical_bytes != 0) {
      common::check_cuda(cudaEventRecord(decompress_events[i].start, stream), "record direct decompress start failed");
    }
    switch (desc.exp_codec_backend) {
      case BatchedCodecBackend::HIGH_LEVEL:
        high_level_decompression_configs.push_back(
            nvcomp_codec::high_level::launch_decompress_device_buffer_with_manager(
                *high_level_manager,
                d_exp_src,
                desc.exp_stored_bytes,
                static_cast<uint8_t*>(serial_exp_workspace.ptr),
                desc.exp_logical_bytes,
                exp_codec,
                stream));
        break;
      case BatchedCodecBackend::LOW_LEVEL: {
        nvcomp_codec::BatchedCompressedBuffer one_compressed;
        one_compressed.device_chunks.push_back(DeviceBuffer{
            const_cast<uint8_t*>(d_exp_src),
            desc.exp_stored_bytes});
        one_compressed.compressed_bytes.push_back(desc.exp_stored_bytes);
        one_compressed.low_level_subchunk_compressed_sizes.push_back(
            desc.exp_low_level_subchunk_compressed_sizes);
        std::vector<nvcomp_codec::BatchedOutputBufferView> one_output;
        one_output.push_back(nvcomp_codec::BatchedOutputBufferView{
            static_cast<uint8_t*>(serial_exp_workspace.ptr),
            desc.exp_logical_bytes});
        std::vector<std::size_t> one_uncompressed_bytes;
        one_uncompressed_bytes.push_back(desc.exp_logical_bytes);
        nvcomp_codec::BatchedCodecRetryStats retry_stats;
        nvcomp_codec::decompress_device_buffers_batched_with_oom_retry(
            one_compressed,
            one_output,
            one_uncompressed_bytes,
            low_level_batched_opts,
            stream,
            collect_metrics ? &retry_stats : nullptr,
            nullptr,
            low_level_session_ptr);
        break;
      }
      default:
        common::throw_invalid("unsupported EXP codec backend in SEQUENTIAL decompression");
    }
    if (collect_metrics && desc.exp_logical_bytes != 0) {
      common::check_cuda(cudaEventRecord(decompress_events[i].stop, stream), "record direct decompress stop failed");
      decompress_recorded[i] = 1;
    }

    if (collect_metrics && task.info.layout.numel() != 0) {
      common::check_cuda(cudaEventRecord(merge_events[i].start, stream), "record direct merge start failed");
    }
    if (task.info.layout.numel() != 0) {
      merge_tensor_cuda(
          static_cast<const uint8_t*>(serial_exp_workspace.ptr),
          d_sm_src,
          packed_output_base,
          task.info.precision,
          task.info.layout,
          stream);
    }
    if (collect_metrics && task.info.layout.numel() != 0) {
      common::check_cuda(cudaEventRecord(merge_events[i].stop, stream), "record direct merge stop failed");
      merge_recorded[i] = 1;
    }

    if (!report.per_tensor.empty()) {
      auto& tm = report.per_tensor[i];
      if (desc.exp_stored_bytes > 0) {
        tm.compression_ratio_exp =
            static_cast<double>(desc.exp_logical_bytes) /
            static_cast<double>(desc.exp_stored_bytes);
      }
    }
  }

  common::check_cuda(cudaStreamSynchronize(stream), "direct final decompress/merge sync failed");
  exception_sync_guard.dismiss();
  for (const auto& config : high_level_decompression_configs) {
    const nvcompStatus_t* status = config.get_status();
    if (status != nullptr && *status != nvcompSuccess) {
      common::throw_runtime(
          "SEQUENTIAL HIGH_LEVEL decompression reported nvcomp error");
    }
  }

  DecompressIntoTensorViewsResult result;
  if (collect_metrics) {
    for (std::size_t i = 0; i < report.per_tensor.size(); ++i) {
      if (decompress_recorded[i] != 0) {
        decompress_ms_by_tensor[i] =
            common::elapsed_ms(decompress_events[i].start, decompress_events[i].stop);
      }
      if (merge_recorded[i] != 0) {
        merge_ms_by_tensor[i] = common::elapsed_ms(merge_events[i].start, merge_events[i].stop);
      }
      report.summary.decompress_ms += decompress_ms_by_tensor[i];
      report.summary.merge_ms += merge_ms_by_tensor[i];
      report.per_tensor[i].decompress_ms = decompress_ms_by_tensor[i];
      report.per_tensor[i].merge_ms = merge_ms_by_tensor[i];
      report.per_tensor[i].total_ms = decompress_ms_by_tensor[i] + merge_ms_by_tensor[i];
    }
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    top::planner::populate_decompress_summary_metrics(report, req.report_opts, plan, total_ms);
    result.report = std::move(report);
    result.report->codec_runtime_info =
        has_low_level_exp
            ? make_codec_runtime_info_for_batched(
                  exp_codec,
                  BatchedCodecBackend::LOW_LEVEL,
                  BatchedCodecBackend::LOW_LEVEL)
            : make_codec_runtime_info_for_serial(
                  exp_codec,
                  BatchedCodecBackend::HIGH_LEVEL);
  }

  return result;
}

} // namespace bftc::top::execution
