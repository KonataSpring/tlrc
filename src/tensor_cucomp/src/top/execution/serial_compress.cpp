#include "tensor_cucomp.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/single_buffer.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/common/codec_internal.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/compress_cleanup.h"
#include "top/execution/multi_stream.h"
#include "top/package/package.h"
#include "top/package/staging_internal.h"
#include "top/package/validation.h"
#include "top/tensor_view_internal.h"

#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensor_cucomp::top::execution {

CompressTensorViewsResult execute_compress_tensor_views_serial(
    const CompressTensorViewsRequest& req) {
  // Caller (tensors_split_compress) has already set the current CUDA device
  // via common::ScopedDevice; do not redundantly switch here.

  common::StreamHandle stream_holder(
      req.scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto stream = stream_holder.stream;

  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto wall_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};

  top::planner::InternalSplitCompressPlan plan =
      top::planner::make_split_compress_plan(req.tensors, collect_metrics);
  LibraryRunReport report;
  if (collect_metrics) {
    report = make_empty_split_report(req.report_opts, plan);
  }

  std::vector<top::planner::SerialSplitState> states(plan.tasks.size());
  const std::size_t total_input_storage_bytes = total_storage_bytes(req.tensors);
  const std::size_t total_sm_payload_bytes = top::planner::sum_sm_logical_bytes(plan.tasks);
  const auto sm_payload_offsets = top::planner::build_sm_payload_offsets(plan.tasks);
  std::size_t total_exp_payload_bytes = 0;

  // See execute_compress_tensor_views_single_stream: use stream-ordered
  // allocation when its ordering is explicit; public release is independent
  // of this stream after the terminal sync.
  const bool stream_ordered_package =
      (req.scheduler_opts.external_stream != nullptr) ||
      (req.output_location != MemoryLocation::DEVICE);

  CompressTensorViewsResult result;
  CompressExecutorCleanupGuard cleanup(result, states, stream);
  result.package.sm_payload = common::allocate_package_payload_buffer(
      req.package_buffer_allocator,
      PackagePayloadKind::SM,
      total_sm_payload_bytes,
      MemoryLocation::DEVICE,
      stream,
      req.split_merge_opts.gpu,
      stream_ordered_package);
  uint8_t* sm_payload_base = static_cast<uint8_t*>(result.package.sm_payload.ptr);

  std::size_t serial_exp_workspace_bytes = 0;
  for (const auto& task : plan.tasks) {
    serial_exp_workspace_bytes =
        std::max(serial_exp_workspace_bytes, task.exp_logical_bytes);
  }
  common::DeviceBufferOwner serial_exp_workspace =
      common::allocate_split_scratch(
          serial_exp_workspace_bytes,
          stream,
          req.split_merge_opts.gpu,
          req.scheduler_opts.workspace_reuse != 0);

  std::vector<common::ScopedEventPair> split_events;
  std::vector<common::ScopedEventPair> compress_events;
  std::vector<int> split_recorded(plan.tasks.size(), 0);
  std::vector<int> compress_recorded(plan.tasks.size(), 0);
  if (collect_metrics) {
    split_events.reserve(plan.tasks.size());
    compress_events.reserve(plan.tasks.size());
    for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
      split_events.emplace_back();
      compress_events.emplace_back();
    }
  }
  std::vector<double> split_ms_by_tensor(plan.tasks.size(), 0.0);
  std::vector<double> compress_ms_by_tensor(plan.tasks.size(), 0.0);
  CodecOptions exp_codec = top::planner::codec_opts_for_exp_part(req.codec_opts);
  nvcomp_codec::BatchedCodecOptions exp_batched_opts =
      top::planner::batched_codec_opts_for_exp_part(req.codec_opts, req.scheduler_opts);
  exp_batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  const bool use_low_level_backend =
      req.scheduler_opts.batched_codec_backend == BatchedCodecBackend::LOW_LEVEL;
  const bool reuse_workspace = (req.scheduler_opts.workspace_reuse != 0);
  const bool use_low_level_session =
      use_low_level_backend &&
      nvcomp_codec::low_level_manager_session_needed(exp_batched_opts);
  std::optional<nvcomp_codec::LowLevelBatchedSession> low_level_session;
  if (use_low_level_session) {
    low_level_session.emplace(exp_batched_opts, stream, req.split_merge_opts.gpu);
  }
  nvcomp_codec::LowLevelBatchedSession* const low_level_session_ptr =
      low_level_session ? &*low_level_session : nullptr;
  std::unique_ptr<nvcomp::nvcompManagerBase> high_level_manager;
  if (!use_low_level_backend) {
    high_level_manager = make_manager(exp_codec, stream);
  }

  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    auto& task = plan.tasks[i];
    auto& st = states[i];

    if (collect_metrics && task.info.layout.numel() != 0) {
      common::check_cuda(cudaEventRecord(split_events[i].start, stream), "record direct split start failed");
    }
    if (task.info.layout.numel() != 0) {
      split_tensor_cuda(
          task.packed_input_base,
          static_cast<uint8_t*>(serial_exp_workspace.ptr),
          common::add_byte_offset(sm_payload_base, sm_payload_offsets[i]),
          task.info.precision,
          task.info.layout,
          stream);
    }
    if (collect_metrics && task.info.layout.numel() != 0) {
      common::check_cuda(cudaEventRecord(split_events[i].stop, stream), "record direct split stop failed");
      split_recorded[i] = 1;
    }

    if (collect_metrics && task.exp_logical_bytes != 0) {
      common::check_cuda(cudaEventRecord(compress_events[i].start, stream), "record direct compress start failed");
    }
    if (use_low_level_backend) {
      std::vector<nvcomp_codec::BatchedInputBufferView> one_input;
      one_input.push_back(nvcomp_codec::BatchedInputBufferView{
          static_cast<const uint8_t*>(serial_exp_workspace.ptr),
          task.exp_logical_bytes});
      nvcomp_codec::BatchedCodecRetryStats retry_stats;
      nvcomp_codec::BatchedCodecResult one = nvcomp_codec::compress_device_buffers_batched_with_oom_retry(
          one_input,
          exp_batched_opts,
          stream,
          collect_metrics ? &retry_stats : nullptr,
          nullptr,
          low_level_session_ptr);
      nvcomp_codec::BatchedCompressedBufferCleanupGuard one_cleanup(one.compressed, stream);
      if (one.compressed.device_chunks.size() != 1 ||
          one.compressed.compressed_bytes.size() != 1) {
        common::throw_runtime("LOW_LEVEL SEQUENTIAL compression returned invalid result size");
      }
      std::vector<std::uint32_t> low_level_subchunk_sizes;
      if (one.compressed.low_level_subchunk_compressed_sizes.size() != 1) {
        common::throw_runtime("LOW_LEVEL SEQUENTIAL compression returned invalid sidecar size");
      }
      low_level_subchunk_sizes =
          std::move(one.compressed.low_level_subchunk_compressed_sizes[0]);
      st.exp_comp.d_buffer = one.compressed.device_chunks[0];
      st.exp_comp.compressed_bytes = one.compressed.compressed_bytes[0];
      st.exp_comp.low_level_subchunk_compressed_sizes =
          std::move(low_level_subchunk_sizes);
      one.compressed.device_chunks[0] = DeviceBuffer{};
      one.compressed.compressed_bytes[0] = 0;
      one_cleanup.dismiss();
    } else {
      // SEQUENTIAL retains every per-tensor compressed buffer in `states` until the
      // final assembly pass, so we must NOT keep the per-tensor max-bound
      // buffer alive (peak would be Sigma(max_bound) + Sigma(actual)). Shrink
      // each tensor's compressed output to its actual size immediately so the
      // accumulated peak is bounded by Sigma(actual) instead.
      CodecResult one =
          high_level_manager
              ? nvcomp_codec::high_level::compress_device_buffer_with_manager(
                    *high_level_manager,
                    static_cast<const uint8_t*>(serial_exp_workspace.ptr),
                    task.exp_logical_bytes,
                    exp_codec,
                    stream,
                    req.scheduler_opts.workspace_reuse,
                    /*shrink_output=*/true)
              : compress_device_buffer_with_workspace_reuse(
                    static_cast<const uint8_t*>(serial_exp_workspace.ptr),
                    task.exp_logical_bytes,
                    exp_codec,
                    stream,
                    req.scheduler_opts.workspace_reuse,
                    /*shrink_output=*/true);
      st.exp_comp = std::move(one.compressed);
    }
    if (collect_metrics && task.exp_logical_bytes != 0) {
      common::check_cuda(cudaEventRecord(compress_events[i].stop, stream), "record direct compress stop failed");
      compress_recorded[i] = 1;
    }

    task.exp_codec_backend = use_low_level_backend
                                 ? BatchedCodecBackend::LOW_LEVEL
                                 : BatchedCodecBackend::HIGH_LEVEL;
    task.exp_compressed.d_buffer = st.exp_comp.d_buffer;
    task.exp_compressed.compressed_bytes = st.exp_comp.compressed_bytes;
    task.exp_compressed.low_level_subchunk_compressed_sizes =
        std::move(st.exp_comp.low_level_subchunk_compressed_sizes);
    total_exp_payload_bytes = common::checked_add(
        total_exp_payload_bytes,
        st.exp_comp.compressed_bytes,
        "aggregate direct exp payload bytes");

    if (!report.per_tensor.empty()) {
      auto& tm = report.per_tensor[i];
      tm.exp_logical_bytes = task.exp_logical_bytes;
      tm.exp_stored_bytes = st.exp_comp.compressed_bytes;
      tm.sm_bytes = task.sm_logical_bytes;
      if (st.exp_comp.compressed_bytes > 0) {
        tm.compression_ratio_exp =
            static_cast<double>(task.exp_logical_bytes) /
            static_cast<double>(st.exp_comp.compressed_bytes);
      }
    }
  }

  // The codec no longer reads split EXP after the serial loop. Release the
  // one exact workspace before allocating the final package payload.
  serial_exp_workspace = common::DeviceBufferOwner{};

  const auto package_assembly_t0 = collect_metrics
                                       ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};

  const auto exp_layout = top::planner::build_exp_payload_layout(plan.tasks, req.codec_opts);
  total_exp_payload_bytes = exp_layout.payload_bytes;

  result.package.exp_payload = common::allocate_package_payload_buffer(
      req.package_buffer_allocator,
      PackagePayloadKind::EXP,
      total_exp_payload_bytes,
      MemoryLocation::DEVICE,
      stream,
      req.split_merge_opts.gpu,
      stream_ordered_package);
  if (exp_layout.payload_holes && total_exp_payload_bytes != 0) {
    common::memset_device_buffer_async(
        result.package.exp_payload.ptr,
        total_exp_payload_bytes,
        stream,
        "cudaMemsetAsync direct exp payload clear failed");
  }
  result.package.meta = package::build_package_meta_from_plan(
      req.codec_opts,
      plan,
      total_input_storage_bytes,
      exp_layout,
      sm_payload_offsets,
      total_exp_payload_bytes,
      total_sm_payload_bytes);
  package::validate_compression_package_meta(result.package.meta);

  uint8_t* exp_payload_base = static_cast<uint8_t*>(result.package.exp_payload.ptr);
  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    const auto& desc = result.package.meta.tensors[i];
    const auto& st = states[i];
    common::copy_device_to_device_async(
        common::add_byte_offset(exp_payload_base, desc.exp_payload_offset),
        st.exp_comp.d_buffer.ptr,
        desc.exp_stored_bytes,
        stream,
        "cudaMemcpyAsync D2D direct exp payload failed");
  }

  common::check_cuda(cudaStreamSynchronize(stream), "direct final package assembly sync failed");
  const double package_assembly_ms =
      collect_metrics
          ? common::wall_elapsed_ms(package_assembly_t0, std::chrono::steady_clock::now())
          : 0.0;

  for (auto& st : states) {
    common::free_compressed_buffer_safe(st.exp_comp);
  }

  if (collect_metrics) {
    for (std::size_t i = 0; i < report.per_tensor.size(); ++i) {
      if (split_recorded[i] != 0) {
        split_ms_by_tensor[i] = common::elapsed_ms(split_events[i].start, split_events[i].stop);
      }
      if (compress_recorded[i] != 0) {
        compress_ms_by_tensor[i] = common::elapsed_ms(compress_events[i].start, compress_events[i].stop);
      }
      report.summary.split_ms += split_ms_by_tensor[i];
      report.summary.compress_ms += compress_ms_by_tensor[i];
      report.per_tensor[i].split_ms = split_ms_by_tensor[i];
      report.per_tensor[i].compress_ms = compress_ms_by_tensor[i];
      report.per_tensor[i].total_ms = split_ms_by_tensor[i] + compress_ms_by_tensor[i];
    }
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    report.summary.write_ms = 0.0;
    report.summary.read_ms = 0.0;
    report.summary.package_assembly_ms += package_assembly_ms;
    top::planner::populate_split_summary_metrics(report, req.report_opts, plan, result.package, total_ms);
    result.report = std::move(report);
    result.report->codec_runtime_info = make_codec_runtime_info_for_serial(
        exp_codec,
        req.scheduler_opts.batched_codec_backend);
  }

  cleanup.dismiss();
  return result;
}

} // namespace tensor_cucomp::top::execution
