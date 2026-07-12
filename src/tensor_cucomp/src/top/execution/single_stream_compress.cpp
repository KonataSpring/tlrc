#include "tensor_cucomp.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/batch_arena.h"
#include "top/execution/compress_cleanup.h"
#include "top/execution/execution_internal.h"
#include "top/execution/multi_stream.h"
#include "top/package/package.h"
#include "top/package/staging_internal.h"
#include "top/package/validation.h"
#include "top/tensor_view_internal.h"
#include "common/workspace_pool.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensor_cucomp::top::execution {

namespace {

class ScopedCudaEvent {
 public:
  ScopedCudaEvent() = default;

  explicit ScopedCudaEvent(unsigned int flags) {
    create(flags);
  }

  ~ScopedCudaEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }

  ScopedCudaEvent(const ScopedCudaEvent&) = delete;
  ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

  void create(unsigned int flags) {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
      event_ = nullptr;
    }
    common::check_cuda(cudaEventCreateWithFlags(&event_, flags), "cudaEventCreateWithFlags failed");
  }

  cudaEvent_t get() const {
    return event_;
  }

 private:
  cudaEvent_t event_ = nullptr;
};

struct PackageAssemblyWorkspace {
  top::planner::ExpPayloadLayout exp_layout;
  std::vector<common::ScopedEventPair> event_pairs;

  const top::planner::ExpPayloadLayout& build_exp_layout(
      const std::vector<top::planner::TensorTask>& tasks,
      const CodecOptions& codec_opts) {
    top::planner::build_exp_payload_layout_into(tasks, codec_opts, exp_layout);
    return exp_layout;
  }

  std::vector<common::ScopedEventPair>& prepare_event_pairs(
      std::size_t count,
      bool collect_metrics) {
    if (!collect_metrics) {
      event_pairs.clear();
      return event_pairs;
    }
    while (event_pairs.size() < count) {
      event_pairs.emplace_back();
    }
    return event_pairs;
  }
};

struct AggregatePayloadCopy {
  const void* source = nullptr;
  void* destination = nullptr;
  std::size_t bytes = 0;
};

bool enqueue_aggregate_payload_copies(
    const nvcomp_codec::BatchedCompressedBuffer& compressed,
    std::size_t global_tensor_begin,
    const std::vector<TensorPartDescriptor>& descriptors,
    std::uint8_t* exp_payload_base,
    cudaStream_t stream) {
  if (compressed.owned_device_allocations.empty()) {
    return false;
  }
  if (compressed.device_chunks.size() != compressed.compressed_bytes.size()) {
    return false;
  }
  if (global_tensor_begin > descriptors.size() ||
      compressed.device_chunks.size() >
          descriptors.size() - global_tensor_begin) {
    return false;
  }

  std::vector<AggregatePayloadCopy> copies;
  copies.reserve(compressed.owned_device_allocations.size());
  std::size_t expected_local_begin = 0;
  for (const auto& owned : compressed.owned_device_allocations) {
    if (owned.tensor_begin != expected_local_begin ||
        owned.tensor_begin > owned.tensor_end ||
        owned.tensor_end > compressed.device_chunks.size()) {
      return false;
    }
    expected_local_begin = owned.tensor_end;

    std::size_t first = owned.tensor_end;
    std::size_t last = owned.tensor_end;
    for (std::size_t local = owned.tensor_begin;
         local < owned.tensor_end;
         ++local) {
      if (compressed.compressed_bytes[local] == 0) {
        continue;
      }
      if (first == owned.tensor_end) {
        first = local;
      }
      last = local;
    }
    if (first == owned.tensor_end) {
      continue;
    }

    const std::size_t global_first = global_tensor_begin + first;
    const std::size_t global_last = global_tensor_begin + last;
    if (owned.buffer.ptr == nullptr) {
      return false;
    }

    const auto& first_chunk = compressed.device_chunks[first];
    const auto& last_chunk = compressed.device_chunks[last];
    const auto& first_desc = descriptors[global_first];
    const auto& last_desc = descriptors[global_last];
    if (first_chunk.ptr == nullptr || last_chunk.ptr == nullptr ||
        first_chunk.bytes != compressed.compressed_bytes[first] ||
        last_chunk.bytes != compressed.compressed_bytes[last] ||
        first_desc.exp_stored_bytes != compressed.compressed_bytes[first] ||
        last_desc.exp_stored_bytes != compressed.compressed_bytes[last]) {
      return false;
    }
    if (last_desc.exp_payload_offset < first_desc.exp_payload_offset) {
      return false;
    }

    const auto owner_address = reinterpret_cast<std::uintptr_t>(owned.buffer.ptr);
    const auto source_begin = reinterpret_cast<std::uintptr_t>(first_chunk.ptr);
    const auto source_last = reinterpret_cast<std::uintptr_t>(last_chunk.ptr);
    if (source_begin < owner_address || source_last < source_begin ||
        last_chunk.bytes > owned.buffer.bytes ||
        source_last - owner_address > owned.buffer.bytes - last_chunk.bytes) {
      return false;
    }
    for (std::size_t local = first; local <= last; ++local) {
      const std::size_t global = global_tensor_begin + local;
      const auto& chunk = compressed.device_chunks[local];
      const auto& desc = descriptors[global];
      if (compressed.compressed_bytes[local] == 0) {
        if (desc.exp_stored_bytes != 0) {
          return false;
        }
        continue;
      }
      const auto chunk_address = reinterpret_cast<std::uintptr_t>(chunk.ptr);
      if (desc.exp_payload_offset < first_desc.exp_payload_offset ||
          chunk.ptr == nullptr ||
          chunk.bytes != compressed.compressed_bytes[local] ||
          desc.exp_stored_bytes != chunk.bytes ||
          chunk_address < source_begin ||
          chunk_address - source_begin !=
              desc.exp_payload_offset - first_desc.exp_payload_offset) {
        return false;
      }
    }
    const std::size_t source_span =
        static_cast<std::size_t>(source_last - source_begin) + last_chunk.bytes;
    const std::size_t destination_span = common::checked_add(
        last_desc.exp_payload_offset - first_desc.exp_payload_offset,
        last_desc.exp_stored_bytes,
        "aggregate EXP payload copy span");
    if (source_span != destination_span) {
      return false;
    }

    copies.push_back(AggregatePayloadCopy{
        first_chunk.ptr,
        common::add_byte_offset(exp_payload_base, first_desc.exp_payload_offset),
        source_span});
  }
  if (expected_local_begin != compressed.device_chunks.size()) {
    return false;
  }

  for (const auto& copy : copies) {
    common::copy_device_to_device_async(
        copy.destination,
        copy.source,
        copy.bytes,
        stream,
        "cudaMemcpyAsync D2D aggregate EXP payload failed");
  }
  return true;
}
} // namespace

CompressTensorViewsResult execute_compress_tensor_views_single_stream(
    const CompressTensorViewsRequest& req) {
  // Device already set by caller (tensors_split_compress) via common::ScopedDevice.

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

  // Use stream-ordered allocation when the allocation stream is externally
  // supplied or when the device package is staged back to host in this call.
  // Public package release is stream-independent after the terminal sync.
  const bool stream_ordered_package =
      (req.scheduler_opts.external_stream != nullptr) ||
      (req.output_location != MemoryLocation::DEVICE);

  const auto batch_memory_planner = top::planner::make_compress_batch_memory_planner(
      plan.tasks,
      req.codec_opts,
      req.scheduler_opts,
      stream);
  const auto batch_task_indices = top::planner::make_task_index_sequence(plan.tasks.size());
  const auto batch_task_infos = top::planner::make_task_infos(plan.tasks);
  std::vector<std::size_t> actual_exp_stored_bytes(plan.tasks.size(), 0);
  const std::size_t resolved_byte_budget = top::planner::resolve_auto_batch_byte_budget(req.scheduler_opts);
  const std::vector<top::planner::BatchMemoryBatchEstimate> batches = top::planner::build_byte_budget_batch_estimates(
      batch_memory_planner,
      batch_task_indices,
      resolved_byte_budget);
  if (collect_metrics) {
    top::planner::initialize_batch_planner_report(
        report.batch_planner,
        batch_memory_planner,
        req.scheduler_opts,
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

  CompressTensorViewsResult result;
  std::vector<nvcomp_codec::BatchedCompressedBuffer> retained_batch_compressed;
  retained_batch_compressed.reserve(batches.size());
  CompressExecutorCleanupGuard cleanup(
      result,
      &states,
      nullptr,
      &retained_batch_compressed,
      stream);
  result.package.sm_payload = common::allocate_package_payload_buffer(
      req.package_buffer_allocator,
      PackagePayloadKind::SM,
      total_sm_payload_bytes,
      MemoryLocation::DEVICE,
      stream,
      req.split_merge_opts.gpu,
      stream_ordered_package);
  uint8_t* sm_payload_base = static_cast<uint8_t*>(result.package.sm_payload.ptr);

  std::vector<common::ScopedEventPair> batch_split_events;
  std::vector<common::ScopedEventPair> batch_compress_events;
  std::vector<int> batch_split_recorded(batches.size(), 0);
  std::vector<int> batch_compress_recorded(batches.size(), 0);
  std::vector<double> batch_split_ms_values(batches.size(), 0.0);
  std::vector<double> batch_compress_ms_values(batches.size(), 0.0);
  std::vector<std::size_t> batch_split_bytes_values(batches.size(), 0);
  std::vector<std::size_t> batch_compress_bytes_values(batches.size(), 0);
  double codec_finalize_sync_ms = 0.0;
  if (collect_metrics) {
    batch_split_events.reserve(batches.size());
    batch_compress_events.reserve(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
      batch_split_events.emplace_back();
      batch_compress_events.emplace_back();
    }
  }
  nvcomp_codec::BatchedCodecOptions exp_batched_opts =
      top::planner::batched_codec_opts_for_exp_part(req.codec_opts, req.scheduler_opts);
  exp_batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  exp_batched_opts.aggregate_compressed_outputs = 1;
  const bool reuse_workspace = (req.scheduler_opts.workspace_reuse != 0);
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

  auto apply_batch_result =
      [&](std::size_t batch_index,
          nvcomp_codec::BatchedCodecResult& batch_comp,
          const nvcomp_codec::BatchedCodecRetryStats& retry_stats) {
        const auto& batch = batches[batch_index];
        nvcomp_codec::BatchedCompressedBufferCleanupGuard batch_comp_cleanup(batch_comp.compressed, stream);
        const std::size_t local_input_count = batch.end - batch.begin;
        for (std::size_t local = 0; local < local_input_count; ++local) {
          const std::size_t i = batch.begin + local;
          auto& task = plan.tasks[i];
          auto& st = states[i];

          st.exp_comp.d_buffer = batch_comp.compressed.device_chunks[local];
          st.exp_comp.compressed_bytes = batch_comp.compressed.compressed_bytes[local];
          task.exp_compressed.d_buffer = st.exp_comp.d_buffer;
          task.exp_compressed.compressed_bytes = st.exp_comp.compressed_bytes;
          if (!batch_comp.compressed.low_level_subchunk_compressed_sizes.empty()) {
            task.exp_compressed.low_level_subchunk_compressed_sizes =
                std::move(batch_comp.compressed.low_level_subchunk_compressed_sizes[local]);
          } else {
            task.exp_compressed.low_level_subchunk_compressed_sizes.clear();
          }
          st.exp_comp_owned = false;
          actual_exp_stored_bytes[i] = st.exp_comp.compressed_bytes;
          task.exp_codec_backend = exp_batched_opts.backend;
          total_exp_payload_bytes = common::checked_add(
              total_exp_payload_bytes,
              st.exp_comp.compressed_bytes,
              "aggregate direct batch exp payload bytes");
        }

        if (collect_metrics) {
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
                &actual_exp_stored_bytes,
                &batch.breakdown,
                &batch_comp.scratch);
          } else {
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
                  &actual_exp_stored_bytes,
                  nullptr,
                  &leaf.scratch);
            }
          }
        }

        retained_batch_compressed.push_back(
            std::move(batch_comp.compressed));
        batch_comp_cleanup.dismiss();

        if (!report.per_tensor.empty()) {
          for (std::size_t i = batch.begin; i < batch.end; ++i) {
            const auto& task = plan.tasks[i];
            const auto& st = states[i];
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
      };

  for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
    const auto& batch = batches[batch_index];
    std::vector<std::size_t> batch_exp_sizes;
    batch_exp_sizes.reserve(batch.end - batch.begin);
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      batch_exp_sizes.push_back(plan.tasks[i].exp_logical_bytes);
    }
    const BatchArenaLayout batch_exp_layout = build_batch_arena_layout(
        batch_exp_sizes,
        alignof(std::max_align_t),
        "single-stream split EXP arena bytes");
    common::DeviceBufferOwner batch_exp_arena = allocate_batch_arena(
        batch_exp_layout,
        req.split_merge_opts.gpu,
        stream,
        reuse_workspace);

    std::vector<SplitTensorDescriptor> split_batch;
    split_batch.reserve(batch.end - batch.begin);
    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_split_events[batch_index].start, stream),
          "record direct batch split start failed");
    }
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      auto& task = plan.tasks[i];
      const std::size_t local = i - batch.begin;

      if (task.info.layout.numel() != 0) {
        split_batch.push_back(SplitTensorDescriptor{
            task.packed_input_base,
            batch_arena_ptr(batch_exp_arena, batch_exp_layout, local),
            common::add_byte_offset(sm_payload_base, sm_payload_offsets[i]),
            task.info.precision,
            task.info.layout});
      }
    }
    if (!split_batch.empty()) {
      SplitMergeRetryStats split_retry_stats;
      split_tensors_cuda_batched_with_oom_retry(
          split_batch,
          stream,
          collect_metrics ? &split_retry_stats : nullptr);
      if (collect_metrics) {
        top::planner::merge_batch_planner_split_merge_retry_stats(
            report.batch_planner,
            split_retry_stats);
      }
    }
    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_split_events[batch_index].stop, stream),
          "record direct batch split stop failed");
      batch_split_recorded[batch_index] = 1;
    }

    std::size_t batch_split_bytes = 0;
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      const auto& task = plan.tasks[i];
      batch_split_bytes = common::checked_add(
          batch_split_bytes,
          common::checked_add(
              task.exp_logical_bytes,
              task.sm_logical_bytes,
              "direct batch split task bytes"),
          "direct batch split bytes");
    }
    batch_split_bytes_values[batch_index] = batch_split_bytes;

    std::vector<nvcomp_codec::BatchedInputBufferView> batch_inputs;
    batch_inputs.reserve(batch.end - batch.begin);
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      const auto& task = plan.tasks[i];
      const std::size_t local = i - batch.begin;
      batch_inputs.push_back(nvcomp_codec::BatchedInputBufferView{
          batch_arena_ptr(batch_exp_arena, batch_exp_layout, local),
          task.exp_logical_bytes});
    }

    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_compress_events[batch_index].start, stream),
          "record direct batch compress start failed");
    }
    nvcomp_codec::BatchedCodecRetryStats retry_stats;
    nvcomp_codec::BatchedCodecResult batch_comp = nvcomp_codec::compress_device_buffers_batched_with_oom_retry(
        batch_inputs,
        exp_batched_opts,
        stream,
        collect_metrics ? &retry_stats : nullptr,
        high_level_session_ptr,
        low_level_session_ptr);
    codec_finalize_sync_ms += batch_comp.finalize_sync_ms;
    // The batched codec has finalized and no longer reads split EXP input.
    // Release the one arena after the stream work that consumed it.
    batch_exp_arena = common::DeviceBufferOwner{};
    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(batch_compress_events[batch_index].stop, stream),
          "record direct batch compress stop failed");
      batch_compress_recorded[batch_index] = 1;
      top::planner::merge_batch_planner_retry_stats(report.batch_planner, retry_stats);
    }

    std::size_t batch_compress_bytes = 0;
    for (std::size_t i = batch.begin; i < batch.end; ++i) {
      batch_compress_bytes = common::checked_add(
          batch_compress_bytes,
          plan.tasks[i].exp_logical_bytes,
          "direct batch compress bytes");
    }
    batch_compress_bytes_values[batch_index] = batch_compress_bytes;

    apply_batch_result(batch_index, batch_comp, retry_stats);
  }

  const auto package_assembly_t0 = collect_metrics
                                       ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};

  PackageAssemblyWorkspace assembly_workspace;
  const auto& exp_layout =
      assembly_workspace.build_exp_layout(plan.tasks, req.codec_opts);
  total_exp_payload_bytes = exp_layout.payload_bytes;

  if (req.scheduler_opts.workspace_reuse != 0) {
    common::trim_workspace_reuse_pool_for_allocation(
        req.split_merge_opts.gpu,
        total_exp_payload_bytes);
  }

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
        "cudaMemsetAsync direct batch exp payload clear failed");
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
  if (retained_batch_compressed.size() != batches.size()) {
    common::throw_runtime(
        "single-stream compression retained batch count mismatch");
  }
  for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
    const auto& batch = batches[batch_index];
    if (!enqueue_aggregate_payload_copies(
            retained_batch_compressed[batch_index],
            batch.begin,
            result.package.meta.tensors,
            exp_payload_base,
            stream)) {
      for (std::size_t i = batch.begin; i < batch.end; ++i) {
        const auto& desc = result.package.meta.tensors[i];
        const auto& st = states[i];
        common::copy_device_to_device_async(
            common::add_byte_offset(exp_payload_base, desc.exp_payload_offset),
            st.exp_comp.d_buffer.ptr,
            desc.exp_stored_bytes,
            stream,
            "cudaMemcpyAsync D2D direct batch exp payload failed");
      }
    }
  }

  common::check_cuda(cudaStreamSynchronize(stream), "direct SINGLE_STREAM final assembly sync failed");
  if (high_level_session) {
    high_level_session->note_stream_synchronized();
  }
  const double package_assembly_ms =
      collect_metrics
          ? common::wall_elapsed_ms(package_assembly_t0, std::chrono::steady_clock::now())
          : 0.0;

  if (collect_metrics) {
    for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
      if (batch_split_recorded[batch_index] != 0) {
        batch_split_ms_values[batch_index] = common::elapsed_ms(
            batch_split_events[batch_index].start,
            batch_split_events[batch_index].stop);
      }
      if (batch_compress_recorded[batch_index] != 0) {
        batch_compress_ms_values[batch_index] = common::elapsed_ms(
            batch_compress_events[batch_index].start,
            batch_compress_events[batch_index].stop);
      }
      report.summary.split_ms += batch_split_ms_values[batch_index];
      report.summary.compress_ms += batch_compress_ms_values[batch_index];
      top::planner::apply_batch_planner_runtime_to_executed_batches(
          report.batch_planner,
          0,
          batch_index,
          batch_split_ms_values[batch_index],
          batch_compress_ms_values[batch_index],
          0.0,
          0.0);
    }
    if (!report.per_tensor.empty()) {
      for (std::size_t batch_index = 0; batch_index < batches.size(); ++batch_index) {
        const auto& batch = batches[batch_index];
        const double batch_split_ms = batch_split_ms_values[batch_index];
        const double batch_compress_ms = batch_compress_ms_values[batch_index];
        const std::size_t batch_split_bytes = batch_split_bytes_values[batch_index];
        const std::size_t batch_compress_bytes = batch_compress_bytes_values[batch_index];
        for (std::size_t i = batch.begin; i < batch.end; ++i) {
          const auto& task = plan.tasks[i];
          auto& tm = report.per_tensor[i];
          const std::size_t tensor_split_weight =
              task.exp_logical_bytes + task.sm_logical_bytes;
          const double split_share =
              (batch_split_bytes == 0)
                  ? 0.0
                  : batch_split_ms * (static_cast<double>(tensor_split_weight) /
                                      static_cast<double>(batch_split_bytes));
          const double compress_share =
              (batch_compress_bytes == 0)
                  ? 0.0
                  : batch_compress_ms * (static_cast<double>(task.exp_logical_bytes) /
                                         static_cast<double>(batch_compress_bytes));
          tm.split_ms += split_share;
          tm.compress_ms += compress_share;
          tm.total_ms = tm.split_ms + tm.compress_ms;
        }
      }
    }
  }

  cleanup_batched_compressed_buffers_noexcept(
      &retained_batch_compressed,
      stream);
  for (auto& st : states) {
    st.exp_comp = CompressedBuffer{};
  }

  if (collect_metrics) {
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    report.summary.write_ms = 0.0;
    report.summary.read_ms = 0.0;
    report.summary.package_assembly_ms += package_assembly_ms;
    report.summary.codec_finalize_sync_ms += codec_finalize_sync_ms;
    top::planner::populate_split_summary_metrics(report, req.report_opts, plan, result.package, total_ms);
    result.report = std::move(report);
    result.report->codec_runtime_info = make_codec_runtime_info_for_batched(
        exp_batched_opts.codec_opts,
        exp_batched_opts.backend,
        nvcomp_codec::resolve_batched_codec_backend(exp_batched_opts));
  }

  cleanup.dismiss();
  return result;
}

CompressTensorViewsResult execute_compress_tensor_views_multi_stream(
    const CompressTensorViewsRequest& req) {
  // Device already set by caller (tensors_split_compress) via common::ScopedDevice.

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

  const std::size_t worker_count =
      top::planner::resolve_stream_count(req.scheduler_opts, plan.tasks.size());
  const auto batch_memory_planner = top::planner::make_compress_batch_memory_planner(
      plan.tasks,
      req.codec_opts,
      req.scheduler_opts,
      nullptr);
  const auto task_costs = top::planner::estimate_task_ordering_costs(batch_memory_planner);
  const auto buckets = assign_tasks_by_cost(task_costs, worker_count);
  const PerStreamBatchPlan batch_plan =
      build_per_stream_batches(buckets, batch_memory_planner, req.scheduler_opts);

  std::vector<const uint8_t*> packed_input_ptrs;
  std::vector<std::size_t> exp_logical_bytes;
  std::vector<std::size_t> sm_logical_bytes;
  std::vector<TensorInfo> tensors;
  packed_input_ptrs.reserve(plan.tasks.size());
  exp_logical_bytes.reserve(plan.tasks.size());
  sm_logical_bytes.reserve(plan.tasks.size());
  tensors.reserve(plan.tasks.size());

  for (const auto& task : plan.tasks) {
    packed_input_ptrs.push_back(task.packed_input_base);
    exp_logical_bytes.push_back(task.exp_logical_bytes);
    sm_logical_bytes.push_back(task.sm_logical_bytes);
    tensors.push_back(task.info);
  }

  if (collect_metrics) {
    top::planner::initialize_batch_planner_report(
        report.batch_planner,
        batch_memory_planner,
        req.scheduler_opts,
        ExecutionMode::MULTI_STREAM,
        worker_count,
        batch_plan.max_rounds,
        top::planner::count_nonempty_batch_estimates(batch_plan.batches),
        batch_plan.resolved_byte_budget);
    for (std::size_t round = 0; round < batch_plan.max_rounds; ++round) {
      for (std::size_t s = 0; s < batch_plan.batches.size(); ++s) {
        if (round >= batch_plan.batches[s].size()) continue;
        const auto& batch = batch_plan.batches[s][round];
        if (batch.begin >= batch.end) continue;
        top::planner::append_batch_planner_planned_batch_report(
            report.batch_planner,
            batch_memory_planner,
            buckets.buckets[s],
            batch,
            s,
            round,
            batch_plan.batch_byte_budget,
            &tensors);
      }
    }
    top::planner::finalize_batch_planner_global_estimates(report.batch_planner, batch_memory_planner);
  }

  const std::size_t total_input_storage_bytes = total_storage_bytes(req.tensors);
  const std::size_t total_sm_payload_bytes = top::planner::sum_sm_logical_bytes(plan.tasks);
  const auto sm_payload_offsets = top::planner::build_sm_payload_offsets(plan.tasks);

  CompressTensorViewsResult result;
  std::vector<CompressedBuffer> exp_compressed;
  std::vector<double> split_ms;
  std::vector<double> compress_ms;
  double split_wall_ms = 0.0;
  double compress_wall_ms = 0.0;
  double codec_finalize_sync_ms = 0.0;

  // Single set of worker streams owned at this level. The inner function
  // queues split + batched compress on these streams; we then queue the
  // assembly D2D copies on the SAME streams (no second common::WorkerStreams set,
  // no second wait on scheduler_opts.external_stream) and finally do one
  // round of stream synchronization before tearing down.
  common::WorkerStreams workers(
      worker_count,
      req.scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  common::WorkerStreamExceptionSyncGuard worker_sync_guard(workers);
  CompressExecutorCleanupGuard cleanup(result, nullptr, &exp_compressed, nullptr);
  cleanup.set_streams(workers.streams);

  result.package.sm_payload = common::allocate_package_payload_buffer(
      req.package_buffer_allocator,
      PackagePayloadKind::SM,
      total_sm_payload_bytes,
      MemoryLocation::DEVICE,
      nullptr,
      req.split_merge_opts.gpu,
      false);
  uint8_t* sm_payload_base = static_cast<uint8_t*>(result.package.sm_payload.ptr);

  nvcomp_codec::BatchedCodecOptions exp_batched_opts =
      top::planner::batched_codec_opts_for_exp_part(req.codec_opts, req.scheduler_opts);
  exp_batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;

  execute_multistream_split_and_batched_compress_exp(
      workers,
      tensors,
      packed_input_ptrs,
      exp_logical_bytes,
      sm_logical_bytes,
      sm_payload_base,
      sm_payload_offsets,
      req.split_merge_opts,
      req.codec_opts,
      req.scheduler_opts,
      buckets,
      batch_memory_planner,
      batch_plan,
      exp_compressed,
      split_ms,
      compress_ms,
      split_wall_ms,
      compress_wall_ms,
      codec_finalize_sync_ms,
      collect_metrics,
      collect_metrics ? &report.batch_planner : nullptr);

  std::size_t total_exp_payload_bytes = 0;
  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    plan.tasks[i].exp_codec_backend = exp_batched_opts.backend;
    plan.tasks[i].exp_compressed = exp_compressed[i];
    total_exp_payload_bytes = common::checked_add(
        total_exp_payload_bytes,
        exp_compressed[i].compressed_bytes,
        "aggregate direct multistream exp payload bytes");

    if (!report.per_tensor.empty()) {
      auto& tm = report.per_tensor[i];
      tm.exp_logical_bytes = plan.tasks[i].exp_logical_bytes;
      tm.exp_stored_bytes = exp_compressed[i].compressed_bytes;
      tm.sm_bytes = plan.tasks[i].sm_logical_bytes;
      tm.split_ms = split_ms[i];
      tm.compress_ms = compress_ms[i];
      tm.total_ms = split_ms[i] + compress_ms[i];
      if (exp_compressed[i].compressed_bytes > 0) {
        tm.compression_ratio_exp =
            static_cast<double>(plan.tasks[i].exp_logical_bytes) /
            static_cast<double>(exp_compressed[i].compressed_bytes);
      }
    }
  }

  const auto package_assembly_t0 = collect_metrics
                                       ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};

  PackageAssemblyWorkspace assembly_workspace;
  const auto& exp_layout =
      assembly_workspace.build_exp_layout(plan.tasks, req.codec_opts);
  total_exp_payload_bytes = exp_layout.payload_bytes;

  if (req.scheduler_opts.workspace_reuse != 0) {
    common::trim_workspace_reuse_pool_for_allocation(
        req.split_merge_opts.gpu,
        total_exp_payload_bytes);
  }

  result.package.exp_payload = common::allocate_package_payload_buffer(
      req.package_buffer_allocator,
      PackagePayloadKind::EXP,
      total_exp_payload_bytes,
      MemoryLocation::DEVICE,
      nullptr,
      req.split_merge_opts.gpu,
      false);
  ScopedCudaEvent exp_payload_clear_done;
  if (exp_layout.payload_holes && total_exp_payload_bytes != 0) {
    const cudaStream_t clear_stream =
        workers.streams.empty() ? nullptr : workers.streams.front();
    common::memset_device_buffer_async(
        result.package.exp_payload.ptr,
        total_exp_payload_bytes,
        clear_stream,
        "cudaMemsetAsync direct multistream exp payload clear failed");
    exp_payload_clear_done.create(cudaEventDisableTiming);
    common::check_cuda(
        cudaEventRecord(exp_payload_clear_done.get(), clear_stream),
        "record direct multistream exp payload clear event failed");
    for (auto stream : workers.streams) {
      common::check_cuda(
          cudaStreamWaitEvent(stream, exp_payload_clear_done.get(), 0),
          "wait direct multistream exp payload clear event failed");
    }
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
  auto& assembly_events =
      assembly_workspace.prepare_event_pairs(worker_count, collect_metrics);

  // Each tensor's compressed buffer lives on whichever worker stream finalize
  // last touched it. Emit the assembly D2D for tensor idx on the SAME stream
  // bucket[s] that produced it, so stream-ordered semantics keep us safe
  // without any cross-stream events.
  for (std::size_t s = 0; s < worker_count; ++s) {
    const auto& bucket = buckets.buckets[s];
    if (bucket.empty()) continue;

    const cudaStream_t stream = workers.streams[s];
    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(assembly_events[s].start, stream),
          "record direct multi_stream assembly start failed");
    }

    for (std::size_t idx : bucket) {
      const auto& desc = result.package.meta.tensors[idx];
      common::copy_device_to_device_async(
          common::add_byte_offset(exp_payload_base, desc.exp_payload_offset),
          exp_compressed[idx].d_buffer.ptr,
          desc.exp_stored_bytes,
          stream,
          "cudaMemcpyAsync D2D direct multistream exp payload failed");
    }

    if (collect_metrics) {
      common::check_cuda(
          cudaEventRecord(assembly_events[s].stop, stream),
          "record direct multi_stream assembly stop failed");
    }
  }

  // Single final sync wave for all worker streams. cudaFree on the per-tensor
  // compressed buffers below requires the in-flight assembly D2D to have
  // drained on each stream.
  for (std::size_t s = 0; s < worker_count; ++s) {
    const auto& bucket = buckets.buckets[s];
    if (bucket.empty()) continue;
    if (!collect_metrics) {
      common::check_cuda(
          cudaStreamSynchronize(workers.streams[s]),
          "direct multistream assembly sync failed");
      continue;
    }
    common::check_cuda(
        cudaEventSynchronize(assembly_events[s].stop),
        "direct multistream assembly event sync failed");
  }
  worker_sync_guard.dismiss();
  const double package_assembly_ms =
      collect_metrics
          ? common::wall_elapsed_ms(package_assembly_t0, std::chrono::steady_clock::now())
          : 0.0;

  for (auto& c : exp_compressed) {
    common::free_compressed_buffer_safe(c);
  }

  if (collect_metrics) {
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    report.summary.split_ms = split_wall_ms;
    report.summary.compress_ms = compress_wall_ms;
    report.summary.write_ms = 0.0;
    report.summary.read_ms = 0.0;
    report.summary.package_assembly_ms += package_assembly_ms;
    report.summary.codec_finalize_sync_ms += codec_finalize_sync_ms;
    top::planner::populate_split_summary_metrics(report, req.report_opts, plan, result.package, total_ms);
    result.report = std::move(report);
    result.report->codec_runtime_info = make_codec_runtime_info_for_batched(
        exp_batched_opts.codec_opts,
        exp_batched_opts.backend,
        nvcomp_codec::resolve_batched_codec_backend(exp_batched_opts));
  }

  cleanup.dismiss();
  return result;
}

} // namespace tensor_cucomp::top::execution
