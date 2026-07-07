#include "top/execution/multi_stream.h"

#include "top/execution/compress_cleanup.h"
#include "top/tensor_view_ops.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "tensor_split_merge_codec.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <utility>

namespace tensor_cucomp::top::execution {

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
    BatchPlannerReport* batch_planner_report) {
  const std::size_t task_count = tensors.size();
  if (packed_input_ptrs.size() != task_count ||
      exp_logical_bytes.size() != task_count ||
      sm_logical_bytes.size() != task_count ||
      sm_payload_offsets.size() != task_count) {
    common::throw_invalid("input vector size mismatch in split+batched-compress");
  }

  out_exp_compressed.assign(task_count, CompressedBuffer{});
  out_split_ms.assign(task_count, 0.0);
  out_compress_ms.assign(task_count, 0.0);
  out_split_wall_ms = 0.0;
  out_compress_wall_ms = 0.0;
  out_codec_finalize_sync_ms = 0.0;
  std::vector<std::size_t> actual_exp_stored_bytes(task_count, 0);

  const std::size_t stream_count = task_buckets.buckets.size();
  if (workers.streams.size() != stream_count) {
    common::throw_invalid(
        "execute_multistream_split_and_batched_compress_exp: workers.streams.size() "
        "must equal task_buckets.buckets.size()");
  }

  nvcomp_codec::BatchedCodecOptions batched_opts = top::planner::batched_codec_opts_for_exp_part(codec_opts, scheduler_opts);
  batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  const bool use_low_level_session =
      nvcomp_codec::low_level_manager_session_needed(batched_opts);
  const int high_level_device = split_merge_opts.gpu;
  std::vector<std::unique_ptr<nvcomp_codec::HighLevelManagerSession>> high_level_sessions(
      stream_count);
  if (nvcomp_codec::high_level_manager_session_needed(batched_opts)) {
    for (std::size_t s = 0; s < stream_count; ++s) {
      high_level_sessions[s] = std::make_unique<nvcomp_codec::HighLevelManagerSession>(
          batched_opts,
          workers.streams[s],
          high_level_device);
    }
  }
  std::vector<std::unique_ptr<nvcomp_codec::LowLevelBatchedSession>> low_level_sessions(
      stream_count);
  if (use_low_level_session) {
    for (std::size_t s = 0; s < stream_count; ++s) {
      low_level_sessions[s] =
          std::make_unique<nvcomp_codec::LowLevelBatchedSession>(
              batched_opts,
              workers.streams[s],
              high_level_device);
    }
  }
  std::vector<common::DeviceBufferOwner> exp_tmps(task_count);
  std::vector<common::DeviceBufferOwner> sm_tmps(task_count);
  // If an exception is thrown after stream work is enqueued, drain worker
  // streams before manager/session and scratch buffers below are destroyed.
  // This guard is intentionally declared after the session and temp-buffer
  // owners so it runs first during stack unwinding.
  common::WorkerStreamExceptionSyncGuard worker_sync_guard(workers);

  const auto& per_stream_batches = batch_plan.batches;

  auto apply_multistream_compress_round_result =
      [&](std::size_t s,
          std::size_t round,
          nvcomp_codec::BatchedCodecResult& batch_result,
          const nvcomp_codec::BatchedCodecRetryStats& round_retry_stats,
          common::ScopedEventPair* compress_event_pair) {
        const auto& bucket = task_buckets.buckets[s];
        const auto& planned_batch = per_stream_batches[s][round];
        const std::size_t begin = planned_batch.begin;
        const std::size_t end = planned_batch.end;
        const cudaStream_t stream = workers.streams[s];

        nvcomp_codec::BatchedCompressedBufferCleanupGuard batch_result_cleanup(
            batch_result.compressed,
            stream);

        out_codec_finalize_sync_ms += batch_result.finalize_sync_ms;

        if (collect_metrics && compress_event_pair != nullptr) {
          common::check_cuda(
              cudaEventRecord(compress_event_pair->stop, stream),
              "record multistream compress stop failed");
        }

        for (std::size_t local = begin; local < end; ++local) {
          const std::size_t idx = bucket[local];
          const std::size_t local_result = local - begin;
          out_exp_compressed[idx].d_buffer =
              batch_result.compressed.device_chunks[local_result];
          out_exp_compressed[idx].compressed_bytes =
              batch_result.compressed.compressed_bytes[local_result];
          if (!batch_result.compressed.low_level_subchunk_compressed_sizes.empty()) {
            out_exp_compressed[idx].low_level_subchunk_compressed_sizes =
                std::move(
                    batch_result.compressed
                        .low_level_subchunk_compressed_sizes[local_result]);
          } else {
            out_exp_compressed[idx].low_level_subchunk_compressed_sizes.clear();
          }
          batch_result.compressed.device_chunks[local_result] = DeviceBuffer{};
          batch_result.compressed.compressed_bytes[local_result] = 0;
          actual_exp_stored_bytes[idx] = out_exp_compressed[idx].compressed_bytes;
          exp_tmps[idx] = common::DeviceBufferOwner{};
          sm_tmps[idx] = common::DeviceBufferOwner{};
        }

        if (batch_planner_report != nullptr) {
          top::planner::merge_batch_planner_retry_stats(*batch_planner_report, round_retry_stats);
          if (round_retry_stats.leaves.empty()) {
            top::planner::append_batch_planner_batch_report(
                *batch_planner_report,
                memory_planner,
                bucket,
                begin,
                end,
                s,
                round,
                batch_plan.batch_byte_budget,
                0,
                0,
                &tensors,
                &actual_exp_stored_bytes,
                &planned_batch.breakdown,
                &batch_result.scratch);
          } else {
            for (const auto& leaf : round_retry_stats.leaves) {
              top::planner::append_batch_planner_batch_report(
                  *batch_planner_report,
                  memory_planner,
                  bucket,
                  begin + leaf.begin,
                  begin + leaf.end,
                  s,
                  round,
                  batch_plan.batch_byte_budget,
                  leaf.retry_depth,
                  leaf.from_oom_retry,
                  &tensors,
                  &actual_exp_stored_bytes,
                  nullptr,
                  &leaf.scratch);
            }
          }
        }

        batch_result.compressed.device_chunks.clear();
        batch_result.compressed.compressed_bytes.clear();
        batch_result.compressed.low_level_subchunk_compressed_sizes.clear();
        batch_result_cleanup.dismiss();
      };

  for (std::size_t round = 0; round < batch_plan.max_rounds; ++round) {
    std::vector<int> round_active(stream_count, 0);
    std::vector<common::ScopedEventPair> split_events =
        make_round_events(stream_count, collect_metrics);
    std::vector<common::ScopedEventPair> compress_events =
        make_round_events(stream_count, collect_metrics);
    std::vector<nvcomp_codec::PendingBatchedCompression> pending_compress(stream_count);
    std::vector<std::vector<nvcomp_codec::BatchedInputBufferView>> round_batch_inputs(stream_count);
    std::vector<nvcomp_codec::BatchedCodecResult> completed_results(stream_count);
    std::vector<int> have_completed_result(stream_count, 0);
    std::vector<nvcomp_codec::BatchedCodecRetryStats> retry_stats(stream_count);

    for (std::size_t s = 0; s < stream_count; ++s) {
      if (round >= per_stream_batches[s].size()) continue;
      const auto& bucket = task_buckets.buckets[s];
      const auto& planned_batch = per_stream_batches[s][round];
      const std::size_t begin = planned_batch.begin;
      const std::size_t end = planned_batch.end;
      if (begin >= end) continue;

      const cudaStream_t stream = workers.streams[s];
      round_active[s] = 1;
      std::vector<SplitTensorDescriptor> split_batch;
      split_batch.reserve(end - begin);
      SplitMergeRetryStats split_retry_stats;

      if (collect_metrics) {
        common::check_cuda(cudaEventRecord(split_events[s].start, stream), "record multistream split start failed");
      }
      for (std::size_t local = begin; local < end; ++local) {
        const std::size_t idx = bucket[local];
        if (scheduler_opts.workspace_reuse != 0) {
          exp_tmps[idx] = common::DeviceBufferOwner(
              exp_logical_bytes[idx],
              split_merge_opts.gpu,
              stream,
              true);
          sm_tmps[idx] = common::DeviceBufferOwner(
              sm_logical_bytes[idx],
              split_merge_opts.gpu,
              stream,
              true);
        } else {
          exp_tmps[idx] = common::DeviceBufferOwner(exp_logical_bytes[idx], stream, true);
          sm_tmps[idx] = common::DeviceBufferOwner(sm_logical_bytes[idx], stream, true);
        }
        if (tensors[idx].layout.numel() != 0) {
          split_batch.push_back(SplitTensorDescriptor{
              packed_input_ptrs[idx],
              static_cast<uint8_t*>(exp_tmps[idx].ptr),
              static_cast<uint8_t*>(sm_tmps[idx].ptr),
              tensors[idx].precision,
              tensors[idx].layout});
        }
      }
      if (!split_batch.empty()) {
        split_tensors_cuda_batched_with_oom_retry(
            split_batch,
            stream,
            collect_metrics ? &split_retry_stats : nullptr);
      }
      if (collect_metrics && batch_planner_report != nullptr) {
        top::planner::merge_batch_planner_split_merge_retry_stats(*batch_planner_report, split_retry_stats);
      }
      for (std::size_t local = begin; local < end; ++local) {
        const std::size_t idx = bucket[local];
        common::copy_device_to_device_async(
            common::add_byte_offset(sm_payload_base, sm_payload_offsets[idx]),
            sm_tmps[idx].ptr,
            sm_logical_bytes[idx],
            stream,
            "cudaMemcpyAsync D2D sm payload failed");
        release_stream_ordered_sm_scratch(sm_tmps[idx]);
      }
      if (collect_metrics) {
        common::check_cuda(cudaEventRecord(split_events[s].stop, stream), "record multistream split stop failed");
        common::check_cuda(
            cudaEventRecord(compress_events[s].start, stream),
            "record multistream compress start failed");
      }

      auto& batch_inputs = round_batch_inputs[s];
      batch_inputs.reserve(end - begin);
      for (std::size_t local = begin; local < end; ++local) {
        const std::size_t idx = bucket[local];
        batch_inputs.push_back(nvcomp_codec::BatchedInputBufferView{
            static_cast<const uint8_t*>(exp_tmps[idx].ptr),
            exp_logical_bytes[idx]});
      }

      nvcomp_codec::HighLevelManagerSession* const high_level_session_ptr =
          high_level_sessions[s].get();
      nvcomp_codec::LowLevelBatchedSession* const low_level_session_ptr =
          use_low_level_session ? low_level_sessions[s].get() : nullptr;
      try {
        pending_compress[s] = nvcomp_codec::launch_compress_device_buffers_batched(
            batch_inputs,
            batched_opts,
            stream,
            high_level_session_ptr,
            low_level_session_ptr);
      } catch (const std::exception& e) {
        if (!nvcomp_codec::is_probable_cuda_oom_exception(e)) {
          throw;
        }
        nvcomp_codec::clear_cuda_error_after_oom();
        completed_results[s] = nvcomp_codec::compress_device_buffers_batched_with_oom_retry(
            batch_inputs,
            batched_opts,
            stream,
            &retry_stats[s],
            high_level_session_ptr,
            low_level_session_ptr);
        top::planner::mark_batched_codec_retry_after_outer_oom(retry_stats[s]);
        have_completed_result[s] = 1;
      }
    }

    double split_round_wall_ms = 0.0;
    double compress_round_wall_ms = 0.0;
    for (std::size_t s = 0; s < stream_count; ++s) {
      if (!round_active[s]) continue;

      const cudaStream_t stream = workers.streams[s];

      nvcomp_codec::BatchedCodecResult batch_result;
      if (have_completed_result[s]) {
        batch_result = std::move(completed_results[s]);
      } else {
        try {
          batch_result = nvcomp_codec::finalize_compress_device_buffers_batched(
              pending_compress[s],
              stream);
        } catch (const std::exception& e) {
          if (!nvcomp_codec::is_probable_cuda_oom_exception(e)) {
            throw;
          }
          nvcomp_codec::clear_cuda_error_after_oom();
          batch_result = nvcomp_codec::compress_device_buffers_batched_with_oom_retry(
              round_batch_inputs[s],
              batched_opts,
              stream,
              &retry_stats[s],
              high_level_sessions[s].get(),
              use_low_level_session ? low_level_sessions[s].get() : nullptr);
          top::planner::mark_batched_codec_retry_after_outer_oom(retry_stats[s]);
        }
      }

      apply_multistream_compress_round_result(
          s,
          round,
          batch_result,
          retry_stats[s],
          collect_metrics ? &compress_events[s] : nullptr);
    }

    if (collect_metrics) {
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (!round_active[s]) continue;
        common::check_cuda(
            cudaEventSynchronize(compress_events[s].stop),
            "multistream compress event sync failed");
      }
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (!round_active[s]) continue;
        const auto& bucket = task_buckets.buckets[s];
        const auto& planned_batch = per_stream_batches[s][round];
        const std::size_t begin = planned_batch.begin;
        const std::size_t end = planned_batch.end;
        const double bucket_split_ms = common::elapsed_ms(split_events[s].start, split_events[s].stop);
        const double bucket_compress_ms = common::elapsed_ms(
            compress_events[s].start,
            compress_events[s].stop);
        split_round_wall_ms = std::max(split_round_wall_ms, bucket_split_ms);
        compress_round_wall_ms = std::max(compress_round_wall_ms, bucket_compress_ms);
        if (batch_planner_report != nullptr) {
          top::planner::apply_batch_planner_runtime_to_executed_batches(
              *batch_planner_report,
              s,
              round,
              bucket_split_ms,
              bucket_compress_ms,
              0.0,
              0.0);
        }
        const std::size_t bucket_count = end - begin;
        const auto index_at = [&](std::size_t local_offset) {
          return bucket[begin + local_offset];
        };
        distribute_bucket_metric(
            bucket_count,
            index_at,
            bucket_split_ms,
            [&](std::size_t idx) {
              return common::checked_add(
                  exp_logical_bytes[idx],
                  sm_logical_bytes[idx],
                  "task split weight");
            },
            out_split_ms,
            "bucket split weight");
        distribute_bucket_metric(
            bucket_count,
            index_at,
            bucket_compress_ms,
            [&](std::size_t idx) {
              return exp_logical_bytes[idx];
            },
            out_compress_ms,
            "bucket compress weight");
      }
    }

    out_split_wall_ms += split_round_wall_ms;
    out_compress_wall_ms += compress_round_wall_ms;
  }

  // No final sync here. The batched codec finalize per round already host-syncs
  // each active stream as part of its size readback; in addition the caller
  // (typically execute_compress_tensor_views_multi_stream) will enqueue
  // assembly D2D copies on these same streams and do a single final sync
  // afterward. See top/execution/multi_stream.h for the lifetime contract.
  worker_sync_guard.dismiss();
}

} // namespace tensor_cucomp::top::execution
