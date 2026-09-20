#include "top/execution/multi_stream.h"

#include "top/tensor_view_ops.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "bftc/split_merge.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

namespace bftc::top::execution {

namespace {

struct RoundDecompressBatch {
  std::vector<std::size_t> indices;
  std::vector<common::DeviceBufferOwner> exp_tmps;
  nvcomp_codec::BatchedCompressedBuffer compressed;
  std::vector<nvcomp_codec::BatchedOutputBufferView> outputs;
  std::vector<std::size_t> uncompressed_bytes;
  nvcomp_codec::BatchedCodecRetryStats retry_stats;
  nvcomp_codec::ScratchStats scratch;
  int completed_by_retry = 0;
};

} // namespace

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
    BatchPlannerReport* batch_planner_report) {
  const std::size_t task_count = tensors.size();
  if (d_exp_payload_ptrs.size() != task_count ||
      exp_stored_bytes.size() != task_count ||
      exp_logical_bytes.size() != task_count ||
      exp_low_level_subchunk_sizes.size() != task_count ||
      d_sm_payload_ptrs.size() != task_count ||
      packed_output_ptrs.size() != task_count) {
    common::throw_invalid("input vector size mismatch in batched-decompress+merge");
  }

  out_decompress_ms.assign(task_count, 0.0);
  out_merge_ms.assign(task_count, 0.0);
  out_decompress_wall_ms = 0.0;
  out_merge_wall_ms = 0.0;

  const std::size_t stream_count = task_buckets.buckets.size();
  common::WorkerStreams workers(
      stream_count,
      scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(scheduler_opts, split_merge_opts));

  nvcomp_codec::BatchedCodecOptions batched_opts = top::planner::batched_codec_opts_for_exp_part(codec_opts, scheduler_opts);
  batched_opts.collect_scratch_metrics = collect_metrics ? 1 : 0;
  const bool uses_low_level_backend =
      nvcomp_codec::resolve_batched_codec_backend_checked(batched_opts) ==
      BatchedCodecBackend::LOW_LEVEL;
  const bool use_low_level_session =
      nvcomp_codec::low_level_manager_session_needed(batched_opts);
  const int high_level_device = split_merge_opts.gpu;
  const bool reuse_workspace = (scheduler_opts.workspace_reuse != 0);

  const PerStreamBatchPlan batch_plan =
      build_per_stream_batches(task_buckets, memory_planner, scheduler_opts);
  const auto& per_stream_batches = batch_plan.batches;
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
  // Defensive: if anything in this function throws after we've enqueued work
  // on worker streams, drain them before manager/session destructors interact
  // with those streams. This guard is declared after the sessions so it runs
  // first during stack unwinding.
  common::WorkerStreamExceptionSyncGuard worker_sync_guard(workers);
  if (batch_planner_report != nullptr) {
    top::planner::initialize_batch_planner_report(
        *batch_planner_report,
        memory_planner,
        scheduler_opts,
        ExecutionMode::MULTI_STREAM,
        stream_count,
        batch_plan.max_rounds,
        top::planner::count_nonempty_batch_estimates(per_stream_batches),
        batch_plan.resolved_byte_budget);
    for (std::size_t round = 0; round < batch_plan.max_rounds; ++round) {
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (round >= per_stream_batches[s].size()) continue;
        const auto& batch = per_stream_batches[s][round];
        if (batch.begin >= batch.end) continue;
        top::planner::append_batch_planner_planned_batch_report(
            *batch_planner_report,
            memory_planner,
            task_buckets.buckets[s],
            batch,
            s,
            round,
            batch_plan.batch_byte_budget,
            &tensors);
      }
    }
    top::planner::finalize_batch_planner_global_estimates(*batch_planner_report, memory_planner);
  }

  for (std::size_t round = 0; round < batch_plan.max_rounds; ++round) {
    std::vector<int> round_active(stream_count, 0);
    std::vector<common::ScopedEventPair> decompress_events =
        make_round_events(stream_count, collect_metrics);
    std::vector<common::ScopedEventPair> merge_events =
        make_round_events(stream_count, collect_metrics);
    std::vector<RoundDecompressBatch> round_batches(stream_count);
    std::vector<nvcomp_codec::PendingBatchedDecompression> pending_decompress(stream_count);

    for (std::size_t s = 0; s < stream_count; ++s) {
      if (round >= per_stream_batches[s].size()) continue;
      const auto& bucket = task_buckets.buckets[s];
      const auto& planned_batch = per_stream_batches[s][round];
      const std::size_t begin = planned_batch.begin;
      const std::size_t end = planned_batch.end;
      if (begin >= end) continue;
      const cudaStream_t stream = workers.streams[s];

      auto& round_batch = round_batches[s];
      auto& idxs = round_batch.indices;
      idxs.reserve(end - begin);
      auto& exp_tmps = round_batch.exp_tmps;
      exp_tmps.reserve(end - begin);
      round_batch.compressed.device_chunks.reserve(end - begin);
      round_batch.compressed.compressed_bytes.reserve(end - begin);
      if (uses_low_level_backend) {
        round_batch.compressed.low_level_subchunk_compressed_sizes.reserve(end - begin);
      }
      round_batch.outputs.reserve(end - begin);
      round_batch.uncompressed_bytes.reserve(end - begin);

      for (std::size_t local = begin; local < end; ++local) {
        const std::size_t idx = bucket[local];
        idxs.push_back(idx);
        if (reuse_workspace) {
          exp_tmps.emplace_back(exp_logical_bytes[idx], split_merge_opts.gpu, stream, true);
        } else {
          exp_tmps.emplace_back(exp_logical_bytes[idx], stream, true);
        }
        round_batch.outputs.push_back(nvcomp_codec::BatchedOutputBufferView{
            exp_logical_bytes[idx] == 0 ? nullptr : static_cast<uint8_t*>(exp_tmps.back().ptr),
            exp_logical_bytes[idx]});
        // Preserve the slot/index while canonicalizing empty codec views.
        round_batch.compressed.device_chunks.push_back(DeviceBuffer{
            exp_stored_bytes[idx] == 0 ? nullptr : const_cast<uint8_t*>(d_exp_payload_ptrs[idx]),
            exp_stored_bytes[idx]});
        round_batch.compressed.compressed_bytes.push_back(exp_stored_bytes[idx]);
        if (uses_low_level_backend) {
          round_batch.compressed.low_level_subchunk_compressed_sizes.push_back(
              exp_low_level_subchunk_sizes[idx]);
        }
        round_batch.uncompressed_bytes.push_back(exp_logical_bytes[idx]);
      }

      round_active[s] = 1;
      if (collect_metrics) {
        common::check_cuda(
            cudaEventRecord(decompress_events[s].start, stream),
            "record multistream decompress start failed");
      }

      nvcomp_codec::HighLevelManagerSession* const high_level_session_ptr =
          high_level_sessions[s].get();
      nvcomp_codec::LowLevelBatchedSession* const low_level_session_ptr =
          use_low_level_session ? low_level_sessions[s].get() : nullptr;
      try {
        pending_decompress[s] = nvcomp_codec::launch_decompress_device_buffers_batched(
            round_batch.compressed,
            round_batch.outputs,
            round_batch.uncompressed_bytes,
            batched_opts,
            stream,
            high_level_session_ptr,
            low_level_session_ptr);
      } catch (const std::exception& e) {
        if (!nvcomp_codec::is_probable_cuda_oom_exception(e)) {
          throw;
        }
        nvcomp_codec::clear_cuda_error_after_oom();
        nvcomp_codec::decompress_device_buffers_batched_with_oom_retry(
            round_batch.compressed,
            round_batch.outputs,
            round_batch.uncompressed_bytes,
            batched_opts,
            stream,
            &round_batch.retry_stats,
            high_level_session_ptr,
            low_level_session_ptr);
        top::planner::mark_batched_codec_retry_after_outer_oom(round_batch.retry_stats);
        round_batch.completed_by_retry = 1;
      }
    }

    double decompress_round_wall_ms = 0.0;
    double merge_round_wall_ms = 0.0;
    for (std::size_t s = 0; s < stream_count; ++s) {
      if (!round_active[s]) continue;

      auto& round_batch = round_batches[s];
      const auto& idxs = round_batch.indices;
      const auto& exp_tmps = round_batch.exp_tmps;
      const cudaStream_t stream = workers.streams[s];
      const auto& planned_batch = per_stream_batches[s][round];
      const std::size_t begin = planned_batch.begin;
      const std::size_t end = planned_batch.end;
      const auto& bucket = task_buckets.buckets[s];

      if (!round_batch.completed_by_retry) {
        try {
          round_batch.scratch =
              nvcomp_codec::finalize_decompress_device_buffers_batched(
                  pending_decompress[s],
                  stream,
                  false);
        } catch (const std::exception& e) {
          if (!nvcomp_codec::is_probable_cuda_oom_exception(e)) {
            throw;
          }
          nvcomp_codec::clear_cuda_error_after_oom();
          nvcomp_codec::decompress_device_buffers_batched_with_oom_retry(
              round_batch.compressed,
              round_batch.outputs,
              round_batch.uncompressed_bytes,
              batched_opts,
              stream,
              &round_batch.retry_stats,
              high_level_sessions[s].get(),
              use_low_level_session ? low_level_sessions[s].get() : nullptr);
          top::planner::mark_batched_codec_retry_after_outer_oom(round_batch.retry_stats);
          round_batch.completed_by_retry = 1;
        }
      }

      if (collect_metrics) {
        common::check_cuda(
            cudaEventRecord(decompress_events[s].stop, stream),
            "record multistream decompress stop failed");
      }

      if (batch_planner_report != nullptr) {
        top::planner::merge_batch_planner_retry_stats(*batch_planner_report, round_batch.retry_stats);
        if (round_batch.retry_stats.leaves.empty()) {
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
              nullptr,
              &planned_batch.breakdown,
              &round_batch.scratch);
        } else {
          for (const auto& leaf : round_batch.retry_stats.leaves) {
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
                nullptr,
                nullptr,
                &leaf.scratch);
          }
        }
      }

      if (collect_metrics) {
        common::check_cuda(cudaEventRecord(merge_events[s].start, stream), "record multistream merge start failed");
      }

      std::vector<MergeTensorDescriptor> merge_batch;
      merge_batch.reserve(idxs.size());
      SplitMergeRetryStats merge_retry_stats;
      for (std::size_t local = 0; local < idxs.size(); ++local) {
        const std::size_t idx = idxs[local];
        if (tensors[idx].layout.numel() != 0) {
          merge_batch.push_back(MergeTensorDescriptor{
              static_cast<const uint8_t*>(exp_tmps[local].ptr),
              d_sm_payload_ptrs[idx],
              packed_output_ptrs[idx],
              tensors[idx].precision,
              tensors[idx].layout});
        }
      }
      if (!merge_batch.empty()) {
        merge_tensors_cuda_batched_with_oom_retry(
            merge_batch,
            stream,
            collect_metrics ? &merge_retry_stats : nullptr);
      }
      if (collect_metrics && batch_planner_report != nullptr) {
        top::planner::merge_batch_planner_split_merge_retry_stats(*batch_planner_report, merge_retry_stats);
      }

      if (collect_metrics) {
        common::check_cuda(cudaEventRecord(merge_events[s].stop, stream), "record multistream merge stop failed");
      }
    }

    if (collect_metrics) {
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (!round_active[s]) continue;
        common::check_cuda(cudaEventSynchronize(merge_events[s].stop), "multistream merge event sync failed");
      }
    }

    if (collect_metrics) {
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (!round_active[s]) continue;
        const auto& idxs = round_batches[s].indices;

        const double bucket_decompress_ms =
            common::elapsed_ms(decompress_events[s].start, decompress_events[s].stop);
        const double bucket_merge_ms =
            common::elapsed_ms(merge_events[s].start, merge_events[s].stop);
        decompress_round_wall_ms = std::max(decompress_round_wall_ms, bucket_decompress_ms);
        merge_round_wall_ms = std::max(merge_round_wall_ms, bucket_merge_ms);
        if (batch_planner_report != nullptr) {
          top::planner::apply_batch_planner_runtime_to_executed_batches(
              *batch_planner_report,
              s,
              round,
              0.0,
              0.0,
              bucket_decompress_ms,
              bucket_merge_ms);
        }

        const auto index_at = [&](std::size_t local_offset) {
          return idxs[local_offset];
        };
        distribute_bucket_metric(
            idxs.size(),
            index_at,
            bucket_decompress_ms,
            [&](std::size_t idx) {
              return exp_logical_bytes[idx];
            },
            out_decompress_ms,
            "bucket decompress weight");
        distribute_bucket_metric(
            idxs.size(),
            index_at,
            bucket_merge_ms,
            [&](std::size_t idx) {
              const auto enc = split_encoding_for_precision(tensors[idx].precision);
              return common::checked_add(
                  exp_logical_bytes[idx],
                  enc.sm_bytes(tensors[idx].layout.numel()),
                  "merge task weight");
            },
            out_merge_ms,
            "bucket merge weight");
      }
    }

    out_decompress_wall_ms += decompress_round_wall_ms;
    out_merge_wall_ms += merge_round_wall_ms;
  }

  for (auto s : workers.streams) {
    common::check_cuda(cudaStreamSynchronize(s), "multistream decompress+merge final sync failed");
  }
  worker_sync_guard.dismiss();
}

} // namespace bftc::top::execution
