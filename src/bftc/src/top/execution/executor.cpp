#include "common/memory.h"
#include "top/planner/codec_options.h"
#include "top/planner/decompress_plan.h"
#include "top/package/buffers.h"
#include "top/execution/executor.h"
#include "top/execution/copy_only.h"
#include "top/execution/batch_arena.h"
#include "top/planner/representation.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "top/planner/execution_plan.h"
#include "top/planner/summary_metrics.h"
#include "top/package/package.h"

#include <algorithm>
#include <deque>

namespace bftc::top::execution {
namespace {
namespace nc = bftc::nvcomp_codec;
namespace pl = bftc::top::planner;

struct Session {
  std::unique_ptr<nc::HighLevelManagerSession> high;
  std::unique_ptr<nc::LowLevelBatchedSession> low;
  Session(const nc::BatchedCodecOptions& options, cudaStream_t stream, int gpu) {
    if (options.backend == BatchedCodecBackend::HIGH_LEVEL) {
      high = std::make_unique<nc::HighLevelManagerSession>(options, stream, gpu);
    } else if (nc::low_level_manager_session_needed(options)) {
      low = std::make_unique<nc::LowLevelBatchedSession>(options, stream, gpu);
    }
  }
};

// Device-side barriers prevent adjacent global rounds from overlapping after
// asynchronous merge. No report-dependent event or host timing wait is involved.
class RoundBarrier {
 public:
  explicit RoundBarrier(std::size_t workers) : events_(workers > 1 ? workers : 0, nullptr) {
    try {
      for (auto& event : events_)
        common::check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                           "create execution round event");
    } catch (...) {
      for (auto event : events_)
        if (event) cudaEventDestroy(event);
      throw;
    }
  }
  ~RoundBarrier() {
    for (auto event : events_)
      if (event) cudaEventDestroy(event);
  }
  void order_next(const std::vector<pl::BatchPlan>& current, const std::vector<pl::BatchPlan>& next,
                  const common::WorkerStreams& workers) {
    if (events_.empty()) return;
    for (const auto& producer : current) {
      bool recorded = false;
      for (const auto& consumer : next) {
        if (producer.worker == consumer.worker) continue;  // Same-stream order is sufficient.
        if (!recorded) {
          common::check_cuda(
              cudaEventRecord(events_[producer.worker], workers.streams[producer.worker]),
              "record execution round completion");
          recorded = true;
        }
        common::check_cuda(
            cudaStreamWaitEvent(workers.streams[consumer.worker], events_[producer.worker], 0),
            "order execution rounds");
      }
    }
  }
  void join_main(cudaStream_t main, const common::WorkerStreams& workers) {
    for (std::size_t i = 0; i < workers.streams.size(); ++i) {
      if (workers.streams[i] == main) continue;
      common::check_cuda(cudaEventRecord(events_[i], workers.streams[i]),
                         "record worker completion");
      common::check_cuda(cudaStreamWaitEvent(main, events_[i], 0), "join worker to main stream");
    }
  }

 private:
  std::vector<cudaEvent_t> events_;
};

struct Batch {
  cudaStream_t stream;
  common::DeviceBufferOwner arena;
  BatchArenaLayout layout;
  std::vector<nc::BatchedInputBufferView> inputs;
  std::vector<nc::BatchedOutputBufferView> outputs;
  std::vector<std::size_t> sizes;
  nc::BatchedCompressedBuffer borrowed;
  nc::BatchedCodecResult result;
  nc::PendingBatchedCompression compress_pending;
  nc::PendingBatchedDecompression decompress_pending;
  nc::BatchedCodecRetryStats retries;
  std::optional<common::ScopedEventPair> transform_events;
  std::optional<common::ScopedEventPair> codec_events;
  bool completed = false;
  bool aligned_copy = false;
  std::vector<bool> staged_parts;

  explicit Batch(cudaStream_t s, bool metrics) : stream(s) {
    if (metrics) {
      transform_events.emplace();
      codec_events.emplace();
    }
  }
  ~Batch() noexcept {
    try {
      nc::free_batched_compressed_buffer(result.compressed, stream);
    } catch (...) {
    }
  }
};

template <typename Address>
bool prepare_round(const pl::ExecutionPlan& execution, const std::vector<pl::BatchPlan>& current,
                   std::deque<std::vector<pl::BatchPlan>>& rounds,
                   std::vector<std::unique_ptr<Batch>>& active, common::WorkerStreams& workers,
                   bool split, bool metrics, int gpu, const SchedulerOptions& scheduler,
                   LibraryRunReport* report, Address address) {
  std::size_t preparing = 0;
  try {
    // Allocate every arena before submitting any work in this round. An arena
    // failure can then retry whole groups without repeating a submitted split.
    for (; preparing < current.size(); ++preparing) {
      const auto& item = current[preparing];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      active.push_back(std::make_unique<Batch>(workers.streams[item.worker], metrics));
      auto& b = *active.back();
      bool needs_arena = split;
      std::vector<std::size_t> arena_sizes;
      for (auto j = range.begin; j < range.end; ++j) {
        const auto& job = run.jobs[j];
        b.sizes.push_back(job.logical);
        const bool stage =
            split || reinterpret_cast<std::uintptr_t>(address(job.tensor)) % run.io_alignment != 0;
        b.staged_parts.push_back(stage);
        arena_sizes.push_back(stage ? job.logical : 0);
        needs_arena |= stage;
      }
      if (needs_arena) {
        b.layout = build_batch_arena_layout(arena_sizes, run.alignment, "execution batch arena");
        b.arena = allocate_batch_arena(b.layout, gpu, b.stream, scheduler.workspace_reuse != 0);
      }
      b.aligned_copy = !split && needs_arena;
    }
  } catch (const std::exception& error) {
    if (!nc::is_probable_cuda_oom_exception(error)) throw;
    for (auto stream : workers.streams)
      common::check_cuda(cudaStreamSynchronize(stream), "drain before arena retry");
    nc::clear_cuda_error_after_oom();
    active.clear();
    auto halves = pl::bisect_batch(execution, current.at(preparing));
    for (auto& half : halves) {
      half.retry_depth = current.at(preparing).retry_depth + 1;
      half.estimated_total_bytes = current.at(preparing).estimated_total_bytes;
    }
    if (halves.empty()) throw;
    // Isolated retries are bounded by the original complete-group batch.
    std::vector<pl::BatchPlan> retry;
    for (std::size_t i = 0; i < current.size(); ++i) {
      if (i == preparing)
        retry.insert(retry.end(), halves.begin(), halves.end());
      else
        retry.push_back(current[i]);
    }
    for (auto it = retry.rbegin(); it != retry.rend(); ++it) rounds.push_front({*it});
    if (report) {
      ++report->batch_planner.oom_retry_count;
      ++report->batch_planner.oom_retry_split_count;
      report->batch_planner.oom_retry_max_depth =
          std::max(report->batch_planner.oom_retry_max_depth, halves.front().retry_depth);
    }
    return false;
  }

  return true;
}

void event_start(std::optional<common::ScopedEventPair>& event, cudaStream_t stream) {
  if (event)
    common::check_cuda(cudaEventRecord(event->start, stream), "record representation start");
}
void event_stop(std::optional<common::ScopedEventPair>& event, cudaStream_t stream) {
  if (event) common::check_cuda(cudaEventRecord(event->stop, stream), "record representation stop");
}
double event_ms(const std::optional<common::ScopedEventPair>& event) {
  if (!event) return 0;
  // Called only after the normal terminal stream completion; reports add no waits.
  return common::elapsed_ms(event->start, event->stop);
}

std::size_t& stored_bytes(TensorPartDescriptor& d, PackagePayloadKind part) {
  return part == PackagePayloadKind::EXP ? d.exp_stored_bytes : d.sm_stored_bytes;
}
std::size_t& payload_offset(TensorPartDescriptor& d, PackagePayloadKind part) {
  return part == PackagePayloadKind::EXP ? d.exp_payload_offset : d.sm_payload_offset;
}
std::vector<std::uint32_t>& sidecar(TensorPartDescriptor& d, PackagePayloadKind part) {
  return part == PackagePayloadKind::EXP ? d.exp_low_level_subchunk_compressed_sizes
                                         : d.sm_low_level_subchunk_compressed_sizes;
}
std::uint8_t* payload_ptr(const CompressionPackage& pkg, const TensorPartDescriptor& d,
                          PackagePayloadKind part) {
  const auto& payload = part == PackagePayloadKind::EXP ? pkg.exp_payload : pkg.sm_payload;
  const auto offset = part == PackagePayloadKind::EXP ? d.exp_payload_offset : d.sm_payload_offset;
  return common::add_byte_offset(static_cast<std::uint8_t*>(payload.ptr), offset);
}

struct PendingReport {
  pl::BatchPlan item;
  std::size_t round;
  nc::ScratchStats scratch;
  nc::BatchedCodecRetryStats retries;
  std::vector<std::size_t> stored;
  double finalize_ms;
  std::optional<common::ScopedEventPair> transform;
  std::optional<common::ScopedEventPair> codec;
};
void defer_report(std::vector<PendingReport>& pending, const pl::BatchPlan& item, Batch& batch,
                  std::size_t round) {
  pending.push_back({item, round, batch.result.scratch, batch.retries,
                     batch.result.compressed.compressed_bytes, batch.result.finalize_sync_ms,
                     std::move(batch.transform_events), std::move(batch.codec_events)});
}
void collect_reports(LibraryRunReport& report, const pl::ExecutionPlan& plan,
                     const std::vector<PendingReport>& pending, bool compress) {
  for (const auto& row : pending)
    pl::record_execution_batch(&report, plan, row.item, row.scratch, row.retries, row.stored,
                               row.finalize_ms, event_ms(row.transform), event_ms(row.codec),
                               row.round, compress);
}
void note_sessions_complete(std::vector<std::unique_ptr<Session>>& sessions) {
  for (auto& session : sessions)
    if (session && session->high) session->high->note_stream_synchronized();
}

void compress_batch(Batch& batch, const pl::CodecRun& run, Session& session) {
  try {
    batch.compress_pending = nc::launch_compress_device_buffers_batched(
        batch.inputs, run.options, batch.stream, session.high.get(), session.low.get());
  } catch (const std::exception& e) {
    if (!nc::is_probable_cuda_oom_exception(e)) throw;
    nc::clear_cuda_error_after_oom();
    batch.result = nc::compress_device_buffers_batched_with_oom_retry(
        batch.inputs, run.options, batch.stream, &batch.retries, session.high.get(),
        session.low.get());
    batch.completed = true;
  }
}

void finish_compress(Batch& batch, const pl::CodecRun& run, Session& session) {
  if (!batch.completed) {
    try {
      batch.result =
          nc::finalize_compress_device_buffers_batched(batch.compress_pending, batch.stream);
    } catch (const std::exception& e) {
      if (!nc::is_probable_cuda_oom_exception(e)) throw;
      nc::clear_cuda_error_after_oom();
      batch.result = nc::compress_device_buffers_batched_with_oom_retry(
          batch.inputs, run.options, batch.stream, &batch.retries, session.high.get(),
          session.low.get());
    }
  }
  event_stop(batch.codec_events, batch.stream);
}
}  // namespace

CompressTensorViewsResult compress_tensors(const CompressTensorViewsRequest& req) {
  if (req.compression_mode == CompressionMode::NONE) return compress_copy_only(req);
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  CompressionPackageOwner owner;
  auto& pkg = owner.get();
  const bool split = pl::uses_split(req.compression_mode);
  auto plan = pl::make_tensor_plan(req, metrics);
  pkg.meta = package::build_representation_meta(req, plan);
  LibraryRunReport report;
  if (metrics) report = bftc::top::planner::make_empty_split_report(req.report_opts, plan);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto execution =
      pl::make_execution_plan(pkg.meta, req.scheduler_opts, main.stream, true, metrics);
  const auto streams = execution.workers;
  if (metrics) pl::describe_execution_plan(report, execution, req.scheduler_opts);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  const auto allocate = [&](PackagePayloadKind part, std::size_t bytes) {
    if (req.output_location == MemoryLocation::HOST && !req.package_buffer_allocator)
      return common::allocate_host_buffer(bytes, req.scheduler_opts.pinned_host_outputs != 0);
    return top::package::allocate_package_payload_buffer(req.package_buffer_allocator, part, bytes,
                                                         req.output_location, main.stream,
                                                         req.split_merge_opts.gpu, true);
  };
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::EXP))
    pkg.exp_payload = allocate(PackagePayloadKind::EXP, pkg.meta.exp_payload_bytes);
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::SM))
    pkg.sm_payload = allocate(PackagePayloadKind::SM, pkg.meta.sm_payload_bytes);
  common::WorkerStreams workers(streams, main.stream, true);
  RoundBarrier barrier(streams);
  std::vector<std::unique_ptr<Batch>> retained;
  struct Copy {
    std::size_t tensor;
    PackagePayloadKind part;
    const void* source;
  };
  std::vector<Copy> copies;
  nc::high_level::HighLevelBatchCompactionWorkspace assembly_workspace[2];
  std::vector<std::unique_ptr<Session>> sessions(execution.runs.size());
  std::vector<PendingReport> pending_reports;
  common::WorkerStreamExceptionSyncGuard worker_guard(workers);
  common::StreamExceptionSyncGuard main_guard(main.stream);
  std::deque<std::vector<pl::BatchPlan>> rounds;
  for (const auto& round : execution.rounds) rounds.push_back(round.batches);
  std::size_t executed_round = 0;
  while (!rounds.empty()) {
    auto current = std::move(rounds.front());
    rounds.pop_front();
    std::vector<std::unique_ptr<Batch>> active;
    common::WorkerStreamExceptionSyncGuard round_guard(workers);
    if (!prepare_round(
            execution, current, rounds, active, workers, split, metrics, req.split_merge_opts.gpu,
            req.scheduler_opts, metrics ? &report : nullptr, [&](std::size_t tensor) {
              const auto& input = req.tensors[tensor];
              return common::add_byte_offset(static_cast<const std::uint8_t*>(input.ptr),
                                             pl::raw_part_offset(input.precision, input.layout));
            })) {
      round_guard.dismiss();
      continue;
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto s = item.worker;
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      if (!sessions[item.run])
        sessions[item.run] =
            std::make_unique<Session>(run.options, workers.streams[s], req.split_merge_opts.gpu);
      auto& b = *active[k];
      if (split) {
        event_start(b.transform_events, b.stream);
        std::vector<SplitTensorDescriptor> descs;
        for (auto j = range.begin; j < range.end;) {
          const auto ti = run.jobs[j].tensor;
          const auto& d = pkg.meta.tensors[ti];
          auto* exp = d.exp_storage_kind == StoredPartKind::RAW
                          ? payload_ptr(pkg, d, PackagePayloadKind::EXP)
                          : nullptr;
          auto* sm = d.sm_storage_kind == StoredPartKind::RAW
                         ? payload_ptr(pkg, d, PackagePayloadKind::SM)
                         : nullptr;
          do {
            auto* ptr = batch_arena_ptr(b.arena, b.layout, j - range.begin);
            if (run.jobs[j].part == PackagePayloadKind::EXP)
              exp = ptr;
            else
              sm = ptr;
            ++j;
          } while (j < range.end && run.jobs[j].tensor == ti);
          descs.push_back({req.tensors[ti].ptr, exp, sm, d.precision, d.layout});
        }
        if (descs.size() == 1) {
          const auto& d = descs.front();
          split_tensor_cuda(d.d_input, d.d_exp, d.d_sm, d.precision, d.layout, b.stream);
        } else {
          split_tensors_cuda_batched_with_oom_retry(descs, b.stream, nullptr);
        }
        event_stop(b.transform_events, b.stream);
      } else {
        b.transform_events.reset();
      }
      for (auto j = range.begin; j < range.end; ++j) {
        b.inputs.push_back(
            {split ? batch_arena_ptr(b.arena, b.layout, j - range.begin)
                   : common::add_byte_offset(
                         static_cast<const std::uint8_t*>(req.tensors[run.jobs[j].tensor].ptr),
                         pl::raw_part_offset(req.tensors[run.jobs[j].tensor].precision,
                                             req.tensors[run.jobs[j].tensor].layout)),
             run.jobs[j].logical});
      }
      if (b.aligned_copy) {
        for (std::size_t j = 0; j < b.inputs.size(); ++j) {
          if (!b.staged_parts[j]) continue;
          auto* dst = batch_arena_ptr(b.arena, b.layout, j);
          common::copy_device_to_device_async(dst, b.inputs[j].ptr, b.inputs[j].bytes, b.stream,
                                              "align direct codec input");
          b.inputs[j].ptr = dst;
        }
      }
      event_start(b.codec_events, b.stream);
      compress_batch(b, run, *sessions[item.run]);
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      auto& b = *active[k];
      finish_compress(b, run, *sessions[item.run]);
      for (auto j = range.begin; j < range.end; ++j) {
        const auto local = j - range.begin;
        const auto& job = run.jobs[j];
        auto& d = pkg.meta.tensors[job.tensor];
        stored_bytes(d, job.part) = b.result.compressed.compressed_bytes.at(local);
        if (!b.result.compressed.low_level_subchunk_compressed_sizes.empty())
          sidecar(d, job.part) = b.result.compressed.low_level_subchunk_compressed_sizes.at(local);
        copies.push_back({job.tensor, job.part, b.result.compressed.device_chunks.at(local).ptr});
      }
      if (metrics) defer_report(pending_reports, item, b, executed_round);
      b.arena = common::DeviceBufferOwner{};
      retained.push_back(std::move(active[k]));
    }
    active.clear();  // Enqueue arena releases before the next round dependency.
    ++executed_round;
    if (!rounds.empty()) barrier.order_next(current, rounds.front(), workers);
    round_guard.dismiss();
  }
  // Device-side dependencies suffice; the public return has one terminal wait.
  barrier.join_main(main.stream, workers);
  const auto assembly_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
    if (!pl::compresses_part(req.compression_mode, part)) continue;
    const auto bytes = package::finalize_representation_part(pkg.meta, part);
    (part == PackagePayloadKind::EXP ? pkg.exp_payload : pkg.sm_payload) = allocate(part, bytes);
  }
  for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
    std::vector<const std::uint8_t*> sources;
    std::vector<std::size_t> sizes;
    nc::high_level::HighLevelBatchOutputLayout layout;
    auto& payload = part == PackagePayloadKind::EXP ? pkg.exp_payload : pkg.sm_payload;
    layout.bytes = payload.bytes;
    for (const auto& copy : copies) {
      if (copy.part != part) continue;
      auto& d = pkg.meta.tensors[copy.tensor];
      sources.push_back(static_cast<const std::uint8_t*>(copy.source));
      sizes.push_back(stored_bytes(d, part));
      layout.offsets.push_back(payload_offset(d, part));
    }
    if (!sources.empty()) {
      // This gather is byte-only: the same existing compaction primitive can
      // assemble LOW_LEVEL or HIGH_LEVEL streams without decoding either.
      nc::high_level::compact_high_level_batch_outputs_async(
          sources, sizes, layout, static_cast<std::uint8_t*>(payload.ptr),
          &assembly_workspace[part == PackagePayloadKind::EXP ? 0 : 1], main.stream);
    }
  }
  common::check_cuda(cudaStreamSynchronize(main.stream), "representation assembly completion");
  const auto assembly_finish = metrics ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
  for (auto& workspace : assembly_workspace) workspace.in_flight = false;
  note_sessions_complete(sessions);
  if (metrics) collect_reports(report, execution, pending_reports, true);
  main_guard.dismiss();
  worker_guard.dismiss();
  CompressTensorViewsResult result;
  if (metrics) {
    report.summary.package_assembly_ms =
        common::wall_elapsed_ms(assembly_start, assembly_finish);
    pl::populate_split_summary_metrics(
        report, req.report_opts, plan, pkg,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, pkg.meta, req.scheduler_opts);
    result.report = std::move(report);
  }
  result.package = owner.release();
  return result;
}

DecompressIntoTensorViewsResult decompress_tensors(const DecompressIntoTensorViewsRequest& req) {
  if (req.package.meta.compression_mode == CompressionMode::NONE) return decompress_copy_only(req);
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto plan = bftc::top::planner::make_decompress_into_plan(req, metrics);
  CompressionPackageMeta selected = req.package.meta;
  selected.tensors.clear();
  for (const auto& task : plan.tasks) selected.tensors.push_back(*task.package_desc);
  selected.tensor_count = selected.tensors.size();
  LibraryRunReport report;
  if (metrics) report = bftc::top::planner::make_empty_decompress_report(req.report_opts, plan);
  const bool split = pl::uses_split(selected.compression_mode);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto execution =
      pl::make_execution_plan(selected, req.scheduler_opts, main.stream, false, metrics);
  const auto streams = execution.workers;
  if (metrics) pl::describe_execution_plan(report, execution, req.scheduler_opts);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  common::WorkerStreams workers(streams, main.stream, true);
  RoundBarrier barrier(streams);
  std::vector<std::unique_ptr<Session>> sessions(execution.runs.size());
  std::vector<PendingReport> pending_reports;
  common::WorkerStreamExceptionSyncGuard outer_guard(workers);
  std::deque<std::vector<pl::BatchPlan>> rounds;
  for (const auto& round : execution.rounds) rounds.push_back(round.batches);
  std::size_t executed_round = 0;
  while (!rounds.empty()) {
    auto current = std::move(rounds.front());
    rounds.pop_front();
    std::vector<std::unique_ptr<Batch>> active;
    common::WorkerStreamExceptionSyncGuard round_guard(workers);
    if (!prepare_round(execution, current, rounds, active, workers, split, metrics,
                       req.split_merge_opts.gpu, req.scheduler_opts, metrics ? &report : nullptr,
                       [&](std::size_t tensor) {
                         const auto& task = plan.tasks[tensor];
                         return common::add_byte_offset(
                             task.packed_output_base,
                             pl::raw_part_offset(task.info.precision, task.info.layout));
                       })) {
      round_guard.dismiss();
      continue;
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto s = item.worker;
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      if (!sessions[item.run])
        sessions[item.run] =
            std::make_unique<Session>(run.options, workers.streams[s], req.split_merge_opts.gpu);
      auto& b = *active[k];
      if (!split) b.transform_events.reset();
      for (auto j = range.begin; j < range.end; ++j) {
        const auto& job = run.jobs[j];
        auto& d = selected.tensors[job.tensor];
        b.borrowed.device_chunks.push_back({payload_ptr(req.package, d, job.part), job.stored});
        b.borrowed.compressed_bytes.push_back(job.stored);
        b.borrowed.low_level_subchunk_compressed_sizes.push_back(sidecar(d, job.part));
        b.outputs.push_back({split ? batch_arena_ptr(b.arena, b.layout, j - range.begin)
                                   : common::add_byte_offset(
                                         plan.tasks[job.tensor].packed_output_base,
                                         pl::raw_part_offset(plan.tasks[job.tensor].info.precision,
                                                             plan.tasks[job.tensor].info.layout)),
                             job.logical});
      }
      event_start(b.codec_events, b.stream);
      if (b.aligned_copy) {
        for (std::size_t j = 0; j < b.outputs.size(); ++j)
          if (b.staged_parts[j]) b.outputs[j].ptr = batch_arena_ptr(b.arena, b.layout, j);
      }
      {
        try {
          b.decompress_pending = nc::launch_decompress_device_buffers_batched(
              b.borrowed, b.outputs, b.sizes, run.options, b.stream, sessions[item.run]->high.get(),
              sessions[item.run]->low.get());
        } catch (const std::exception& e) {
          if (!nc::is_probable_cuda_oom_exception(e)) throw;
          nc::clear_cuda_error_after_oom();
          nc::decompress_device_buffers_batched_with_oom_retry(
              b.borrowed, b.outputs, b.sizes, run.options, b.stream, &b.retries,
              sessions[item.run]->high.get(), sessions[item.run]->low.get());
          b.completed = true;
        }
      }
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      auto& b = *active[k];
      if (!b.completed) {
        try {
          b.result.scratch =
              nc::finalize_decompress_device_buffers_batched(b.decompress_pending, b.stream);
        } catch (const std::exception& e) {
          if (!nc::is_probable_cuda_oom_exception(e)) throw;
          nc::clear_cuda_error_after_oom();
          nc::decompress_device_buffers_batched_with_oom_retry(
              b.borrowed, b.outputs, b.sizes, run.options, b.stream, &b.retries,
              sessions[item.run]->high.get(), sessions[item.run]->low.get());
        }
      }
      event_stop(b.codec_events, b.stream);
      if (b.aligned_copy) {
        for (auto j = range.begin; j < range.end; ++j) {
          if (!b.staged_parts[j - range.begin]) continue;
          const auto& task = plan.tasks[run.jobs[j].tensor];
          common::copy_device_to_device_async(
              common::add_byte_offset(task.packed_output_base,
                                      pl::raw_part_offset(task.info.precision, task.info.layout)),
              b.outputs[j - range.begin].ptr, run.jobs[j].logical, b.stream,
              "unaligned direct restore output");
        }
      }
      if (split) {
        event_start(b.transform_events, b.stream);
        std::vector<MergeTensorDescriptor> merges;
        for (auto j = range.begin; j < range.end;) {
          const auto ti = run.jobs[j].tensor;
          const auto& d = selected.tensors[ti];
          const auto* exp = d.exp_storage_kind == StoredPartKind::RAW
                                ? payload_ptr(req.package, d, PackagePayloadKind::EXP)
                                : nullptr;
          const auto* sm = d.sm_storage_kind == StoredPartKind::RAW
                               ? payload_ptr(req.package, d, PackagePayloadKind::SM)
                               : nullptr;
          do {
            const auto* ptr = b.outputs[j - range.begin].ptr;
            if (run.jobs[j].part == PackagePayloadKind::EXP)
              exp = ptr;
            else
              sm = ptr;
            ++j;
          } while (j < range.end && run.jobs[j].tensor == ti);
          const auto& task = plan.tasks[ti];
          merges.push_back(
              {exp, sm, task.packed_output_base, task.info.precision, task.info.layout});
        }
        if (merges.size() == 1) {
          const auto& d = merges.front();
          merge_tensor_cuda(d.d_exp, d.d_sm, d.d_output, d.precision, d.layout, b.stream);
        } else {
          merge_tensors_cuda_batched_with_oom_retry(merges, b.stream, nullptr);
        }
        event_stop(b.transform_events, b.stream);
      }
      if (metrics) defer_report(pending_reports, item, b, executed_round);
    }
    // Arena release is stream-ordered after merge; no per-batch merge wait.
    active.clear();  // Enqueue arena releases before the next round dependency.
    ++executed_round;
    if (!rounds.empty()) barrier.order_next(current, rounds.front(), workers);
    round_guard.dismiss();
  }
  barrier.join_main(main.stream, workers);
  common::check_cuda(cudaStreamSynchronize(main.stream), "tensor restore completion");
  note_sessions_complete(sessions);
  if (metrics) collect_reports(report, execution, pending_reports, false);
  outer_guard.dismiss();
  DecompressIntoTensorViewsResult result;
  if (metrics) {
    pl::populate_decompress_summary_metrics(
        report, req.report_opts, plan,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, selected, req.scheduler_opts);
    result.report = std::move(report);
  }
  return result;
}
}  // namespace bftc::top::execution
