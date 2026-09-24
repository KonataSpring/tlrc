#include "common/memory.h"
#include "top/package/segments.h"
#include "common/host_memory.h"
#include "top/planner/codec_options.h"
#include "top/planner/decompress_plan.h"
#include "top/package/buffers.h"
#include "top/execution/executor.h"
#include "top/execution/memory_budget.h"
#include "top/execution/input_prefetch.h"
#include "top/execution/output_staging.h"
#include "nvcomp_codec/batched/output_compaction.h"
#include "common/workspace_pool.h"
#include "top/execution/copy_only.h"
#include "top/execution/batch_arena.h"
#include "top/planner/representation.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "top/planner/execution_plan.h"
#include "top/planner/input_staging_layout.h"
#include "top/planner/summary_metrics.h"
#include "top/package/package.h"

#include <algorithm>
#include <deque>
#include <cstring>

namespace tlrc::top::execution {
namespace {
namespace nc = tlrc::nvcomp_codec;
namespace pl = tlrc::top::planner;

struct Session {
  std::unique_ptr<nc::LowLevelBatchedSession> low;
  Session(const nc::BatchedCodecOptions& options, cudaStream_t stream, int gpu) {
    if (nc::low_level_manager_session_needed(options)) {
      low = std::make_unique<nc::LowLevelBatchedSession>(options, stream, gpu);
    }
  }
};

pl::RuntimeMemorySnapshot runtime_snapshot(
    const std::vector<std::unique_ptr<Session>>& sessions, MemoryBudget& memory,
    LibraryRunReport* report, const InputPrefetch* prefetch = nullptr) {
  const auto begin = report ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  memory.collect();
  pl::RuntimeMemorySnapshot state;
  state.free_bytes = memory.free_bytes();
  state.live_owned_bytes = memory.bytes();
  if (prefetch) {
    state.reusable_staging_bytes = prefetch->available_capacity();
    state.spare_staging_bytes = prefetch->available_capacity(1);
  }
  for (const auto& session : sessions) {
    pl::BatchMemoryRetainedWorkspace usage;
    if (session && session->low) {
      const auto actual = session->low->workspace_usage();
      usage.codec_bytes = actual.codec;
      usage.aux_bytes = actual.aux;
      usage.intermediate_bytes = actual.intermediate;
      usage.pack_tensor_bytes = actual.pack_tensor;
      usage.pack_subchunk_bytes = actual.pack_subchunk;
    }
    state.sessions.push_back(usage);
    state.live_owned_bytes =
        common::checked_add(state.live_owned_bytes, pl::retained_workspace_total_bytes(usage),
                            "live operation workspace");
  }
  if (report) report->batch_planner.resource_query_ms +=
      common::wall_elapsed_ms(begin, std::chrono::steady_clock::now());
  return state;
}

template <typename Function>
auto measure_planning(LibraryRunReport* report, Function function) {
  const auto begin = report ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto result = function();
  if (report) report->batch_planner.runtime_planning_ms +=
      common::wall_elapsed_ms(begin, std::chrono::steady_clock::now());
  return result;
}

struct Batch {
  cudaStream_t stream;
  common::DeviceBufferOwner arena;
  OutputStaging output_staging;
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
  bool finalized = false;
  bool completion_submitted = false;
  bool aligned_copy = false;
  std::vector<bool> staged_parts;
  std::unique_ptr<StagedInputs> staged;
  std::optional<common::ScopedEventPair> input_events;
  std::optional<common::ScopedEventPair> output_events;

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

template <typename Address, typename Stage>
bool prepare_round(const pl::ExecutionPlan& execution, const std::vector<pl::BatchPlan>& current,
                   std::deque<std::vector<pl::BatchPlan>>& rounds,
                   std::vector<std::unique_ptr<Batch>>& active, cudaStream_t compute,
                   bool split, bool metrics, int gpu, const SchedulerOptions& scheduler,
                   LibraryRunReport* report, Address address,
                   MemoryBudget* memory, Stage stage, std::unique_ptr<StagedInputs>* resident,
                   const std::vector<OutputTarget>* output_targets = nullptr) {
  std::size_t preparing = 0;
  try {
    // Allocate every arena before submitting any work in this round. An arena
    // failure can then retry whole groups without repeating a submitted split.
    for (; preparing < current.size(); ++preparing) {
      const auto& item = current[preparing];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      active.push_back(std::make_unique<Batch>(compute, metrics));
      auto& b = *active.back();
      b.staged = stage(item);
      b.staged->consume(compute);
      b.input_events = std::move(b.staged->timing);
      b.staged->timing.reset();
      if (output_targets) {
        b.output_staging.allocate(*output_targets, item.groups, *memory, gpu, compute,
                                  scheduler.workspace_reuse != 0);
        if (metrics && b.output_staging.has_staging()) b.output_events.emplace();
      }
      bool needs_arena = split;
      std::vector<std::size_t> arena_sizes;
      for (auto j = range.begin; j < range.end; ++j) {
        const auto& job = run.jobs[j];
        b.sizes.push_back(job.logical);
        const auto* input = address(job.tensor, b);
        const bool stage = split || reinterpret_cast<std::uintptr_t>(input) % run.io_alignment != 0;
        b.staged_parts.push_back(stage);
        arena_sizes.push_back(stage ? job.logical : 0);
        needs_arena |= stage;
      }
      if (needs_arena) {
        b.layout = build_batch_arena_layout(arena_sizes, run.alignment, "execution batch arena");
        b.arena = allocate_batch_arena(b.layout, gpu, b.stream, scheduler.workspace_reuse != 0, memory);
        if (memory) memory->observe(b.arena.ptr, b.arena.bytes, MemoryRole::ARENA);
      }
      b.aligned_copy = !split && needs_arena;
    }
  } catch (const std::exception& error) {
    if (!nc::is_probable_cuda_oom_exception(error)) throw;
    common::check_cuda(cudaStreamSynchronize(compute), "drain before arena retry");
    nc::clear_cuda_error_after_oom();
    if (memory) {
      for (auto& batch : active) {
        std::vector<void*> pointers;
        if (batch->staged) {
          if (batch->input_events) {
            batch->staged->timing = std::move(batch->input_events);
            batch->input_events.reset();
          }
          if (*resident) (*resident)->restore(std::move(batch->staged));
          else *resident = std::move(batch->staged);
        }
        if (batch->arena.ptr) pointers.push_back(batch->arena.ptr);
        batch->arena = common::DeviceBufferOwner{};
        memory->retire(pointers, batch->stream);
        batch->output_staging.retire(*memory, batch->stream);
      }
    }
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
std::uint8_t* payload_ptr(const TlrPackage& pkg, const TensorPartDescriptor& d,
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
  std::optional<common::ScopedEventPair> input;
  std::optional<common::ScopedEventPair> output;
};
void defer_report(std::vector<PendingReport>& pending, const pl::BatchPlan& item, Batch& batch,
                  std::size_t round) {
  pending.push_back({item, round, batch.result.scratch, batch.retries,
                     batch.result.compressed.compressed_bytes, batch.result.finalize_sync_ms,
                     std::move(batch.transform_events), std::move(batch.codec_events),
                     std::move(batch.input_events), std::move(batch.output_events)});
}
void collect_reports(LibraryRunReport& report, const pl::ExecutionPlan& plan,
                     const std::vector<PendingReport>& pending, pl::BatchMemoryOperation operation) {
  for (const auto& row : pending) {
    const auto input_ms = event_ms(row.input);
    report.summary.host_to_device_stage_ms += input_ms;
    report.summary.read_ms += input_ms;
    const auto output_ms = event_ms(row.output);
    report.summary.device_to_host_stage_ms += output_ms;
    report.summary.write_ms += output_ms;
    pl::record_execution_batch(&report, plan, row.item, row.scratch, row.retries, row.stored,
                               row.finalize_ms, event_ms(row.transform), event_ms(row.codec),
                               row.round, operation);
  }
}

void compress_batch(Batch& batch, const pl::CodecRun& run, Session& session) {
  try {
    batch.compress_pending = nc::launch_compress_device_buffers_batched(
        batch.inputs, run.options, batch.stream, session.low.get());
  } catch (const std::exception& e) {
    if (!nc::is_probable_cuda_oom_exception(e)) throw;
    nc::clear_cuda_error_after_oom();
    batch.result = nc::compress_device_buffers_batched_with_oom_retry(
        batch.inputs, run.options, batch.stream, &batch.retries, session.low.get());
    batch.completed = true;
  }
}

void finish_compress(Batch& batch, const pl::CodecRun& run, Session& session,
                     bool ready = false) {
  if (batch.finalized) return;
  if (!batch.completed) {
    try {
      batch.result =
          nc::finalize_compress_device_buffers_batched(batch.compress_pending, batch.stream, ready);
    } catch (const std::exception& e) {
      if (!nc::is_probable_cuda_oom_exception(e)) throw;
      nc::clear_cuda_error_after_oom();
      batch.result = nc::compress_device_buffers_batched_with_oom_retry(
          batch.inputs, run.options, batch.stream, &batch.retries, session.low.get());
    }
  }
  event_stop(batch.codec_events, batch.stream);
  batch.finalized = true;
}

void finish_decompress(Batch& batch, const pl::CodecRun& run, Session& session,
                       bool ready, bool metrics) {
  if (batch.finalized) return;
  const auto begin = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (!batch.completed) {
    try {
      batch.result.scratch = nc::finalize_decompress_device_buffers_batched(
          batch.decompress_pending, batch.stream, ready);
    } catch (const std::exception& error) {
      if (!nc::is_probable_cuda_oom_exception(error)) throw;
      nc::clear_cuda_error_after_oom();
      // This retry may read the compressed input again. Do not release its lease
      // until both normal finalization and any retry have completed successfully.
      nc::decompress_device_buffers_batched_with_oom_retry(batch.borrowed, batch.outputs,
          batch.sizes, run.options, batch.stream, &batch.retries, session.low.get());
    }
  }
  if (metrics && !ready && !batch.completed)
    batch.result.finalize_sync_ms = common::wall_elapsed_ms(begin, std::chrono::steady_clock::now());
  event_stop(batch.codec_events, batch.stream);
  batch.finalized = true;
}
}  // namespace

EncodeResult compress_tensors(const EncodeRequest& req) {
  const auto* destination_allocator = req.destination_allocator ? &req.destination_allocator : nullptr;
  if (req.compression_mode == CompressionMode::NONE) return compress_copy_only(req);
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  TlrPackageOwner owner;
  TlrPackageOwner raw_transfer_owner;
  auto& pkg = owner.get();
  const bool split = pl::uses_split(req.compression_mode);
  auto plan = pl::make_tensor_plan(req, metrics);
  pkg.meta = package::build_representation_meta(req, plan);
  LibraryRunReport report;
  if (metrics) report = tlrc::top::planner::make_empty_split_report(req.report_opts, plan);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::vector<std::size_t> staging_bytes;
  std::vector<std::uintptr_t> direct_addresses;
  for (const auto& tensor : req.tensors) {
    const bool host = common::detect_memory_location(
        tensor.ptr, tensor.storage_byte_size, "compression input", req.split_merge_opts.gpu) ==
            MemoryLocation::HOST;
    staging_bytes.push_back(host ? pl::input_staging_bytes(tensor.storage_byte_size) : 0);
    direct_addresses.push_back((host ? 0 : reinterpret_cast<std::uintptr_t>(tensor.ptr)) +
        pl::raw_part_offset(tensor.precision, tensor.layout));
  }
  auto execution = pl::make_execution_plan(pkg.meta, req.scheduler_opts, main.stream, pl::BatchMemoryOperation::COMPRESS, metrics,
      staging_bytes, direct_addresses, {}, req.output_location == MemoryLocation::HOST);
  MemoryBudget memory(req.split_merge_opts.gpu);
  // RAW fields remain live through all batches and assembly. Surplus must fit
  // both forecast peaks, not just the initial allocation's free-memory check.
  memory.set_reuse_surplus(pl::reuse_surplus_budget(execution.budget, 0,
      std::max(execution.execution_peak_bytes, execution.assembly_peak_bytes)));
  if (metrics) pl::describe_execution_plan(report, execution, req.scheduler_opts);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  const auto allocate = [&](PackagePayloadKind part, std::size_t bytes, MemoryLocation location) {
    try {
      if (req.output_location == MemoryLocation::HOST && location == MemoryLocation::DEVICE) {
        // RAW split fields are operation-local temporaries, not final package
        // allocations. Retain physical capacity and return it to the existing
        // bounded event-guarded workspace pool after the last D2H reader.
        auto buffer = std::make_shared<common::DeviceBufferOwner>(
            memory.allocate_temporary(bytes, main.stream, req.scheduler_opts.workspace_reuse != 0));
        OwnedBuffer out;
        out.ptr = buffer->ptr;
        out.bytes = buffer->bytes;
        out.location = MemoryLocation::DEVICE;
        out.device = req.split_merge_opts.gpu;
        out.ownership = BufferOwnership::LIBRARY;
        out.owner = std::move(buffer);
        return out;
      }
      if (location == MemoryLocation::HOST && !req.package_buffer_allocator)
        return common::allocate_host_buffer(bytes, req.scheduler_opts.pinned_host_outputs != 0);
      const auto allocator = location == req.output_location ? req.package_buffer_allocator : PackageBufferAllocator{};
      return top::package::allocate_package_payload_buffer(allocator, part,
                                                           bytes, location, main.stream,
                                                           req.split_merge_opts.gpu, true);
    } catch (const std::exception& error) {
      throw std::runtime_error(memory.diagnostic(bytes, part == PackagePayloadKind::EXP
                                                            ? "EXP payload allocation"
                                                            : "SM payload allocation") +
                               "; allocator_error=" + error.what());
    }
  };
  // Opaque caller allocators may return preallocated storage already reflected
  // in free memory. Their allocation contract remains authoritative.
  if (!req.package_buffer_allocator || req.output_location == MemoryLocation::HOST) {
    if (execution.raw_payload_bytes) {
      const auto available = memory.reclaim(execution.raw_payload_bytes, memory.free_bytes());
      memory.require(execution.raw_payload_bytes, available, "raw payload allocation");
    }
  }
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::EXP))
    pkg.exp_payload = allocate(PackagePayloadKind::EXP, pkg.meta.exp_payload_bytes, MemoryLocation::DEVICE);
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::SM))
    pkg.sm_payload = allocate(PackagePayloadKind::SM, pkg.meta.sm_payload_bytes, MemoryLocation::DEVICE);
  memory.observe(pkg.exp_payload.ptr, pkg.exp_payload.bytes, MemoryRole::PAYLOAD);
  memory.observe(pkg.sm_payload.ptr, pkg.sm_payload.bytes, MemoryRole::PAYLOAD);
  InputPrefetch prefetch(false, main.stream, execution.pinned_window_bytes,
                         split || !execution.prefetch ? 1 : 2, req.scheduler_opts.workspace_reuse != 0);
  std::unique_ptr<StagedInputs> ahead;
  std::vector<std::unique_ptr<Batch>> retained;
  struct Copy {
    std::size_t tensor;
    PackagePayloadKind part;
    const void* source;
    const void* allocation;
  };
  std::vector<Copy> copies;
  nc::batched::BatchCompactionWorkspace assembly_workspace[2];
  std::vector<std::unique_ptr<Session>> sessions(execution.runs.size());
  std::vector<PendingReport> pending_reports;
  PayloadDestinations destinations; // Must outlive exceptional stream draining.
  common::StreamExceptionSyncGuard main_guard(main.stream);
  const auto input_spans = [&](const pl::BatchPlan& item) {
    std::vector<InputSpan> spans;
    for (auto tensor : item.groups) {
      const auto& input = req.tensors[tensor];
      spans.push_back({tensor * 2, input.ptr, input.storage_byte_size,
                       staging_bytes[tensor] != 0});
    }
    return spans;
  };
  auto pending = pl::pending_batches(execution);
  std::deque<std::vector<pl::BatchPlan>> retries;
  const auto snapshot = [&] { return runtime_snapshot(sessions, memory, metrics ? &report : nullptr, &prefetch); };
  const auto drain_and_retire_sessions = [&] {
    common::check_cuda(cudaStreamSynchronize(main.stream), "retire codec last readers");
    for (auto& session : sessions) session.reset();
    memory.collect();
  };
  std::size_t executed_round = 0;
  while (pl::has_pending_batches(pending)) {
    auto state = snapshot();
    auto admission = measure_planning(metrics ? &report : nullptr, [&] {
      return pl::admit_batch(execution, pending, state, ahead ? ahead->bytes : 0); });
    if (metrics) report.batch_planner.memory_admission_replans += admission.split_count;
    if (admission.batches.empty()) {
      prefetch.retire_idle(memory, main.stream);
      drain_and_retire_sessions();
      common::check_cuda(cudaStreamSynchronize(main.stream), "retire workspace allocations");
      memory.reclaim(admission.minimum_required_bytes, memory.free_bytes());
      state = snapshot();
      admission = measure_planning(metrics ? &report : nullptr, [&] {
      return pl::admit_batch(execution, pending, state, ahead ? ahead->bytes : 0); });
      if (metrics) report.batch_planner.memory_admission_replans += admission.split_count;
      if (admission.batches.empty())
        throw std::runtime_error(
            memory.diagnostic(admission.minimum_required_bytes, "compression round"));
    }
    const bool may_prefetch = measure_planning(metrics ? &report : nullptr, [&] {
      const auto& current_batch = admission.batches.front();
      if (ahead && ahead->bytes > current_batch.staging_bytes) return false;
      return pl::prepare_prefetch(execution, pending, state, current_batch,
                                  admission.additional_bytes, ahead ? ahead->physical_capacity() : 0); });
    memory.set_reuse_surplus(pl::round_reuse_surplus(execution, state, admission,
        ahead ? ahead->physical_capacity() : 0, may_prefetch ? &pending.front() : nullptr));
    if (may_prefetch) prefetch.enable_transfer();
    auto current = std::move(admission.batches);
    for (auto& item : current)
      item.estimated_total_bytes =
          common::checked_add(
              common::checked_add(state.live_owned_bytes, admission.additional_bytes, "admitted batch"),
              may_prefetch && !execution.reuse_split_input &&
                      pending.front().staging_bytes > (ahead ? state.reusable_staging_bytes : state.spare_staging_bytes)
                  ? pending.front().staging_bytes : 0, "admitted prefetch");
    std::vector<std::unique_ptr<Batch>> active;
    common::StreamExceptionSyncGuard round_guard(main.stream);
    if (!prepare_round(
            execution, current, retries, active, main.stream, split, metrics, req.split_merge_opts.gpu,
            req.scheduler_opts, metrics ? &report : nullptr,
            [&](std::size_t tensor, const Batch& b) {
              return common::add_byte_offset(b.staged->bases.at(tensor * 2),
                  pl::raw_part_offset(req.tensors[tensor].precision, req.tensors[tensor].layout));
            }, &memory, [&](const pl::BatchPlan& item) {
              if (ahead) {
                std::vector<std::size_t> keys;
                for (const auto& span : input_spans(item)) keys.push_back(span.key);
                auto consumed = ahead->take(keys);
                if (ahead->bases.empty() || !ahead->bytes) ahead.reset();
                return consumed;
              }
              return prefetch.stage(input_spans(item), memory, metrics);
            }, &ahead)) {
      for (auto r = retries.rbegin(); r != retries.rend(); ++r)
        for (auto item = r->rbegin(); item != r->rend(); ++item)
          pending.push_front(*item);
      retries.clear();
      round_guard.dismiss();
      continue;
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      if (!sessions[item.run])
        sessions[item.run] =
            std::make_unique<Session>(run.options, main.stream, req.split_merge_opts.gpu);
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
          descs.push_back({b.staged->bases.at(ti * 2), exp, sm, d.precision, d.layout});
        }
        if (descs.size() == 1) {
          const auto& d = descs.front();
          split_tensor_cuda(d.d_input, d.d_exp, d.d_sm, d.precision, d.layout, b.stream);
        } else {
          split_tensors_cuda_batched_with_oom_retry(descs, b.stream, nullptr);
        }
        event_stop(b.transform_events, b.stream);
        b.staged->mark_consumed(b.stream);
      } else {
        b.transform_events.reset();
      }
      for (auto j = range.begin; j < range.end; ++j) {
        b.inputs.push_back({split
                                ? batch_arena_ptr(b.arena, b.layout, j - range.begin)
                                : common::add_byte_offset(
                                      b.staged->bases.at(run.jobs[j].tensor * 2),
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
    if (may_prefetch && prefetch.can_stage()) {
      bool compute_progress_failed = false;
      try {
        auto& batch = *active.front();
        const auto& item = current.front();
        StagedInputs::ReadyEvent codec_ready;
        if (!batch.completed) {
          common::check_cuda(cudaEventCreateWithFlags(&codec_ready.event, cudaEventDisableTiming),
                             "create codec progress event");
          // launch includes sizes/status D2H. This control event is independent
          // of reports and precedes all later compute submissions.
          common::check_cuda(cudaEventRecord(codec_ready.event, batch.stream), "record codec progress");
        }
        const auto progress = [&] {
          if (batch.finalized) return;
          if (!batch.completed) {
            const auto status = cudaEventQuery(codec_ready.event);
            if (status == cudaErrorNotReady) {
              return;
            } else common::check_cuda(status, "query codec progress");
          }
          try {
            finish_compress(batch, execution.runs[item.run], *sessions[item.run], true);
          } catch (...) {
            compute_progress_failed = true;
            throw;
          }
        };
        ahead = prefetch.stage(input_spans(pending.front()), memory, metrics, progress);
        if (metrics) ++report.batch_planner.prefetched_batch_count;
      } catch (const std::exception& error) {
        if (compute_progress_failed) throw;
        if (!nc::is_probable_cuda_oom_exception(error)) throw;
        prefetch.drain();
        nc::clear_cuda_error_after_oom();
        memory.collect();
        ++prefetch.slot_fallbacks;
        prefetch.fallback_reason = "prefetch_allocation_failure";
        if (metrics) ++report.batch_planner.prefetch_deferred_count;
      }
    } else if (execution.prefetch && !pending.empty()) {
      if (!split) {
        ++prefetch.slot_fallbacks;
        prefetch.fallback_reason = "budget_or_resident_input";
      }
      if (metrics) ++report.batch_planner.prefetch_deferred_count;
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
        const void* allocation_base = nullptr;
        for (const auto& allocation : b.result.compressed.owned_device_allocations)
          if (local >= allocation.tensor_begin && local < allocation.tensor_end)
            allocation_base = allocation.buffer.ptr;
        copies.push_back({job.tensor, job.part, b.result.compressed.device_chunks.at(local).ptr, allocation_base});
      }
      if (metrics) defer_report(pending_reports, item, b, executed_round);
      memory.observe(b.result.compressed);
      b.staged->mark_consumed(b.stream);
      std::vector<void*> retired;
      if (b.arena.ptr) retired.push_back(b.arena.ptr);
      b.arena = common::DeviceBufferOwner{};
      memory.retire(retired, b.stream);
      retained.push_back(std::move(active[k]));
    }
    active.clear();  // Enqueue arena releases before the next round dependency.
    ++executed_round;
    round_guard.dismiss();
  }
  prefetch.retire_slots(memory, main.stream);
  const auto assembly_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::size_t retired_sessions = 0;
  for (auto& session : sessions) {
    if (!session || !session->low) continue;
    const auto usage = session->low->workspace_usage();
    for (auto bytes : {usage.codec, usage.aux, usage.intermediate,
                       usage.pack_tensor, usage.pack_subchunk})
      retired_sessions = common::checked_add(retired_sessions, bytes, "retired session bytes");
    session->low->retire_device_workspace();
  }
  // Join after enqueuing releases. Host session/descriptor owners stay alive
  // through the terminal wait, including exceptional cleanup. No host barrier
  // is needed when the existing free space already admits final assembly.
  std::size_t final_bytes = 0;
  for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM})
    if (pl::compresses_part(req.compression_mode, part))
      final_bytes =
          common::checked_add(final_bytes, package::finalize_representation_part(pkg.meta, part),
                              "final encoded payload bytes");
  const bool host_output = req.output_location == MemoryLocation::HOST;
  bool adopted[2] = {false, false};
  if (!host_output && !req.package_buffer_allocator && retained.size() == 1) {
    auto& encoded = retained.front()->result.compressed;
    if (encoded.owned_device_allocations.size() == 1) {
      auto& allocation = encoded.owned_device_allocations.front();
      for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
        if (!pl::compresses_part(req.compression_mode, part)) continue;
        const auto bytes = part == PackagePayloadKind::EXP ? pkg.meta.exp_payload_bytes : pkg.meta.sm_payload_bytes;
        if (!bytes || bytes > allocation.buffer.bytes || !allocation.buffer.ptr) continue;
        std::size_t matched = 0, live_views = 0;
        bool matches = true;
        for (const auto& view : encoded.device_chunks) if (view.ptr) ++live_views;
        for (const auto& copy : copies) {
          if (copy.part != part) continue;
          const auto& d = pkg.meta.tensors[copy.tensor];
          matches &= copy.allocation == allocation.buffer.ptr &&
              copy.source == static_cast<const std::uint8_t*>(allocation.buffer.ptr) +
                  (part == PackagePayloadKind::EXP ? d.exp_payload_offset : d.sm_payload_offset);
          ++matched;
        }
        if (!matches || matched != live_views) continue;
        const auto capacity = allocation.buffer.bytes;
        auto payload = package::adopt_package_device_buffer(allocation.buffer, bytes, req.split_merge_opts.gpu);
        memory.observe(payload.ptr, capacity, MemoryRole::PAYLOAD);
        (part == PackagePayloadKind::EXP ? pkg.exp_payload : pkg.sm_payload) = std::move(payload);
        for (auto& view : encoded.device_chunks) view = {};
        encoded.owned_device_allocations.clear();
        adopted[part == PackagePayloadKind::EXP ? 0 : 1] = true;
        final_bytes -= bytes;
        if (metrics) report.batch_planner.adopted_payload_bytes += bytes;
        break; // A slab containing BOTH fields cannot be adopted by just one.
      }
    }
  }
  const auto required = pl::assembly_allocation_reservation(
      host_output || req.package_buffer_allocator ? 0 : final_bytes,
      host_output ? 0 : execution.assembly_scratch_bytes);
  auto available = memory.free_bytes();
  if (required > available) {
    common::check_cuda(cudaStreamSynchronize(main.stream), "complete assembly resource retirement");
    available = memory.reclaim(required, memory.free_bytes());
  }
  memory.collect();
  memory.require(required, available, "final payload assembly");
  if (memory.active_bytes(MemoryRole::STAGING) || memory.active_bytes(MemoryRole::ARENA))
    common::throw_runtime("assembly reached with live transform resources");
  if (metrics) {
    report.batch_planner.staging_peak_bytes = memory.staging_peak();
    report.batch_planner.staging_bytes_at_assembly = memory.bytes(MemoryRole::STAGING);
    report.batch_planner.retired_session_bytes = retired_sessions;
    report.batch_planner.retained_output_capacity_bytes = memory.bytes(MemoryRole::RETAINED);
    report.batch_planner.assembly_required_additional_bytes = required;
  }
  if (host_output && !req.package_buffer_allocator && !destination_allocator)
    common::require_host_memory(common::checked_add(pkg.meta.exp_payload_bytes, pkg.meta.sm_payload_bytes,
                                                   "HOST final payload bytes"), "HOST final payload");
  if (!destination_allocator) for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
    const auto index = part == PackagePayloadKind::EXP ? 0 : 1;
    auto& payload = index == 0 ? pkg.exp_payload : pkg.sm_payload;
    const auto bytes = index == 0 ? pkg.meta.exp_payload_bytes : pkg.meta.sm_payload_bytes;
    if (adopted[index]) continue;
    if (host_output && !pl::compresses_part(req.compression_mode, part)) {
      auto& temporary = index == 0 ? raw_transfer_owner.get().exp_payload : raw_transfer_owner.get().sm_payload;
      temporary = std::exchange(payload, OwnedBuffer{});
      payload = allocate(part, bytes, MemoryLocation::HOST);
    } else if (pl::compresses_part(req.compression_mode, part)) {
      payload = allocate(part, bytes, req.output_location);
    }
  }
  std::optional<common::ScopedEventPair> output_events;
  if (host_output && metrics) {
    output_events.emplace();
    event_start(output_events, main.stream);
  }
  package::PayloadTransferStats destination_stats;
  if (destination_allocator) {
    destinations = (*destination_allocator)(pkg.meta);
    std::vector<package::PayloadCopy> fields[2];
    for (int part = 0; part < 2; ++part) fields[part].resize(pkg.meta.tensors.size());
    for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
      const auto index = part == PackagePayloadKind::EXP ? 0 : 1;
      if (!pl::compresses_part(req.compression_mode, part)) {
        const auto& raw = index ? pkg.sm_payload : pkg.exp_payload;
        for (std::size_t i = 0; i < pkg.meta.tensors.size(); ++i) {
          auto& d = pkg.meta.tensors[i];
          fields[index][i] = {payload_ptr(pkg, d, part), stored_bytes(d, part), payload_offset(d, part), raw.ptr};
        }
      }
    }
    for (const auto& copy : copies) {
      auto& d = pkg.meta.tensors[copy.tensor];
      fields[copy.part == PackagePayloadKind::EXP ? 0 : 1][copy.tensor] = {
          static_cast<const std::uint8_t*>(copy.source), stored_bytes(d, copy.part),
          payload_offset(d, copy.part), copy.allocation};
    }
    package::copy_to_payload_destinations(pkg.meta, destinations, fields[0], fields[1],
                                         main.stream, req.split_merge_opts.gpu, destination_stats);
  } else for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
    const auto index = part == PackagePayloadKind::EXP ? 0 : 1;
    if (adopted[index]) continue;
    auto& payload = index == 0 ? pkg.exp_payload : pkg.sm_payload;
    if (host_output && !pl::compresses_part(req.compression_mode, part)) {
      const auto& source = index == 0 ? raw_transfer_owner.get().exp_payload : raw_transfer_owner.get().sm_payload;
      if (payload.bytes)
        common::copy_buffer_to_host_async(payload.ptr, source.ptr, payload.bytes, main.stream, "raw field D2H");
      continue;
    }
    std::vector<const std::uint8_t*> sources;
    std::vector<std::size_t> sizes;
    std::vector<package::PayloadCopy> host_copies;
    nc::batched::BatchOutputLayout layout;
    layout.bytes = payload.bytes;
    for (const auto& copy : copies) {
      if (copy.part != part) continue;
      auto& d = pkg.meta.tensors[copy.tensor];
      sources.push_back(static_cast<const std::uint8_t*>(copy.source));
      sizes.push_back(stored_bytes(d, part));
      layout.offsets.push_back(payload_offset(d, part));
      host_copies.push_back({sources.back(), sizes.back(), layout.offsets.back(), copy.allocation});
    }
    if (host_output) {
      package::copy_payload_to_host(host_copies, payload, main.stream);
    } else if (!sources.empty()) {
      nc::batched::compact_batch_outputs_async(sources, sizes, layout,
          static_cast<std::uint8_t*>(payload.ptr), &assembly_workspace[index], main.stream);
      if (metrics)
        for (const auto bytes : sizes)
          report.batch_planner.assembly_device_copy_bytes =
              common::checked_add(report.batch_planner.assembly_device_copy_bytes, bytes, "assembly copied bytes");
    }
  }
  event_stop(output_events, main.stream);
  common::check_cuda(cudaStreamSynchronize(main.stream), "representation assembly completion");
  prefetch.complete();
  if (metrics) {
    report.batch_planner.output_d2h_bytes = destination_stats.bytes;
    report.batch_planner.output_d2h_calls = destination_stats.calls;
    report.summary.device_to_host_stage_ms += event_ms(output_events);
    report.summary.write_ms += event_ms(output_events);
    prefetch.report(report.batch_planner);
    report.batch_planner.batch_estimate_evaluations = execution.estimate_evaluations;
    report.batch_planner.pinned_staging_peak_bytes = prefetch.pinned_bytes();
    report.batch_planner.input_h2d_calls = prefetch.h2d_calls;
    report.batch_planner.input_h2d_bytes = prefetch.h2d_bytes;
    report.batch_planner.input_staging_padding_bytes = prefetch.staging_padding_bytes;
    report.batch_planner.pageable_staging_copy_bytes = prefetch.pageable_copy_bytes;
    report.batch_planner.pinned_staging_allocation_count = prefetch.pinned_allocations;
    report.batch_planner.pinned_staging_retry_count = prefetch.pinned_retries;
    report.batch_planner.pinned_window_wait_count = prefetch.window_waits;
  }
  const auto assembly_finish =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  for (auto& workspace : assembly_workspace) workspace.in_flight = false;
  if (metrics) collect_reports(report, execution, pending_reports, pl::BatchMemoryOperation::COMPRESS);
  main_guard.dismiss();
  EncodeResult result;
  if (metrics) {
    report.summary.package_assembly_ms = common::wall_elapsed_ms(assembly_start, assembly_finish);
    pl::populate_split_summary_metrics(
        report, req.report_opts, plan, pkg,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, pkg.meta, req.scheduler_opts);
    result.report = std::move(report);
  }
  if (destination_allocator) {
    result.package.meta = std::move(pkg.meta);
    result.package.exp_segments = std::move(destinations.exp_segments);
    result.package.sm_segments = std::move(destinations.sm_segments);
    result.package.discarded_tensor_indices = std::move(destinations.discarded_tensor_indices);
  } else {
    result.package = owner.release();
  }
  return result;
}

DecodeResult decompress_tensors(const DecodeRequest& req) {
  if (req.package.meta.compression_mode == CompressionMode::NONE) return decompress_copy_only(req);
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto plan = tlrc::top::planner::make_decompress_into_plan(req, metrics);
  TlrPackageMeta selected = req.package.meta;
  selected.tensors.clear();
  for (const auto& task : plan.tasks) selected.tensors.push_back(*task.package_desc);
  selected.tensor_count = selected.tensors.size();
  LibraryRunReport report;
  if (metrics) report = tlrc::top::planner::make_empty_decompress_report(req.report_opts, plan);
  const bool split = pl::uses_split(selected.compression_mode);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::vector<std::array<package::PayloadSpan, 2>> input_fields;
  std::vector<std::size_t> staging_bytes;
  for (const auto& d : selected.tensors) {
    const auto exp = package::resolve_payload_span(req.package, d, PackagePayloadKind::EXP, req.split_merge_opts.gpu);
    const auto sm = package::resolve_payload_span(req.package, d, PackagePayloadKind::SM, req.split_merge_opts.gpu);
    input_fields.push_back({exp, sm});
    staging_bytes.push_back(common::checked_add(exp.host ? pl::input_staging_bytes(exp.bytes) : 0,
        sm.host ? pl::input_staging_bytes(sm.bytes) : 0, "restore staging"));
  }
  std::vector<OutputTarget> output_targets;
  std::vector<std::size_t> output_staging_bytes;
  std::vector<std::uintptr_t> direct_addresses;
  for (const auto& task : plan.tasks) {
    const auto& info = task.info;
    const bool host = common::detect_memory_location(task.packed_output_base, info.storage_byte_size,
        "restore output", req.split_merge_opts.gpu) == MemoryLocation::HOST;
    const auto raw_offset = pl::raw_part_offset(info.precision, info.layout);
    const auto span = split ? (info.layout.numel() ? common::checked_mul(
        info.layout.required_storage_elems(), storage_element_size(info.precision), "restore storage extent") : 0)
        : common::checked_add(raw_offset, task.exp_logical_bytes, "raw restore extent");
    output_targets.push_back({task.packed_output_base, host ? span : 0,
                              task.exp_logical_bytes, info.precision, info.layout});
    output_staging_bytes.push_back(host ? pl::input_staging_bytes(span) : 0);
    direct_addresses.push_back((host ? 0 : reinterpret_cast<std::uintptr_t>(task.packed_output_base)) + raw_offset);
  }
  auto execution = pl::make_execution_plan(selected, req.scheduler_opts, main.stream, pl::BatchMemoryOperation::DECOMPRESS,
                                           metrics, staging_bytes, direct_addresses, output_staging_bytes);
  MemoryBudget memory(req.split_merge_opts.gpu);
  if (metrics) pl::describe_execution_plan(report, execution, req.scheduler_opts);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  InputPrefetch prefetch(false, main.stream, execution.pinned_window_bytes,
                         execution.prefetch ? 2 : 1, req.scheduler_opts.workspace_reuse != 0);
  std::unique_ptr<StagedInputs> ahead;
  std::vector<std::unique_ptr<Session>> sessions(execution.runs.size());
  std::vector<PendingReport> pending_reports;
  common::StreamExceptionSyncGuard outer_guard(main.stream);
  const auto input_spans = [&](const pl::BatchPlan& item) {
    std::vector<InputSpan> spans;
    for (auto tensor : item.groups) {
      for (std::size_t part = 0; part < 2; ++part) {
        const auto& span = input_fields[tensor][part];
        spans.push_back({tensor * 2 + part, span.ptr, span.bytes, span.host,
                         span.registration_offset, span.registration_bytes,
                         span.source_region, span.alignment});
      }
    }
    return spans;
  };
  auto pending = pl::pending_batches(execution);
  std::deque<std::vector<pl::BatchPlan>> retries;
  std::size_t executed_round = 0;
  while (!pending.empty()) {
    auto state = runtime_snapshot(sessions, memory, metrics ? &report : nullptr, &prefetch);
    auto admission = measure_planning(metrics ? &report : nullptr, [&] {
      return pl::admit_batch(execution, pending, state, ahead ? ahead->bytes : 0); });
    if (admission.batches.empty()) {
      prefetch.retire_idle(memory, main.stream);
      common::check_cuda(cudaStreamSynchronize(main.stream), "retire restore workspace");
      for (auto& session : sessions) session.reset();
      common::check_cuda(cudaStreamSynchronize(main.stream), "complete restore frees");
      memory.reclaim(admission.minimum_required_bytes, memory.free_bytes());
      state = runtime_snapshot(sessions, memory, metrics ? &report : nullptr, &prefetch);
      admission = measure_planning(metrics ? &report : nullptr, [&] {
        return pl::admit_batch(execution, pending, state, ahead ? ahead->bytes : 0); });
      if (admission.batches.empty())
        throw std::runtime_error(memory.diagnostic(admission.minimum_required_bytes, "restore batch"));
    }
    const bool may_prefetch = measure_planning(metrics ? &report : nullptr, [&] {
      const auto& current_batch = admission.batches.front();
      if (ahead && ahead->bytes > current_batch.staging_bytes) return false;
      return pl::prepare_prefetch(execution, pending, state, current_batch,
                                  admission.additional_bytes, ahead ? ahead->physical_capacity() : 0); });
    memory.set_reuse_surplus(pl::round_reuse_surplus(execution, state, admission,
        ahead ? ahead->physical_capacity() : 0, may_prefetch ? &pending.front() : nullptr));
    if (may_prefetch) prefetch.enable_transfer();
    auto current = std::move(admission.batches);
    for (auto& item : current)
      item.estimated_total_bytes = common::checked_add(
          common::checked_add(state.live_owned_bytes, admission.additional_bytes, "restore admission"),
          may_prefetch && pending.front().staging_bytes >
                  (ahead ? state.reusable_staging_bytes : state.spare_staging_bytes)
              ? pending.front().staging_bytes : 0, "restore prefetch admission");
    std::vector<std::unique_ptr<Batch>> active;
    common::StreamExceptionSyncGuard round_guard(main.stream);
    if (!prepare_round(execution, current, retries, active, main.stream, split, metrics,
                       req.split_merge_opts.gpu, req.scheduler_opts, metrics ? &report : nullptr,
                       [&](std::size_t tensor, const Batch& batch) {
                         const auto& task = plan.tasks[tensor];
                         return common::add_byte_offset(
                             batch.output_staging.base(tensor),
                             pl::raw_part_offset(task.info.precision, task.info.layout));
                       }, &memory, [&](const pl::BatchPlan& item) {
                         if (ahead) {
                std::vector<std::size_t> keys;
                for (const auto& span : input_spans(item)) keys.push_back(span.key);
                auto consumed = ahead->take(keys);
                if (ahead->bases.empty() || !ahead->bytes) ahead.reset();
                return consumed;
              }
                         return prefetch.stage(input_spans(item), memory, metrics);
                       }, &ahead, &output_targets)) {
      for (auto r = retries.rbegin(); r != retries.rend(); ++r)
        for (auto item = r->rbegin(); item != r->rend(); ++item) pending.push_front(*item);
      retries.clear();
      round_guard.dismiss();
      continue;
    }
    for (std::size_t k = 0; k < current.size(); ++k) {
      const auto& item = current[k];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      if (!sessions[item.run])
        sessions[item.run] =
            std::make_unique<Session>(run.options, main.stream, req.split_merge_opts.gpu);
      auto& b = *active[k];
      if (!split) b.transform_events.reset();
      for (auto j = range.begin; j < range.end; ++j) {
        const auto& job = run.jobs[j];
        auto& d = selected.tensors[job.tensor];
        b.borrowed.device_chunks.push_back({const_cast<std::uint8_t*>(b.staged->bases.at(job.tensor * 2 +
            (job.part == PackagePayloadKind::SM ? 1 : 0))), job.stored});
        b.borrowed.compressed_bytes.push_back(job.stored);
        b.borrowed.low_level_subchunk_compressed_sizes.push_back(sidecar(d, job.part));
        b.outputs.push_back({split ? batch_arena_ptr(b.arena, b.layout, j - range.begin)
                                   : common::add_byte_offset(
                                         b.output_staging.base(job.tensor),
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
              b.borrowed, b.outputs, b.sizes, run.options, b.stream, sessions[item.run]->low.get());
        } catch (const std::exception& e) {
          if (!nc::is_probable_cuda_oom_exception(e)) throw;
          nc::clear_cuda_error_after_oom();
          nc::decompress_device_buffers_batched_with_oom_retry(b.borrowed, b.outputs, b.sizes,
                                                               run.options, b.stream, &b.retries,
                                                               sessions[item.run]->low.get());
          b.completed = true;
        }
      }
    }
    const auto complete_restore = [&](std::size_t k, bool ready) {
      const auto& item = current[k];
      const auto& run = execution.runs[item.run];
      const auto& range = item.range;
      auto& b = *active[k];
      if (b.completion_submitted) return;
      finish_decompress(b, run, *sessions[item.run], ready, metrics);
      const bool leased = !b.staged->owners.empty();
      const bool staged_raw = std::any_of(item.groups.begin(), item.groups.end(), [&](auto ti) {
        const auto& d = selected.tensors[ti];
        return (input_fields[ti][0].host && d.exp_storage_kind == StoredPartKind::RAW && d.exp_stored_bytes) ||
               (input_fields[ti][1].host && d.sm_storage_kind == StoredPartKind::RAW && d.sm_stored_bytes);
      });
      if (!staged_raw) {
        // BOTH/DIRECT (and DEVICE-resident raw fields) no longer read the input
        // slot after successful decode/finalize/retry. Merge reads field arenas.
        b.staged->mark_consumed(b.stream);
        if (metrics && leased) ++report.batch_planner.restore_decode_lease_release_count;
      }
      const auto raw_source = [&](std::size_t ti, PackagePayloadKind part) -> const std::uint8_t* {
        const auto& d = selected.tensors[ti];
        if (!(part == PackagePayloadKind::EXP ? d.exp_stored_bytes : d.sm_stored_bytes)) return nullptr;
        const auto& span = input_fields[ti][part == PackagePayloadKind::EXP ? 0 : 1];
        const bool host = span.host;
        return host ? b.staged->bases.at(ti * 2 + (part == PackagePayloadKind::SM ? 1 : 0))
                    : span.ptr;
      };
      if (b.aligned_copy) {
        for (auto j = range.begin; j < range.end; ++j) {
          if (!b.staged_parts[j - range.begin]) continue;
          const auto& task = plan.tasks[run.jobs[j].tensor];
          common::copy_device_to_device_async(
              common::add_byte_offset(b.output_staging.base(run.jobs[j].tensor),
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
                                ? raw_source(ti, PackagePayloadKind::EXP)
                                : nullptr;
          const auto* sm = d.sm_storage_kind == StoredPartKind::RAW
                               ? raw_source(ti, PackagePayloadKind::SM)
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
              {exp, sm, b.output_staging.base(ti), task.info.precision, task.info.layout});
        }
        if (merges.size() == 1) {
          const auto& d = merges.front();
          merge_tensor_cuda(d.d_exp, d.d_sm, d.d_output, d.precision, d.layout, b.stream);
        } else {
          merge_tensors_cuda_batched_with_oom_retry(merges, b.stream, nullptr);
        }
        event_stop(b.transform_events, b.stream);
      }
      if (staged_raw) {
        // Raw HOST fields are read directly by merge; its submission is their
        // last reader. Output D2H reads a different allocation and need not hold
        // this input lease. Resident retry suffixes still prevent whole-slot reuse.
        b.staged->mark_consumed(b.stream);
        if (metrics && leased) ++report.batch_planner.restore_merge_lease_release_count;
      }
      event_start(b.output_events, b.stream);
      b.output_staging.copy_to_host(output_targets, item.groups, split, b.stream);
      event_stop(b.output_events, b.stream);
      b.output_staging.retire(memory, b.stream);
      if (metrics) defer_report(pending_reports, item, b, executed_round);
      std::vector<void*> retired;
      if (b.arena.ptr) retired.push_back(b.arena.ptr);
      b.arena = common::DeviceBufferOwner{};
      memory.retire(retired, b.stream);
      b.completion_submitted = true;
    };

    if (may_prefetch && prefetch.can_stage()) {
      bool compute_progress_failed = false;
      try {
        const auto progress = [&] {
          for (std::size_t k = 0; k < active.size(); ++k) {
            if (active[k]->completion_submitted) continue;
            try {
              auto& batch = *active[k];
              if (!batch.completed) {
                try {
                  if (!nc::progress_decompress_device_buffers_batched(batch.decompress_pending,
                                                                      batch.stream)) continue;
                } catch (const std::exception& error) {
                  if (!nc::is_probable_cuda_oom_exception(error)) throw;
                  // Drain before reusing the failed pending stage's session controls.
                  batch.decompress_pending = {};
                  nc::clear_cuda_error_after_oom();
                  const auto& item = current[k];
                  nc::decompress_device_buffers_batched_with_oom_retry(
                      batch.borrowed, batch.outputs, batch.sizes, execution.runs[item.run].options,
                      batch.stream, &batch.retries, sessions[item.run]->low.get());
                  batch.completed = true;
                }
              }
              complete_restore(k, true);
              if (metrics) ++report.batch_planner.restore_progress_completions;
            } catch (...) {
              compute_progress_failed = true;
              throw;
            }
          }
        };
        progress();
        ahead = prefetch.stage(input_spans(pending.front()), memory, metrics, progress);
        if (metrics) ++report.batch_planner.prefetched_batch_count;
      } catch (const std::exception& error) {
        if (compute_progress_failed || !nc::is_probable_cuda_oom_exception(error)) throw;
        prefetch.drain();
        nc::clear_cuda_error_after_oom();
        memory.collect();
        ++prefetch.slot_fallbacks;
        prefetch.fallback_reason = "restore_prefetch_allocation_failure";
        if (metrics) ++report.batch_planner.prefetch_deferred_count;
      }
    } else if (metrics && execution.prefetch && !pending.empty()) {
      ++report.batch_planner.prefetch_deferred_count;
    }
    for (std::size_t k = 0; k < current.size(); ++k) complete_restore(k, false);
    // Arena release is stream-ordered after merge; no per-batch merge wait.
    active.clear();  // Enqueue arena releases before the next round dependency.
    ++executed_round;
    round_guard.dismiss();
  }
  prefetch.retire_slots(memory, main.stream);
  common::check_cuda(cudaStreamSynchronize(main.stream), "tensor restore completion");
  prefetch.complete();
  if (metrics) {
    report.batch_planner.staging_peak_bytes = memory.staging_peak();
    report.batch_planner.output_staging_peak_bytes = memory.output_peak();
    prefetch.report(report.batch_planner);
    report.batch_planner.batch_estimate_evaluations = execution.estimate_evaluations;
    report.batch_planner.pinned_staging_peak_bytes = prefetch.pinned_bytes();
    report.batch_planner.input_h2d_calls = prefetch.h2d_calls;
    report.batch_planner.input_h2d_bytes = prefetch.h2d_bytes;
    report.batch_planner.input_staging_padding_bytes = prefetch.staging_padding_bytes;
    report.batch_planner.pageable_staging_copy_bytes = prefetch.pageable_copy_bytes;
    report.batch_planner.pinned_staging_allocation_count = prefetch.pinned_allocations;
    report.batch_planner.pinned_staging_retry_count = prefetch.pinned_retries;
    report.batch_planner.pinned_window_wait_count = prefetch.window_waits;
  }
  if (metrics) collect_reports(report, execution, pending_reports, pl::BatchMemoryOperation::DECOMPRESS);
  outer_guard.dismiss();
  DecodeResult result;
  if (metrics) {
    pl::populate_decompress_summary_metrics(
        report, req.report_opts, plan,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    pl::describe_representation_report(report, selected, req.scheduler_opts);
    result.report = std::move(report);
  }
  return result;
}
}  // namespace tlrc::top::execution
