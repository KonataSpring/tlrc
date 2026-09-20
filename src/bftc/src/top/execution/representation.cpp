#include "top/execution/representation.h"
#include "top/execution/batch_arena.h"
#include "top/execution/compress_cleanup.h"
#include "top/planner/representation.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/high_level/single_buffer.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>

namespace bftc::top::execution {
namespace {
namespace nc = bftc::nvcomp_codec;
namespace pl = bftc::top::planner;

void copy_raw_bytes(void* dst, const void* src, std::size_t bytes, cudaStream_t stream, int gpu) {
  if (bytes == 0 || dst == src) return;
  const auto source = common::detect_memory_location(src, bytes, "raw source", gpu);
  const auto target = common::detect_memory_location(dst, bytes, "raw target", gpu);
  if (source == MemoryLocation::HOST && target == MemoryLocation::HOST) {
    std::memmove(dst, src, bytes);
  } else if (target == MemoryLocation::HOST) {
    common::copy_buffer_to_host_async(dst, src, bytes, stream, "raw device to host copy");
  } else if (source == MemoryLocation::HOST) {
    common::copy_buffer_to_device_async(dst, src, bytes, stream, "raw host to device copy");
  } else {
    common::copy_device_to_device_async(dst, src, bytes, stream, "raw device copy");
  }
}

std::size_t codec_io_alignment(const CodecOptions& opts, bool compress) {
  nvcompAlignmentRequirements_t alignment{};
  nvcompStatus_t status = nvcompErrorNotSupported;
#define BFTC_ALIGN_CASE(Kind, Name, CompressOpts, DecompressOpts)                               \
  case CodecAlgorithm::Kind:                                                                    \
    status =                                                                                    \
        compress                                                                                \
            ? nvcompBatched##Name##CompressGetRequiredAlignments(CompressOpts, &alignment)      \
            : nvcompBatched##Name##DecompressGetRequiredAlignments(DecompressOpts, &alignment); \
    break
  switch (opts.algorithm) {
    BFTC_ALIGN_CASE(ANS, ANS, nc::make_low_level_ans_compress_opts(opts),
                    nc::make_low_level_ans_decompress_opts(opts));
    BFTC_ALIGN_CASE(BITCOMP, Bitcomp, nc::make_low_level_bitcomp_compress_opts(opts),
                    nc::make_low_level_bitcomp_decompress_opts(opts));
    BFTC_ALIGN_CASE(CASCADED, Cascaded, nc::make_low_level_cascaded_compress_opts(opts),
                    nc::make_low_level_cascaded_decompress_opts(opts));
    BFTC_ALIGN_CASE(DEFLATE, Deflate, nc::make_low_level_deflate_compress_opts(opts),
                    nc::make_low_level_deflate_decompress_opts(opts));
    BFTC_ALIGN_CASE(GDEFLATE, Gdeflate, nc::make_low_level_gdeflate_compress_opts(opts),
                    nc::make_low_level_gdeflate_decompress_opts(opts));
    BFTC_ALIGN_CASE(LZ4, LZ4, nc::make_low_level_lz4_compress_opts(opts),
                    nc::make_low_level_lz4_decompress_opts(opts));
    BFTC_ALIGN_CASE(SNAPPY, Snappy, nvcompBatchedSnappyCompressDefaultOpts,
                    nc::low_level::make_low_level_snappy_decompress_opts(opts));
    BFTC_ALIGN_CASE(ZSTD, Zstd, nvcompBatchedZstdCompressDefaultOpts,
                    nc::low_level::make_low_level_zstd_decompress_opts(opts));
  }
#undef BFTC_ALIGN_CASE
  if (status != nvcompSuccess)
    common::throw_invalid("nvCOMP rejected codec datatype/alignment options");
  return std::max<std::size_t>(1, compress ? alignment.input : alignment.output);
}

struct PartJob {
  std::size_t tensor;
  PackagePayloadKind part;
  std::size_t logical;
  std::size_t stored;
};

struct CodecRun {
  nc::BatchedCodecOptions options;
  std::vector<PartJob> jobs;
  pl::BatchMemoryPlanner planner;
  std::vector<std::size_t> indices;
  std::vector<std::size_t> group_ends;
  std::vector<pl::BatchMemoryBatchEstimate> batches;
  std::size_t alignment = alignof(std::max_align_t);
  std::size_t io_alignment = 1;
};

struct Session {
  std::unique_ptr<nc::HighLevelManagerSession> high;
  std::unique_ptr<nc::LowLevelBatchedSession> low;
  std::shared_ptr<nvcomp::nvcompManagerBase> manager;
  Session(const nc::BatchedCodecOptions& options, cudaStream_t stream, int gpu) {
    if (options.backend == BatchedCodecBackend::HIGH_LEVEL) {
      high = std::make_unique<nc::HighLevelManagerSession>(options, stream, gpu);
      manager = high->valid()
                    ? high->manager()
                    : nc::high_level::make_high_level_manager_for_batched_codec(options, stream);
    } else if (nc::low_level_manager_session_needed(options)) {
      low = std::make_unique<nc::LowLevelBatchedSession>(options, stream, gpu);
    }
  }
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

void event_start(std::optional<common::ScopedEventPair>& event, cudaStream_t stream) {
  if (event)
    common::check_cuda(cudaEventRecord(event->start, stream), "record representation start");
}
void event_stop(std::optional<common::ScopedEventPair>& event, cudaStream_t stream) {
  if (event) common::check_cuda(cudaEventRecord(event->stop, stream), "record representation stop");
}
double event_ms(const std::optional<common::ScopedEventPair>& event) {
  if (!event) return 0;
  // Only the reporting path waits for timestamps, after normal codec finalize.
  common::check_cuda(cudaEventSynchronize(event->stop), "wait representation timing");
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

std::vector<CodecRun> make_runs(const CompressionPackageMeta& meta,
                                const SchedulerOptions& scheduler, cudaStream_t stream,
                                bool compress, bool metrics) {
  std::map<DataType, CodecRun> by_type;
  for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
    const auto& d = meta.tensors[i];
    for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
      const bool exp = part == PackagePayloadKind::EXP;
      const auto logical = exp ? d.exp_logical_bytes : d.sm_logical_bytes;
      if (!pl::compresses_part(meta.compression_mode, part) || logical == 0) continue;
      const auto type = exp ? d.exp_codec_data_type : DataType::CHAR;
      auto& run = by_type[type];
      run.options.codec_opts = meta.codec_opts;
      run.options.codec_opts.data_type = type;
      run.options.backend = exp ? d.exp_codec_backend : d.sm_codec_backend;
      run.options.workspace_reuse = scheduler.workspace_reuse;
      run.options.collect_scratch_metrics = metrics;
      run.options.aggregate_compressed_outputs =
          scheduler.execution_mode == ExecutionMode::SEQUENTIAL ? 0 : 1;
      run.jobs.push_back({i, part, logical, exp ? d.exp_stored_bytes : d.sm_stored_bytes});
    }
  }
  std::vector<CodecRun> runs;
  for (auto& entry : by_type) {
    auto& run = entry.second;
    const auto required_alignment = codec_io_alignment(run.options.codec_opts, compress);
    run.io_alignment = required_alignment;
    run.alignment = std::max<std::size_t>(alignof(std::max_align_t), required_alignment);
    if (run.options.backend == BatchedCodecBackend::LOW_LEVEL &&
        run.options.codec_opts.chunk_size % required_alignment != 0) {
      common::throw_invalid("LOW_LEVEL chunk size must preserve codec input/output alignment");
    }
    std::vector<pl::BatchMemoryTask> tasks;
    for (std::size_t j = 0; j < run.jobs.size(); ++j) {
      const auto& job = run.jobs[j];
      tasks.push_back({job.logical, 0, job.stored});
      if (j + 1 == run.jobs.size() || job.tensor != run.jobs[j + 1].tensor)
        run.group_ends.push_back(j + 1);
    }
    auto memory_scheduler = scheduler;
    memory_scheduler.batched_codec_backend = run.options.backend;
    // This executor uses aligned arenas/aggregate outputs on every batched stream.
    if (scheduler.execution_mode != ExecutionMode::SEQUENTIAL)
      memory_scheduler.execution_mode = ExecutionMode::SINGLE_STREAM;
    run.planner = pl::make_batch_memory_planner(
        compress ? pl::BatchMemoryOperation::COMPRESS : pl::BatchMemoryOperation::DECOMPRESS, tasks,
        run.options.codec_opts, memory_scheduler, stream);
    run.planner.outputs_budgeted_externally = compress;
    run.planner.arena_alignment = run.alignment;
    run.indices.resize(tasks.size());
    std::iota(run.indices.begin(), run.indices.end(), 0);
    runs.push_back(std::move(run));
  }
  return runs;
}

std::size_t plan_runs(std::vector<CodecRun>& runs, const SchedulerOptions& scheduler,
                      std::size_t resident, std::size_t streams, bool compress,
                      LibraryRunReport* report) {
  const auto budget = pl::resolve_auto_batch_byte_budget(scheduler);
  if (compress) {
    for (const auto& run : runs)
      resident = common::checked_add(resident,
                                     pl::estimate_compress_retained_output_bound_bytes(run.planner),
                                     "retained part outputs");
  }
  // Reserve the retained output bound ONCE globally, not once per stream/run.
  // This affects planning only: final payloads use measured compressed sizes.
  const auto scratch_budget =
      std::max<std::size_t>(1, (budget > resident ? budget - resident : 0) / streams);
  if (report) {
    auto& r = report->batch_planner;
    r.enabled = 1;
    r.execution_mode = scheduler.execution_mode;
    r.stream_count = streams;
    r.resolved_byte_budget = budget;
    r.batch_memory_fraction = scheduler.batch_memory_fraction;
    r.budget_source =
        "free GPU bytes; global retained outputs reserved once; per-stream scratch quota";
  }
  for (auto& run : runs) {
    run.batches = pl::build_byte_budget_batch_estimates(
        run.planner, run.indices, scratch_budget, run.group_ends,
        scheduler.execution_mode == ExecutionMode::SEQUENTIAL);
    if (report) {
      auto& r = report->batch_planner;
      r.task_count += run.jobs.size();
      r.planned_batch_count += run.batches.size();
      r.max_rounds += (run.batches.size() + streams - 1) / streams;
      for (const auto& b : run.batches) {
        BatchPlannerBatchReport row;
        row.batch_index = r.planned_batches.size();
        row.stream_index = row.batch_index % streams;
        row.begin = b.begin;
        row.end = b.end;
        row.tensor_count = static_cast<std::size_t>(
            std::count_if(run.group_ends.begin(), run.group_ends.end(),
                          [&](auto end) { return end > b.begin && end <= b.end; }));
        row.byte_budget = scratch_budget;
        row.estimated_variable_bytes = b.breakdown.variable_bytes;
        row.estimated_total_bytes = b.breakdown.variable_bytes;
        row.estimated_bound_source = b.breakdown.bound_source;
        r.planned_batches.push_back(row);
        const auto global = common::checked_add(
            resident,
            common::checked_mul(streams, b.breakdown.variable_bytes, "parallel part scratch"),
            "global part peak");
        r.max_estimated_global_memory_bytes = std::max(r.max_estimated_global_memory_bytes, global);
        if (global > budget) r.estimated_global_peak_exceeds_budget = 1;
      }
    }
  }
  return scratch_budget;
}

void record_batch(LibraryRunReport* report, const CodecRun& run,
                  const pl::BatchMemoryBatchEstimate& range, const Batch& batch, std::size_t stream,
                  std::size_t budget, bool compress) {
  if (!report) return;
  pl::merge_batch_planner_retry_stats(report->batch_planner, batch.retries);
  BatchPlannerBatchReport row;
  row.batch_index = report->batch_planner.executed_batches.size();
  row.stream_index = stream;
  row.begin = range.begin;
  row.end = range.end;
  // A planner task here is one encoded field, so BOTH has two tasks per tensor.
  row.tensor_count = static_cast<std::size_t>(
      std::count_if(run.group_ends.begin(), run.group_ends.end(),
                    [&](auto end) { return end > range.begin && end <= range.end; }));
  row.byte_budget = budget;
  row.estimated_variable_bytes = range.breakdown.variable_bytes;
  row.estimated_total_bytes = range.breakdown.variable_bytes;
  row.estimated_bound_source = range.breakdown.bound_source;
  row.estimated_exp_tmp_bytes = range.breakdown.exp_tmp_bytes;
  row.estimated_compressed_output_bound_bytes = range.breakdown.compressed_output_bound_bytes;
  row.actual_scratch_peak_bytes = batch.result.scratch.peak_bytes;
  row.actual_scratch_total_allocated_bytes = batch.result.scratch.total_allocated_bytes;
  row.actual_scratch_allocation_count = batch.result.scratch.allocation_count;
  report->batch_planner.executed_batches.push_back(row);
  ++report->batch_planner.executed_batch_count;
  auto& planner_report = report->batch_planner;
  planner_report.max_actual_scratch_peak_bytes =
      std::max(planner_report.max_actual_scratch_peak_bytes, batch.result.scratch.peak_bytes);
  planner_report.total_actual_scratch_allocated_bytes += batch.result.scratch.total_allocated_bytes;
  planner_report.total_actual_scratch_allocation_count += batch.result.scratch.allocation_count;
  const double transform_ms = event_ms(batch.transform_events);
  const double codec_ms = event_ms(batch.codec_events);
  if (compress) {
    report->summary.split_ms += transform_ms;
    report->summary.compress_ms += codec_ms;
  } else {
    report->summary.merge_ms += transform_ms;
    report->summary.decompress_ms += codec_ms;
  }
  report->summary.codec_finalize_sync_ms += batch.result.finalize_sync_ms;
  std::size_t bytes = 0;
  for (auto j = range.begin; j < range.end; ++j) bytes += run.jobs[j].logical;
  for (auto j = range.begin; j < range.end; ++j) {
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

void describe_report(LibraryRunReport& report, const CompressionPackageMeta& meta,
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
  report.codec_runtime_info =
      make_default_codec_runtime_info(meta.codec_opts,
                                      scheduler.execution_mode == ExecutionMode::SEQUENTIAL &&
                                              effective_backend == BatchedCodecBackend::HIGH_LEVEL
                                          ? CodecExecutionKind::SINGLE_BUFFER
                                          : CodecExecutionKind::BATCHED,
                                      scheduler.batched_codec_backend);
  report.codec_runtime_info.effective_batched_backend = effective_backend;
  if (meta.compression_mode == CompressionMode::NONE) {
    report.codec_runtime_info.used_batched_codec = 0;
    report.codec_runtime_info.note = "NONE: no codec, split or merge; storage copies only";
  } else {
    report.codec_runtime_info.note =
        "codec_data_types/direct_byte_fallbacks are per original tensor; planner tasks are encoded "
        "fields";
  }
}

void compress_batch(Batch& batch, const CodecRun& run, Session& session, bool serial) {
  if (serial && run.options.backend == BatchedCodecBackend::HIGH_LEVEL) {
    auto& out = batch.result.compressed;
    out.device_chunks.reserve(batch.inputs.size());
    out.compressed_bytes.reserve(batch.inputs.size());
    for (const auto& input : batch.inputs) {
      auto r = nc::high_level::compress_device_buffer_with_manager(
          *session.manager, input.ptr, input.bytes, run.options.codec_opts, batch.stream,
          run.options.workspace_reuse, true);
      out.device_chunks.push_back(r.compressed.d_buffer);
      out.compressed_bytes.push_back(r.compressed.compressed_bytes);
    }
    batch.completed = true;
  } else {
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
}

void finish_compress(Batch& batch, const CodecRun& run, Session& session) {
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

CompressTensorViewsResult compress_representation(const CompressTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  CompressionPackageOwner owner;
  auto& pkg = owner.get();
  pkg.meta.compression_mode = req.compression_mode;
  pkg.meta.codec_opts =
      req.compression_mode == CompressionMode::NONE ? CodecOptions{} : req.codec_opts;
  pkg.meta.codec_opts.data_type = DataType::CHAR;
  pkg.meta.tensor_count = req.tensors.size();
  const bool split = pl::uses_split(req.compression_mode);
  auto plan = pl::make_split_compress_plan(req.tensors, metrics);
  for (std::size_t i = 0; i < req.tensors.size(); ++i) {
    const auto& input = req.tensors[i];
    auto& task = plan.tasks[i];
    TensorPartDescriptor d;
    d.name = input.name;
    d.layer_name = input.layer_name;
    d.tensor_index = input.tensor_index;
    d.precision = input.precision;
    d.layout = input.layout;
    d.source_storage_byte_offset = pkg.meta.original_packed_storage_bytes;
    d.source_storage_byte_size = input.storage_byte_size;
    pkg.meta.original_packed_storage_bytes = common::checked_add(
        pkg.meta.original_packed_storage_bytes, input.storage_byte_size, "original storage bytes");
    d.exp_logical_bytes =
        split ? task.exp_logical_bytes
              : pl::raw_part_bytes(input.precision, input.layout, input.storage_byte_size);
    d.sm_logical_bytes = split ? task.sm_logical_bytes : 0;
    task.exp_logical_bytes = d.exp_logical_bytes;
    task.sm_logical_bytes = d.sm_logical_bytes;
    d.exp_codec_backend = d.sm_codec_backend = req.scheduler_opts.batched_codec_backend;
    if (req.compression_mode == CompressionMode::DIRECT) {
      d.exp_codec_data_type = pl::direct_codec_data_type(req.codec_opts.algorithm, input.precision);
      d.direct_byte_fallback = pl::direct_byte_fallback(req.codec_opts.algorithm, input.precision);
    }
    d.exp_storage_kind = pl::compresses_part(req.compression_mode, PackagePayloadKind::EXP)
                             ? StoredPartKind::COMPRESSED
                             : StoredPartKind::RAW;
    d.sm_storage_kind = pl::compresses_part(req.compression_mode, PackagePayloadKind::SM)
                            ? StoredPartKind::COMPRESSED
                            : StoredPartKind::RAW;
    if (d.exp_storage_kind == StoredPartKind::RAW) {
      d.exp_stored_bytes = d.exp_logical_bytes;
      d.exp_payload_offset = pkg.meta.exp_payload_bytes;
      pkg.meta.exp_payload_bytes =
          common::checked_add(pkg.meta.exp_payload_bytes, d.exp_stored_bytes, "raw EXP bytes");
    }
    if (d.sm_storage_kind == StoredPartKind::RAW) {
      d.sm_stored_bytes = d.sm_logical_bytes;
      d.sm_payload_offset = pkg.meta.sm_payload_bytes;
      pkg.meta.sm_payload_bytes =
          common::checked_add(pkg.meta.sm_payload_bytes, d.sm_stored_bytes, "raw SM bytes");
    }
    pkg.meta.tensors.push_back(std::move(d));
  }
  LibraryRunReport report;
  if (metrics) report = make_empty_split_report(req.report_opts, plan);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto runs = make_runs(pkg.meta, req.scheduler_opts, main.stream, true, metrics);
  const std::size_t streams = req.compression_mode == CompressionMode::NONE ? 1
                              : req.scheduler_opts.execution_mode == ExecutionMode::MULTI_STREAM
                                  ? pl::resolve_stream_count(req.scheduler_opts, req.tensors.size())
                                  : 1;
  const auto scratch_budget =
      runs.empty()
          ? 0
          : plan_runs(runs, req.scheduler_opts,
                      common::checked_add(pkg.meta.exp_payload_bytes, pkg.meta.sm_payload_bytes,
                                          "raw resident payload"),
                      streams, true, metrics ? &report : nullptr);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  const auto allocate = [&](PackagePayloadKind part, std::size_t bytes) {
    if (req.output_location == MemoryLocation::HOST && !req.package_buffer_allocator)
      return common::allocate_host_buffer(bytes, req.scheduler_opts.pinned_host_outputs != 0);
    return common::allocate_package_payload_buffer(req.package_buffer_allocator, part, bytes,
                                                   req.output_location, main.stream,
                                                   req.split_merge_opts.gpu, true);
  };
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::EXP))
    pkg.exp_payload = allocate(PackagePayloadKind::EXP, pkg.meta.exp_payload_bytes);
  if (!pl::compresses_part(req.compression_mode, PackagePayloadKind::SM))
    pkg.sm_payload = allocate(PackagePayloadKind::SM, pkg.meta.sm_payload_bytes);
  common::WorkerStreams workers(streams, main.stream, true);
  std::vector<std::unique_ptr<Batch>> retained;
  struct Copy {
    std::size_t tensor;
    PackagePayloadKind part;
    const void* source;
  };
  std::vector<Copy> copies;
  nc::high_level::HighLevelBatchCompactionWorkspace assembly_workspace[2];
  common::WorkerStreamExceptionSyncGuard worker_guard(workers);
  common::StreamExceptionSyncGuard main_guard(main.stream);
  if (req.compression_mode == CompressionMode::NONE) {
    for (std::size_t i = 0; i < req.tensors.size(); ++i) {
      copy_raw_bytes(payload_ptr(pkg, pkg.meta.tensors[i], PackagePayloadKind::EXP),
                     common::add_byte_offset(
                         static_cast<const std::uint8_t*>(req.tensors[i].ptr),
                         pl::raw_part_offset(req.tensors[i].precision, req.tensors[i].layout)),
                     pkg.meta.tensors[i].exp_logical_bytes, main.stream, req.split_merge_opts.gpu);
    }
  }
  for (auto& run : runs) {
    std::vector<std::unique_ptr<Session>> sessions;
    for (auto s : workers.streams)
      sessions.push_back(std::make_unique<Session>(run.options, s, req.split_merge_opts.gpu));
    for (std::size_t round = 0; round < run.batches.size(); round += streams) {
      std::vector<std::unique_ptr<Batch>> active;
      active.reserve(streams);
      common::WorkerStreamExceptionSyncGuard round_guard(workers);
      for (std::size_t s = 0; s < streams && round + s < run.batches.size(); ++s) {
        const auto& range = run.batches[round + s];
        active.push_back(std::make_unique<Batch>(workers.streams[s], metrics));
        auto& b = *active.back();
        for (auto j = range.begin; j < range.end; ++j) b.sizes.push_back(run.jobs[j].logical);
        if (split) {
          b.layout = build_batch_arena_layout(b.sizes, run.alignment, "part input arena");
          b.arena = allocate_batch_arena(b.layout, req.split_merge_opts.gpu, b.stream,
                                         req.scheduler_opts.workspace_reuse != 0);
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
          split_tensors_cuda_batched_with_oom_retry(descs, b.stream, nullptr);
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
        if (!split && std::any_of(b.inputs.begin(), b.inputs.end(), [&](const auto& input) {
              return reinterpret_cast<std::uintptr_t>(input.ptr) % run.io_alignment != 0;
            })) {
          b.layout = build_batch_arena_layout(b.sizes, run.alignment, "aligned direct input");
          b.arena = allocate_batch_arena(b.layout, req.split_merge_opts.gpu, b.stream,
                                         req.scheduler_opts.workspace_reuse != 0);
          for (std::size_t j = 0; j < b.inputs.size(); ++j) {
            auto* dst = batch_arena_ptr(b.arena, b.layout, j);
            common::copy_device_to_device_async(dst, b.inputs[j].ptr, b.inputs[j].bytes, b.stream,
                                                "align direct codec input");
            b.inputs[j].ptr = dst;
          }
        }
        event_start(b.codec_events, b.stream);
        compress_batch(b, run, *sessions[s],
                       req.scheduler_opts.execution_mode == ExecutionMode::SEQUENTIAL);
      }
      for (std::size_t s = 0; s < active.size(); ++s) {
        auto& b = *active[s];
        const auto& range = run.batches[round + s];
        finish_compress(b, run, *sessions[s]);
        for (auto j = range.begin; j < range.end; ++j) {
          const auto local = j - range.begin;
          const auto& job = run.jobs[j];
          auto& d = pkg.meta.tensors[job.tensor];
          stored_bytes(d, job.part) = b.result.compressed.compressed_bytes.at(local);
          if (!b.result.compressed.low_level_subchunk_compressed_sizes.empty())
            sidecar(d, job.part) =
                b.result.compressed.low_level_subchunk_compressed_sizes.at(local);
          copies.push_back({job.tensor, job.part, b.result.compressed.device_chunks.at(local).ptr});
        }
        record_batch(metrics ? &report : nullptr, run, range, b, s, scratch_budget, true);
        b.arena = common::DeviceBufferOwner{};
        retained.push_back(std::move(active[s]));
      }
      round_guard.dismiss();
    }
  }
  const auto assembly_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
    if (!pl::compresses_part(req.compression_mode, part)) continue;
    std::size_t cursor = 0;
    for (auto& d : pkg.meta.tensors) {
      const auto bytes = stored_bytes(d, part);
      const auto aligned =
          bytes ? pl::align_up_payload_offset(cursor, 8, "compressed part offset") : cursor;
      pkg.meta.payload_holes |= aligned != cursor;
      payload_offset(d, part) = aligned;
      cursor = common::checked_add(aligned, bytes, "final compressed part bytes");
    }
    pkg.meta.payload_alignment = 8;
    if (part == PackagePayloadKind::EXP) {
      pkg.meta.exp_payload_bytes = cursor;
      pkg.exp_payload = allocate(part, cursor);
    } else {
      pkg.meta.sm_payload_bytes = cursor;
      pkg.sm_payload = allocate(part, cursor);
    }
    auto& payload = part == PackagePayloadKind::EXP ? pkg.exp_payload : pkg.sm_payload;
    common::memset_device_buffer_async(payload.ptr, payload.bytes, main.stream,
                                       "zero container alignment padding");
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
      if (req.scheduler_opts.execution_mode == ExecutionMode::SEQUENTIAL) {
        common::copy_device_to_device_async(payload_ptr(pkg, d, part), copy.source,
                                            stored_bytes(d, part), main.stream,
                                            "assemble sequential part");
      } else {
        sources.push_back(static_cast<const std::uint8_t*>(copy.source));
        sizes.push_back(stored_bytes(d, part));
        layout.offsets.push_back(payload_offset(d, part));
      }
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
  for (auto& workspace : assembly_workspace) workspace.in_flight = false;
  main_guard.dismiss();
  worker_guard.dismiss();
  CompressTensorViewsResult result;
  if (metrics) {
    report.summary.package_assembly_ms =
        common::wall_elapsed_ms(assembly_start, std::chrono::steady_clock::now());
    pl::populate_split_summary_metrics(
        report, req.report_opts, plan, pkg,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    describe_report(report, pkg.meta, req.scheduler_opts);
    result.report = std::move(report);
  }
  result.package = owner.release();
  return result;
}

DecompressIntoTensorViewsResult decompress_representation(
    const DecompressIntoTensorViewsRequest& req) {
  const bool metrics = common::metrics_enabled(req.report_opts);
  const auto start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  common::StreamHandle main(
      req.scheduler_opts.external_stream,
      pl::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  auto plan = make_decompress_into_plan(req, metrics);
  CompressionPackageMeta selected = req.package.meta;
  selected.tensors.clear();
  for (const auto& task : plan.tasks) selected.tensors.push_back(*task.package_desc);
  selected.tensor_count = selected.tensors.size();
  LibraryRunReport report;
  if (metrics) report = make_empty_decompress_report(req.report_opts, plan);
  const bool split = pl::uses_split(selected.compression_mode);
  const auto plan_start =
      metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto runs = make_runs(selected, req.scheduler_opts, main.stream, false, metrics);
  const std::size_t streams =
      runs.empty() ? 1
      : req.scheduler_opts.execution_mode == ExecutionMode::MULTI_STREAM
          ? pl::resolve_stream_count(req.scheduler_opts, selected.tensor_count)
          : 1;
  const auto budget = runs.empty() ? 0
                                   : plan_runs(runs, req.scheduler_opts, 0, streams, false,
                                               metrics ? &report : nullptr);
  if (metrics)
    report.summary.plan_ms += common::wall_elapsed_ms(plan_start, std::chrono::steady_clock::now());
  common::WorkerStreams workers(streams, main.stream, true);
  common::WorkerStreamExceptionSyncGuard outer_guard(workers);
  if (selected.compression_mode == CompressionMode::NONE) {
    for (const auto& task : plan.tasks)
      copy_raw_bytes(
          common::add_byte_offset(task.packed_output_base,
                                  pl::raw_part_offset(task.info.precision, task.info.layout)),
          payload_ptr(req.package, *task.package_desc, PackagePayloadKind::EXP),
          task.package_desc->exp_logical_bytes, main.stream, req.split_merge_opts.gpu);
  }
  for (auto& run : runs) {
    std::vector<std::unique_ptr<Session>> sessions;
    for (auto s : workers.streams)
      sessions.push_back(std::make_unique<Session>(run.options, s, req.split_merge_opts.gpu));
    for (std::size_t round = 0; round < run.batches.size(); round += streams) {
      std::vector<std::unique_ptr<Batch>> active;
      common::WorkerStreamExceptionSyncGuard round_guard(workers);
      for (std::size_t s = 0; s < streams && round + s < run.batches.size(); ++s) {
        const auto& range = run.batches[round + s];
        active.push_back(std::make_unique<Batch>(workers.streams[s], metrics));
        auto& b = *active.back();
        for (auto j = range.begin; j < range.end; ++j) b.sizes.push_back(run.jobs[j].logical);
        if (split) {
          b.layout = build_batch_arena_layout(b.sizes, run.alignment, "part restore arena");
          b.arena = allocate_batch_arena(b.layout, req.split_merge_opts.gpu, b.stream,
                                         req.scheduler_opts.workspace_reuse != 0);
        } else {
          b.transform_events.reset();
        }
        for (auto j = range.begin; j < range.end; ++j) {
          const auto& job = run.jobs[j];
          auto& d = selected.tensors[job.tensor];
          b.borrowed.device_chunks.push_back({payload_ptr(req.package, d, job.part), job.stored});
          b.borrowed.compressed_bytes.push_back(job.stored);
          b.borrowed.low_level_subchunk_compressed_sizes.push_back(sidecar(d, job.part));
          b.outputs.push_back({split
                                   ? batch_arena_ptr(b.arena, b.layout, j - range.begin)
                                   : common::add_byte_offset(
                                         plan.tasks[job.tensor].packed_output_base,
                                         pl::raw_part_offset(plan.tasks[job.tensor].info.precision,
                                                             plan.tasks[job.tensor].info.layout)),
                               job.logical});
        }
        event_start(b.codec_events, b.stream);
        if (!split && std::any_of(b.outputs.begin(), b.outputs.end(), [&](const auto& output) {
              return reinterpret_cast<std::uintptr_t>(output.ptr) % run.io_alignment != 0;
            })) {
          b.layout = build_batch_arena_layout(b.sizes, run.alignment, "aligned direct output");
          b.arena = allocate_batch_arena(b.layout, req.split_merge_opts.gpu, b.stream,
                                         req.scheduler_opts.workspace_reuse != 0);
          for (std::size_t j = 0; j < b.outputs.size(); ++j)
            b.outputs[j].ptr = batch_arena_ptr(b.arena, b.layout, j);
          b.aligned_copy = true;
        }
        if (req.scheduler_opts.execution_mode == ExecutionMode::SEQUENTIAL &&
            run.options.backend == BatchedCodecBackend::HIGH_LEVEL) {
          std::vector<nvcomp::DecompressionConfig> configs;
          common::StreamExceptionSyncGuard sync(b.stream);
          for (std::size_t j = 0; j < b.outputs.size(); ++j)
            configs.push_back(nc::high_level::launch_decompress_device_buffer_with_manager(
                *sessions[s]->manager, b.borrowed.device_chunks[j].ptr,
                b.borrowed.compressed_bytes[j], b.outputs[j].ptr, b.sizes[j],
                run.options.codec_opts, b.stream));
          common::check_cuda(cudaStreamSynchronize(b.stream), "single-buffer part restore");
          nc::high_level::check_high_level_decompress_statuses(configs);
          sync.dismiss();
          b.completed = true;
        } else {
          try {
            b.decompress_pending = nc::launch_decompress_device_buffers_batched(
                b.borrowed, b.outputs, b.sizes, run.options, b.stream, sessions[s]->high.get(),
                sessions[s]->low.get());
          } catch (const std::exception& e) {
            if (!nc::is_probable_cuda_oom_exception(e)) throw;
            nc::clear_cuda_error_after_oom();
            nc::decompress_device_buffers_batched_with_oom_retry(
                b.borrowed, b.outputs, b.sizes, run.options, b.stream, &b.retries,
                sessions[s]->high.get(), sessions[s]->low.get());
            b.completed = true;
          }
        }
      }
      for (std::size_t s = 0; s < active.size(); ++s) {
        auto& b = *active[s];
        const auto& range = run.batches[round + s];
        if (!b.completed) {
          try {
            b.result.scratch =
                nc::finalize_decompress_device_buffers_batched(b.decompress_pending, b.stream);
          } catch (const std::exception& e) {
            if (!nc::is_probable_cuda_oom_exception(e)) throw;
            nc::clear_cuda_error_after_oom();
            nc::decompress_device_buffers_batched_with_oom_retry(
                b.borrowed, b.outputs, b.sizes, run.options, b.stream, &b.retries,
                sessions[s]->high.get(), sessions[s]->low.get());
          }
        }
        event_stop(b.codec_events, b.stream);
        if (b.aligned_copy) {
          for (auto j = range.begin; j < range.end; ++j) {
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
          merge_tensors_cuda_batched_with_oom_retry(merges, b.stream, nullptr);
          event_stop(b.transform_events, b.stream);
        }
        record_batch(metrics ? &report : nullptr, run, range, b, s, budget, false);
      }
      // Arena release is stream-ordered after merge; no per-batch merge wait.
      round_guard.dismiss();
    }
    for (auto stream : workers.streams)
      common::check_cuda(cudaStreamSynchronize(stream), "part restore completion");
  }
  if (runs.empty())
    common::check_cuda(cudaStreamSynchronize(main.stream), "raw restore completion");
  outer_guard.dismiss();
  DecompressIntoTensorViewsResult result;
  if (metrics) {
    pl::populate_decompress_summary_metrics(
        report, req.report_opts, plan,
        common::wall_elapsed_ms(start, std::chrono::steady_clock::now()));
    describe_report(report, selected, req.scheduler_opts);
    result.report = std::move(report);
  }
  return result;
}
}  // namespace bftc::top::execution
