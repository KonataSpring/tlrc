#include "top/planner/execution_plan.h"

#include "common/common_internal.h"
#include "split_merge/capabilities.h"
#include "top/planner/representation.h"
#include "top/planner/split_compress_plan.h"
#include "top/planner/backend_selection.h"
#include "top/planner/input_staging_layout.h"
#include "nvcomp_codec/low_level/capabilities.h"

#include <algorithm>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <limits>
#include "nvcomp_codec/batched/output_compaction.h"
#include <tuple>

namespace tlrc::top::planner {
namespace {
int dma_engine_count(int device) {
  static std::mutex mutex;
  static std::map<int, int> counts;
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = counts.find(device);
  if (found != counts.end()) return found->second;
  cudaDeviceProp properties{};
  common::check_cuda(cudaGetDeviceProperties(&properties, device), "query DMA capabilities");
  counts.emplace(device, properties.asyncEngineCount);
  return properties.asyncEngineCount;
}
std::size_t resolve_auto_batch_byte_budget(const SchedulerOptions& scheduler,
                                           std::size_t& free_bytes, std::size_t& total_bytes) {
  common::check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "query execution budget");
  const long double scaled = static_cast<long double>(free_bytes) * scheduler.batch_memory_fraction;
  return std::max<std::size_t>(
      1, static_cast<std::size_t>(
             std::min(scaled, static_cast<long double>(std::numeric_limits<std::size_t>::max()))));
}
std::size_t add(std::size_t a, std::size_t b) {
  return common::checked_add(a, b, "execution plan memory");
}
BatchPlan make_batch(const ExecutionPlan& plan, std::size_t run_index,
                     const BatchMemoryBatchEstimate& range) {
  const auto& run = plan.runs.at(run_index);
  BatchPlan batch{run_index, range, {}};
  for (auto j = range.begin; j < range.end; ++j) {
    if (batch.groups.empty() || batch.groups.back() != run.jobs[j].tensor)
      batch.groups.push_back(run.jobs[j].tensor);
  }
  std::size_t output_bytes = 0;
  std::map<TensorPrecision, std::size_t> transform_counts;
  std::size_t max_transform_count = 0;
  for (auto group : batch.groups) {
    const auto& tensor_group = plan.groups[group];
    batch.staging_bytes = add(batch.staging_bytes, tensor_group.staging_bytes);
    output_bytes = add(output_bytes, tensor_group.output_staging_bytes);
    if (tensor_group.split && tensor_group.descriptor.layout.numel()) {
      auto& count = transform_counts[tensor_group.descriptor.precision];
      count = add(count, 1);
      max_transform_count = std::max(max_transform_count, count);
    }
  }
  // Dtype launches reuse one descriptor slab. Small launches pass their
  // descriptors as kernel arguments, so only the largest dtype group can
  // require a device allocation. Recompute after each admission slice.
  const auto transform_bytes =
      split_merge::batched_transform_descriptor_bytes(max_transform_count);
  auto& memory = batch.range.breakdown;
  if (run.planner.operation == BatchMemoryOperation::COMPRESS) {
    memory.split_phase_bytes = add(memory.exp_tmp_bytes, transform_bytes);
    memory.variable_bytes = std::max({memory.split_phase_bytes, memory.codec_phase_bytes,
                                      memory.pack_phase_bytes, memory.compact_phase_bytes});
    // Split descriptors are transient, even if a larger codec workspace hides
    // them under the absolute peak. A reused session still owns that workspace
    // while split runs, so its capacity cannot pay for descriptor allocations.
    memory.non_workspace_variable_bytes =
        std::max(memory.non_workspace_variable_bytes, memory.split_phase_bytes);
  } else {
    // No split during restore. Merge uploads may coexist with retained codec
    // workspace, so include their bound in the restore codec/merge phase.
    memory.split_phase_bytes = 0;
    memory.codec_phase_bytes = add(memory.codec_phase_bytes, transform_bytes);
    memory.variable_bytes = memory.codec_phase_bytes;
    memory.non_workspace_variable_bytes = add(memory.non_workspace_variable_bytes, transform_bytes);
  }
  // Staging is conservatively included in every batch phase; runtime releases
  // it after the last reader. Host inputs are no longer staged before planning.
  const auto staging = add(batch.staging_bytes, output_bytes);
  for (auto* phase : {&memory.split_phase_bytes, &memory.codec_phase_bytes,
                      &memory.pack_phase_bytes, &memory.compact_phase_bytes})
    if (*phase) *phase = add(*phase, staging);
  memory.variable_bytes = add(memory.variable_bytes, staging);
  memory.non_workspace_variable_bytes =
      add(memory.non_workspace_variable_bytes, staging);
  return batch;
}
}  // namespace



namespace {
const BatchMemoryEstimateBreakdown& range_estimate(const ExecutionPlan& plan,
    std::size_t run_index, std::size_t begin, std::size_t end) {
  const auto& run = plan.runs.at(run_index);
  const auto key = std::make_pair(begin, end);
  const auto found = run.range_estimates.find(key);
  if (found != run.range_estimates.end()) return found->second;
  auto estimate = estimate_batch_memory_breakdown(run.planner, run.indices, begin, end);
  ++plan.estimate_evaluations;
  return run.range_estimates.emplace(key, std::move(estimate)).first->second;
}
BatchPlan slice_batch(const ExecutionPlan& plan, const BatchPlan& batch,
                      std::size_t first_group, std::size_t end_group) {
  const auto& run = plan.runs.at(batch.run);
  const auto base = static_cast<std::size_t>(std::upper_bound(run.group_ends.begin(),
      run.group_ends.end(), batch.range.begin) - run.group_ends.begin());
  const auto start = first_group ? run.group_ends.at(base + first_group - 1) : batch.range.begin;
  const auto finish = end_group < batch.groups.size()
      ? run.group_ends.at(base + end_group - 1) : batch.range.end;
  auto out = make_batch(plan, batch.run, {start, finish,
      range_estimate(plan, batch.run, start, finish)});
  out.retry_depth = batch.retry_depth;
  return out;
}
BatchPlan coalesce_front(const ExecutionPlan& plan, PendingBatches& pending) {
  auto batch = pending.front();
  if (plan.one_group_per_batch || batch.retry_depth) return batch;
  std::size_t count = 1;
  while (count < pending.size() && pending[count].run == batch.run &&
         pending[count].range.begin == batch.range.end && !pending[count].retry_depth) {
    batch.range.end = pending[count].range.end;
    batch.groups.insert(batch.groups.end(), pending[count].groups.begin(), pending[count].groups.end());
    ++count;
  }
  if (count > 1) {
    batch = slice_batch(plan, batch, 0, batch.groups.size());
    while (count--) pending.pop_front();
    pending.push_front(batch);
  }
  return batch;
}
void retain_suffix(const ExecutionPlan& plan, PendingBatches& pending,
                   const BatchPlan& original, const BatchPlan& prefix) {
  pending.pop_front();
  if (prefix.groups.size() < original.groups.size())
    pending.push_front(slice_batch(plan, original, prefix.groups.size(), original.groups.size()));
}
}
std::vector<BatchPlan> bisect_batch(const ExecutionPlan& plan, const BatchPlan& batch) {
  if (batch.groups.size() < 2) return {};
  const auto middle = batch.groups.size() / 2;
  return {slice_batch(plan, batch, 0, middle),
          slice_batch(plan, batch, middle, batch.groups.size())};
}

void schedule_execution_rounds(ExecutionPlan& plan, BatchMemoryOperation operation) {
  const bool compress = is_compression_operation(operation);
  plan.rounds.clear();
  plan.execution_peak_bytes = 0;
  plan.lookahead_reserve_bytes = 0;
  std::vector<BatchMemoryRetainedWorkspace> workspace(plan.runs.size());
  PendingBatches pending(plan.batches.begin(), plan.batches.end());
  std::size_t retained = 0;
  std::size_t slot_capacity = 0;
  while (!pending.empty()) {
    ExecutionRound step;
    step.retained_before = retained;
    for (const auto& w : workspace)
      step.workspace_before = add(step.workspace_before, retained_workspace_total_bytes(w));
    const auto base = add(add(add(plan.raw_payload_bytes, retained), step.workspace_before), slot_capacity);
    // Static forecasts use bounds. Runtime repeats admission with actual retained
    // capacities and may greedily merge these forecast slices into larger batches.
    RuntimeMemorySnapshot state;
    state.live_owned_bytes = base;
    state.free_bytes = std::numeric_limits<std::size_t>::max();
    state.sessions = workspace;
    state.reusable_staging_bytes = slot_capacity;
    auto admitted = admit_batch(plan, pending, state);
    auto batch = std::move(admitted.batches.front());
    auto peak = add(base, admitted.additional_bytes);
    if (plan.prefetch && !plan.reuse_split_input && !pending.empty()) {
      const auto allowance = plan.budget > peak ? plan.budget - peak : 0;
      const auto reserved = std::min(batch.staging_bytes, allowance);
      plan.lookahead_reserve_bytes = std::max(plan.lookahead_reserve_bytes, reserved);
      peak = add(peak, reserved);
    }
    slot_capacity = std::max(slot_capacity, batch.staging_bytes);
    workspace[batch.run] = merge_retained_workspace(workspace[batch.run], batch.range.breakdown);
    if (compress) retained = add(retained, batch.range.breakdown.retained_output_bytes);
    step.retained_after = retained;
    for (const auto& w : workspace)
      step.workspace_after = add(step.workspace_after, retained_workspace_total_bytes(w));
    batch.estimated_total_bytes = step.peak_bytes = peak;
    step.batches.push_back(std::move(batch));
    plan.execution_peak_bytes = std::max(plan.execution_peak_bytes, peak);
    plan.rounds.push_back(std::move(step));
  }
  plan.retained_output_bound = retained;
  plan.assembly_peak_bytes =
      compress ? add(add(add(plan.raw_payload_bytes, retained),
                         plan.host_compressed_output ? 0 : plan.final_payload_bound),
                     plan.assembly_scratch_bytes) : 0;
}

ExecutionPlan make_execution_plan(const TlrPackageMeta& meta,
                                  const SchedulerOptions& scheduler, cudaStream_t stream,
                                  BatchMemoryOperation operation, bool metrics,
                                  const std::vector<std::size_t>& staging_bytes,
                                  const std::vector<std::uintptr_t>& direct_addresses,
                                  const std::vector<std::size_t>& output_staging_bytes,
                                  bool host_compressed_output,
                                  const std::vector<std::array<std::uintptr_t, 2>>& device_input_addresses) {
  ExecutionPlan plan;
  const bool compress = is_compression_operation(operation);
  if (meta.compression_mode == CompressionMode::NONE)
    common::throw_invalid("NONE must bypass codec planning");
  // Compression snapshots precede owned staging and output allocations. GPU
  // inputs are borrowed and already reflected in free_bytes, never charged twice.
  plan.budget = resolve_auto_batch_byte_budget(scheduler, plan.free_bytes, plan.total_bytes);
  const auto count = meta.tensors.size();
  if (!device_input_addresses.empty() && (compress || device_input_addresses.size() != count))
    common::throw_invalid("device restore input addresses do not match tensor groups");
  if (!staging_bytes.empty() && staging_bytes.size() != count)
    common::throw_invalid("input location count does not match tensor groups");
  const bool has_host_input = std::any_of(staging_bytes.begin(), staging_bytes.end(),
      [](std::size_t bytes) { return bytes != 0; });
  // Pure DEVICE work needs neither CPU input windows nor a DMA capability
  // decision. Reports can still request the actual host/device observations.
  if (has_host_input || metrics) {
    plan.host_memory = common::query_host_memory();
    int device = 0;
    common::check_cuda(cudaGetDevice(&device), "query planner device");
    plan.dma_async_engine_count = dma_engine_count(device);
  }
  if (has_host_input)
    plan.host_staging_budget = static_cast<std::size_t>(
        static_cast<long double>(plan.host_memory.available_bytes) * scheduler.pinned_memory_fraction);
  plan.one_group_per_batch = scheduler.execution_mode == ExecutionMode::SEQUENTIAL;
  plan.host_compressed_output = host_compressed_output;
  plan.reuse_split_input = compress && uses_split(meta.compression_mode);
  plan.prefetch = has_host_input && scheduler.execution_mode == ExecutionMode::MULTI_STREAM &&
                  scheduler.enable_input_prefetch && plan.dma_async_engine_count > 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& d = meta.tensors[i];
    TensorGroup group{d, uses_split(meta.compression_mode), {}};
    if (!staging_bytes.empty()) group.staging_bytes = staging_bytes[i];
    if (!output_staging_bytes.empty()) group.output_staging_bytes = output_staging_bytes.at(i);
    for (auto part : {PackagePayloadKind::EXP, PackagePayloadKind::SM}) {
      const bool exp = part == PackagePayloadKind::EXP;
      PartPlan field{
          i,
          part,
          exp ? d.exp_logical_bytes : d.sm_logical_bytes,
          exp ? d.exp_stored_bytes : d.sm_stored_bytes,
          compresses_part(meta.compression_mode, part) ? PartAction::CODEC : PartAction::COPY,
          exp ? d.exp_codec_data_type : DataType::CHAR};
      group.parts.push_back(field);
      if (compress && field.action == PartAction::COPY) {
        plan.raw_payload_bytes = add(plan.raw_payload_bytes, field.logical);
        auto& section = plan.final_section_bounds[exp ? 0 : 1];
        section = add(section, field.logical);
      }
    }
    plan.groups.push_back(std::move(group));
  }
  if (has_host_input) {
    plan.pinned_window_bytes = std::min(scheduler.input_staging_window_bytes,
                                       plan.host_staging_budget / 2);
    std::size_t total_input = 0;
    for (const auto bytes : staging_bytes) total_input = add(total_input, bytes);
    plan.pinned_window_bytes = std::min(plan.pinned_window_bytes, total_input);
    if (!plan.pinned_window_bytes) common::throw_runtime("insufficient CPU staging budget");
  }
  // One compute chain; runs differ only by effective codec configuration.
  using Key = std::tuple<BatchedCodecBackend, DataType>;
  std::map<Key, std::size_t> run_indices;
  for (std::size_t i = 0; i < count; ++i) {
    auto& group = plan.groups[i];
    for (auto& part : group.parts) {
      if (part.action != PartAction::CODEC || part.logical == 0) continue;
      const auto backend = part.part == PackagePayloadKind::EXP ? group.descriptor.exp_codec_backend
                                                                : group.descriptor.sm_codec_backend;
      const Key key{backend, part.input_type};
      auto entry = run_indices.emplace(key, plan.runs.size());
      if (entry.second) {
        CodecRun run;
        run.options.codec_opts = meta.codec_opts;
        run.options.codec_opts.data_type = part.input_type;
        run.options.backend = backend;
        run.options.workspace_reuse = scheduler.workspace_reuse;
        run.options.collect_scratch_metrics = metrics;
        run.options.aggregate_compressed_outputs = 1;
        const auto codec_operation = compress ? nvcomp_codec::CodecOperation::COMPRESS
                                             : nvcomp_codec::CodecOperation::DECOMPRESS;
        nvcomp_codec::validate_codec_chunk_size(run.options.codec_opts, codec_operation);
        const auto alignments = nvcomp_codec::codec_alignments(run.options.codec_opts, codec_operation);
        run.io_alignment = compress ? alignments.input : alignments.output;
        run.input_alignment = alignments.input;
        run.alignment = std::max<std::size_t>(alignof(std::max_align_t), run.io_alignment);
        if (backend == BatchedCodecBackend::LOW_LEVEL &&
            run.options.codec_opts.chunk_size % run.io_alignment != 0)
          common::throw_invalid("LOW_LEVEL chunk size must preserve codec input/output alignment");
        plan.runs.push_back(std::move(run));
      }
      part.alignment = plan.runs[entry.first->second].io_alignment;
      part.input_alignment = plan.runs[entry.first->second].input_alignment;
      if (!device_input_addresses.empty()) {
        const auto address = device_input_addresses[i][part.part == PackagePayloadKind::EXP ? 0 : 1];
        const auto alignment = part.input_alignment;
        part.stage_device_input = address && address % alignment != 0;
        if (part.stage_device_input) {
          if (kInputStagingAlignment % alignment)
            common::throw_invalid("device input arena cannot satisfy codec input alignment");
          group.staging_bytes = add(group.staging_bytes, input_staging_bytes(part.stored));
        }
      }
      plan.runs[entry.first->second].jobs.push_back(part);
    }
  }
  for (std::size_t ri = 0; ri < plan.runs.size(); ++ri) {
    auto& run = plan.runs[ri];
    std::vector<BatchMemoryTask> tasks;
    for (std::size_t j = 0; j < run.jobs.size(); ++j) {
      const auto& job = run.jobs[j];
      const bool arena = plan.groups[job.tensor].split || direct_addresses.empty() ||
          direct_addresses.at(job.tensor) % run.io_alignment != 0 ||
          ((plan.groups[job.tensor].staging_bytes || plan.groups[job.tensor].output_staging_bytes) &&
           run.io_alignment > 256);
      tasks.push_back({job.logical, 0, job.stored, arena});
      if (j + 1 == run.jobs.size() || job.tensor != run.jobs[j + 1].tensor)
        run.group_ends.push_back(j + 1);
    }
    auto memory_scheduler = scheduler;
    memory_scheduler.batched_codec_backend = run.options.backend;
    // Every group batch uses the same aggregate codec facade and arena model.
    memory_scheduler.execution_mode = ExecutionMode::MULTI_STREAM;
    run.planner = make_batch_memory_planner(
        operation, tasks,
        run.options.codec_opts, memory_scheduler, stream);
    run.planner.arena_alignment = run.alignment;
    run.indices.resize(tasks.size());
    std::iota(run.indices.begin(), run.indices.end(), 0);
    prepare_batch_memory_index(run.planner, run.indices);
    if (plan.one_group_per_batch) {
      std::size_t start = 0;
      for (auto end : run.group_ends) {
        plan.batches.push_back(make_batch(plan, ri, {start, end,
            range_estimate(plan, ri, start, end)}));
        start = end;
      }
    } else if (!run.jobs.empty()) {
      plan.batches.push_back(make_batch(plan, ri, {0, run.jobs.size(),
          range_estimate(plan, ri, 0, run.jobs.size())}));
    }
    if (compress) {
      for (std::size_t j = 0; j < run.jobs.size(); ++j) {
        const auto bound = add(run.planner.compress_output_bound_bytes[j], 7);
        plan.final_payload_bound = add(plan.final_payload_bound, bound);
        const bool exp = run.jobs[j].part == PackagePayloadKind::EXP;
        auto& section = plan.final_section_bounds[exp ? 0 : 1];
        section = add(section, bound);
        if (exp) plan.retained_exp_output_bound = add(plan.retained_exp_output_bound, bound);
      }
    }
  }
  if (compress && !host_compressed_output) {
    std::size_t part_counts[2] = {0, 0};
    for (const auto& run : plan.runs)
      for (const auto& job : run.jobs) ++part_counts[job.part == PackagePayloadKind::EXP ? 0 : 1];
    for (auto count : part_counts)
      if (count > 1)
        plan.assembly_scratch_bytes =
            add(plan.assembly_scratch_bytes,
                nvcomp_codec::batched::batch_compaction_device_workspace_bytes(count));
  }
  schedule_execution_rounds(plan, operation);
  return plan;
}

InternalSplitCompressPlan make_tensor_plan(const EncodeRequest& req, bool metrics) {
  auto plan = make_split_compress_plan(req.tensors, req.compression_mode, metrics);
  if (!uses_split(req.compression_mode)) {
    for (std::size_t i = 0; i < req.tensors.size(); ++i) {
      const auto& input = req.tensors[i];
      plan.tasks[i].exp_logical_bytes =
          raw_part_bytes(input.precision, input.layout, input.storage_byte_size);
      plan.tasks[i].sm_logical_bytes = 0;
    }
  }
  return plan;
}
}  // namespace tlrc::top::planner

namespace tlrc::top::planner {
PendingBatches pending_batches(const ExecutionPlan& plan) {
  // Consume the already refined plan, not its unrefined candidates; otherwise
  // execution repeats the same binary splits performed by static planning.
  if (plan.rounds.empty()) return PendingBatches(plan.batches.begin(), plan.batches.end());
  PendingBatches pending;
  for (const auto& step : plan.rounds)
    for (const auto& batch : step.batches) pending.push_back(batch);
  return pending;
}
bool has_pending_batches(const PendingBatches& pending) { return !pending.empty(); }
std::size_t batch_allocation_reservation(const BatchPlan& batch,
                                         const BatchMemoryRetainedWorkspace& current) {
  const auto& m = batch.range.breakdown;
  if (!m.retained_workspace_bytes) return m.variable_bytes;
  const auto& required = m.retained_workspace;
  // Growing a buffer can allocate a replacement before releasing the old one.
  // Reserve the whole replacement, not just the capacity difference.
  const auto growth = [](auto need, auto capacity) { return need > capacity ? need : 0; };
  auto result = m.non_workspace_variable_bytes;
  for (auto bytes : {growth(required.codec_bytes, current.codec_bytes),
                     growth(required.aux_bytes, current.aux_bytes),
                     growth(required.intermediate_bytes, current.intermediate_bytes),
                     growth(required.pack_tensor_bytes, current.pack_tensor_bytes),
                     growth(required.pack_subchunk_bytes, current.pack_subchunk_bytes),
                     growth(required.compaction_bytes, current.compaction_bytes),
                     growth(required.bound_output_bytes, current.bound_output_bytes)})
    result = common::checked_add(result, bytes, "round allocation reservation");
  return result;
}
BatchAdmission admit_batch(const ExecutionPlan& plan, PendingBatches& pending,
                            const RuntimeMemorySnapshot& state, std::size_t staged_credit) {
  BatchAdmission admission;
  if (pending.empty()) return admission;
  const auto original = staged_credit ? pending.front() : coalesce_front(plan, pending);
  const auto soft = plan.budget > state.live_owned_bytes ? plan.budget - state.live_owned_bytes : 0;
  const auto target = std::min(soft, state.free_bytes);
  const auto required = [&](const BatchPlan& batch) {
    const auto full = batch_allocation_reservation(batch, state.sessions.at(batch.run));
    const auto capacity = std::max(staged_credit, state.reusable_staging_bytes);
    // A larger replacement needs its full capacity; only an existing fitting
    // slot can pay for staging. Growth happens after draining its old readers.
    return full - (batch.staging_bytes <= capacity ? batch.staging_bytes : 0);
  };
  const auto fits = [&](const BatchPlan& batch) {
    const auto need = required(batch);
    // First admit useful compute. A second DIRECT/restore slot is opportunistic,
    // never a reason to reduce the current batch solely to reserve lookahead.
    const auto capacity = std::max(staged_credit, state.reusable_staging_bytes);
    if (capacity && batch.staging_bytes > capacity && batch.groups.size() > 1) return false;
    return need <= target;
  };
  auto chosen = original;
  if (!fits(chosen) && chosen.groups.size() > 1) {
    chosen = slice_batch(plan, original, 0, 1);
    // Positive per-group costs make larger prefixes impossible when even the
    // minimum does not fit. Avoid logarithmic searches for every forced singleton.
    if (fits(chosen)) {
      std::size_t low = 2, high = original.groups.size() - 1;
      while (low <= high) {
        const auto middle = low + (high - low) / 2;
        auto candidate = slice_batch(plan, original, 0, middle);
        if (fits(candidate)) {
          chosen = std::move(candidate);
          low = middle + 1;
        } else {
          high = middle - 1;
        }
      }
    }
    ++admission.split_count;
  }
  admission.minimum_required_bytes = required(chosen);
  if (admission.minimum_required_bytes <= state.free_bytes) {
    admission.additional_bytes = admission.minimum_required_bytes;
    admission.batches.push_back(chosen);
    retain_suffix(plan, pending, original, chosen);
  }
  return admission;
}
std::size_t assembly_allocation_reservation(std::size_t final_bytes, std::size_t scratch_bytes) {
  return common::checked_add(final_bytes, scratch_bytes, "assembly allocation reservation");
}
std::size_t reusable_capacity_limit(std::size_t required, std::size_t surplus) {
  // floor(1.5 * required), using integer arithmetic without overflowing.
  const auto extra = std::min({required / 2, surplus,
                               std::numeric_limits<std::size_t>::max() - required});
  return required + extra;
}

std::size_t reuse_surplus_budget(std::size_t budget, std::size_t live, std::size_t reserved) {
  const auto remaining = budget > live ? budget - live : 0;
  return remaining > reserved ? remaining - reserved : 0;
}

namespace {
struct PrefetchBudget {
  RuntimeMemorySnapshot future;
  std::size_t current_capacity = 0;
  std::size_t next_capacity = 0;
  std::size_t persistent_growth = 0;
};
PrefetchBudget prefetch_budget(const ExecutionPlan& plan, const RuntimeMemorySnapshot& state,
                              const BatchPlan& current, std::size_t resident_capacity) {
  PrefetchBudget out;
  out.future = state;
  const auto before = retained_workspace_total_bytes(out.future.sessions.at(current.run));
  out.future.sessions[current.run] = merge_retained_workspace(out.future.sessions[current.run], current.range.breakdown);
  const auto growth = retained_workspace_total_bytes(out.future.sessions[current.run]) - before;
  const auto retained = plan.runs[current.run].planner.operation == BatchMemoryOperation::COMPRESS
                            ? current.range.breakdown.retained_output_bytes : 0;
  out.current_capacity = std::max({current.staging_bytes, resident_capacity, state.reusable_staging_bytes});
  out.next_capacity = plan.reuse_split_input ? out.current_capacity
      : (resident_capacity ? state.reusable_staging_bytes : state.spare_staging_bytes);
  const auto current_new = current.staging_bytes <= std::max(resident_capacity, state.reusable_staging_bytes)
                               ? 0 : current.staging_bytes;
  out.persistent_growth = add(add(current_new, growth), retained);
  out.future.live_owned_bytes = add(state.live_owned_bytes, out.persistent_growth);
  out.future.free_bytes = state.free_bytes > out.persistent_growth ? state.free_bytes - out.persistent_growth : 0;
  return out;
}
std::size_t prefetch_upload_reservation(const PrefetchBudget& budget, const BatchPlan& next) {
  return next.staging_bytes <= budget.next_capacity ? 0 : next.staging_bytes;
}
std::size_t prefetch_compute_reservation(const PrefetchBudget& budget, const BatchPlan& next) {
  return add(batch_allocation_reservation(next, budget.future.sessions.at(next.run)) - next.staging_bytes,
             prefetch_upload_reservation(budget, next));
}
}  // namespace

std::size_t round_reuse_surplus(const ExecutionPlan& plan, const RuntimeMemorySnapshot& state,
                              const BatchAdmission& admission, std::size_t resident_capacity,
                              const BatchPlan* prefetched) {
  if (admission.batches.empty()) return 0;
  auto surplus = reuse_surplus_budget(plan.budget, state.live_owned_bytes, admission.additional_bytes);
  if (!prefetched) return surplus;
  const auto budget = prefetch_budget(plan, state, admission.batches.front(), resident_capacity);
  const auto extra = prefetch_upload_reservation(budget, *prefetched);
  surplus = surplus > extra ? surplus - extra : 0;
  // Even temporary surplus is conservatively retained across the forecast:
  // do not consume the next admitted batch's transform/workspace budget.
  return std::min(surplus, reuse_surplus_budget(plan.budget, budget.future.live_owned_bytes,
                                               prefetch_compute_reservation(budget, *prefetched)));
}
}  // namespace tlrc::top::planner

namespace tlrc::top::planner {
bool prepare_prefetch(const ExecutionPlan& plan, PendingBatches& pending,
                      const RuntimeMemorySnapshot& state, const BatchPlan& current,
                      std::size_t current_reservation, std::size_t resident_capacity) {
  if (!plan.prefetch || pending.empty()) return false;
  auto original = coalesce_front(plan, pending);
  const auto budget = prefetch_budget(plan, state, current, resident_capacity);
  const auto& future = budget.future;
  // Persistent slots are not freed after split. Reuse is a capacity credit,
  // not an increase in cudaMemGetInfo's free bytes.
  const auto fits = [&](const BatchPlan& batch) {
    if (!batch.staging_bytes) return false;
    if (plan.reuse_split_input && batch.staging_bytes > budget.current_capacity) return false;
    const auto extra = prefetch_upload_reservation(budget, batch);
    const auto soft = plan.budget > state.live_owned_bytes ? plan.budget - state.live_owned_bytes : 0;
    const auto available = std::min(soft, state.free_bytes);
    if (current_reservation > available || extra > available - current_reservation) return false;
    // Its upload allocation is charged separately; executing a resident next
    // batch must still leave enough room for transforms/codec/retained outputs.
    const auto next = prefetch_compute_reservation(budget, batch);
    return next <= std::min(future.free_bytes, plan.budget > future.live_owned_bytes
                                               ? plan.budget - future.live_owned_bytes : 0);
  };
  auto chosen = original;
  if (!fits(chosen)) {
    if (original.groups.size() == 1) return false;
    chosen = slice_batch(plan, original, 0, 1);
    if (!fits(chosen)) return false;
    std::size_t low = 2, high = original.groups.size() - 1;
    while (low <= high) {
      const auto middle = low + (high - low) / 2;
      auto candidate = slice_batch(plan, original, 0, middle);
      if (fits(candidate)) {
        chosen = std::move(candidate);
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
  }
  retain_suffix(plan, pending, original, chosen);
  pending.push_front(std::move(chosen));
  return true;
}
}
