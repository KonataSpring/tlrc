#include "top/planner/execution_plan.h"

#include "common/common_internal.h"
#include "split_merge/capabilities.h"
#include "top/planner/representation.h"
#include "top/planner/split_compress_plan.h"
#include "top/planner/backend_selection.h"
#include "nvcomp_codec/low_level/capabilities.h"

#include <algorithm>
#include <deque>
#include <map>
#include <numeric>
#include <limits>
#include "nvcomp_codec/high_level/batch_output_compaction.h"
#include <tuple>

namespace bftc::top::planner {
namespace {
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
  BatchPlan batch{run_index, run.worker, range, {}};
  for (auto j = range.begin; j < range.end; ++j) {
    if (batch.groups.empty() || batch.groups.back() != run.jobs[j].tensor)
      batch.groups.push_back(run.jobs[j].tensor);
  }
  std::size_t transform_bytes = 0;
  for (auto group : batch.groups) {
    if (batch.groups.size() > 1 && plan.groups[group].split)
      transform_bytes = add(transform_bytes, split_merge::batched_transform_workspace_bound(
                                                 plan.groups[group].descriptor.layout.numel()));
  }
  auto& memory = batch.range.breakdown;
  const auto before = memory.variable_bytes;
  if (run.planner.operation == BatchMemoryOperation::COMPRESS) {
    memory.split_phase_bytes = add(memory.exp_tmp_bytes, transform_bytes);
    memory.variable_bytes = std::max({memory.split_phase_bytes, memory.codec_phase_bytes,
                                      memory.pack_phase_bytes, memory.compact_phase_bytes});
  } else {
    // No split during restore. Merge uploads may coexist with retained codec
    // workspace, so include their bound in the restore codec/merge phase.
    memory.split_phase_bytes = 0;
    memory.codec_phase_bytes = add(memory.codec_phase_bytes, transform_bytes);
    memory.variable_bytes = memory.codec_phase_bytes;
  }
  memory.non_workspace_variable_bytes =
      add(memory.non_workspace_variable_bytes, memory.variable_bytes - before);
  return batch;
}
}  // namespace

std::vector<std::size_t> assign_group_workers(const std::vector<std::size_t>& costs,
                                              std::size_t workers) {
  if (workers == 0) common::throw_invalid("execution plan requires a worker");
  std::vector<std::size_t> order(costs.size()), assigned(costs.size()), loads(workers);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return costs[a] > costs[b]; });
  for (auto group : order) {
    const auto worker =
        static_cast<std::size_t>(std::min_element(loads.begin(), loads.end()) - loads.begin());
    assigned[group] = worker;
    loads[worker] = add(loads[worker], costs[group]);
  }
  return assigned;
}

std::vector<BatchPlan> bisect_batch(const ExecutionPlan& plan, const BatchPlan& batch) {
  if (batch.groups.size() < 2) return {};
  const auto& run = plan.runs.at(batch.run);
  const auto middle_group = batch.groups[batch.groups.size() / 2];
  auto middle = batch.range.begin;
  while (middle < batch.range.end && run.jobs[middle].tensor != middle_group) ++middle;
  if (middle == batch.range.begin || middle == batch.range.end)
    common::throw_invalid("invalid complete-group batch boundary");
  std::vector<BatchPlan> halves;
  for (auto limits :
       {std::make_pair(batch.range.begin, middle), std::make_pair(middle, batch.range.end)}) {
    BatchMemoryBatchEstimate range{
        limits.first, limits.second,
        estimate_batch_memory_breakdown(run.planner, run.indices, limits.first, limits.second)};
    halves.push_back(make_batch(plan, batch.run, range));
  }
  return halves;
}

void schedule_execution_rounds(ExecutionPlan& plan, bool compress) {
  plan.rounds.clear();
  plan.execution_peak_bytes = 0;
  std::vector<std::deque<BatchPlan>> queues(plan.workers);
  for (const auto& batch : plan.batches) queues.at(batch.worker).push_back(batch);
  // A worker can retain sessions for multiple DIRECT input types. Track their
  // workspaces separately, rather than taking one maximum across the worker.
  std::vector<BatchMemoryRetainedWorkspace> workspace(plan.runs.size());
  std::size_t retained = 0;
  for (;;) {
    bool pending = false;
    ExecutionRound round;
    round.retained_before = retained;
    for (const auto& w : workspace)
      round.workspace_before = add(round.workspace_before, retained_workspace_total_bytes(w));
    auto peak = add(add(plan.raw_payload_bytes, retained), round.workspace_before);
    for (std::size_t worker = 0; worker < queues.size(); ++worker) {
      auto& queue = queues[worker];
      if (queue.empty()) continue;
      pending = true;
      for (;;) {
        const auto& candidate = queue.front();
        const auto& before = workspace[candidate.run];
        const auto active =
            estimate_batch_decision_variable_bytes(candidate.range.breakdown, before);
        const auto delta = active - retained_workspace_total_bytes(before);
        const auto proposed = add(peak, delta);
        if (proposed <= plan.budget) {
          peak = proposed;
          round.batches.push_back(candidate);
          queue.pop_front();
          break;
        }
        // A batch which cannot fit even on its own is reduced only at complete
        // tensor boundaries. A single oversized group must still make progress.
        const auto alone =
            add(add(add(plan.raw_payload_bytes, retained), round.workspace_before), delta);
        if (alone > plan.budget && candidate.groups.size() > 1) {
          auto halves = bisect_batch(plan, candidate);
          queue.pop_front();
          queue.push_front(std::move(halves[1]));
          queue.push_front(std::move(halves[0]));
          continue;
        }
        break;
      }
    }
    if (!pending) break;
    if (round.batches.empty()) {
      // Deterministic isolated progress for an indivisible oversized group.
      std::size_t chosen = queues.size(), smallest = ~std::size_t{0};
      for (std::size_t w = 0; w < queues.size(); ++w) {
        if (queues[w].empty()) continue;
        const auto& b = queues[w].front();
        const auto active =
            estimate_batch_decision_variable_bytes(b.range.breakdown, workspace[b.run]);
        const auto delta = active - retained_workspace_total_bytes(workspace[b.run]);
        if (chosen == queues.size() || delta < smallest) {
          chosen = w;
          smallest = delta;
        }
      }
      peak = add(peak, smallest);
      round.batches.push_back(queues[chosen].front());
      queues[chosen].pop_front();
    }
    for (const auto& batch : round.batches) {
      workspace[batch.run] = merge_retained_workspace(workspace[batch.run], batch.range.breakdown);
      if (compress) retained = add(retained, batch.range.breakdown.retained_output_bytes);
    }
    round.retained_after = retained;
    for (const auto& w : workspace)
      round.workspace_after = add(round.workspace_after, retained_workspace_total_bytes(w));
    for (auto& batch : round.batches) batch.estimated_total_bytes = peak;
    round.peak_bytes = peak;
    plan.execution_peak_bytes = std::max(plan.execution_peak_bytes, peak);
    plan.rounds.push_back(std::move(round));
  }
  std::size_t final_workspace = 0;
  for (const auto& w : workspace)
    final_workspace = add(final_workspace, retained_workspace_total_bytes(w));
  plan.retained_output_bound = retained;
  plan.assembly_peak_bytes =
      compress ? add(add(add(add(plan.raw_payload_bytes, retained), plan.final_payload_bound),
                         plan.assembly_scratch_bytes),
                     final_workspace)
               : 0;
}

ExecutionPlan make_execution_plan(const CompressionPackageMeta& meta,
                                  const SchedulerOptions& scheduler, cudaStream_t stream,
                                  bool compress, bool metrics) {
  ExecutionPlan plan;
  if (meta.compression_mode == CompressionMode::NONE)
    common::throw_invalid("NONE must bypass codec planning");
  // Snapshot before planner queries or output allocations, after caller staging.
  plan.budget = resolve_auto_batch_byte_budget(scheduler, plan.free_bytes, plan.total_bytes);
  const auto count = meta.tensors.size();
  plan.workers = scheduler.execution_mode == ExecutionMode::MULTI_STREAM && count
                     ? std::max<std::size_t>(
                           1, std::min<std::size_t>(count, scheduler.max_concurrent_streams
                                                               ? scheduler.max_concurrent_streams
                                                               : 4))
                     : 1;
  std::vector<std::size_t> costs;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& d = meta.tensors[i];
    TensorGroup group{d, uses_split(meta.compression_mode), {}, 0, 0};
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
      group.cost = add(group.cost, add(field.logical, compress ? field.logical : field.stored));
      if (compress && field.action == PartAction::COPY) {
        plan.raw_payload_bytes = add(plan.raw_payload_bytes, field.logical);
        auto& section = plan.final_section_bounds[exp ? 0 : 1];
        section = add(section, field.logical);
      }
    }
    costs.push_back(group.cost);
    plan.groups.push_back(std::move(group));
  }
  const auto assignments = assign_group_workers(costs, plan.workers);
  // All effective codec settings other than dtype/backend are immutable at the
  // package level. Including those two and worker therefore fully keys a run.
  using Key = std::tuple<std::size_t, BatchedCodecBackend, DataType>;
  std::map<Key, std::size_t> run_indices;
  for (std::size_t i = 0; i < count; ++i) {
    auto& group = plan.groups[i];
    group.worker = assignments[i];
    for (auto& part : group.parts) {
      if (part.action != PartAction::CODEC || part.logical == 0) continue;
      const auto backend = part.part == PackagePayloadKind::EXP ? group.descriptor.exp_codec_backend
                                                                : group.descriptor.sm_codec_backend;
      const Key key{group.worker, backend, part.input_type};
      auto entry = run_indices.emplace(key, plan.runs.size());
      if (entry.second) {
        CodecRun run;
        run.worker = group.worker;
        run.options.codec_opts = meta.codec_opts;
        run.options.codec_opts.data_type = part.input_type;
        run.options.backend = backend;
        run.options.workspace_reuse = scheduler.workspace_reuse;
        run.options.collect_scratch_metrics = metrics;
        run.options.aggregate_compressed_outputs = 1;
        run.io_alignment = nvcomp_codec::codec_io_alignment(run.options.codec_opts, compress);
        run.alignment = std::max<std::size_t>(alignof(std::max_align_t), run.io_alignment);
        if (backend == BatchedCodecBackend::LOW_LEVEL &&
            run.options.codec_opts.chunk_size % run.io_alignment != 0)
          common::throw_invalid("LOW_LEVEL chunk size must preserve codec input/output alignment");
        plan.runs.push_back(std::move(run));
      }
      part.alignment = plan.runs[entry.first->second].io_alignment;
      plan.runs[entry.first->second].jobs.push_back(part);
    }
  }
  for (std::size_t ri = 0; ri < plan.runs.size(); ++ri) {
    auto& run = plan.runs[ri];
    std::vector<BatchMemoryTask> tasks;
    for (std::size_t j = 0; j < run.jobs.size(); ++j) {
      const auto& job = run.jobs[j];
      tasks.push_back({job.logical, 0, job.stored});
      if (j + 1 == run.jobs.size() || job.tensor != run.jobs[j + 1].tensor)
        run.group_ends.push_back(j + 1);
    }
    auto memory_scheduler = scheduler;
    memory_scheduler.batched_codec_backend = run.options.backend;
    // Every group batch uses the same aggregate codec facade and arena model.
    memory_scheduler.execution_mode = ExecutionMode::SINGLE_STREAM;
    run.planner = make_batch_memory_planner(
        compress ? BatchMemoryOperation::COMPRESS : BatchMemoryOperation::DECOMPRESS, tasks,
        run.options.codec_opts, memory_scheduler, stream);
    run.planner.arena_alignment = run.alignment;
    run.indices.resize(tasks.size());
    std::iota(run.indices.begin(), run.indices.end(), 0);
    const auto available =
        plan.budget > plan.raw_payload_bytes ? plan.budget - plan.raw_payload_bytes : 1;
    for (const auto& range :
         build_byte_budget_batch_estimates(run.planner, run.indices, available, run.group_ends,
                                           scheduler.execution_mode == ExecutionMode::SEQUENTIAL))
      plan.batches.push_back(make_batch(plan, ri, range));
    if (compress) {
      for (std::size_t j = 0; j < run.jobs.size(); ++j) {
        const auto bound = add(run.planner.compress_output_bound_bytes[j], 7);
        plan.final_payload_bound = add(plan.final_payload_bound, bound);
        const bool exp = run.jobs[j].part == PackagePayloadKind::EXP;
        auto& section = plan.final_section_bounds[exp ? 0 : 1];
        section = add(section, bound);
        if (exp) plan.retained_exp_output_bound = add(plan.retained_exp_output_bound, bound);
      }
      // Two pointer tables, lengths and offsets in the existing gather workspace.
      plan.assembly_scratch_bytes =
          add(plan.assembly_scratch_bytes,
              nvcomp_codec::high_level::high_level_batch_compaction_device_workspace_bytes(
                  tasks.size()));
    }
  }
  schedule_execution_rounds(plan, compress);
  return plan;
}

InternalSplitCompressPlan make_tensor_plan(const CompressTensorViewsRequest& req, bool metrics) {
  auto plan = make_split_compress_plan(req.tensors, metrics);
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
}  // namespace bftc::top::planner
