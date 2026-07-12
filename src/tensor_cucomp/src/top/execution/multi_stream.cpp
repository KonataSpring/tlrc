#include "top/execution/multi_stream.h"

#include "top/planner/plan_internal.h"

#include <algorithm>
#include <numeric>

namespace tensor_cucomp::top::execution {
namespace {

std::size_t count_remaining_stream_batches(
    const std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>>& batches,
    const std::vector<std::size_t>& next_batch) {
  std::size_t remaining = 0;
  for (std::size_t s = 0; s < batches.size(); ++s) {
    if (next_batch[s] < batches[s].size()) {
      remaining += batches[s].size() - next_batch[s];
    }
  }
  return remaining;
}

std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>> schedule_stream_batches_by_round_budget(
    const std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>>& raw_batches,
    const top::planner::BatchMemoryPlanner& memory_planner,
    std::size_t byte_budget) {
  const std::size_t stream_count = raw_batches.size();
  std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>> scheduled(stream_count);
  std::vector<std::size_t> next_batch(stream_count, 0);
  byte_budget = std::max<std::size_t>(1, byte_budget);
  const std::size_t fixed_cost = top::planner::batch_memory_fixed_cost_bytes(memory_planner);
  const std::size_t long_lived_bytes =
      top::planner::estimate_compress_final_sm_payload_bytes(memory_planner);
  std::size_t retained_before_round = 0;
  std::vector<top::planner::BatchMemoryRetainedWorkspace>
      retained_workspace_by_stream(stream_count);

  while (count_remaining_stream_batches(raw_batches, next_batch) != 0) {
    std::vector<top::planner::BatchMemoryBatchEstimate> round(stream_count);
    std::vector<int> used_stream(stream_count, 0);
    std::size_t round_variable_cost = 0;
    std::size_t retained_workspace_before_round = 0;
    for (const auto& retained : retained_workspace_by_stream) {
      retained_workspace_before_round = common::checked_add(
          retained_workspace_before_round,
          top::planner::retained_workspace_total_bytes(retained),
          "multistream retained workspace by stream");
    }
    bool made_progress = false;

    while (true) {
      std::size_t best_stream = stream_count;
      std::size_t best_cost = 0;
      bool best_fits_budget = false;
      std::size_t selected_retained_workspace_before = 0;
      for (std::size_t s = 0; s < stream_count; ++s) {
        if (used_stream[s]) {
          selected_retained_workspace_before = common::checked_add(
              selected_retained_workspace_before,
              top::planner::retained_workspace_total_bytes(
                  retained_workspace_by_stream[s]),
              "multistream selected retained workspace bytes");
        }
      }

      for (std::size_t s = 0; s < stream_count; ++s) {
        if (used_stream[s] || next_batch[s] >= raw_batches[s].size()) {
          continue;
        }
        const std::size_t cost =
            top::planner::estimate_batch_decision_variable_bytes(
                raw_batches[s][next_batch[s]].breakdown,
                retained_workspace_by_stream[s]);
        const std::size_t selected_plus_candidate_workspace = common::checked_add(
            selected_retained_workspace_before,
            top::planner::retained_workspace_total_bytes(
                retained_workspace_by_stream[s]),
            "multistream selected+candidate retained workspace bytes");
        if (selected_plus_candidate_workspace > retained_workspace_before_round) {
          common::throw_invalid(
              "multistream retained workspace accounting invariant failed");
        }
        const std::size_t retained_workspace_other_streams =
            retained_workspace_before_round -
            selected_plus_candidate_workspace;
        const std::size_t round_context_with_current = common::checked_add(
            common::checked_add(
                common::checked_add(
                    common::checked_add(
                        fixed_cost,
                        long_lived_bytes,
                        "multistream round fixed+long-lived bytes"),
                    retained_before_round,
                    "multistream round retained output bytes"),
                retained_workspace_other_streams,
                "multistream round retained workspace bytes"),
            round_variable_cost,
            "multistream round retained+current variable bytes");
        const std::size_t round_cost_with_candidate = common::checked_add(
            round_context_with_current,
            cost,
            "multistream round candidate bytes");
        const bool fits_budget = round_cost_with_candidate <= byte_budget;
        if (!fits_budget && made_progress) {
          continue;
        }
        if (best_stream == stream_count ||
            (fits_budget && !best_fits_budget) ||
            (fits_budget == best_fits_budget &&
             ((fits_budget && cost > best_cost) ||
              (!fits_budget && cost < best_cost) ||
              (cost == best_cost && s < best_stream)))) {
          best_stream = s;
          best_cost = cost;
          best_fits_budget = fits_budget;
        }
      }

      if (best_stream == stream_count) {
        break;
      }

      round[best_stream] = raw_batches[best_stream][next_batch[best_stream]];
      used_stream[best_stream] = 1;
      next_batch[best_stream] += 1;
      round_variable_cost = common::checked_add(
          round_variable_cost,
          best_cost,
          "multistream round variable bytes");
      made_progress = true;
    }

    for (std::size_t s = 0; s < stream_count; ++s) {
      scheduled[s].push_back(round[s]);
    }
    for (std::size_t s = 0; s < stream_count; ++s) {
      if (!used_stream[s]) {
        continue;
      }
      retained_before_round = common::checked_add(
          retained_before_round,
          round[s].breakdown.retained_output_bytes,
          "multistream retained output after round");
      retained_workspace_by_stream[s] =
          top::planner::merge_retained_workspace(
          retained_workspace_by_stream[s],
          round[s].breakdown);
    }
  }

  return scheduled;
}

std::size_t max_stream_rounds(
    const std::vector<std::vector<top::planner::BatchMemoryBatchEstimate>>& batches) {
  std::size_t out = 0;
  for (const auto& stream_batches : batches) {
    out = std::max(out, stream_batches.size());
  }
  return out;
}

} // namespace

PerStreamBatchPlan build_per_stream_batches(
    const StreamTaskBuckets& task_buckets,
    const top::planner::BatchMemoryPlanner& memory_planner,
    const SchedulerOptions& scheduler_opts) {
  PerStreamBatchPlan plan;
  const std::size_t stream_count = task_buckets.buckets.size();
  plan.batches.resize(stream_count);

  const std::size_t global_budget = top::planner::resolve_auto_batch_byte_budget(scheduler_opts);
  plan.resolved_byte_budget = global_budget;
  const std::size_t per_stream_budget = global_budget;
  plan.batch_byte_budget = global_budget;
  for (std::size_t s = 0; s < stream_count; ++s) {
    const auto& bucket = task_buckets.buckets[s];
    plan.batches[s] = top::planner::build_byte_budget_batch_estimates(
        memory_planner,
        bucket,
        per_stream_budget);
  }

  plan.batches = schedule_stream_batches_by_round_budget(
      plan.batches,
      memory_planner,
      global_budget);
  plan.max_rounds = max_stream_rounds(plan.batches);
  return plan;
}

std::vector<common::ScopedEventPair> make_round_events(
    std::size_t stream_count,
    bool collect_metrics) {
  std::vector<common::ScopedEventPair> events;
  if (!collect_metrics) return events;

  events.reserve(stream_count);
  for (std::size_t s = 0; s < stream_count; ++s) {
    events.emplace_back();
  }
  return events;
}

StreamTaskBuckets assign_tasks_by_cost(
    const std::vector<std::size_t>& task_costs,
    std::size_t stream_count) {
  if (stream_count == 0) {
    common::throw_invalid("stream_count must be > 0");
  }

  StreamTaskBuckets out;
  out.buckets.resize(stream_count);

  std::vector<std::size_t> task_indices(task_costs.size());
  std::iota(task_indices.begin(), task_indices.end(), std::size_t{0});
  std::stable_sort(
      task_indices.begin(),
      task_indices.end(),
      [&](std::size_t a, std::size_t b) {
        if (task_costs[a] != task_costs[b]) {
          return task_costs[a] > task_costs[b];
        }
        return a < b;
      });

  std::vector<std::size_t> stream_costs(stream_count, 0);
  for (const std::size_t idx : task_indices) {
    std::size_t best_stream = 0;
    for (std::size_t s = 1; s < stream_count; ++s) {
      if (stream_costs[s] < stream_costs[best_stream] ||
          (stream_costs[s] == stream_costs[best_stream] &&
           out.buckets[s].size() < out.buckets[best_stream].size())) {
        best_stream = s;
      }
    }
    out.buckets[best_stream].push_back(idx);
    stream_costs[best_stream] = common::checked_add(
        stream_costs[best_stream],
        task_costs[idx],
        "stream bucket batch cost");
  }

  for (auto& bucket : out.buckets) {
    std::sort(bucket.begin(), bucket.end());
  }
  return out;
}

} // namespace tensor_cucomp::top::execution
