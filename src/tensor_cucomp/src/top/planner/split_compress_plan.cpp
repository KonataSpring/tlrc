#include "top/planner/split_compress_plan.h"

#include "common/memory.h"
#include "tensor_split_merge_codec.h"

#include <chrono>
#include <utility>

namespace tensor_cucomp::top::planner {

InternalSplitCompressPlan make_split_compress_plan(
    const std::vector<TensorInputView>& tensors,
    bool collect_metrics) {
  const auto t0 = collect_metrics
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
  InternalSplitCompressPlan plan;
  plan.tasks.reserve(tensors.size());

  for (const auto& view : tensors) {
    TensorTask task;
    task.info.name = view.name;
    task.info.tensor_index = view.tensor_index;
    task.info.layer_name = view.layer_name;
    task.info.precision = view.precision;
    task.info.layout = view.layout;
    task.info.storage_byte_offset = 0;
    task.info.storage_byte_size = view.storage_byte_size;
    task.packed_input_base =
        (view.layout.numel() == 0) ? nullptr : static_cast<const uint8_t*>(view.ptr);

    const auto enc = split_encoding_for_precision(view.precision);
    task.exp_logical_bytes = common::checked_mul(
        view.layout.numel(),
        enc.exp_bytes_per_elem,
        "task exp logical bytes");
    task.sm_logical_bytes = common::checked_mul(
        view.layout.numel(),
        enc.sm_bytes_per_elem,
        "task sm logical bytes");

    plan.tasks.push_back(std::move(task));
  }

  if (collect_metrics) {
    const auto t1 = std::chrono::steady_clock::now();
    plan.plan_ms = common::wall_elapsed_ms(t0, t1);
  }
  return plan;
}

} // namespace tensor_cucomp::top::planner
