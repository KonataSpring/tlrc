#include "top/planner/split_compress_plan.h"

#include "common/memory.h"
#include "tlrc/split_merge.h"
#include "top/planner/representation.h"

#include <chrono>
#include <utility>

namespace tlrc::top::planner {

InternalSplitCompressPlan make_split_compress_plan(
    const std::vector<TensorInputView>& tensors,
    CompressionMode mode,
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

    validate_tensor_compression_mode(mode, view.precision);
    if (uses_split(mode)) {
      const auto enc = split_encoding_for_precision(view.precision);
      const auto numel = view.layout.numel();
      task.exp_logical_bytes = enc.exp_bytes(numel);
      task.sm_logical_bytes = enc.sm_bytes(numel);
    }

    plan.tasks.push_back(std::move(task));
  }

  if (collect_metrics) {
    const auto t1 = std::chrono::steady_clock::now();
    plan.plan_ms = common::wall_elapsed_ms(t0, t1);
  }
  return plan;
}

} // namespace tlrc::top::planner

namespace tlrc::top::planner {
std::size_t total_storage_bytes(const std::vector<TensorInputView>& tensors) {
  std::size_t total = 0;
  for (const auto& tensor : tensors) {
    total = common::checked_add(
        total,
        tensor.storage_byte_size,
        "aggregate tensor input storage bytes");
  }
  return total;
}

}
