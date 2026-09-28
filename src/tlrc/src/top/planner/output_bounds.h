#pragma once
#include "common/common_internal.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "top/planner/backend_selection.h"
#include "top/planner/batch_memory_planner.h"
#include <unordered_map>
namespace tlrc::top::planner {
constexpr std::uint8_t kBoundSourceNone = 0;
constexpr std::uint8_t kBoundSourceLowLevel = 2;
struct CompressOutputBoundEstimate {
  std::vector<std::size_t> bytes;
  std::vector<std::size_t> intermediate_bytes;
  std::vector<std::uint8_t> sources;
};
inline CompressOutputBoundEstimate estimate_compress_output_bound_details(
    const std::vector<BatchMemoryTask>& tasks, const CodecOptions& opts,
    const SchedulerOptions& scheduler, cudaStream_t stream) {
  static_cast<void>(stream);
  nvcomp_codec::resolve_batched_codec_backend_checked(make_planner_batched_opts(opts, scheduler));
  CompressOutputBoundEstimate out;
  out.bytes.resize(tasks.size());
  out.intermediate_bytes.resize(tasks.size());
  out.sources.assign(tasks.size(), kBoundSourceNone);
  std::unordered_map<std::size_t, nvcomp_codec::low_level::TensorOutputBounds> cache;
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    const auto bytes = tasks[i].exp_logical_bytes;
    if (!bytes) continue;
    auto entry = cache.try_emplace(bytes);
    if (entry.second) entry.first->second = nvcomp_codec::low_level::tensor_output_bounds(opts, bytes);
    out.bytes[i] = entry.first->second.packed_bytes;
    out.intermediate_bytes[i] = entry.first->second.intermediate_bytes;
    out.sources[i] = kBoundSourceLowLevel;
  }
  return out;
}
inline std::string bound_source_mask_to_string(std::uint8_t mask) {
  if (mask == kBoundSourceNone) return "none";
  if (mask == kBoundSourceLowLevel) return "low_level";
  common::throw_invalid("unknown codec output bound source");
}
}
