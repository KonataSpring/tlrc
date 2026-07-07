#pragma once

#include "common/common_internal.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "top/planner/backend_selection.h"
#include "top/planner/batch_memory_planner.h"
#include "top/planner/planner_cache.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace tensor_cucomp::top::planner {

constexpr std::uint8_t kBoundSourceNone = 0;
constexpr std::uint8_t kBoundSourceHighLevelConfig = 1u << 0;
constexpr std::uint8_t kBoundSourceLowLevel = 1u << 1;

struct CompressOutputBoundEstimate {
  std::vector<std::size_t> bytes;
  std::vector<std::uint8_t> sources;
};

inline std::mutex& high_level_bound_cache_mutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::unordered_map<std::string, std::size_t>& high_level_bound_cache() {
  static std::unordered_map<std::string, std::size_t> cache;
  return cache;
}

inline std::size_t low_level_output_bound_bytes(
    const CodecOptions& opts,
    std::size_t bytes) {
  if (bytes == 0) {
    return 0;
  }
  return nvcomp_codec::low_level_packed_tensor_bound_bytes(opts, bytes);
}

inline std::vector<std::size_t> configure_output_bounds_with_manager(
    const std::vector<BatchMemoryTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    cudaStream_t stream) {
  std::vector<std::size_t> bounds(tasks.size(), 0);
  constexpr std::size_t kNoUniqueIndex = static_cast<std::size_t>(-1);
  std::vector<std::size_t> unique_sizes;
  std::vector<std::size_t> task_unique_indices(tasks.size(), kNoUniqueIndex);
  std::unordered_map<std::size_t, std::size_t> unique_index_by_size;
  unique_sizes.reserve(tasks.size());
  unique_index_by_size.reserve(tasks.size());
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    if (tasks[i].exp_logical_bytes == 0) continue;
    const std::size_t bytes = tasks[i].exp_logical_bytes;
    const auto inserted = unique_index_by_size.emplace(bytes, unique_sizes.size());
    if (inserted.second) {
      unique_sizes.push_back(bytes);
    }
    task_unique_indices[i] = inserted.first->second;
  }
  if (unique_sizes.empty()) return bounds;

  std::vector<std::size_t> unique_bounds(unique_sizes.size(), 0);
  std::vector<std::size_t> miss_sizes;
  std::vector<std::size_t> miss_unique_indices;
  miss_sizes.reserve(unique_sizes.size());
  miss_unique_indices.reserve(unique_sizes.size());

  {
    std::lock_guard<std::mutex> lock(high_level_bound_cache_mutex());
    auto& cache = high_level_bound_cache();
    for (std::size_t local = 0; local < unique_sizes.size(); ++local) {
      const std::string key = make_planner_high_level_bound_cache_key(codec_opts, unique_sizes[local]);
      const auto found = cache.find(key);
      if (found != cache.end()) {
        unique_bounds[local] = found->second;
      } else {
        miss_sizes.push_back(unique_sizes[local]);
        miss_unique_indices.push_back(local);
      }
    }
  }

  try {
    if (!miss_sizes.empty()) {
      const nvcomp_codec::BatchedCodecOptions batched_opts =
          make_planner_batched_opts(codec_opts, scheduler_opts);
      auto manager = nvcomp_codec::make_high_level_manager_for_batched_codec(
          batched_opts,
          stream);
      const auto configs = manager->configure_compression(miss_sizes);
      if (configs.size() != miss_sizes.size()) {
        return {};
      }
      std::lock_guard<std::mutex> lock(high_level_bound_cache_mutex());
      auto& cache = high_level_bound_cache();
      constexpr std::size_t kMaxCacheEntries = 8192;
      if (cache.size() > kMaxCacheEntries) {
        cache.clear();
      }
      for (std::size_t local = 0; local < configs.size(); ++local) {
        const std::size_t unique_index = miss_unique_indices[local];
        const std::size_t bound = configs[local].max_compressed_buffer_size;
        unique_bounds[unique_index] = bound;
        cache[make_planner_high_level_bound_cache_key(codec_opts, miss_sizes[local])] = bound;
      }
    }
    for (std::size_t i = 0; i < task_unique_indices.size(); ++i) {
      const std::size_t unique_index = task_unique_indices[i];
      if (unique_index == kNoUniqueIndex) continue;
      bounds[i] = unique_bounds[unique_index];
    }
  } catch (...) {
    return {};
  }
  return bounds;
}

inline CompressOutputBoundEstimate estimate_compress_output_bound_details(
    const std::vector<BatchMemoryTask>& tasks,
    const CodecOptions& codec_opts,
    const SchedulerOptions& scheduler_opts,
    cudaStream_t stream) {
  CompressOutputBoundEstimate out;
  out.bytes.assign(tasks.size(), 0);
  out.sources.assign(tasks.size(), kBoundSourceNone);
  const bool use_low_level = planner_uses_low_level_backend(codec_opts, scheduler_opts);

  std::vector<std::size_t> high_level_bounds;
  std::unordered_map<std::size_t, std::size_t> low_level_bound_by_size;
  if (!use_low_level) {
    high_level_bounds = configure_output_bounds_with_manager(
        tasks,
        codec_opts,
        scheduler_opts,
        stream);
    if (high_level_bounds.size() != tasks.size()) {
      high_level_bounds.assign(tasks.size(), 0);
    }
  }

  for (std::size_t i = 0; i < tasks.size(); ++i) {
    if (tasks[i].exp_logical_bytes == 0) {
      continue;
    }
    if (use_low_level) {
      const std::size_t bytes = tasks[i].exp_logical_bytes;
      const auto inserted = low_level_bound_by_size.emplace(bytes, 0);
      if (inserted.second) {
        inserted.first->second = low_level_output_bound_bytes(codec_opts, bytes);
      }
      out.bytes[i] = inserted.first->second;
      out.sources[i] = kBoundSourceLowLevel;
      continue;
    }
    if (!high_level_bounds.empty() && high_level_bounds[i] != 0) {
      out.bytes[i] = high_level_bounds[i];
      out.sources[i] = kBoundSourceHighLevelConfig;
      continue;
    }

    common::throw_runtime(
        "failed to estimate compressed output bound: HIGH_LEVEL configure_compression failed for HIGH_LEVEL planner");
  }
  return out;
}

inline std::string bound_source_mask_to_string(std::uint8_t source_mask) {
  if (source_mask == kBoundSourceNone) {
    return "none";
  }
  if (source_mask == kBoundSourceHighLevelConfig) {
    return "high_level_config";
  }
  if (source_mask == kBoundSourceLowLevel) {
    return "low_level";
  }
  common::throw_runtime("internal error: mixed compressed output bound sources are not supported");
}

} // namespace tensor_cucomp::top::planner
