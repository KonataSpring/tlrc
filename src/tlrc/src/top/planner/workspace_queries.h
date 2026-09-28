#pragma once

#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "top/planner/batch_memory_planner.h"
#include "top/planner/planner_cache.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace tlrc::top::planner {

inline std::size_t query_planner_pack_workspace_bytes_cached(
    const BatchMemoryPlanner& planner, std::size_t num_chunks) {
  if (num_chunks <= 1) return 0;
  const auto key = std::string("pack_subchunk:") + std::to_string(num_chunks);
  const auto found = planner.workspace_cache.find(key);
  if (found != planner.workspace_cache.end()) return found->second;
  const auto bytes = nvcomp_codec::low_level::low_level_pack_subchunk_workspace_bound_bytes(num_chunks);
  planner.workspace_cache.emplace(key, bytes);
  return bytes;
}

inline std::size_t query_planner_compress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  std::size_t temp_bytes = 0;
  const nvcompStatus_t status = nvcomp_codec::low_level::query_compress_temp_status(
      opts,
      num_chunks,
      std::max<std::size_t>(1, max_chunk_bytes),
      max_total_uncompressed_bytes,
      &temp_bytes);
  nvcomp_codec::check_nvcomp(status, "query compress workspace bytes for batch planner");
  return temp_bytes;
}

inline std::size_t query_planner_decompress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  std::size_t temp_bytes = 0;
  const nvcompStatus_t status = nvcomp_codec::low_level::query_decompress_temp_status(
      opts,
      num_chunks,
      std::max<std::size_t>(1, max_chunk_bytes),
      max_total_uncompressed_bytes,
      &temp_bytes);
  nvcomp_codec::check_nvcomp(status, "query decompress workspace bytes for batch planner");
  return temp_bytes;
}

inline std::size_t query_planner_compress_temp_bytes_cached(
    const BatchMemoryPlanner& planner,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  const std::size_t normalized_max_chunk_bytes =
      std::max<std::size_t>(1, max_chunk_bytes);
  const std::string key = make_planner_workspace_cache_key(
      num_chunks,
      normalized_max_chunk_bytes,
      max_total_uncompressed_bytes);
  const auto found = planner.workspace_cache.find(key);
  if (found != planner.workspace_cache.end()) {
    return found->second;
  }
  const std::size_t workspace_bytes = query_planner_compress_temp_bytes(
      planner.codec_opts,
      num_chunks,
      normalized_max_chunk_bytes,
      max_total_uncompressed_bytes);
  planner.workspace_cache.emplace(key, workspace_bytes);
  return workspace_bytes;
}

inline std::size_t query_planner_decompress_temp_bytes_cached(
    const BatchMemoryPlanner& planner,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  const std::size_t normalized_max_chunk_bytes =
      std::max<std::size_t>(1, max_chunk_bytes);
  const std::string key = make_planner_workspace_cache_key(
      num_chunks,
      normalized_max_chunk_bytes,
      max_total_uncompressed_bytes);
  const auto found = planner.workspace_cache.find(key);
  if (found != planner.workspace_cache.end()) {
    return found->second;
  }
  const std::size_t workspace_bytes = query_planner_decompress_temp_bytes(
      planner.codec_opts,
      num_chunks,
      normalized_max_chunk_bytes,
      max_total_uncompressed_bytes);
  planner.workspace_cache.emplace(key, workspace_bytes);
  return workspace_bytes;
}

} // namespace tlrc::top::planner
