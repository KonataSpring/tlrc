#pragma once

#include "common/common_internal.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "top/planner/batch_memory_planner.h"
#include "top/planner/planner_cache.h"

#include <algorithm>
#include <cstddef>
#include <string>

#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace tensor_cucomp::top::planner {

inline nvcompStatus_t query_planner_compress_temp_status(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes,
    std::size_t* temp_bytes) {
  namespace ll = nvcomp_codec::low_level;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      return nvcompBatchedANSCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_ans_compress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::BITCOMP:
      return nvcompBatchedBitcompCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_bitcomp_compress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::CASCADED:
    {
      auto c = nvcompBatchedCascadedCompressDefaultOpts;
      c.internal_chunk_bytes = static_cast<std::size_t>(opts.cascaded_internal_chunk_bytes);
      c.type = nvcomp_codec::to_nvcomp_type(opts.data_type);
      c.num_RLEs = opts.cascaded_rles;
      c.num_deltas = opts.cascaded_deltas;
      c.use_bp = opts.cascaded_use_bp;
      return nvcompBatchedCascadedCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          c,
          temp_bytes,
          max_total_uncompressed_bytes);
    }
    case CodecAlgorithm::GDEFLATE:
      return nvcompBatchedGdeflateCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_gdeflate_compress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::DEFLATE:
      return nvcompBatchedDeflateCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_deflate_compress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::LZ4:
      return nvcompBatchedLZ4CompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_lz4_compress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::SNAPPY:
      return nvcompBatchedSnappyCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          nvcompBatchedSnappyCompressDefaultOpts,
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::ZSTD:
      return nvcompBatchedZstdCompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          nvcompBatchedZstdCompressDefaultOpts,
          temp_bytes,
          max_total_uncompressed_bytes);
  }
  return nvcompErrorInvalidValue;
}

inline nvcompStatus_t query_planner_decompress_temp_status(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes,
    std::size_t* temp_bytes) {
  namespace ll = nvcomp_codec::low_level;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      return nvcompBatchedANSDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_ans_decompress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::BITCOMP:
      return nvcompBatchedBitcompDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_bitcomp_decompress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::CASCADED:
      return nvcompBatchedCascadedDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_cascaded_decompress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::GDEFLATE:
      return nvcompBatchedGdeflateDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          ll::make_low_level_gdeflate_decompress_opts(opts),
          temp_bytes,
          max_total_uncompressed_bytes);
    case CodecAlgorithm::DEFLATE:
    {
      auto d = nvcompBatchedDeflateDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = nvcomp_codec::to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return nvcompBatchedDeflateDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          d,
          temp_bytes,
          max_total_uncompressed_bytes);
    }
    case CodecAlgorithm::LZ4:
    {
      auto d = nvcompBatchedLZ4DecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = nvcomp_codec::to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return nvcompBatchedLZ4DecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          d,
          temp_bytes,
          max_total_uncompressed_bytes);
    }
    case CodecAlgorithm::SNAPPY:
    {
      auto d = nvcompBatchedSnappyDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
      d.backend = nvcomp_codec::to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
#endif
      return nvcompBatchedSnappyDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          d,
          temp_bytes,
          max_total_uncompressed_bytes);
    }
    case CodecAlgorithm::ZSTD:
      return nvcompBatchedZstdDecompressGetTempSizeAsync(
          num_chunks,
          max_chunk_bytes,
          nvcompBatchedZstdDecompressDefaultOpts,
          temp_bytes,
          max_total_uncompressed_bytes);
  }
  return nvcompErrorInvalidValue;
}

inline std::size_t query_planner_compress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  std::size_t temp_bytes = 0;
  const nvcompStatus_t status = query_planner_compress_temp_status(
      opts,
      num_chunks,
      std::max<std::size_t>(1, max_chunk_bytes),
      max_total_uncompressed_bytes,
      &temp_bytes);
  if (status != nvcompSuccess) {
    common::throw_runtime(
        "failed to query nvCOMP compress workspace bytes for batch planner: nvcomp status " +
        std::to_string(static_cast<int>(status)));
  }
  return temp_bytes;
}

inline std::size_t query_planner_decompress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t max_total_uncompressed_bytes) {
  if (num_chunks == 0 || max_total_uncompressed_bytes == 0) return 0;
  std::size_t temp_bytes = 0;
  const nvcompStatus_t status = query_planner_decompress_temp_status(
      opts,
      num_chunks,
      std::max<std::size_t>(1, max_chunk_bytes),
      max_total_uncompressed_bytes,
      &temp_bytes);
  if (status != nvcompSuccess) {
    common::throw_runtime(
        "failed to query nvCOMP decompress workspace bytes for batch planner: nvcomp status " +
        std::to_string(static_cast<int>(status)));
  }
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

} // namespace tensor_cucomp::top::planner
