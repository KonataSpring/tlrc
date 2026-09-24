#pragma once

#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "nvcomp_codec/low_level/utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace bftc::nvcomp_codec::low_level {

inline std::size_t low_level_compress_output_bound(
    const CodecOptions& opts,
    std::size_t input_bytes) {
  std::size_t bound = 0;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      check_nvcomp(
          nvcompBatchedANSCompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_ans_compress_opts(opts), &bound),
          "nvcompBatchedANSCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::BITCOMP:
      check_nvcomp(
          nvcompBatchedBitcompCompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_bitcomp_compress_opts(opts), &bound),
          "nvcompBatchedBitcompCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::CASCADED:
      check_nvcomp(
          nvcompBatchedCascadedCompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_cascaded_compress_opts(opts), &bound),
          "nvcompBatchedCascadedCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::DEFLATE:
      check_nvcomp(
          nvcompBatchedDeflateCompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_deflate_compress_opts(opts), &bound),
          "nvcompBatchedDeflateCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::GDEFLATE:
      check_nvcomp(
          nvcompBatchedGdeflateCompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_gdeflate_compress_opts(opts), &bound),
          "nvcompBatchedGdeflateCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::LZ4:
      check_nvcomp(
          nvcompBatchedLZ4CompressGetMaxOutputChunkSize(
              input_bytes, make_low_level_lz4_compress_opts(opts), &bound),
          "nvcompBatchedLZ4CompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::SNAPPY:
      check_nvcomp(
          nvcompBatchedSnappyCompressGetMaxOutputChunkSize(
              input_bytes, nvcompBatchedSnappyCompressDefaultOpts, &bound),
          "nvcompBatchedSnappyCompressGetMaxOutputChunkSize failed");
      break;
    case CodecAlgorithm::ZSTD:
      check_nvcomp(
          nvcompBatchedZstdCompressGetMaxOutputChunkSize(
              input_bytes, nvcompBatchedZstdCompressDefaultOpts, &bound),
          "nvcompBatchedZstdCompressGetMaxOutputChunkSize failed");
      break;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL output bound");
  }
  if (bound > std::numeric_limits<std::uint32_t>::max())
    throw_invalid("codec output bound exceeds the metadata v6 uint32 subchunk size limit");
  return bound;
}

// Pointer-free upper-bound query shared by planning and execution.
inline nvcompStatus_t query_compress_temp_status(
    const CodecOptions& opts, std::size_t num_chunks, std::size_t max_chunk_bytes,
    std::size_t total_uncompressed_bytes, std::size_t* temp_bytes) {
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      return nvcompBatchedANSCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_ans_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::BITCOMP:
      return nvcompBatchedBitcompCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_bitcomp_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::CASCADED:
      return nvcompBatchedCascadedCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_cascaded_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::DEFLATE:
      return nvcompBatchedDeflateCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_deflate_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::GDEFLATE:
      return nvcompBatchedGdeflateCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_gdeflate_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::LZ4:
      return nvcompBatchedLZ4CompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_lz4_compress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::SNAPPY:
      return nvcompBatchedSnappyCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          nvcompBatchedSnappyCompressDefaultOpts, temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::ZSTD:
      return nvcompBatchedZstdCompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          nvcompBatchedZstdCompressDefaultOpts, temp_bytes, total_uncompressed_bytes);
  }
  return nvcompErrorInvalidValue;
}

inline std::size_t low_level_compress_temp_bytes(
    const CodecOptions& opts, std::size_t num_chunks, std::size_t max_chunk_bytes,
    std::size_t total_uncompressed_bytes) {
  std::size_t bytes = 0;
  check_nvcomp(query_compress_temp_status(opts, num_chunks, max_chunk_bytes,
                                              total_uncompressed_bytes, &bytes),
                "query codec compress workspace upper bound");
  return bytes;
}

// Pointer-free upper-bound query shared by planning and execution.
inline nvcompStatus_t query_decompress_temp_status(
    const CodecOptions& opts, std::size_t num_chunks, std::size_t max_chunk_bytes,
    std::size_t total_uncompressed_bytes, std::size_t* temp_bytes) {
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      return nvcompBatchedANSDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_ans_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::BITCOMP:
      return nvcompBatchedBitcompDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_bitcomp_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::CASCADED:
      return nvcompBatchedCascadedDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_cascaded_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::DEFLATE:
      return nvcompBatchedDeflateDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_deflate_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::GDEFLATE:
      return nvcompBatchedGdeflateDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_gdeflate_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::LZ4:
      return nvcompBatchedLZ4DecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_lz4_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::SNAPPY:
      return nvcompBatchedSnappyDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_snappy_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
    case CodecAlgorithm::ZSTD:
      return nvcompBatchedZstdDecompressGetTempSizeAsync(num_chunks, max_chunk_bytes,
          make_low_level_zstd_decompress_opts(opts), temp_bytes, total_uncompressed_bytes);
  }
  return nvcompErrorInvalidValue;
}

inline std::size_t low_level_decompress_temp_bytes(
    const CodecOptions& opts, std::size_t num_chunks, std::size_t max_chunk_bytes,
    std::size_t total_uncompressed_bytes) {
  std::size_t bytes = 0;
  check_nvcomp(query_decompress_temp_status(opts, num_chunks, max_chunk_bytes,
                                              total_uncompressed_bytes, &bytes),
                "query codec decompress workspace upper bound");
  return bytes;
}

// Execution-time query: requires ready device-side compressed descriptors.
inline std::size_t low_level_decompress_temp_bytes_sync(
    const CodecOptions& opts, const void* const* compressed_ptrs,
    const std::size_t* compressed_sizes, std::size_t num_chunks,
    std::size_t max_chunk_bytes, std::size_t total_uncompressed_bytes,
    nvcompStatus_t* statuses, cudaStream_t stream) {
  std::size_t bytes = 0;
  nvcompStatus_t status = nvcompErrorInvalidValue;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      status = nvcompBatchedANSDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_ans_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::BITCOMP:
      status = nvcompBatchedBitcompDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_bitcomp_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::CASCADED:
      status = nvcompBatchedCascadedDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_cascaded_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::DEFLATE:
      status = nvcompBatchedDeflateDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_deflate_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::GDEFLATE:
      status = nvcompBatchedGdeflateDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_gdeflate_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::LZ4:
      status = nvcompBatchedLZ4DecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_lz4_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::SNAPPY:
      status = nvcompBatchedSnappyDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_snappy_decompress_opts(opts), statuses, stream);
      break;
    case CodecAlgorithm::ZSTD:
      status = nvcompBatchedZstdDecompressGetTempSizeSync(compressed_ptrs,
          compressed_sizes, num_chunks, max_chunk_bytes, &bytes, total_uncompressed_bytes,
          make_low_level_zstd_decompress_opts(opts), statuses, stream);
      break;
  }
  check_nvcomp(status, "query synchronous codec decompression workspace");
  return bytes;
}

} // namespace bftc::nvcomp_codec::low_level
