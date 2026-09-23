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

inline std::size_t low_level_compress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_input_bytes,
    std::size_t total_input_bytes) {
  std::size_t temp_bytes = 0;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      check_nvcomp(
          nvcompBatchedANSCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_ans_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedANSCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::BITCOMP:
      check_nvcomp(
          nvcompBatchedBitcompCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_bitcomp_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedBitcompCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::CASCADED:
      check_nvcomp(
          nvcompBatchedCascadedCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_cascaded_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedCascadedCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::DEFLATE:
      check_nvcomp(
          nvcompBatchedDeflateCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_deflate_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedDeflateCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::GDEFLATE:
      check_nvcomp(
          nvcompBatchedGdeflateCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_gdeflate_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedGdeflateCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::LZ4:
      check_nvcomp(
          nvcompBatchedLZ4CompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              make_low_level_lz4_compress_opts(opts),
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedLZ4CompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::SNAPPY:
      check_nvcomp(
          nvcompBatchedSnappyCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              nvcompBatchedSnappyCompressDefaultOpts,
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedSnappyCompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::ZSTD:
      check_nvcomp(
          nvcompBatchedZstdCompressGetTempSizeAsync(
              num_chunks,
              max_input_bytes,
              nvcompBatchedZstdCompressDefaultOpts,
              &temp_bytes,
              total_input_bytes),
          "nvcompBatchedZstdCompressGetTempSizeAsync failed");
      break;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL temp size");
  }
  return temp_bytes;
}

inline std::size_t low_level_decompress_temp_bytes(
    const CodecOptions& opts,
    std::size_t num_chunks,
    std::size_t max_uncompressed_chunk_bytes,
    std::size_t total_uncompressed_bytes) {
  std::size_t temp_bytes = 0;
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      check_nvcomp(
          nvcompBatchedANSDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_ans_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedANSDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::BITCOMP:
      check_nvcomp(
          nvcompBatchedBitcompDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_bitcomp_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedBitcompDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::CASCADED:
      check_nvcomp(
          nvcompBatchedCascadedDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_cascaded_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedCascadedDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::DEFLATE:
      check_nvcomp(
          nvcompBatchedDeflateDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_deflate_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedDeflateDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::GDEFLATE:
      check_nvcomp(
          nvcompBatchedGdeflateDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_gdeflate_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedGdeflateDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::LZ4:
      check_nvcomp(
          nvcompBatchedLZ4DecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_lz4_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedLZ4DecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::SNAPPY:
      check_nvcomp(
          nvcompBatchedSnappyDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_snappy_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedSnappyDecompressGetTempSizeAsync failed");
      break;
    case CodecAlgorithm::ZSTD:
      check_nvcomp(
          nvcompBatchedZstdDecompressGetTempSizeAsync(
              num_chunks,
              max_uncompressed_chunk_bytes,
              make_low_level_zstd_decompress_opts(opts),
              &temp_bytes,
              total_uncompressed_bytes),
          "nvcompBatchedZstdDecompressGetTempSizeAsync failed");
      break;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL decompress temp size");
  }
  return temp_bytes;
}

} // namespace bftc::nvcomp_codec::low_level
