#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tensor_nvcomp::nvcomp_codec::low_level {

std::size_t low_level_max_chunk_bytes(CodecAlgorithm algorithm) {
  switch (algorithm) {
    case CodecAlgorithm::ANS:
      return nvcompANSCompressionMaxAllowedChunkSize;
    case CodecAlgorithm::BITCOMP:
      return nvcompBitcompCompressionMaxAllowedChunkSize;
    case CodecAlgorithm::CASCADED:
      return nvcompCascadedCompressionMaxAllowedChunkSize;
    case CodecAlgorithm::DEFLATE:
      return 65536;
    case CodecAlgorithm::GDEFLATE:
      return 65536;
    case CodecAlgorithm::LZ4:
      return nvcompLZ4CompressionMaxAllowedChunkSize;
    case CodecAlgorithm::SNAPPY:
      return nvcompSnappyCompressionMaxAllowedChunkSize;
    case CodecAlgorithm::ZSTD:
      return 1u << 24;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL");
  }
}

std::size_t low_level_chunk_count_for_bytes(std::size_t bytes, std::size_t chunk_size) {
  return ceil_div_nonzero(bytes, std::max<std::size_t>(1, chunk_size));
}

std::size_t low_level_packed_header_bytes(std::size_t num_subchunks) {
  return sizeof(std::uint32_t) + num_subchunks * sizeof(std::uint32_t);
}

std::size_t low_level_intermediate_chunk_bound_bytes(
    const CodecOptions& opts,
    std::size_t uncompressed_bytes) {
  if (uncompressed_bytes == 0) {
    return 0;
  }
  const std::size_t chunk_size = std::max<std::size_t>(1, opts.chunk_size);
  std::size_t total = 0;
  std::size_t offset = 0;
  while (offset < uncompressed_bytes) {
    const std::size_t chunk_bytes = std::min(chunk_size, uncompressed_bytes - offset);
    total = checked_size_add(
        total,
        low_level_compress_output_bound(opts, chunk_bytes),
        "LOW_LEVEL intermediate chunk bound bytes");
    offset += chunk_bytes;
  }
  return total;
}

std::size_t low_level_intermediate_chunk_slab_bound_bytes(
    const CodecOptions& opts,
    std::size_t uncompressed_bytes) {
  if (uncompressed_bytes == 0) {
    return 0;
  }
  const std::size_t chunk_size = std::max<std::size_t>(1, opts.chunk_size);
  const std::size_t payload_alignment = low_level_payload_alignment(opts);
  std::size_t total = 0;
  std::size_t offset = 0;
  while (offset < uncompressed_bytes) {
    const std::size_t chunk_bytes = std::min(chunk_size, uncompressed_bytes - offset);
    total = align_up(total, payload_alignment);
    total = checked_size_add(
        total,
        low_level_compress_output_bound(opts, chunk_bytes),
        "LOW_LEVEL intermediate chunk slab bound bytes");
    offset += chunk_bytes;
  }
  return total;
}

std::size_t low_level_pack_workspace_bound_bytes(
    std::size_t tensor_count,
    std::size_t subchunk_count) {
  if (tensor_count == 0 || subchunk_count == 0) {
    return 0;
  }
  std::size_t total = 0;
  total = checked_size_add(
      total,
      checked_size_mul(
          tensor_count,
          sizeof(LowLevelPackTensorDescriptor),
          "LOW_LEVEL pack descriptor bytes"),
      "LOW_LEVEL pack workspace bytes");
  total = checked_size_add(
      total,
      checked_size_mul(
          checked_size_add(
              tensor_count,
              1,
              "LOW_LEVEL pack segment count"),
          sizeof(std::size_t),
          "LOW_LEVEL pack segment begin bytes"),
      "LOW_LEVEL pack workspace bytes");
  total = checked_size_add(
      total,
      checked_size_mul(
          subchunk_count,
          2 * sizeof(std::size_t),
          "LOW_LEVEL pack aligned size/prefix bytes"),
      "LOW_LEVEL pack workspace bytes");
  // Planner-only conservative bound for the CUB exclusive-scan temp storage
  // used by the GPU pack path. We intentionally avoid querying CUB here so
  // memory planning stays a pure CPU-side estimate.
  total = checked_size_add(
      total,
      checked_size_mul(
          subchunk_count,
          sizeof(std::size_t),
          "LOW_LEVEL pack CUB temp estimate bytes"),
      "LOW_LEVEL pack workspace bytes");
  return total;
}

std::size_t low_level_packed_tensor_bound_bytes(
    const CodecOptions& opts,
    std::size_t uncompressed_bytes) {
  if (uncompressed_bytes == 0) {
    return 0;
  }
  const std::size_t chunk_size = std::max<std::size_t>(1, opts.chunk_size);
  const std::size_t num_subchunks = low_level_chunk_count_for_bytes(uncompressed_bytes, chunk_size);
  const std::size_t payload_alignment = low_level_payload_alignment(opts);
  std::size_t packed_bound = align_up(
      low_level_packed_header_bytes(num_subchunks),
      payload_alignment);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < num_subchunks; ++i) {
    const std::size_t chunk_bytes = std::min(chunk_size, uncompressed_bytes - offset);
    packed_bound = align_up(packed_bound, payload_alignment);
    packed_bound = checked_size_add(
        packed_bound,
        low_level_compress_output_bound(opts, chunk_bytes),
        "LOW_LEVEL packed tensor payload bound");
    offset += chunk_bytes;
  }
  return packed_bound;
}

} // namespace tensor_nvcomp::nvcomp_codec::low_level
