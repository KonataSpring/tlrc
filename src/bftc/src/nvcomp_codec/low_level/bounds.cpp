#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace bftc::nvcomp_codec::low_level {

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
  return checked_size_add(
      sizeof(std::uint32_t),
      checked_size_mul(
          num_subchunks,
          sizeof(std::uint32_t),
          "LOW_LEVEL packed header size table bytes"),
      "LOW_LEVEL packed header bytes");
}

std::size_t low_level_intermediate_chunk_slab_bound_bytes(
    const CodecOptions& opts, std::size_t uncompressed_bytes) {
  if (!uncompressed_bytes) return 0;
  const auto chunk = std::max<std::size_t>(1, opts.chunk_size);
  const auto alignment = low_level_payload_alignment(opts);
  const auto full = uncompressed_bytes / chunk;
  const auto tail = uncompressed_bytes % chunk;
  std::size_t total = 0;
  if (full) {
    const auto bound = low_level_compress_output_bound(opts, chunk);
    total = checked_size_add(
        checked_size_mul(full - 1, align_up(bound, alignment), "full chunk slab bound"),
        bound, "last full chunk bound");
  }
  if (tail)
    total = checked_size_add(align_up(total, alignment),
        low_level_compress_output_bound(opts, tail), "tail chunk slab bound");
  return total;
}

std::size_t low_level_pack_tensor_workspace_bound_bytes(
    std::size_t tensor_count) {
  if (tensor_count == 0) {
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
          tensor_count,
          sizeof(std::size_t),
          "LOW_LEVEL pack segment begin bytes"),
      "LOW_LEVEL pack workspace bytes");
  return total;
}

std::size_t low_level_pack_subchunk_workspace_bound_bytes(
    std::size_t subchunk_count) {
  if (subchunk_count == 0) {
    return 0;
  }
  std::size_t total = 0;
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

std::size_t low_level_pack_workspace_bound_bytes(
    std::size_t tensor_count,
    std::size_t subchunk_count) {
  if (tensor_count == 0 || subchunk_count == 0) {
    return 0;
  }
  return checked_size_add(
      low_level_pack_tensor_workspace_bound_bytes(tensor_count),
      low_level_pack_subchunk_workspace_bound_bytes(subchunk_count),
      "LOW_LEVEL pack workspace bytes");
}

std::size_t low_level_packed_tensor_bound_bytes(
    const CodecOptions& opts, std::size_t uncompressed_bytes) {
  if (!uncompressed_bytes) return 0;
  const auto chunks = low_level_chunk_count_for_bytes(
      uncompressed_bytes, std::max<std::size_t>(1, opts.chunk_size));
  const auto header = align_up(low_level_packed_header_bytes(chunks),
                              low_level_payload_alignment(opts));
  return checked_size_add(header,
      low_level_intermediate_chunk_slab_bound_bytes(opts, uncompressed_bytes),
      "packed tensor bound");
}

} // namespace bftc::nvcomp_codec::low_level
