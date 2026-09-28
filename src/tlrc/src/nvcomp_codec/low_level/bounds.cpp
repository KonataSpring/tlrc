#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tlrc::nvcomp_codec::low_level {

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

TensorOutputBounds tensor_output_bounds(
    const CodecOptions& opts, std::size_t uncompressed_bytes) {
  if (!uncompressed_bytes) return {};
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
  const auto chunks = low_level_chunk_count_for_bytes(uncompressed_bytes, chunk);
  const auto header = align_up(low_level_packed_header_bytes(chunks), alignment);
  return {checked_size_add(header, total, "packed tensor bound"), total};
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

} // namespace tlrc::nvcomp_codec::low_level
