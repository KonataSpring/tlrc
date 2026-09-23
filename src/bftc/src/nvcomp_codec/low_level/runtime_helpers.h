#pragma once

#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/subchunk_plan.h"
#include "nvcomp_codec/low_level/utils.h"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace bftc::nvcomp_codec::low_level {

inline double low_level_host_elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

inline void check_low_level_statuses(
    const nvcompStatus_t* statuses,
    std::size_t count) {
  if (count != 0 && statuses == nullptr) {
    throw_runtime("LOW_LEVEL status buffer is null");
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (statuses[i] != nvcompSuccess) {
      throw_runtime(
          "LOW_LEVEL reported nvCOMP status " +
          std::to_string(static_cast<int>(statuses[i])) + " on element " + std::to_string(i));
    }
  }
}

inline void validate_low_level_batched_codec_options(const BatchedCodecOptions& opts) {
  if (opts.codec_opts.checksum_mode != ChecksumPolicy::NO_CHECKSUM)
    throw_invalid("LOW_LEVEL does not support checksum computation/verification");
  if (opts.codec_opts.bitstream_mode != BitstreamKind::NVCOMP_NATIVE) {
    throw_invalid("LOW_LEVEL requires bitstream_mode=NVCOMP_NATIVE");
  }
  const std::size_t max_chunk = low_level_max_chunk_bytes(opts.codec_opts.algorithm);
  if (opts.codec_opts.chunk_size == 0) {
    throw_invalid("LOW_LEVEL requires codec_opts.chunk_size > 0");
  }
  if (opts.codec_opts.chunk_size > max_chunk) {
    throw_runtime(
        "LOW_LEVEL codec_opts.chunk_size exceeds per-chunk limit of " +
        std::to_string(max_chunk) + " bytes");
  }
}

inline void validate_low_level_subchunk_inputs(
    const std::vector<LowLevelSubchunkDesc>& subchunks,
    const CodecOptions& opts) {
  const std::size_t max_chunk = low_level_max_chunk_bytes(opts.algorithm);
  const std::size_t type_size = data_type_size(opts.data_type);
  for (std::size_t i = 0; i < subchunks.size(); ++i) {
    if (subchunks[i].input_bytes > max_chunk) {
      throw_runtime(
          "LOW_LEVEL sub-chunk " + std::to_string(i) +
          " exceeds per-chunk limit of " + std::to_string(max_chunk) + " bytes");
    }
    switch (opts.algorithm) {
      case CodecAlgorithm::ANS:
      case CodecAlgorithm::BITCOMP:
      case CodecAlgorithm::CASCADED:
      case CodecAlgorithm::LZ4:
        if (type_size > 1 && (subchunks[i].input_bytes % type_size) != 0) {
          throw_runtime(
              "LOW_LEVEL sub-chunk byte size must be a multiple of data type size");
        }
        break;
      default:
        break;
    }
  }
}

inline void record_low_level_device_alloc_free(
    ScratchStats* stats,
    const CodecDeviceBufferOwner& alloc) {
  record_scratch_free(stats, alloc.buf.bytes);
}

inline void record_low_level_optional_device_alloc_free(
    ScratchStats* stats,
    const std::optional<CodecDeviceBufferOwner>& alloc) {
  if (alloc.has_value()) {
    record_low_level_device_alloc_free(stats, *alloc);
  }
}

inline void record_owned_compression_scratch_frees(
    PendingBatchedCompressionImpl& impl,
    ScratchStats* stats) {
  if (impl.low_level_session != nullptr) {
    return;
  }
  record_scratch_free(stats, impl.low_level_owned_chunk_output_slab.bytes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_temp);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_input_ptrs);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_input_sizes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_output_ptrs);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_output_sizes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_statuses);
}

inline void record_owned_decompression_scratch_frees(
    PendingBatchedDecompressionImpl& impl,
    ScratchStats* stats) {
  if (impl.low_level_session != nullptr) {
    return;
  }
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_temp);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_comp_ptrs);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_comp_sizes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_uncomp_ptrs);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_uncomp_sizes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_actual_uncomp_sizes);
  record_low_level_optional_device_alloc_free(stats, impl.low_level_owned_statuses);
}

} // namespace bftc::nvcomp_codec::low_level
