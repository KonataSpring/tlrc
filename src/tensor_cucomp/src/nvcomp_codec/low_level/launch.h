#pragma once

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "nvcomp_codec/low_level/utils.h"

#include <cstddef>

#include <cuda_runtime.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace tensor_cucomp::nvcomp_codec::low_level {

inline void launch_low_level_compress_async(
    const CodecOptions& opts,
    const CodecDeviceBufferOwner& d_input_ptrs,
    const CodecDeviceBufferOwner& d_input_sizes,
    std::size_t max_input_bytes,
    std::size_t num_chunks,
    const CodecDeviceBufferOwner& d_temp,
    std::size_t temp_bytes,
    const CodecDeviceBufferOwner& d_output_ptrs,
    const CodecDeviceBufferOwner& d_output_sizes,
    const CodecDeviceBufferOwner& d_statuses,
    cudaStream_t stream) {
  const void* const* input_ptrs =
      reinterpret_cast<const void* const*>(d_input_ptrs.buf.ptr);
  const size_t* input_sizes = static_cast<const size_t*>(d_input_sizes.buf.ptr);
  void* const* output_ptrs = reinterpret_cast<void* const*>(d_output_ptrs.buf.ptr);
  size_t* output_sizes = static_cast<size_t*>(d_output_sizes.buf.ptr);
  nvcompStatus_t* statuses = static_cast<nvcompStatus_t*>(d_statuses.buf.ptr);
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      check_nvcomp_status(
          nvcompBatchedANSCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_ans_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedANSCompressAsync failed");
      break;
    case CodecAlgorithm::BITCOMP:
      check_nvcomp_status(
          nvcompBatchedBitcompCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_bitcomp_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedBitcompCompressAsync failed");
      break;
    case CodecAlgorithm::CASCADED:
      check_nvcomp_status(
          nvcompBatchedCascadedCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_cascaded_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedCascadedCompressAsync failed");
      break;
    case CodecAlgorithm::DEFLATE:
      check_nvcomp_status(
          nvcompBatchedDeflateCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_deflate_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedDeflateCompressAsync failed");
      break;
    case CodecAlgorithm::GDEFLATE:
      check_nvcomp_status(
          nvcompBatchedGdeflateCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_gdeflate_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedGdeflateCompressAsync failed");
      break;
    case CodecAlgorithm::LZ4:
      check_nvcomp_status(
          nvcompBatchedLZ4CompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              make_low_level_lz4_compress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedLZ4CompressAsync failed");
      break;
    case CodecAlgorithm::SNAPPY:
      check_nvcomp_status(
          nvcompBatchedSnappyCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              nvcompBatchedSnappyCompressDefaultOpts,
              statuses,
              stream),
          "nvcompBatchedSnappyCompressAsync failed");
      break;
    case CodecAlgorithm::ZSTD:
      check_nvcomp_status(
          nvcompBatchedZstdCompressAsync(
              input_ptrs,
              input_sizes,
              max_input_bytes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              output_ptrs,
              output_sizes,
              nvcompBatchedZstdCompressDefaultOpts,
              statuses,
              stream),
          "nvcompBatchedZstdCompressAsync failed");
      break;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL launch");
  }
}

inline void launch_low_level_decompress_async(
    const CodecOptions& opts,
    const CodecDeviceBufferOwner& d_comp_ptrs,
    const CodecDeviceBufferOwner& d_comp_sizes,
    const CodecDeviceBufferOwner& d_uncomp_ptrs,
    const CodecDeviceBufferOwner& d_uncomp_sizes,
    const CodecDeviceBufferOwner& d_actual_uncomp_sizes,
    std::size_t max_uncompressed_chunk_bytes,
    std::size_t num_chunks,
    const CodecDeviceBufferOwner& d_temp,
    std::size_t temp_bytes,
    const CodecDeviceBufferOwner& d_statuses,
    cudaStream_t stream) {
  const void* const* comp_ptrs =
      reinterpret_cast<const void* const*>(d_comp_ptrs.buf.ptr);
  const size_t* comp_sizes = static_cast<const size_t*>(d_comp_sizes.buf.ptr);
  void* const* uncomp_ptrs = reinterpret_cast<void* const*>(d_uncomp_ptrs.buf.ptr);
  const size_t* uncomp_sizes = static_cast<const size_t*>(d_uncomp_sizes.buf.ptr);
  size_t* actual_uncomp_sizes =
      static_cast<size_t*>(d_actual_uncomp_sizes.buf.ptr);
  nvcompStatus_t* statuses = static_cast<nvcompStatus_t*>(d_statuses.buf.ptr);
  switch (opts.algorithm) {
    case CodecAlgorithm::ANS:
      check_nvcomp_status(
          nvcompBatchedANSDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_ans_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedANSDecompressAsync failed");
      break;
    case CodecAlgorithm::BITCOMP:
      check_nvcomp_status(
          nvcompBatchedBitcompDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_bitcomp_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedBitcompDecompressAsync failed");
      break;
    case CodecAlgorithm::CASCADED:
      check_nvcomp_status(
          nvcompBatchedCascadedDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_cascaded_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedCascadedDecompressAsync failed");
      break;
    case CodecAlgorithm::DEFLATE:
      check_nvcomp_status(
          nvcompBatchedDeflateDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_deflate_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedDeflateDecompressAsync failed");
      break;
    case CodecAlgorithm::GDEFLATE:
      check_nvcomp_status(
          nvcompBatchedGdeflateDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_gdeflate_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedGdeflateDecompressAsync failed");
      break;
    case CodecAlgorithm::LZ4:
      check_nvcomp_status(
          nvcompBatchedLZ4DecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              make_low_level_lz4_decompress_opts(opts),
              statuses,
              stream),
          "nvcompBatchedLZ4DecompressAsync failed");
      break;
    case CodecAlgorithm::SNAPPY:
      check_nvcomp_status(
          nvcompBatchedSnappyDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              nvcompBatchedSnappyDecompressDefaultOpts,
              statuses,
              stream),
          "nvcompBatchedSnappyDecompressAsync failed");
      break;
    case CodecAlgorithm::ZSTD:
      check_nvcomp_status(
          nvcompBatchedZstdDecompressAsync(
              comp_ptrs,
              comp_sizes,
              uncomp_sizes,
              actual_uncomp_sizes,
              num_chunks,
              d_temp.buf.ptr,
              temp_bytes,
              uncomp_ptrs,
              nvcompBatchedZstdDecompressDefaultOpts,
              statuses,
              stream),
          "nvcompBatchedZstdDecompressAsync failed");
      break;
    default:
      throw_invalid("unsupported algorithm for LOW_LEVEL decompress launch");
  }
}

} // namespace tensor_cucomp::nvcomp_codec::low_level
