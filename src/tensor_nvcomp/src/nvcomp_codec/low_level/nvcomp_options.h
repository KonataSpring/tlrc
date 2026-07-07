#pragma once

#include "nvcomp_codec/common/batched_options.h"

#include <nvcomp/ans.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/lz4.h>

namespace tensor_nvcomp::nvcomp_codec::low_level {

inline nvcompBatchedANSCompressOpts_t make_low_level_ans_compress_opts(const CodecOptions& opts) {
  nvcompBatchedANSCompressOpts_t c = nvcompBatchedANSCompressDefaultOpts;
  c.type = to_nvcomp_ans_type(opts.ans_scheme);
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedANSDecompressOpts_t make_low_level_ans_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedANSDecompressOpts_t d = nvcompBatchedANSDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

inline nvcompBatchedBitcompCompressOpts_t make_low_level_bitcomp_compress_opts(const CodecOptions& opts) {
  nvcompBatchedBitcompCompressOpts_t c = nvcompBatchedBitcompCompressDefaultOpts;
#ifdef nvcompBatchedBitcompAlgorithmDefault
  c.algorithm = static_cast<nvcompBatchedBitcompAlgorithm_t>(opts.bitcomp_algorithm);
#else
  c.algorithm = opts.bitcomp_algorithm;
#endif
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedBitcompDecompressOpts_t make_low_level_bitcomp_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedBitcompDecompressOpts_t d = nvcompBatchedBitcompDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

inline nvcompBatchedCascadedCompressOpts_t make_low_level_cascaded_compress_opts(const CodecOptions& opts) {
  nvcompBatchedCascadedCompressOpts_t c = nvcompBatchedCascadedCompressDefaultOpts;
  if (opts.cascaded_internal_chunk_bytes != 0) {
    c.internal_chunk_bytes = opts.cascaded_internal_chunk_bytes;
  }
  c.type = to_nvcomp_type(opts.data_type);
  c.num_RLEs = opts.cascaded_rles;
  c.num_deltas = opts.cascaded_deltas;
  c.use_bp = opts.cascaded_use_bp;
  return c;
}

inline nvcompBatchedCascadedDecompressOpts_t make_low_level_cascaded_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedCascadedDecompressOpts_t d = nvcompBatchedCascadedDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

inline nvcompBatchedDeflateCompressOpts_t make_low_level_deflate_compress_opts(const CodecOptions& opts) {
  nvcompBatchedDeflateCompressOpts_t c = nvcompBatchedDeflateCompressDefaultOpts;
#ifdef nvcompBatchedDeflateAlgorithmDefault
  c.algorithm = static_cast<nvcompBatchedDeflateAlgorithm_t>(opts.deflate_algorithm);
#else
  c.algorithm = opts.deflate_algorithm;
#endif
  return c;
}

inline nvcompBatchedDeflateDecompressOpts_t make_low_level_deflate_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedDeflateDecompressOpts_t d = nvcompBatchedDeflateDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

inline nvcompBatchedGdeflateCompressOpts_t make_low_level_gdeflate_compress_opts(const CodecOptions& opts) {
  nvcompBatchedGdeflateCompressOpts_t c = nvcompBatchedGdeflateCompressDefaultOpts;
#ifdef nvcompBatchedGdeflateAlgorithmDefault
  c.algorithm = static_cast<nvcompBatchedGdeflateAlgorithm_t>(opts.gdeflate_algorithm);
#else
  c.algorithm = opts.gdeflate_algorithm;
#endif
  return c;
}

inline nvcompBatchedGdeflateDecompressOpts_t make_low_level_gdeflate_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedGdeflateDecompressOpts_t d = nvcompBatchedGdeflateDecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

inline nvcompBatchedLZ4CompressOpts_t make_low_level_lz4_compress_opts(const CodecOptions& opts) {
  nvcompBatchedLZ4CompressOpts_t c = nvcompBatchedLZ4CompressDefaultOpts;
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedLZ4DecompressOpts_t make_low_level_lz4_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedLZ4DecompressOpts_t d = nvcompBatchedLZ4DecompressDefaultOpts;
#ifdef NVCOMP_DECOMPRESS_BACKEND_DEFAULT
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
#endif
  return d;
}

} // namespace tensor_nvcomp::nvcomp_codec::low_level

namespace tensor_nvcomp::nvcomp_codec {

using low_level::make_low_level_ans_compress_opts;
using low_level::make_low_level_ans_decompress_opts;
using low_level::make_low_level_bitcomp_compress_opts;
using low_level::make_low_level_bitcomp_decompress_opts;
using low_level::make_low_level_cascaded_compress_opts;
using low_level::make_low_level_cascaded_decompress_opts;
using low_level::make_low_level_deflate_compress_opts;
using low_level::make_low_level_deflate_decompress_opts;
using low_level::make_low_level_gdeflate_compress_opts;
using low_level::make_low_level_gdeflate_decompress_opts;
using low_level::make_low_level_lz4_compress_opts;
using low_level::make_low_level_lz4_decompress_opts;

} // namespace tensor_nvcomp::nvcomp_codec
