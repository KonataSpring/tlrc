#pragma once

#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/option_domains.h"

#include <nvcomp/ans.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace bftc::nvcomp_codec::low_level {

inline nvcompBatchedANSCompressOpts_t make_low_level_ans_compress_opts(const CodecOptions& opts) {
  nvcompBatchedANSCompressOpts_t c = nvcompBatchedANSCompressDefaultOpts;
  c.type = to_nvcomp_ans_type(opts.ans_scheme);
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedANSDecompressOpts_t make_low_level_ans_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedANSDecompressOpts_t d = nvcompBatchedANSDecompressDefaultOpts;
  d.data_type = to_nvcomp_type(opts.data_type);
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  return d;
}

inline nvcompBatchedBitcompCompressOpts_t make_low_level_bitcomp_compress_opts(const CodecOptions& opts) {
  nvcompBatchedBitcompCompressOpts_t c = nvcompBatchedBitcompCompressDefaultOpts;
  common::require_enum(kBitcompAlgorithms, opts.bitcomp_algorithm, "codec_opts.bitcomp_algorithm");
  c.algorithm = static_cast<int>(opts.bitcomp_algorithm);
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedBitcompDecompressOpts_t make_low_level_bitcomp_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedBitcompDecompressOpts_t d = nvcompBatchedBitcompDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  return d;
}

inline nvcompBatchedCascadedCompressOpts_t make_low_level_cascaded_compress_opts(const CodecOptions& opts) {
  nvcompBatchedCascadedCompressOpts_t c = nvcompBatchedCascadedCompressDefaultOpts;
  validate_cascaded_internal_chunk_bytes(opts.cascaded_internal_chunk_bytes);
  c.type = to_nvcomp_type(opts.data_type);
  c.num_RLEs = opts.cascaded_rles;
  c.num_deltas = opts.cascaded_deltas;
  c.use_bp = opts.cascaded_use_bp;
  return c;
}

inline nvcompBatchedCascadedDecompressOpts_t make_low_level_cascaded_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedCascadedDecompressOpts_t d = nvcompBatchedCascadedDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  return d;
}

inline nvcompBatchedDeflateCompressOpts_t make_low_level_deflate_compress_opts(const CodecOptions& opts) {
  nvcompBatchedDeflateCompressOpts_t c = nvcompBatchedDeflateCompressDefaultOpts;
  common::require_enum(kDeflateAlgorithms, opts.deflate_algorithm, "codec_opts.deflate_algorithm");
  c.algorithm = static_cast<int>(opts.deflate_algorithm);
  return c;
}

inline nvcompBatchedDeflateDecompressOpts_t make_low_level_deflate_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedDeflateDecompressOpts_t d = nvcompBatchedDeflateDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
  return d;
}

inline nvcompBatchedGdeflateCompressOpts_t make_low_level_gdeflate_compress_opts(const CodecOptions& opts) {
  nvcompBatchedGdeflateCompressOpts_t c = nvcompBatchedGdeflateCompressDefaultOpts;
  common::require_enum(kDeflateAlgorithms, opts.gdeflate_algorithm, "codec_opts.gdeflate_algorithm");
  c.algorithm = static_cast<int>(opts.gdeflate_algorithm);
  return c;
}

inline nvcompBatchedGdeflateDecompressOpts_t make_low_level_gdeflate_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedGdeflateDecompressOpts_t d = nvcompBatchedGdeflateDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  return d;
}

inline nvcompBatchedLZ4CompressOpts_t make_low_level_lz4_compress_opts(const CodecOptions& opts) {
  nvcompBatchedLZ4CompressOpts_t c = nvcompBatchedLZ4CompressDefaultOpts;
  c.data_type = to_nvcomp_type(opts.data_type);
  return c;
}

inline nvcompBatchedLZ4DecompressOpts_t make_low_level_lz4_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedLZ4DecompressOpts_t d = nvcompBatchedLZ4DecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
  return d;
}

inline nvcompBatchedSnappyDecompressOpts_t make_low_level_snappy_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedSnappyDecompressOpts_t d = nvcompBatchedSnappyDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  d.sort_before_hw_decompress = opts.sort_before_hw_decompress;
  return d;
}

inline nvcompBatchedZstdDecompressOpts_t make_low_level_zstd_decompress_opts(const CodecOptions& opts) {
  nvcompBatchedZstdDecompressOpts_t d = nvcompBatchedZstdDecompressDefaultOpts;
  d.backend = to_nvcomp_decompress_backend(opts.decompress_backend);
  return d;
}

} // namespace bftc::nvcomp_codec::low_level

namespace bftc::nvcomp_codec {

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

} // namespace bftc::nvcomp_codec
