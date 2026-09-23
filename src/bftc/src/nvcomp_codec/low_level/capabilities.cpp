#include "nvcomp_codec/low_level/capabilities.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_error.h"
namespace bftc::nvcomp_codec {
namespace nc = bftc::nvcomp_codec;
CodecAlignments codec_alignments(const CodecOptions& opts, CodecOperation operation) {
  if (operation != CodecOperation::COMPRESS && operation != CodecOperation::DECOMPRESS)
    common::throw_invalid("invalid codec operation");
  const bool compress = operation == CodecOperation::COMPRESS;
  nvcompAlignmentRequirements_t alignment{};
  nvcompStatus_t status = nvcompErrorNotSupported;
#define BFTC_ALIGN_CASE(Kind, Name, CompressOpts, DecompressOpts)                               \
  case CodecAlgorithm::Kind:                                                                    \
    status =                                                                                    \
        compress                                                                                \
            ? nvcompBatched##Name##CompressGetRequiredAlignments(CompressOpts, &alignment)      \
            : nvcompBatched##Name##DecompressGetRequiredAlignments(DecompressOpts, &alignment); \
    break
  switch (opts.algorithm) {
    BFTC_ALIGN_CASE(ANS, ANS, nc::make_low_level_ans_compress_opts(opts),
                    nc::make_low_level_ans_decompress_opts(opts));
    BFTC_ALIGN_CASE(BITCOMP, Bitcomp, nc::make_low_level_bitcomp_compress_opts(opts),
                    nc::make_low_level_bitcomp_decompress_opts(opts));
    BFTC_ALIGN_CASE(CASCADED, Cascaded, nc::make_low_level_cascaded_compress_opts(opts),
                    nc::make_low_level_cascaded_decompress_opts(opts));
    BFTC_ALIGN_CASE(DEFLATE, Deflate, nc::make_low_level_deflate_compress_opts(opts),
                    nc::make_low_level_deflate_decompress_opts(opts));
    BFTC_ALIGN_CASE(GDEFLATE, Gdeflate, nc::make_low_level_gdeflate_compress_opts(opts),
                    nc::make_low_level_gdeflate_decompress_opts(opts));
    BFTC_ALIGN_CASE(LZ4, LZ4, nc::make_low_level_lz4_compress_opts(opts),
                    nc::make_low_level_lz4_decompress_opts(opts));
    BFTC_ALIGN_CASE(SNAPPY, Snappy, nvcompBatchedSnappyCompressDefaultOpts,
                    nc::low_level::make_low_level_snappy_decompress_opts(opts));
    BFTC_ALIGN_CASE(ZSTD, Zstd, nvcompBatchedZstdCompressDefaultOpts,
                    nc::low_level::make_low_level_zstd_decompress_opts(opts));
  }
#undef BFTC_ALIGN_CASE
  check_nvcomp(status, "query codec input/output/temp alignments");
  if (!alignment.input || !alignment.output || !alignment.temp)
    common::throw_runtime("nvCOMP returned zero alignment");
  return {alignment.input, alignment.output, alignment.temp};
}

CodecChunkLimits codec_chunk_limits(CodecAlgorithm algorithm) {
#define BFTC_LIMIT_CASE(Kind, Name) \
  case CodecAlgorithm::Kind: return {nvcomp##Name##CompressionMaxAllowedChunkSize, \
      nvcomp##Name##DecompressionMaxAllowedChunkSize, nvcomp##Name##DecompressionMaxAllowedChunkSize}
  switch (algorithm) {
    BFTC_LIMIT_CASE(ANS, ANS);
    BFTC_LIMIT_CASE(BITCOMP, Bitcomp);
    BFTC_LIMIT_CASE(CASCADED, Cascaded);
    BFTC_LIMIT_CASE(DEFLATE, Deflate);
    BFTC_LIMIT_CASE(GDEFLATE, Gdeflate);
    BFTC_LIMIT_CASE(LZ4, LZ4);
    BFTC_LIMIT_CASE(SNAPPY, Snappy);
    BFTC_LIMIT_CASE(ZSTD, Zstd);
  }
#undef BFTC_LIMIT_CASE
  common::throw_invalid("invalid codec algorithm for chunk limits");
}

void validate_codec_chunk_size(const CodecOptions& opts, CodecOperation operation) {
  const auto limits = codec_chunk_limits(opts.algorithm);
  std::size_t maximum = 0;
  switch (operation) {
    case CodecOperation::COMPRESS: maximum = limits.compression_input; break;
    case CodecOperation::DECOMPRESS: maximum = limits.decompression_output; break;
    default: common::throw_invalid("invalid codec operation");
  }
  if (!opts.chunk_size || opts.chunk_size > maximum)
    common::throw_invalid("codec_opts.chunk_size exceeds the supported operation range (1.." +
                          std::to_string(maximum) + " bytes)");
}

void validate_codec_buffer_alignment(const void* ptr, std::size_t bytes,
                                     std::size_t alignment, const char* role) {
  if (!alignment || (bytes && (!ptr || reinterpret_cast<std::uintptr_t>(ptr) % alignment)))
    common::throw_invalid(std::string(role) + " violates nvCOMP alignment " + std::to_string(alignment));
}

void validate_codec_decompression_sizes(std::size_t compressed, std::size_t uncompressed,
                                       const CodecChunkLimits& limits) {
  if (compressed > limits.decompression_input || uncompressed > limits.decompression_output)
    common::throw_invalid("codec decompression chunk exceeds compressed-input or output limit");
}
}
