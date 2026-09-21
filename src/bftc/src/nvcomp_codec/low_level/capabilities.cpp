#include "nvcomp_codec/low_level/capabilities.h"
#include "nvcomp_codec/low_level/nvcomp_options.h"
#include "common/common_internal.h"
namespace bftc::nvcomp_codec {
namespace nc = bftc::nvcomp_codec;
std::size_t codec_io_alignment(const CodecOptions& opts, bool compress) {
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
  if (status != nvcompSuccess)
    common::throw_invalid("nvCOMP rejected codec datatype/alignment options");
  return std::max<std::size_t>(1, compress ? alignment.input : alignment.output);
}

}
