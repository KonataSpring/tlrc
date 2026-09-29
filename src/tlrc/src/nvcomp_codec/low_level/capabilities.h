#pragma once
#include "tlrc/nvcomp_codec.h"
namespace tlrc::nvcomp_codec {
enum class CodecOperation { COMPRESS, DECOMPRESS };
struct CodecAlignments {
  std::size_t input = 1;
  std::size_t output = 1;
  std::size_t temp = 1;
};
struct CodecChunkLimits {
  std::size_t compression_input;
  std::size_t decompression_input;
  std::size_t decompression_output;
};
// Effective launch constraints: compressed buffers satisfy both vendor and
// packed-layout alignment. Planning and execution share this contract.
CodecAlignments codec_alignments(const CodecOptions& opts, CodecOperation operation);
CodecChunkLimits codec_chunk_limits(CodecAlgorithm algorithm);
void validate_codec_chunk_size(const CodecOptions& opts, CodecOperation operation);
void validate_codec_buffer_alignment(const void* ptr, std::size_t bytes,
                                     std::size_t alignment, const char* role);
void validate_codec_decompression_sizes(std::size_t compressed, std::size_t uncompressed,
                                       const CodecChunkLimits& limits);
}
