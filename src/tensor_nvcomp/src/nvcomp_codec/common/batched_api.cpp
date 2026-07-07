#include "common/workspace_pool.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_options.h"

namespace tensor_nvcomp::nvcomp_codec::batched {

void free_batched_compressed_buffer(BatchedCompressedBuffer& buf, cudaStream_t stream) {
  for (std::size_t i = 0; i < buf.device_chunks.size(); ++i) {
    if (buf.device_chunks[i].ptr != nullptr) {
      if (!common::try_release_workspace_reuse_buffer(buf.device_chunks[i], stream)) {
        cudaFree(buf.device_chunks[i].ptr);
        buf.device_chunks[i].ptr = nullptr;
        buf.device_chunks[i].bytes = 0;
      }
    }
  }
  buf.device_chunks.clear();
  buf.compressed_bytes.clear();
  buf.low_level_subchunk_compressed_sizes.clear();
}

bool supports_batched_codec_backend(CodecAlgorithm algorithm, BatchedCodecBackend backend) {
  switch (backend) {
    case BatchedCodecBackend::HIGH_LEVEL:
      switch (algorithm) {
        case CodecAlgorithm::ANS:
        case CodecAlgorithm::BITCOMP:
        case CodecAlgorithm::LZ4:
        case CodecAlgorithm::SNAPPY:
        case CodecAlgorithm::DEFLATE:
        case CodecAlgorithm::GDEFLATE:
        case CodecAlgorithm::ZSTD:
        case CodecAlgorithm::CASCADED:
          return true;
        default:
          return false;
      }
    case BatchedCodecBackend::LOW_LEVEL:
      switch (algorithm) {
        case CodecAlgorithm::ANS:
        case CodecAlgorithm::BITCOMP:
        case CodecAlgorithm::LZ4:
        case CodecAlgorithm::SNAPPY:
        case CodecAlgorithm::DEFLATE:
        case CodecAlgorithm::GDEFLATE:
        case CodecAlgorithm::ZSTD:
        case CodecAlgorithm::CASCADED:
          return true;
        default:
          return false;
      }
    default:
      return false;
  }
}

BatchedCodecBackend resolve_batched_codec_backend(const BatchedCodecOptions& opts) {
  return nvcomp_codec::resolve_batched_codec_backend_checked(opts);
}

} // namespace tensor_nvcomp::nvcomp_codec::batched

namespace tensor_nvcomp::nvcomp_codec {

void free_batched_compressed_buffer(BatchedCompressedBuffer& buf, cudaStream_t stream) {
  batched::free_batched_compressed_buffer(buf, stream);
}

bool supports_batched_codec_backend(CodecAlgorithm algorithm, BatchedCodecBackend backend) {
  return batched::supports_batched_codec_backend(algorithm, backend);
}

BatchedCodecBackend resolve_batched_codec_backend(const BatchedCodecOptions& opts) {
  return batched::resolve_batched_codec_backend(opts);
}

} // namespace tensor_nvcomp::nvcomp_codec
