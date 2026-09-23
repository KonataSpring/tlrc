#include "bftc/nvcomp_codec.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/codec_validation.h"

namespace bftc {

CodecResult compress_device_buffer(const uint8_t* input, std::size_t bytes,
                                   const CodecOptions& options, cudaStream_t stream) {
  nvcomp_codec::validate_codec_options(options);
  nvcomp_codec::BatchedCodecOptions opts;
  opts.codec_opts = options;
  auto result = nvcomp_codec::compress_device_buffers_batched_with_oom_retry(
      {{input, bytes}}, opts, stream, nullptr);
  nvcomp_codec::BatchedCompressedBufferCleanupGuard guard(result.compressed, stream);
  CodecResult out;
  common::check_cuda(cudaGetDevice(&out.compressed.device), "codec allocation device");
  out.compressed.compressed_bytes = result.compressed.compressed_bytes.at(0);
  out.compressed.low_level_subchunk_compressed_sizes =
      result.compressed.low_level_subchunk_compressed_sizes.at(0);
  out.compressed.d_buffer = result.compressed.device_chunks.at(0);
  result.compressed.device_chunks[0] = {};
  guard.dismiss();  // The sole owning allocation was transferred, with no pending work.
  return out;
}

void decompress_device_buffer(const CompressedBuffer& compressed, uint8_t* output,
                              std::size_t bytes, const CodecOptions& options, cudaStream_t stream) {
  nvcomp_codec::validate_codec_options(options);
  nvcomp_codec::BatchedCodecOptions opts;
  opts.codec_opts = options;
  nvcomp_codec::BatchedCompressedBuffer view;
  view.device_chunks = {compressed.d_buffer};
  view.compressed_bytes = {compressed.compressed_bytes};
  view.low_level_subchunk_compressed_sizes = {compressed.low_level_subchunk_compressed_sizes};
  nvcomp_codec::decompress_device_buffers_batched_with_oom_retry(
      view, {{output, bytes}}, {bytes}, opts, stream, nullptr);
}

void free_compressed_buffer(CompressedBuffer& buffer) {
  common::ScopedDeviceNoThrow device(buffer.device);
  if (device.ready() && buffer.d_buffer.ptr)
    common::free_raw_device_buffer_noexcept(buffer.d_buffer, nullptr, false);
  buffer = {};
}

void free_codec_result(CodecResult& result) { free_compressed_buffer(result.compressed); }

}  // namespace bftc
