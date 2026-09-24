#include "tlrc/nvcomp_codec.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/codec_validation.h"

namespace tlrc {

CompressedBuffer compress_device_buffer(const uint8_t* input, std::size_t bytes,
                                   const CodecOptions& options, cudaStream_t stream) {
  nvcomp_codec::validate_codec_options(options);
  nvcomp_codec::BatchedCodecOptions opts;
  opts.codec_opts = options;
  auto pending = nvcomp_codec::launch_compress_device_buffers_batched({{input, bytes}}, opts, stream);
  auto result = nvcomp_codec::finalize_compress_device_buffers_batched(pending, stream);
  nvcomp_codec::BatchedCompressedBufferCleanupGuard guard(result.compressed, stream);
  CompressedBuffer out;
  common::check_cuda(cudaGetDevice(&out.device), "codec allocation device");
  out.compressed_bytes = result.compressed.compressed_bytes.at(0);
  out.low_level_subchunk_compressed_sizes =
      result.compressed.low_level_subchunk_compressed_sizes.at(0);
  out.d_buffer = result.compressed.device_chunks.at(0);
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
  auto pending = nvcomp_codec::launch_decompress_device_buffers_batched(
      view, {{output, bytes}}, {bytes}, opts, stream);
  nvcomp_codec::finalize_decompress_device_buffers_batched(pending, stream);
}

void free_compressed_buffer(CompressedBuffer& buffer) {
  common::ScopedDeviceNoThrow device(buffer.device);
  if (device.ready() && buffer.d_buffer.ptr)
    common::free_raw_device_buffer_noexcept(buffer.d_buffer, nullptr, false);
  buffer = {};
}


}  // namespace tlrc
