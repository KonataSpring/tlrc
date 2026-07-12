#include "nvcomp_codec.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/codec_internal.h"
#include "nvcomp_codec/high_level/single_buffer.h"

#include <cstdint>
#include <string>

namespace tensor_cucomp::nvcomp_codec::high_level {
namespace {

bool is_nvcomp_compressed_input_aligned(
    const void* ptr,
    std::size_t required_alignment) {
  if (required_alignment <= 1) {
    return true;
  }
  return (reinterpret_cast<std::uintptr_t>(ptr) % required_alignment) == 0;
}

class AsyncDeviceBufferGuard {
 public:
  explicit AsyncDeviceBufferGuard(cudaStream_t stream) : stream_(stream) {}

  ~AsyncDeviceBufferGuard() {
    if (ptr_ != nullptr) {
      if (cudaFreeAsync(ptr_, stream_) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  AsyncDeviceBufferGuard(const AsyncDeviceBufferGuard&) = delete;
  AsyncDeviceBufferGuard& operator=(const AsyncDeviceBufferGuard&) = delete;

  void reset(void* ptr) {
    ptr_ = ptr;
  }

  void release() {
    ptr_ = nullptr;
  }

 private:
  void* ptr_ = nullptr;
  cudaStream_t stream_ = nullptr;
};

} // namespace

void decompress_device_buffer(
    const void* d_compressed,
    std::size_t compressed_bytes,
    uint8_t* d_output,
    std::size_t output_bytes,
    const CodecOptions& opts,
    cudaStream_t stream) {
  if (output_bytes == 0) {
    if (compressed_bytes != 0) {
      throw_invalid("decompress_device_buffer requires compressed_bytes == 0 when output_bytes == 0");
    }
    return;
  }
  auto manager = make_manager(opts, stream);
  auto decomp_config = launch_decompress_device_buffer_with_manager(
      *manager,
      d_compressed,
      compressed_bytes,
      d_output,
      output_bytes,
      opts,
      stream);
  check_cuda(
      cudaStreamSynchronize(stream),
      "single-buffer decompression sync failed");
  const nvcompStatus_t* status = decomp_config.get_status();
  if (status != nullptr && *status != nvcompSuccess) {
    throw_runtime("single-buffer decompression reported nvcomp error");
  }
}

nvcomp::DecompressionConfig launch_decompress_device_buffer_with_manager(
    nvcomp::nvcompManagerBase& manager,
    const void* d_compressed,
    std::size_t compressed_bytes,
    uint8_t* d_output,
    std::size_t output_bytes,
    const CodecOptions& opts,
    cudaStream_t stream) {
  if (output_bytes == 0) {
    if (compressed_bytes != 0) {
      throw_invalid("decompress_device_buffer requires compressed_bytes == 0 when output_bytes == 0");
    }
    return nvcomp::DecompressionConfig{};
  }
  if (d_compressed == nullptr) {
    throw_invalid("decompress_device_buffer requires non-null compressed input when output_bytes > 0");
  }
  if (d_output == nullptr) {
    throw_invalid("decompress_device_buffer requires non-null output when output_bytes > 0");
  }

  const uint8_t* decomp_input = static_cast<const uint8_t*>(d_compressed);
  const std::size_t required_alignment = required_decompression_alignment(opts);
  void* staged_compressed = nullptr;
  AsyncDeviceBufferGuard staged_guard(stream);
  if (compressed_bytes != 0 &&
      !is_nvcomp_compressed_input_aligned(decomp_input, required_alignment)) {
    check_cuda(
        cudaMallocAsync(&staged_compressed, compressed_bytes, stream),
        "cudaMallocAsync failed for aligned decompression staging");
    staged_guard.reset(staged_compressed);
    check_cuda(
        cudaMemcpyAsync(
            staged_compressed,
            d_compressed,
            compressed_bytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync failed for aligned decompression staging");
    decomp_input = static_cast<const uint8_t*>(staged_compressed);
  }

  DeviceSizeValue comp_size;
  size_t* comp_size_ptr = nullptr;
  if (opts.bitstream_mode == BitstreamKind::RAW) {
    comp_size = DeviceSizeValue(stream, compressed_bytes);
    comp_size_ptr = comp_size.get();
  }
  auto decomp_cfg = manager.configure_decompression(
      decomp_input, comp_size_ptr);
  common::StreamExceptionSyncGuard exception_sync_guard(stream);

  if (decomp_cfg.decomp_data_size != output_bytes) {
    throw_runtime(
        "decompressed size mismatch: expected " + std::to_string(output_bytes) +
        ", got " + std::to_string(decomp_cfg.decomp_data_size));
  }

  manager.decompress(
      d_output,
      decomp_input,
      decomp_cfg,
      comp_size_ptr);
  if (staged_compressed != nullptr) {
    check_cuda(
        cudaFreeAsync(staged_compressed, stream),
        "cudaFreeAsync failed for aligned decompression staging");
    staged_guard.release();
  }
  exception_sync_guard.dismiss();
  return decomp_cfg;
}

} // namespace tensor_cucomp::nvcomp_codec::high_level

namespace tensor_cucomp {

void decompress_device_buffer(
    const void* d_compressed,
    std::size_t compressed_bytes,
    uint8_t* d_output,
    std::size_t output_bytes,
    const CodecOptions& opts,
    cudaStream_t stream) {
  nvcomp_codec::high_level::decompress_device_buffer(
      d_compressed,
      compressed_bytes,
      d_output,
      output_bytes,
      opts,
      stream);
}

} // namespace tensor_cucomp
