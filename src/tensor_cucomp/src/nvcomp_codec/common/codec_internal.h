#pragma once

#include "nvcomp_codec.h"

#include <cuda_runtime.h>

#include <memory>
#include <string>

#include <nvcomp.hpp>
#include <nvcomp/ans.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/cascaded.hpp>
#include <nvcomp/deflate.hpp>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/zstd.hpp>

namespace tensor_cucomp {

[[noreturn]] void throw_invalid(const std::string& msg);
[[noreturn]] void throw_runtime(const std::string& msg);
void check_cuda(cudaError_t err, const char* msg);
std::string lower_ascii(std::string s);

class DeviceSizeValue {
 public:
  DeviceSizeValue() = default;
  explicit DeviceSizeValue(cudaStream_t stream, std::size_t host_value);
  ~DeviceSizeValue();

  DeviceSizeValue(const DeviceSizeValue&) = delete;
  DeviceSizeValue& operator=(const DeviceSizeValue&) = delete;

  DeviceSizeValue(DeviceSizeValue&& other) noexcept;
  DeviceSizeValue& operator=(DeviceSizeValue&& other) noexcept;

  static DeviceSizeValue allocate_empty(cudaStream_t stream);

  size_t* get() const;
  std::size_t copy_to_host() const;

 private:
  void reset() noexcept;

  size_t* ptr_ = nullptr;
  cudaStream_t stream_ = nullptr;
  int device_ = -1;
};

nvcompType_t to_nvcomp_type(DataType t);
nvcomp::ChecksumPolicy to_checksum_policy(ChecksumPolicy mode);
nvcomp::BitstreamKind to_bitstream_kind(BitstreamKind mode);
nvcompDecompressBackend_t to_backend(const std::string& backend_str);
nvcompANSType_t to_ans_type(ANSCompressionType t);

std::unique_ptr<nvcomp::nvcompManagerBase> make_manager(
    const CodecOptions& opts,
    cudaStream_t stream);

// Compress a single device buffer.
//
// shrink_output=true:
//   After the actual compressed size is known, the function allocates a
//   compact buffer sized to actual compressed bytes (workspace buffer pool
//   returns may be slightly larger), copies the compressed bytes over (D2D,
//   stream-ordered), and frees the original max-bound buffer. The returned
//   d_buffer is "right-sized": d_buffer.bytes >= compressed_bytes and
//   typically equals compressed_bytes (the workspace buffer pool may return a
//   slightly oversized cached buffer). Callers must use compressed_bytes
//   for the logical size of the data; d_buffer.bytes is only the size of
//   the underlying allocation. This is meant for SEQUENTIAL paths that must
//   hold the result alive across many tensors and cannot afford the
//   per-tensor max-bound overhead.
//
// shrink_output=false (default):
//   The returned d_buffer is the full max-bound buffer with d_buffer.bytes
//   set to the upper bound. compressed_bytes is the actual compressed size.
//   No extra alloc/copy.
CodecResult compress_device_buffer_with_workspace_reuse(
    const uint8_t* d_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream,
    int workspace_reuse,
    bool shrink_output = false);

inline std::size_t required_decompression_alignment(CodecAlgorithm algorithm) {
  static_cast<void>(algorithm);
  // Keep one conservative alignment across all codecs so payload layout and
  // manager-based decompression staging follow a single rule.
  return 8;
}

inline std::size_t required_decompression_alignment(const CodecOptions& opts) {
  return required_decompression_alignment(opts.algorithm);
}

} // namespace tensor_cucomp
