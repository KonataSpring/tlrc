#pragma once

#include "bftc/nvcomp_codec.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

namespace bftc::nvcomp_codec {

namespace high_level {
class HighLevelManagerSession;
} // namespace high_level
using HighLevelManagerSession = high_level::HighLevelManagerSession;
namespace low_level {
class LowLevelBatchedSession;
} // namespace low_level
using LowLevelBatchedSession = low_level::LowLevelBatchedSession;

struct BatchedCodecOptions {
  CodecOptions codec_opts{};
  BatchedCodecBackend backend = BatchedCodecBackend::LOW_LEVEL;

  int workspace_reuse = 0;
  int collect_scratch_metrics = 0;

  // Internal execution hint. A backend may place all exact-size tensor
  // outputs for one codec batch in a single owning allocation while exposing
  // non-owning per-tensor views through device_chunks. SINGLE_STREAM enables
  // this, as do batched representation workers. The default EXP MULTI_STREAM
  // path and SEQUENTIAL keep their native ownership models.
  int aggregate_compressed_outputs = 0;
};

struct BatchedInputBufferView {
  const uint8_t* ptr = nullptr;
  std::size_t bytes = 0;
};

struct BatchedOutputBufferView {
  uint8_t* ptr = nullptr;
  std::size_t bytes = 0;
};

struct ScratchStats {
  std::size_t current_bytes = 0;
  std::size_t peak_bytes = 0;
  std::size_t total_allocated_bytes = 0;
  std::size_t allocation_count = 0;
  std::size_t free_count = 0;
  std::size_t max_single_allocation_bytes = 0;
};

struct BatchedOwnedDeviceAllocation {
  DeviceBuffer buffer{};
  std::size_t tensor_begin = 0;
  std::size_t tensor_end = 0;
};

struct BatchedCompressedBuffer {
  // Non-owning tensor views consumed by the batched decompressor.
  std::vector<DeviceBuffer> device_chunks;
  std::vector<std::size_t> compressed_bytes;
  std::vector<std::vector<std::uint32_t>> low_level_subchunk_compressed_sizes;

  // When non-empty, these allocations own the storage referenced by
  // device_chunks. An OOM-retry result can contain more than one allocation.
  // When empty, each non-null device_chunks entry owns its allocation for
  // HIGH_LEVEL and non-aggregate LOW_LEVEL paths.
  std::vector<BatchedOwnedDeviceAllocation> owned_device_allocations;
};

struct BatchedCodecResult {
  BatchedCompressedBuffer compressed;
  ScratchStats scratch{};
  double finalize_sync_ms = 0.0;
};

struct BatchedCodecRetryLeaf {
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t retry_depth = 0;
  int from_oom_retry = 0;
  ScratchStats scratch{};
};

struct BatchedCodecRetryStats {
  std::size_t oom_retry_count = 0;
  std::size_t oom_retry_split_count = 0;
  std::size_t oom_retry_max_depth = 0;
  std::vector<BatchedCodecRetryLeaf> leaves;
};

struct PendingBatchedCompression {
  std::shared_ptr<void> impl;
};

struct PendingBatchedDecompression {
  std::shared_ptr<void> impl;
};

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    HighLevelManagerSession* high_level_session = nullptr,
    LowLevelBatchedSession* low_level_session = nullptr);

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized = false);

BatchedCodecResult compress_device_buffers_batched_with_oom_retry(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    HighLevelManagerSession* high_level_session = nullptr,
    LowLevelBatchedSession* low_level_session = nullptr);

PendingBatchedDecompression launch_decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    HighLevelManagerSession* high_level_session = nullptr,
    LowLevelBatchedSession* low_level_session = nullptr);

ScratchStats finalize_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized = false);

void decompress_device_buffers_batched_with_oom_retry(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    HighLevelManagerSession* high_level_session = nullptr,
    LowLevelBatchedSession* low_level_session = nullptr);

void free_batched_compressed_buffer(
    BatchedCompressedBuffer& buf,
    cudaStream_t stream = nullptr);

bool supports_batched_codec_backend(
    CodecAlgorithm algorithm,
    BatchedCodecBackend backend);

BatchedCodecBackend resolve_batched_codec_backend(
    const BatchedCodecOptions& opts);

} // namespace bftc::nvcomp_codec
