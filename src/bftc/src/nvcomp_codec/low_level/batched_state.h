#pragma once
#include "nvcomp_codec/common/workspace_usage.h"

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace bftc::nvcomp_codec {

struct PendingBatchedCompressionImpl;
struct PendingBatchedDecompressionImpl;

} // namespace bftc::nvcomp_codec

namespace bftc::nvcomp_codec::low_level {

std::size_t low_level_max_chunk_bytes(CodecAlgorithm algorithm);
std::size_t low_level_chunk_count_for_bytes(std::size_t bytes, std::size_t chunk_size);
std::size_t low_level_packed_tensor_bound_bytes(
    const CodecOptions& opts,
    std::size_t uncompressed_bytes);
std::size_t low_level_packed_header_bytes(std::size_t num_subchunks);
std::size_t low_level_intermediate_chunk_slab_bound_bytes(
    const CodecOptions& opts,
    std::size_t uncompressed_bytes);
std::size_t low_level_pack_workspace_bound_bytes(
    std::size_t tensor_count,
    std::size_t subchunk_count);
std::size_t low_level_pack_tensor_workspace_bound_bytes(
    std::size_t tensor_count);
std::size_t low_level_pack_subchunk_workspace_bound_bytes(
    std::size_t subchunk_count);

struct LowLevelPackTensorDescriptor {
  std::uint8_t* output = nullptr;
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t header_bytes = 0;
  std::size_t span_bytes = 0; // includes inter-tensor padding in aggregate slabs
};

struct LowLevelPackWorkspace {
  CodecDeviceBufferOwner d_descs;
  CodecDeviceBufferOwner d_segment_begins;
  CodecDeviceBufferOwner d_aligned_chunk_sizes;
  CodecDeviceBufferOwner d_chunk_prefix_offsets;
  CodecDeviceBufferOwner d_cub_temp;
  std::size_t cub_temp_bytes = 0;
  std::vector<LowLevelPackTensorDescriptor> host_tensor_descs;
  std::vector<std::size_t> host_segment_begins;
};

class LowLevelBatchedSession {
 public:
  LowLevelBatchedSession(
      const BatchedCodecOptions& opts,
      cudaStream_t stream,
      int device);
  ~LowLevelBatchedSession();
  CodecWorkspaceUsage workspace_usage() const;
  // Terminal device retirement on the owning stream. Keep this session alive
  // until completion: host descriptor storage can still be read by queued copies.
  // No further codec operations may use the session after this call.
  void retire_device_workspace() noexcept;

  LowLevelBatchedSession(const LowLevelBatchedSession&) = delete;
  LowLevelBatchedSession& operator=(const LowLevelBatchedSession&) = delete;

 private:
  // Session-owned workspaces are only created when workspace_reuse is enabled.
  // Host pinned buffers here grow to the largest batch seen by this session and
  // are released with the session; they are intentionally not global caches.
  BatchedCodecOptions opts_;
  cudaStream_t stream_ = nullptr;
  int device_ = -1;
  std::size_t chunk_size_ = 0;

  std::size_t workspace_num_chunks_ = 0;
  std::size_t workspace_max_chunk_bytes_ = 0;
  // Official nvCOMP output-bound queries depend only on the session codec
  // options and subchunk size. Most batches contain many repeated full-size
  // chunks, so cache those exact query results for the session lifetime.
  std::unordered_map<std::size_t, std::size_t> compress_output_bound_cache_;
  CodecDeviceBufferOwner d_temp_{};
  CodecDeviceBufferOwner d_input_ptrs_{};
  CodecDeviceBufferOwner d_input_sizes_{};
  CodecDeviceBufferOwner d_output_ptrs_{};
  CodecDeviceBufferOwner d_output_sizes_{};
  CodecDeviceBufferOwner d_actual_uncomp_sizes_{};
  CodecDeviceBufferOwner d_statuses_{};
  PinnedSizeBuffer h_output_sizes_{0};
  PinnedByteBuffer h_descriptor_slab_{};
  const void** h_input_ptrs_ = nullptr;
  std::size_t* h_input_sizes_ = nullptr;
  void** h_output_ptrs_ = nullptr;
  std::size_t* h_descriptor_output_sizes_ = nullptr;
  PinnedByteBuffer h_statuses_{};
  nvcompStatus_t* h_statuses_ptr_ = nullptr;
  // Owns all intermediate LOW_LEVEL chunk outputs as one contiguous allocation.
  // chunk_bound_outputs_ contains non-owning per-subchunk views into this slab.
  DeviceBuffer chunk_output_slab_{};
  std::size_t chunk_output_stride_bytes_ = 0;
  std::vector<DeviceBuffer> chunk_bound_outputs_{};
  LowLevelPackWorkspace pack_workspace_{};

  void ensure_workspace(
      std::size_t num_chunks,
      std::size_t max_chunk_bytes,
      std::size_t temp_bytes,
      bool need_chunk_outputs,
      ScratchStats* scratch_stats,
      const std::vector<std::size_t>* chunk_output_bounds = nullptr);

  friend PendingBatchedCompression launch_compress_device_buffers_batched_low_level(
      const std::vector<BatchedInputBufferView>& inputs,
      const BatchedCodecOptions& opts,
      cudaStream_t stream,
      LowLevelBatchedSession* session);
  friend BatchedCodecResult finalize_compress_device_buffers_batched_low_level(
      PendingBatchedCompressionImpl& impl,
      cudaStream_t stream,
      bool stream_already_synchronized);
  friend PendingBatchedDecompression launch_decompress_device_buffers_batched_low_level(
      const BatchedCompressedBuffer& compressed,
      const std::vector<BatchedOutputBufferView>& outputs,
      const std::vector<std::size_t>& uncompressed_bytes,
      const BatchedCodecOptions& opts,
      cudaStream_t stream,
      LowLevelBatchedSession* session);
  friend void finalize_decompress_device_buffers_batched_low_level(
      PendingBatchedDecompressionImpl& impl,
      cudaStream_t stream,
      bool stream_already_synchronized);
};

PendingBatchedCompression launch_compress_device_buffers_batched_low_level(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* session);

BatchedCodecResult finalize_compress_device_buffers_batched_low_level(
    PendingBatchedCompressionImpl& impl,
    cudaStream_t stream,
    bool stream_already_synchronized);

PendingBatchedDecompression launch_decompress_device_buffers_batched_low_level(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* session);

void finalize_decompress_device_buffers_batched_low_level(
    PendingBatchedDecompressionImpl& impl,
    cudaStream_t stream,
    bool stream_already_synchronized);

void pack_low_level_compressed_tensors(
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    int device,
    bool reusable_outputs,
    std::size_t result_count,
    const std::vector<std::pair<std::size_t, std::size_t>>& tensor_ranges,
    std::size_t subchunk_count,
    const std::size_t* h_output_sizes,
    const void* single_chunk_source,
    const DeviceBuffer& d_chunk_output_ptrs,
    const DeviceBuffer& d_chunk_output_sizes,
    BatchedCodecResult& out,
    bool sync_after_pack,
    double& pack_sync_ms,
    ScratchStats* scratch_stats,
    LowLevelPackWorkspace* pack_workspace);

void launch_low_level_gpu_pack_async(
    const std::vector<LowLevelPackTensorDescriptor>& host_tensor_descs,
    const DeviceBuffer& d_chunk_output_ptrs,
    const DeviceBuffer& d_chunk_output_sizes,
    std::size_t subchunk_count,
    std::size_t payload_alignment,
    LowLevelPackWorkspace* workspace,
    ScratchStats* scratch_stats,
    cudaStream_t stream);

} // namespace bftc::nvcomp_codec::low_level

namespace bftc::nvcomp_codec {

using low_level::LowLevelBatchedSession;
using low_level::LowLevelPackTensorDescriptor;
using low_level::LowLevelPackWorkspace;
using low_level::finalize_compress_device_buffers_batched_low_level;
using low_level::finalize_decompress_device_buffers_batched_low_level;
using low_level::launch_compress_device_buffers_batched_low_level;
using low_level::launch_decompress_device_buffers_batched_low_level;
using low_level::launch_low_level_gpu_pack_async;
using low_level::low_level_chunk_count_for_bytes;
using low_level::low_level_intermediate_chunk_slab_bound_bytes;
using low_level::low_level_max_chunk_bytes;
using low_level::low_level_pack_workspace_bound_bytes;
using low_level::low_level_pack_tensor_workspace_bound_bytes;
using low_level::low_level_pack_subchunk_workspace_bound_bytes;
using low_level::low_level_packed_header_bytes;
using low_level::low_level_packed_tensor_bound_bytes;

} // namespace bftc::nvcomp_codec
