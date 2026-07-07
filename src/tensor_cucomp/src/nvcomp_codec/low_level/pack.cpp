#include "nvcomp_codec/low_level/runtime_helpers.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/workspace.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace tensor_cucomp::nvcomp_codec::low_level {

void pack_low_level_compressed_tensors(
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    int device,
    bool reusable_outputs,
    std::size_t result_count,
    const std::vector<std::pair<std::size_t, std::size_t>>& tensor_ranges,
    const std::size_t* h_output_sizes,
    const DeviceBuffer& d_chunk_output_ptrs,
    const DeviceBuffer& d_chunk_output_sizes,
    BatchedCodecResult& out,
    bool sync_after_pack,
    double& pack_sync_ms,
    ScratchStats* scratch_stats,
    LowLevelPackWorkspace* pack_workspace) {
  const std::size_t payload_alignment =
      low_level_payload_alignment(opts.codec_opts);
  std::vector<LowLevelPackTensorDescriptor> local_pack_descs;
  auto& pack_descs =
      pack_workspace != nullptr ? pack_workspace->host_tensor_descs : local_pack_descs;
  pack_descs.clear();
  pack_descs.reserve(result_count);
  std::size_t pack_subchunk_count = 0;

  for (std::size_t tensor_index = 0; tensor_index < result_count; ++tensor_index) {
    if (tensor_index >= tensor_ranges.size()) {
      break;
    }
    const auto& range = tensor_ranges[tensor_index];
    if (range.first >= range.second) {
      continue;
    }
    const std::size_t num_subchunks = range.second - range.first;
    auto& stored_sizes =
        out.compressed.low_level_subchunk_compressed_sizes[tensor_index];
    stored_sizes.clear();
    stored_sizes.reserve(num_subchunks);
    std::size_t packed_bytes = align_up(
        low_level_packed_header_bytes(num_subchunks),
        payload_alignment);
    for (std::size_t local = range.first; local < range.second; ++local) {
      packed_bytes = align_up(packed_bytes, payload_alignment);
      if (h_output_sizes[local] >
          static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw_runtime("LOW_LEVEL compressed sub-chunk size exceeds uint32 range");
      }
      stored_sizes.push_back(static_cast<std::uint32_t>(h_output_sizes[local]));
      packed_bytes = checked_size_add(
          packed_bytes,
          h_output_sizes[local],
          "LOW_LEVEL packed tensor bytes");
    }

    DeviceBuffer packed_buf;
    if (reusable_outputs) {
      packed_buf = common::acquire_workspace_reuse_buffer(device, packed_bytes, stream);
    } else {
      packed_buf.bytes = packed_bytes;
      check_cuda(
          cudaMalloc(&packed_buf.ptr, packed_bytes),
          "cudaMalloc failed for LOW_LEVEL packed tensor output");
    }
    DeviceBufferCleanupGuard packed_cleanup(packed_buf, reusable_outputs, device, stream);

    const std::size_t header_region_bytes = align_up(
        low_level_packed_header_bytes(num_subchunks),
        payload_alignment);
    pack_descs.push_back(LowLevelPackTensorDescriptor{
        static_cast<std::uint8_t*>(packed_buf.ptr),
        range.first,
        range.second,
        header_region_bytes});
    pack_subchunk_count = std::max(pack_subchunk_count, range.second);

    if (reusable_outputs && packed_buf.ptr != nullptr) {
      common::register_workspace_reuse_buffer(packed_buf, device);
    }

    out.compressed.device_chunks[tensor_index] = packed_buf;
    out.compressed.compressed_bytes[tensor_index] = packed_bytes;
    packed_cleanup.dismiss();
  }

  if (pack_subchunk_count != 0) {
    launch_low_level_gpu_pack_async(
        pack_descs,
        d_chunk_output_ptrs,
        d_chunk_output_sizes,
        pack_subchunk_count,
        payload_alignment,
        pack_workspace,
        scratch_stats,
        stream);
  }

  if (sync_after_pack) {
    const auto pack_sync_start = std::chrono::steady_clock::now();
    check_cuda(cudaStreamSynchronize(stream), "LOW_LEVEL pack sync failed");
    pack_sync_ms += low_level_host_elapsed_ms(
        pack_sync_start,
        std::chrono::steady_clock::now());
  }
}

} // namespace tensor_cucomp::nvcomp_codec::low_level
