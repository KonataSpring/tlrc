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

namespace bftc::nvcomp_codec::low_level {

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
    LowLevelPackWorkspace* pack_workspace) {
  const std::size_t payload_alignment =
      low_level_payload_alignment(opts.codec_opts);
  if (tensor_ranges.size() != result_count) {
    throw_runtime(
        "LOW_LEVEL pack tensor range count does not match result count");
  }
  if (subchunk_count != 0 && h_output_sizes == nullptr) {
    throw_runtime("LOW_LEVEL pack output-size table is null");
  }
  std::size_t expected_range_begin = 0;
  for (std::size_t tensor_index = 0; tensor_index < result_count;
       ++tensor_index) {
    const auto& range = tensor_ranges[tensor_index];
    if (range.first != expected_range_begin || range.second < range.first ||
        range.second > subchunk_count) {
      throw_runtime(
          "LOW_LEVEL pack tensor ranges do not form a canonical sub-chunk partition");
    }
    expected_range_begin = range.second;
  }
  if (expected_range_begin != subchunk_count) {
    throw_runtime(
        "LOW_LEVEL pack tensor ranges do not cover every sub-chunk");
  }
  std::vector<LowLevelPackTensorDescriptor> local_pack_descs;
  auto& pack_descs =
      pack_workspace != nullptr ? pack_workspace->host_tensor_descs : local_pack_descs;
  pack_descs.clear();
  pack_descs.reserve(result_count);
  std::vector<std::size_t> packed_sizes(result_count, 0);
  std::vector<std::size_t> header_region_sizes(result_count, 0);

  for (std::size_t tensor_index = 0; tensor_index < result_count; ++tensor_index) {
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

    packed_sizes[tensor_index] = packed_bytes;
    header_region_sizes[tensor_index] = align_up(
        low_level_packed_header_bytes(num_subchunks),
        payload_alignment);
    out.compressed.compressed_bytes[tensor_index] = packed_bytes;
  }

  if (opts.aggregate_compressed_outputs != 0) {
    std::vector<std::size_t> packed_offsets(result_count, 0);
    std::size_t packed_slab_bytes = 0;
    for (std::size_t tensor_index = 0; tensor_index < result_count; ++tensor_index) {
      if (packed_sizes[tensor_index] == 0) {
        continue;
      }
      packed_slab_bytes = align_up(packed_slab_bytes, payload_alignment);
      packed_offsets[tensor_index] = packed_slab_bytes;
      packed_slab_bytes = checked_size_add(
          packed_slab_bytes,
          packed_sizes[tensor_index],
          "LOW_LEVEL aggregate packed output bytes");
    }

    DeviceBuffer packed_slab;
    if (reusable_outputs) {
      packed_slab = common::acquire_workspace_reuse_buffer(
          device,
          packed_slab_bytes,
          stream);
    } else if (packed_slab_bytes != 0) {
      packed_slab.bytes = packed_slab_bytes;
      check_cuda(
          cudaMalloc(&packed_slab.ptr, packed_slab_bytes),
          "cudaMalloc failed for LOW_LEVEL aggregate packed output");
    }
    DeviceBufferCleanupGuard packed_slab_cleanup(
        packed_slab,
        reusable_outputs,
        device,
        stream);

    if (reusable_outputs && packed_slab.ptr != nullptr) {
      common::register_workspace_reuse_buffer(packed_slab, device);
    }
    if (packed_slab.ptr != nullptr) {
      out.compressed.owned_device_allocations.push_back(
          BatchedOwnedDeviceAllocation{packed_slab, 0, result_count});
    }
    // Ownership has transferred to out.compressed. From this point onward,
    // its cleanup guard is the only object allowed to release the slab.
    packed_slab_cleanup.dismiss();
    auto* packed_slab_base = static_cast<std::uint8_t*>(packed_slab.ptr);
    for (std::size_t tensor_index = 0; tensor_index < result_count; ++tensor_index) {
      if (packed_sizes[tensor_index] == 0) {
        continue;
      }
      const auto& range = tensor_ranges[tensor_index];
      DeviceBuffer packed_view{
          packed_slab_base + packed_offsets[tensor_index],
          packed_sizes[tensor_index]};
      out.compressed.device_chunks[tensor_index] = packed_view;
      pack_descs.push_back(LowLevelPackTensorDescriptor{
          static_cast<std::uint8_t*>(packed_view.ptr),
          range.first,
          range.second,
          header_region_sizes[tensor_index],
          std::min(align_up(packed_sizes[tensor_index], payload_alignment),
                   packed_slab_bytes - packed_offsets[tensor_index])});
    }
  } else {
    for (std::size_t tensor_index = 0; tensor_index < result_count; ++tensor_index) {
      if (packed_sizes[tensor_index] == 0) {
        continue;
      }
      const auto& range = tensor_ranges[tensor_index];

      DeviceBuffer packed_buf;
      if (reusable_outputs) {
        packed_buf = common::acquire_workspace_reuse_buffer(
            device,
            packed_sizes[tensor_index],
            stream);
      } else {
        packed_buf.bytes = packed_sizes[tensor_index];
        check_cuda(
            cudaMalloc(&packed_buf.ptr, packed_buf.bytes),
            "cudaMalloc failed for LOW_LEVEL packed tensor output");
      }
      DeviceBufferCleanupGuard packed_cleanup(
          packed_buf,
          reusable_outputs,
          device,
          stream);

      pack_descs.push_back(LowLevelPackTensorDescriptor{
          static_cast<std::uint8_t*>(packed_buf.ptr),
          range.first,
          range.second,
          header_region_sizes[tensor_index],
          packed_sizes[tensor_index]});

      if (reusable_outputs && packed_buf.ptr != nullptr) {
        common::register_workspace_reuse_buffer(packed_buf, device);
      }

      out.compressed.device_chunks[tensor_index] = packed_buf;
      packed_cleanup.dismiss();
    }
  }

  if (subchunk_count == 1) {
    if (pack_descs.size() != 1 || single_chunk_source == nullptr)
      throw_runtime("single-subchunk packing requires exactly one source and destination");
    const auto& desc = pack_descs.front();
    const auto bytes = h_output_sizes[0];
    if (desc.header_bytes != 0)
      check_cuda(cudaMemsetAsync(desc.output, 0, desc.header_bytes, stream), "zero single pack header");
    check_cuda(cudaMemcpyAsync(desc.output + desc.header_bytes, single_chunk_source, bytes,
                               cudaMemcpyDeviceToDevice, stream), "pack single subchunk");
    const auto end = desc.header_bytes + bytes;
    if (end < desc.span_bytes)
      check_cuda(cudaMemsetAsync(desc.output + end, 0, desc.span_bytes - end, stream), "zero single pack padding");
  } else if (subchunk_count != 0) {
    launch_low_level_gpu_pack_async(
        pack_descs,
        d_chunk_output_ptrs,
        d_chunk_output_sizes,
        subchunk_count,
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

} // namespace bftc::nvcomp_codec::low_level
