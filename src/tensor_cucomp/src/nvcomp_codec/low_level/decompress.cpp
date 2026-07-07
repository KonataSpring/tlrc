#include "nvcomp_codec/low_level/runtime_helpers.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/launch.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/workspace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace tensor_cucomp::nvcomp_codec::low_level {
namespace {

struct LowLevelDecompressDescriptorStats {
  std::size_t num_chunks = 0;
  std::size_t max_uncompressed_chunk_bytes = 0;
  std::size_t total_uncompressed_bytes = 0;
};

LowLevelDecompressDescriptorStats build_low_level_decompress_descriptors(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    std::size_t chunk_size,
    std::size_t payload_alignment,
    LowLevelHostDescriptorViews* views) {
  LowLevelDecompressDescriptorStats stats;
  std::size_t descriptor_index = 0;
  for (std::size_t tensor_index = 0; tensor_index < outputs.size(); ++tensor_index) {
    if (uncompressed_bytes[tensor_index] == 0) {
      continue;
    }
    const auto* packed_base =
        static_cast<const std::uint8_t*>(compressed.device_chunks[tensor_index].ptr);
    const std::size_t packed_bytes = compressed.compressed_bytes[tensor_index];
    const auto& compressed_sizes =
        compressed.low_level_subchunk_compressed_sizes[tensor_index];
    if (compressed_sizes.empty()) {
      throw_runtime(
          "LOW_LEVEL packed tensor metadata is missing sub-chunk compressed sizes");
    }
    const std::size_t expected_subchunks =
        low_level_chunk_count_for_bytes(uncompressed_bytes[tensor_index], chunk_size);
    if (compressed_sizes.size() != expected_subchunks) {
      throw_runtime("LOW_LEVEL packed tensor sub-chunk count mismatch");
    }

    std::size_t payload_offset = align_up(
        low_level_packed_header_bytes(compressed_sizes.size()),
        payload_alignment);
    for (std::size_t local = 0; local < compressed_sizes.size(); ++local) {
      payload_offset = align_up(payload_offset, payload_alignment);
      const std::size_t comp_bytes =
          static_cast<std::size_t>(compressed_sizes[local]);
      if (comp_bytes == 0) {
        throw_runtime("LOW_LEVEL packed tensor sub-chunk compressed size is 0");
      }
      if (payload_offset > packed_bytes || comp_bytes > packed_bytes - payload_offset) {
        throw_runtime("LOW_LEVEL packed tensor payload is truncated");
      }
      const std::size_t chunk_begin = local * chunk_size;
      const std::size_t uncomp_bytes = std::min(
          chunk_size,
          uncompressed_bytes[tensor_index] - chunk_begin);
      if (views != nullptr) {
        views->input_ptrs[descriptor_index] = packed_base + payload_offset;
        views->input_sizes[descriptor_index] = comp_bytes;
        views->output_ptrs[descriptor_index] = outputs[tensor_index].ptr + chunk_begin;
        views->output_sizes[descriptor_index] = uncomp_bytes;
      }
      ++descriptor_index;
      payload_offset += comp_bytes;
      stats.max_uncompressed_chunk_bytes =
          std::max(stats.max_uncompressed_chunk_bytes, uncomp_bytes);
      stats.total_uncompressed_bytes = checked_size_add(
          stats.total_uncompressed_bytes,
          uncomp_bytes,
          "LOW_LEVEL decompress total");
    }
  }
  stats.num_chunks = descriptor_index;
  return stats;
}

} // namespace

PendingBatchedDecompression launch_decompress_device_buffers_batched_low_level(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* session) {
  validate_low_level_batched_codec_options(opts);
  if (compressed.device_chunks.size() != outputs.size() ||
      compressed.device_chunks.size() != uncompressed_bytes.size() ||
      compressed.low_level_subchunk_compressed_sizes.size() != compressed.device_chunks.size()) {
    throw_invalid("LOW_LEVEL batched decompression input size mismatch");
  }

  auto impl = std::make_shared<PendingBatchedDecompressionImpl>();
  impl->stream = stream;
  impl->low_level_session = session;
  impl->low_level_pending = 1;
  impl->low_level_opts = opts;
  ScratchStats* scratch_stats =
      (opts.collect_scratch_metrics != 0) ? &impl->low_level_scratch : nullptr;

  const std::size_t chunk_size = std::max<std::size_t>(1, opts.codec_opts.chunk_size);
  const std::size_t payload_alignment =
      low_level_payload_alignment(opts.codec_opts);
  const LowLevelDecompressDescriptorStats descriptor_stats =
      build_low_level_decompress_descriptors(
          compressed,
          outputs,
          uncompressed_bytes,
          chunk_size,
          payload_alignment,
          nullptr);

  if (descriptor_stats.num_chunks == 0) {
    impl->completed_sync = true;
    impl->finalized = true;
    PendingBatchedDecompression pending;
    pending.impl = std::move(impl);
    return pending;
  }

  const std::size_t num_chunks = descriptor_stats.num_chunks;
  impl->low_level_num_chunks = num_chunks;
  const std::size_t temp_bytes = low_level_decompress_temp_bytes(
      opts.codec_opts,
      num_chunks,
      descriptor_stats.max_uncompressed_chunk_bytes,
      descriptor_stats.total_uncompressed_bytes);

  LowLevelHostDescriptorViews host_descriptors;
  CodecDeviceBufferOwner* d_comp_ptrs = nullptr;
  CodecDeviceBufferOwner* d_comp_sizes = nullptr;
  CodecDeviceBufferOwner* d_uncomp_ptrs = nullptr;
  CodecDeviceBufferOwner* d_uncomp_sizes = nullptr;
  CodecDeviceBufferOwner* d_actual_uncomp_sizes = nullptr;
  CodecDeviceBufferOwner* d_statuses = nullptr;
  CodecDeviceBufferOwner* d_temp = nullptr;
  if (session != nullptr) {
    session->ensure_workspace(
        num_chunks,
        descriptor_stats.max_uncompressed_chunk_bytes,
        temp_bytes,
        false,
        scratch_stats);
    d_comp_ptrs = &session->d_input_ptrs_;
    d_comp_sizes = &session->d_input_sizes_;
    d_uncomp_ptrs = &session->d_output_ptrs_;
    d_uncomp_sizes = &session->d_output_sizes_;
    d_actual_uncomp_sizes = &session->d_actual_uncomp_sizes_;
    d_statuses = &session->d_statuses_;
    d_temp = &session->d_temp_;
    host_descriptors.input_ptrs = session->h_input_ptrs_;
    host_descriptors.input_sizes = session->h_input_sizes_;
    host_descriptors.output_ptrs = session->h_output_ptrs_;
    host_descriptors.output_sizes = session->h_descriptor_output_sizes_;
    if (session->h_statuses_.size() < num_chunks) {
      session->h_statuses_.assign(num_chunks, nvcompSuccess);
    }
  } else {
    impl->low_level_owned_descriptors.emplace(
        low_level_descriptor_slab_bytes(num_chunks));
    host_descriptors =
        bind_low_level_descriptor_views(*impl->low_level_owned_descriptors, num_chunks);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(void*));
    impl->low_level_owned_comp_ptrs.emplace(num_chunks * sizeof(void*), stream, true);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(std::size_t));
    impl->low_level_owned_comp_sizes.emplace(num_chunks * sizeof(std::size_t), stream, true);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(void*));
    impl->low_level_owned_uncomp_ptrs.emplace(num_chunks * sizeof(void*), stream, true);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(std::size_t));
    impl->low_level_owned_uncomp_sizes.emplace(num_chunks * sizeof(std::size_t), stream, true);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(std::size_t));
    impl->low_level_owned_actual_uncomp_sizes.emplace(
        num_chunks * sizeof(std::size_t),
        stream,
        true);
    record_scratch_allocation(scratch_stats, num_chunks * sizeof(nvcompStatus_t));
    impl->low_level_owned_statuses.emplace(num_chunks * sizeof(nvcompStatus_t), stream, true);
    record_scratch_allocation(scratch_stats, temp_bytes);
    impl->low_level_owned_temp.emplace(temp_bytes, stream, true);
    d_comp_ptrs = &*impl->low_level_owned_comp_ptrs;
    d_comp_sizes = &*impl->low_level_owned_comp_sizes;
    d_uncomp_ptrs = &*impl->low_level_owned_uncomp_ptrs;
    d_uncomp_sizes = &*impl->low_level_owned_uncomp_sizes;
    d_actual_uncomp_sizes = &*impl->low_level_owned_actual_uncomp_sizes;
    d_statuses = &*impl->low_level_owned_statuses;
    d_temp = &*impl->low_level_owned_temp;
  }

  build_low_level_decompress_descriptors(
      compressed,
      outputs,
      uncompressed_bytes,
      chunk_size,
      payload_alignment,
      &host_descriptors);

  check_cuda(
      cudaMemcpyAsync(
          d_comp_ptrs->buf.ptr,
          host_descriptors.input_ptrs,
          num_chunks * sizeof(void*),
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL decompress comp pointers");
  check_cuda(
      cudaMemcpyAsync(
          d_comp_sizes->buf.ptr,
          host_descriptors.input_sizes,
          num_chunks * sizeof(std::size_t),
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL decompress comp sizes");
  check_cuda(
      cudaMemcpyAsync(
          d_uncomp_ptrs->buf.ptr,
          host_descriptors.output_ptrs,
          num_chunks * sizeof(void*),
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL decompress uncomp pointers");
  check_cuda(
      cudaMemcpyAsync(
          d_uncomp_sizes->buf.ptr,
          host_descriptors.output_sizes,
          num_chunks * sizeof(std::size_t),
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL decompress uncomp sizes");

  launch_low_level_decompress_async(
      opts.codec_opts,
      *d_comp_ptrs,
      *d_comp_sizes,
      *d_uncomp_ptrs,
      *d_uncomp_sizes,
      *d_actual_uncomp_sizes,
      descriptor_stats.max_uncompressed_chunk_bytes,
      num_chunks,
      *d_temp,
      temp_bytes,
      *d_statuses,
      stream);

  PendingBatchedDecompression pending;
  pending.impl = std::move(impl);
  return pending;
}

void finalize_decompress_device_buffers_batched_low_level(
    PendingBatchedDecompressionImpl& impl,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!impl.low_level_pending) {
    return;
  }
  if (impl.low_level_num_chunks == 0) {
    impl.finalized = true;
    return;
  }
  if (!stream_already_synchronized) {
    check_cuda(cudaStreamSynchronize(stream), "LOW_LEVEL decompression sync failed");
  }

  CodecDeviceBufferOwner* d_statuses = nullptr;
  if (impl.low_level_session != nullptr) {
    d_statuses = &impl.low_level_session->d_statuses_;
  } else if (impl.low_level_owned_statuses.has_value()) {
    d_statuses = &*impl.low_level_owned_statuses;
  } else {
    throw_runtime("internal error: LOW_LEVEL decompress finalize missing status buffer");
  }

  std::vector<nvcompStatus_t> local_h_statuses;
  std::vector<nvcompStatus_t>* h_statuses = &local_h_statuses;
  if (impl.low_level_session != nullptr) {
    h_statuses = &impl.low_level_session->h_statuses_;
  }
  h_statuses->assign(impl.low_level_num_chunks, nvcompSuccess);
  check_cuda(
      cudaMemcpy(
          h_statuses->data(),
          d_statuses->buf.ptr,
          impl.low_level_num_chunks * sizeof(nvcompStatus_t),
          cudaMemcpyDeviceToHost),
      "cudaMemcpy failed for LOW_LEVEL decompress statuses");
  check_low_level_statuses(*h_statuses);
  ScratchStats* scratch_stats =
      (impl.low_level_opts.collect_scratch_metrics != 0) ? &impl.low_level_scratch : nullptr;
  record_owned_decompression_scratch_frees(impl, scratch_stats);
  impl.finalized = true;
}

void decompress_device_buffers_batched_low_level(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* session) {
  auto pending = launch_decompress_device_buffers_batched_low_level(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      session);
  auto impl = std::static_pointer_cast<PendingBatchedDecompressionImpl>(pending.impl);
  if (!impl->completed_sync) {
    finalize_decompress_device_buffers_batched_low_level(*impl, stream, false);
  }
}

} // namespace tensor_cucomp::nvcomp_codec::low_level
