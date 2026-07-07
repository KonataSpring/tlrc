#include "nvcomp_codec/low_level/runtime_helpers.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/workspace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tensor_cucomp::nvcomp_codec::low_level {
namespace {

CodecDeviceBufferOwner& ensure_device_alloc(
    CodecDeviceBufferOwner& alloc,
    std::size_t bytes,
    ScratchStats* scratch_stats,
    cudaStream_t stream) {
  if (alloc.buf.bytes < bytes) {
    record_scratch_allocation(scratch_stats, bytes);
    record_scratch_free(scratch_stats, alloc.buf.bytes);
    alloc = CodecDeviceBufferOwner(bytes, stream, true);
  }
  return alloc;
}

} // namespace

void LowLevelBatchedSession::ensure_workspace(
    std::size_t num_chunks,
    std::size_t max_chunk_bytes,
    std::size_t temp_bytes,
    bool need_chunk_outputs,
    ScratchStats* scratch_stats,
    const std::vector<std::size_t>* chunk_output_bounds) {
  if (num_chunks > workspace_num_chunks_) {
    workspace_num_chunks_ = num_chunks;
    ensure_device_alloc(
        d_input_ptrs_,
        workspace_num_chunks_ * sizeof(void*),
        scratch_stats,
        stream_);
    ensure_device_alloc(
        d_input_sizes_,
        workspace_num_chunks_ * sizeof(std::size_t),
        scratch_stats,
        stream_);
    ensure_device_alloc(
        d_output_ptrs_,
        workspace_num_chunks_ * sizeof(void*),
        scratch_stats,
        stream_);
    ensure_device_alloc(
        d_output_sizes_,
        workspace_num_chunks_ * sizeof(std::size_t),
        scratch_stats,
        stream_);
    ensure_device_alloc(
        d_actual_uncomp_sizes_,
        workspace_num_chunks_ * sizeof(std::size_t),
        scratch_stats,
        stream_);
    ensure_device_alloc(
        d_statuses_,
        workspace_num_chunks_ * sizeof(nvcompStatus_t),
        scratch_stats,
        stream_);
    h_descriptor_slab_ =
        PinnedByteBuffer(low_level_descriptor_slab_bytes(workspace_num_chunks_));
    LowLevelHostDescriptorViews descriptor_views =
        bind_low_level_descriptor_views(h_descriptor_slab_, workspace_num_chunks_);
    h_input_ptrs_ = descriptor_views.input_ptrs;
    h_input_sizes_ = descriptor_views.input_sizes;
    h_output_ptrs_ = descriptor_views.output_ptrs;
    h_descriptor_output_sizes_ = descriptor_views.output_sizes;
    if (h_output_sizes_.count < workspace_num_chunks_) {
      h_output_sizes_ = PinnedSizeBuffer(workspace_num_chunks_);
    }
    if (h_statuses_.size() < workspace_num_chunks_) {
      h_statuses_.assign(workspace_num_chunks_, nvcompSuccess);
    }
  }

  if (max_chunk_bytes > workspace_max_chunk_bytes_) {
    workspace_max_chunk_bytes_ = max_chunk_bytes;
  }

  if (need_chunk_outputs && workspace_max_chunk_bytes_ != 0) {
    const bool reusable_outputs = (opts_.workspace_reuse != 0);
    const std::size_t payload_alignment =
        low_level_payload_alignment(opts_.codec_opts);
    std::size_t slab_bytes = 0;
    std::vector<std::size_t> offsets;

    if (chunk_output_bounds != nullptr &&
        chunk_output_bounds->size() == num_chunks) {
      offsets.assign(num_chunks, 0);
      for (std::size_t i = 0; i < num_chunks; ++i) {
        slab_bytes = align_up(slab_bytes, payload_alignment);
        offsets[i] = slab_bytes;
        slab_bytes = checked_size_add(
            slab_bytes,
            (*chunk_output_bounds)[i],
            "LOW_LEVEL exact session chunk output slab bytes");
      }
      chunk_output_stride_bytes_ = 0;
    } else {
      const std::size_t bound =
          low_level_compress_output_bound(opts_.codec_opts, workspace_max_chunk_bytes_);
      const std::size_t stride = align_up(bound, payload_alignment);
      slab_bytes =
          checked_size_mul(workspace_num_chunks_, stride, "LOW_LEVEL chunk output slab bytes");
      chunk_output_stride_bytes_ = stride;
    }

    if (chunk_output_slab_.bytes < slab_bytes) {
      record_scratch_allocation(scratch_stats, slab_bytes);
      record_scratch_free(scratch_stats, chunk_output_slab_.bytes);
      DeviceBuffer replacement =
          allocate_low_level_slab(slab_bytes, reusable_outputs, device_, stream_);
      DeviceBuffer old = chunk_output_slab_;
      chunk_output_slab_ = replacement;
      release_low_level_slab_noexcept(
          old,
          reusable_outputs,
          device_,
          stream_,
          /*synchronize_before_free=*/true);
    }
    if (chunk_output_bounds != nullptr &&
        chunk_output_bounds->size() == num_chunks) {
      rebuild_exact_slab_views(
          chunk_output_slab_,
          offsets,
          *chunk_output_bounds,
          chunk_bound_outputs_);
    } else {
      const std::size_t bound =
          low_level_compress_output_bound(opts_.codec_opts, workspace_max_chunk_bytes_);
      rebuild_uniform_slab_views(
          chunk_output_slab_,
          workspace_num_chunks_,
          chunk_output_stride_bytes_,
          bound,
          chunk_bound_outputs_);
    }
  }

  ensure_device_alloc(d_temp_, temp_bytes, scratch_stats, stream_);
}

LowLevelBatchedSession::LowLevelBatchedSession(
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    int device)
    : opts_(opts), stream_(stream), device_(device) {
  validate_low_level_batched_codec_options(opts_);
  chunk_size_ = std::max<std::size_t>(1, opts_.codec_opts.chunk_size);
}

LowLevelBatchedSession::~LowLevelBatchedSession() {
  if (chunk_output_slab_.ptr == nullptr) {
    chunk_bound_outputs_.clear();
    return;
  }

  const bool reusable_outputs = (opts_.workspace_reuse != 0);
  release_low_level_slab_noexcept(
      chunk_output_slab_,
      reusable_outputs,
      device_,
      stream_,
      /*synchronize_before_free=*/true);
  chunk_bound_outputs_.clear();
  chunk_output_stride_bytes_ = 0;
}

BatchedCodecResult LowLevelBatchedSession::compress_batched(
    const std::vector<BatchedInputBufferView>& inputs) {
  return compress_device_buffers_batched_low_level(inputs, opts_, stream_, this);
}

void LowLevelBatchedSession::decompress_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes) {
  decompress_device_buffers_batched_low_level(
      compressed,
      outputs,
      uncompressed_bytes,
      opts_,
      stream_,
      this);
}

} // namespace tensor_cucomp::nvcomp_codec::low_level
