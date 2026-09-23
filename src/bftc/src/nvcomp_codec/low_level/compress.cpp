#include "nvcomp_codec/low_level/runtime_helpers.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/launch.h"
#include "nvcomp_codec/low_level/size_queries.h"
#include "nvcomp_codec/low_level/subchunk_plan.h"
#include "nvcomp_codec/low_level/workspace.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bftc::nvcomp_codec::low_level {

PendingBatchedCompression launch_compress_device_buffers_batched_low_level(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* session) {
  validate_low_level_batched_codec_options(opts);
  validate_codec_chunk_size(opts.codec_opts, CodecOperation::COMPRESS);
  const auto alignment = codec_alignments(opts.codec_opts, CodecOperation::COMPRESS);
  if (low_level_payload_alignment(opts.codec_opts) % alignment.output)
    throw_invalid("metadata v6 packed layout cannot satisfy codec output alignment");

  auto impl = std::make_shared<PendingBatchedCompressionImpl>();
  impl->result_count = inputs.size();
  impl->stream = stream;
  impl->low_level_opts = opts;
  impl->low_level_session = session;
  impl->reusable_outputs = (opts.workspace_reuse != 0);
  ScratchStats* scratch_stats =
      (opts.collect_scratch_metrics != 0) ? &impl->low_level_scratch : nullptr;
  check_cuda(cudaGetDevice(&impl->device), "cudaGetDevice failed for LOW_LEVEL compression");
  if (session != nullptr) {
    impl->device = session->device_;
  }

  const std::size_t chunk_size = std::max<std::size_t>(1, opts.codec_opts.chunk_size);
  std::vector<LowLevelSubchunkDesc> subchunks;
  std::vector<LowLevelTensorChunkRange> tensor_ranges;
  build_low_level_subchunk_plan(inputs, chunk_size, subchunks, tensor_ranges);
  impl->low_level_tensor_ranges.assign(inputs.size(), {0, 0});
  for (std::size_t i = 0; i < tensor_ranges.size(); ++i) {
    impl->low_level_tensor_ranges[i] = {tensor_ranges[i].begin, tensor_ranges[i].end};
  }

  if (subchunks.empty()) {
    impl->completed_sync = true;
    impl->finalized = true;
    impl->completed_result.compressed.device_chunks.resize(inputs.size());
    impl->completed_result.compressed.compressed_bytes.assign(inputs.size(), 0);
    impl->completed_result.compressed.low_level_subchunk_compressed_sizes.assign(
        inputs.size(),
        std::vector<std::uint32_t>{});
    PendingBatchedCompression pending;
    pending.impl = std::move(impl);
    return pending;
  }
  validate_low_level_subchunk_inputs(subchunks, opts.codec_opts, alignment);
  impl->low_level_pending = 1;
  impl->low_level_subchunk_count = subchunks.size();
  const std::size_t pointer_table_bytes = checked_size_mul(
      subchunks.size(),
      sizeof(void*),
      "LOW_LEVEL compression pointer table bytes");
  const std::size_t size_table_bytes = checked_size_mul(
      subchunks.size(),
      sizeof(std::size_t),
      "LOW_LEVEL compression size table bytes");
  const std::size_t status_table_bytes = checked_size_mul(
      subchunks.size(),
      sizeof(nvcompStatus_t),
      "LOW_LEVEL compression status table bytes");

  LowLevelHostDescriptorViews host_descriptors;
  std::size_t max_input_bytes = 0;
  std::size_t total_input_bytes = 0;
  std::vector<std::size_t> subchunk_output_bounds;
  subchunk_output_bounds.reserve(subchunks.size());
  std::unordered_map<std::size_t, std::size_t> local_output_bound_cache;
  auto& output_bound_cache =
      (session != nullptr)
          ? session->compress_output_bound_cache_
          : local_output_bound_cache;
  for (const auto& subchunk : subchunks) {
    max_input_bytes = std::max(max_input_bytes, subchunk.input_bytes);
    total_input_bytes =
        checked_size_add(total_input_bytes, subchunk.input_bytes, "LOW_LEVEL sub-chunk input total");
    const auto cached = output_bound_cache.find(subchunk.input_bytes);
    const std::size_t output_bound =
        (cached != output_bound_cache.end())
            ? cached->second
            : output_bound_cache.emplace(
                  subchunk.input_bytes,
                  low_level_compress_output_bound(
                      opts.codec_opts,
                      subchunk.input_bytes))
                  .first->second;
    subchunk_output_bounds.push_back(output_bound);
  }

  const std::size_t temp_bytes = low_level_compress_temp_bytes(
      opts.codec_opts,
      subchunks.size(),
      max_input_bytes,
      total_input_bytes);

  if (session != nullptr) {
    session->ensure_workspace(
        subchunks.size(),
        max_input_bytes,
        temp_bytes,
        true,
        scratch_stats,
        &subchunk_output_bounds);
    host_descriptors.input_ptrs = session->h_input_ptrs_;
    host_descriptors.input_sizes = session->h_input_sizes_;
    host_descriptors.output_ptrs = session->h_output_ptrs_;
    host_descriptors.output_sizes = session->h_descriptor_output_sizes_;
    impl->low_level_h_output_sizes_ptr = session->h_output_sizes_.ptr;
    impl->low_level_h_statuses_ptr = session->h_statuses_ptr_;
  } else {
    impl->low_level_h_output_sizes = PinnedSizeBuffer(subchunks.size());
    impl->low_level_h_output_sizes_ptr = impl->low_level_h_output_sizes.ptr;
    impl->low_level_h_statuses = PinnedByteBuffer(status_table_bytes);
    impl->low_level_h_statuses_ptr =
        static_cast<nvcompStatus_t*>(impl->low_level_h_statuses.ptr);
    impl->low_level_owned_descriptors.emplace(
        low_level_descriptor_slab_bytes(subchunks.size()));
    host_descriptors =
        bind_low_level_descriptor_views(*impl->low_level_owned_descriptors, subchunks.size());
    const std::size_t payload_alignment =
        low_level_payload_alignment(opts.codec_opts);
    std::vector<std::size_t> output_offsets(subchunks.size(), 0);
    std::size_t slab_bytes = 0;
    for (std::size_t i = 0; i < subchunks.size(); ++i) {
      slab_bytes = align_up(slab_bytes, payload_alignment);
      output_offsets[i] = slab_bytes;
      slab_bytes = checked_size_add(
          slab_bytes,
          subchunk_output_bounds[i],
          "LOW_LEVEL exact chunk output slab bytes");
    }
    record_scratch_allocation(scratch_stats, slab_bytes);
    impl->low_level_owned_chunk_output_slab =
        allocate_low_level_slab(slab_bytes, impl->reusable_outputs, impl->device, stream);
    impl->low_level_owned_chunk_outputs.resize(subchunks.size());
    auto* slab_base =
        static_cast<std::uint8_t*>(impl->low_level_owned_chunk_output_slab.ptr);
    for (std::size_t i = 0; i < subchunks.size(); ++i) {
      impl->low_level_owned_chunk_outputs[i].ptr = slab_base + output_offsets[i];
      impl->low_level_owned_chunk_outputs[i].bytes = subchunk_output_bounds[i];
    }
    record_scratch_allocation(scratch_stats, temp_bytes);
    impl->low_level_owned_temp.emplace(temp_bytes, stream, true);
    record_scratch_allocation(scratch_stats, pointer_table_bytes);
    impl->low_level_owned_input_ptrs.emplace(pointer_table_bytes, stream, true);
    record_scratch_allocation(scratch_stats, size_table_bytes);
    impl->low_level_owned_input_sizes.emplace(size_table_bytes, stream, true);
    record_scratch_allocation(scratch_stats, pointer_table_bytes);
    impl->low_level_owned_output_ptrs.emplace(pointer_table_bytes, stream, true);
    record_scratch_allocation(scratch_stats, size_table_bytes);
    impl->low_level_owned_output_sizes.emplace(size_table_bytes, stream, true);
    record_scratch_allocation(scratch_stats, status_table_bytes);
    impl->low_level_owned_statuses.emplace(status_table_bytes, stream, true);
  }

  for (std::size_t i = 0; i < subchunks.size(); ++i) {
    host_descriptors.input_ptrs[i] = subchunks[i].input_ptr;
    host_descriptors.input_sizes[i] = subchunks[i].input_bytes;
    host_descriptors.output_ptrs[i] =
        (session != nullptr)
            ? session->chunk_bound_outputs_[i].ptr
            : impl->low_level_owned_chunk_outputs[i].ptr;
    validate_codec_buffer_alignment(host_descriptors.output_ptrs[i], subchunk_output_bounds[i],
                                    alignment.output, "codec compression output");
  }

  CodecDeviceBufferOwner* d_temp = nullptr;
  CodecDeviceBufferOwner* d_input_ptrs = nullptr;
  CodecDeviceBufferOwner* d_input_sizes = nullptr;
  CodecDeviceBufferOwner* d_output_ptrs = nullptr;
  CodecDeviceBufferOwner* d_output_sizes = nullptr;
  CodecDeviceBufferOwner* d_statuses = nullptr;
  if (session != nullptr) {
    d_temp = &session->d_temp_;
    d_input_ptrs = &session->d_input_ptrs_;
    d_input_sizes = &session->d_input_sizes_;
    d_output_ptrs = &session->d_output_ptrs_;
    d_output_sizes = &session->d_output_sizes_;
    d_statuses = &session->d_statuses_;
  } else {
    d_temp = &*impl->low_level_owned_temp;
    d_input_ptrs = &*impl->low_level_owned_input_ptrs;
    d_input_sizes = &*impl->low_level_owned_input_sizes;
    d_output_ptrs = &*impl->low_level_owned_output_ptrs;
    d_output_sizes = &*impl->low_level_owned_output_sizes;
    d_statuses = &*impl->low_level_owned_statuses;
  }

  validate_codec_buffer_alignment(d_temp->buf.ptr, temp_bytes, alignment.temp, "codec compression temp");
  check_cuda(
      cudaMemcpyAsync(
          d_input_ptrs->buf.ptr,
          host_descriptors.input_ptrs,
          pointer_table_bytes,
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL input pointers");
  check_cuda(
      cudaMemcpyAsync(
          d_input_sizes->buf.ptr,
          host_descriptors.input_sizes,
          size_table_bytes,
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL input sizes");
  check_cuda(
      cudaMemcpyAsync(
          d_output_ptrs->buf.ptr,
          host_descriptors.output_ptrs,
          pointer_table_bytes,
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL output pointers");

  launch_low_level_compress_async(
      opts.codec_opts,
      *d_input_ptrs,
      *d_input_sizes,
      max_input_bytes,
      subchunks.size(),
      *d_temp,
      temp_bytes,
      *d_output_ptrs,
      *d_output_sizes,
      *d_statuses,
      stream);
  check_cuda(
      cudaMemcpyAsync(
          impl->low_level_h_output_sizes_ptr,
          d_output_sizes->buf.ptr,
          size_table_bytes,
          cudaMemcpyDeviceToHost,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL compressed sizes");
  check_cuda(
      cudaMemcpyAsync(
          impl->low_level_h_statuses_ptr,
          d_statuses->buf.ptr,
          status_table_bytes,
          cudaMemcpyDeviceToHost,
          stream),
      "cudaMemcpyAsync failed for LOW_LEVEL statuses");

  PendingBatchedCompression pending;
  pending.impl = std::move(impl);
  return pending;
}

BatchedCodecResult finalize_compress_device_buffers_batched_low_level(
    PendingBatchedCompressionImpl& impl,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!impl.low_level_pending) {
    throw_runtime("internal error: LOW_LEVEL finalize on non-low-level pending state");
  }

  BatchedCodecResult out;
  out.compressed.device_chunks.resize(impl.result_count);
  out.compressed.compressed_bytes.assign(impl.result_count, 0);
  out.compressed.low_level_subchunk_compressed_sizes.assign(
      impl.result_count,
      std::vector<std::uint32_t>{});
  BatchedCompressedBufferCleanupGuard out_cleanup(out.compressed, stream);

  double low_level_sync_ms = 0.0;
  double pack_sync_ms = 0.0;
  if (!stream_already_synchronized) {
    const auto sync_start = std::chrono::steady_clock::now();
    check_cuda(cudaStreamSynchronize(stream), "LOW_LEVEL compression sync failed");
    low_level_sync_ms += low_level_host_elapsed_ms(
        sync_start,
        std::chrono::steady_clock::now());
  }
  if (impl.low_level_h_output_sizes_ptr == nullptr) {
    throw_runtime("internal error: LOW_LEVEL finalize missing output sizes buffer");
  }

  CodecDeviceBufferOwner* d_output_ptrs = nullptr;
  CodecDeviceBufferOwner* d_output_sizes = nullptr;
  if (impl.low_level_session != nullptr) {
    d_output_ptrs = &impl.low_level_session->d_output_ptrs_;
    d_output_sizes = &impl.low_level_session->d_output_sizes_;
  } else if (
      impl.low_level_owned_output_ptrs.has_value() &&
      impl.low_level_owned_output_sizes.has_value()) {
    d_output_ptrs = &*impl.low_level_owned_output_ptrs;
    d_output_sizes = &*impl.low_level_owned_output_sizes;
  } else {
    throw_runtime("internal error: LOW_LEVEL finalize missing descriptor buffers");
  }

  check_low_level_statuses(
      impl.low_level_h_statuses_ptr,
      impl.low_level_subchunk_count);

  const auto& chunk_outputs =
      impl.low_level_session != nullptr
          ? impl.low_level_session->chunk_bound_outputs_
          : impl.low_level_owned_chunk_outputs;
  if (chunk_outputs.size() < impl.low_level_subchunk_count) {
    throw_runtime(
        "internal error: LOW_LEVEL finalize is missing chunk output bounds");
  }
  for (std::size_t i = 0; i < impl.low_level_subchunk_count; ++i) {
    const std::size_t actual = impl.low_level_h_output_sizes_ptr[i];
    if (actual == 0) {
      throw_runtime(
          "LOW_LEVEL produced an empty compressed sub-chunk at index " +
          std::to_string(i));
    }
    if (actual > chunk_outputs[i].bytes) {
      throw_runtime(
          "LOW_LEVEL compressed sub-chunk exceeds its output bound at index " +
          std::to_string(i));
    }
  }

  pack_low_level_compressed_tensors(
      impl.low_level_opts,
      stream,
      impl.device,
      impl.reusable_outputs,
      impl.result_count,
      impl.low_level_tensor_ranges,
      impl.low_level_subchunk_count,
      impl.low_level_h_output_sizes_ptr,
      impl.low_level_subchunk_count == 1 ? chunk_outputs.front().ptr : nullptr,
      d_output_ptrs->buf,
      d_output_sizes->buf,
      out,
      impl.low_level_session == nullptr,
      pack_sync_ms,
      (impl.low_level_opts.collect_scratch_metrics != 0) ? &impl.low_level_scratch : nullptr,
      impl.low_level_session != nullptr ? &impl.low_level_session->pack_workspace_ : nullptr);

  if (impl.low_level_session == nullptr) {
    ScratchStats* scratch_stats =
        (impl.low_level_opts.collect_scratch_metrics != 0) ? &impl.low_level_scratch : nullptr;
    record_owned_compression_scratch_frees(impl, scratch_stats);
    release_low_level_slab_noexcept(
        impl.low_level_owned_chunk_output_slab,
        impl.reusable_outputs,
        impl.device,
        stream,
        /*synchronize_before_free=*/false);
    impl.low_level_owned_chunk_outputs.clear();
  }

  out.finalize_sync_ms = low_level_sync_ms + pack_sync_ms;
  out.scratch = impl.low_level_scratch;
  validate_batched_compression_result(out.compressed, impl.result_count);
  impl.finalized = true;
  out_cleanup.dismiss();
  return out;
}

} // namespace bftc::nvcomp_codec::low_level
