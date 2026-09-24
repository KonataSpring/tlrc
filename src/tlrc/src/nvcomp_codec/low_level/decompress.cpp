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

namespace tlrc::nvcomp_codec::low_level {
namespace {

struct LowLevelDecompressDescriptorStats {
  std::size_t num_chunks = 0;
  std::size_t max_uncompressed_chunk_bytes = 0;
  std::size_t total_uncompressed_bytes = 0;
};

LowLevelDecompressDescriptorStats estimate_low_level_decompress_descriptor_stats(
    const std::vector<std::size_t>& uncompressed_bytes,
    std::size_t chunk_size) {
  LowLevelDecompressDescriptorStats stats;
  for (const std::size_t tensor_bytes : uncompressed_bytes) {
    if (tensor_bytes == 0) {
      continue;
    }
    const std::size_t tensor_chunks =
        low_level_chunk_count_for_bytes(tensor_bytes, chunk_size);
    stats.num_chunks = checked_size_add(
        stats.num_chunks,
        tensor_chunks,
        "LOW_LEVEL decompress descriptor count");
    stats.max_uncompressed_chunk_bytes = std::max(
        stats.max_uncompressed_chunk_bytes,
        std::min(tensor_bytes, chunk_size));
    stats.total_uncompressed_bytes = checked_size_add(
        stats.total_uncompressed_bytes,
        tensor_bytes,
        "LOW_LEVEL decompress logical byte total");
  }
  return stats;
}

LowLevelDecompressDescriptorStats build_low_level_decompress_descriptors(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    std::size_t chunk_size,
    std::size_t payload_alignment,
    const CodecAlignments& alignment,
    const CodecChunkLimits& limits,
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
      const std::size_t chunk_begin = checked_size_mul(
          local,
          chunk_size,
          "LOW_LEVEL decompression chunk offset");
      if (chunk_begin >= uncompressed_bytes[tensor_index]) {
        throw_runtime(
            "LOW_LEVEL decompression sub-chunk offset exceeds tensor size");
      }
      const std::size_t uncomp_bytes = std::min(
          chunk_size,
          uncompressed_bytes[tensor_index] - chunk_begin);
      validate_codec_decompression_sizes(comp_bytes, uncomp_bytes, limits);
      validate_codec_buffer_alignment(packed_base + payload_offset, comp_bytes,
                                      alignment.input, "codec decompression input");
      validate_codec_buffer_alignment(outputs[tensor_index].ptr + chunk_begin, uncomp_bytes,
                                      alignment.output, "codec decompression output");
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
    if (payload_offset != packed_bytes) {
      throw_runtime(
          "LOW_LEVEL packed tensor contains trailing or misaligned payload bytes");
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
  validate_codec_chunk_size(opts.codec_opts, CodecOperation::DECOMPRESS);
  const auto limits = codec_chunk_limits(opts.codec_opts.algorithm);
  const auto alignment = codec_alignments(opts.codec_opts, CodecOperation::DECOMPRESS);
  if (low_level_payload_alignment(opts.codec_opts) % alignment.input)
    throw_invalid("metadata v6 packed layout cannot satisfy codec input alignment");
  if (compressed.device_chunks.size() != outputs.size() ||
      compressed.device_chunks.size() != uncompressed_bytes.size() ||
      compressed.low_level_subchunk_compressed_sizes.size() != compressed.device_chunks.size()) {
    throw_invalid("LOW_LEVEL batched decompression input size mismatch");
  }

  auto impl = std::make_shared<PendingBatchedDecompressionImpl>();
  impl->stream = stream;
  check_cuda(
      cudaGetDevice(&impl->device),
      "cudaGetDevice failed for LOW_LEVEL decompression");
  if (session != nullptr) {
    impl->device = session->device_;
  }
  impl->low_level_session = session;
  impl->low_level_pending = 1;
  impl->low_level_opts = opts;
  ScratchStats* scratch_stats =
      (opts.collect_scratch_metrics != 0) ? &impl->low_level_scratch : nullptr;

  const std::size_t chunk_size = std::max<std::size_t>(1, opts.codec_opts.chunk_size);
  const std::size_t payload_alignment =
      low_level_payload_alignment(opts.codec_opts);
  const LowLevelDecompressDescriptorStats descriptor_stats =
      estimate_low_level_decompress_descriptor_stats(
          uncompressed_bytes,
          chunk_size);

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

  auto& controls = session ? session->controls_ : impl->low_level_owned_controls;
  if (session != nullptr) {
    session->ensure_workspace(num_chunks, descriptor_stats.max_uncompressed_chunk_bytes,
                              temp_bytes, false, scratch_stats);
  } else {
    controls.ensure(num_chunks, impl->device, stream, opts.workspace_reuse != 0, scratch_stats);
    record_scratch_allocation(scratch_stats, temp_bytes);
    impl->low_level_owned_temp.emplace(temp_bytes, stream, true);
  }
  auto host_descriptors = controls.host_views();
  impl->low_level_h_statuses_ptr = controls.host_statuses();
  const auto& temp = session ? session->d_temp_.buf : impl->low_level_owned_temp->buf;

  const LowLevelDecompressDescriptorStats populated_descriptor_stats =
      build_low_level_decompress_descriptors(
      compressed,
      outputs,
      uncompressed_bytes,
      chunk_size,
      payload_alignment,
      alignment,
      limits,
      &host_descriptors);
  if (populated_descriptor_stats.num_chunks != descriptor_stats.num_chunks ||
      populated_descriptor_stats.max_uncompressed_chunk_bytes !=
          descriptor_stats.max_uncompressed_chunk_bytes ||
      populated_descriptor_stats.total_uncompressed_bytes !=
          descriptor_stats.total_uncompressed_bytes) {
    throw_runtime(
        "LOW_LEVEL decompress descriptor planning invariant failed");
  }

  validate_codec_buffer_alignment(temp.ptr, temp_bytes, alignment.temp, "codec decompression temp");
  // Descriptors and failure statuses have one owner and one ordered H2D.
  controls.upload_decompress();
  const auto required_temp_bytes = low_level_decompress_temp_bytes_sync(
      opts.codec_opts, static_cast<const void* const*>(controls.input_ptrs().ptr),
      static_cast<const std::size_t*>(controls.input_sizes().ptr), num_chunks,
      descriptor_stats.max_uncompressed_chunk_bytes, descriptor_stats.total_uncompressed_bytes,
      static_cast<nvcompStatus_t*>(controls.statuses().ptr), stream);
  if (required_temp_bytes > temp_bytes)
    throw_runtime("codec preflight workspace exceeds the planned upper bound");
  controls.download_statuses();
  impl->max_chunk_bytes = descriptor_stats.max_uncompressed_chunk_bytes;
  impl->temp_bytes = temp_bytes;
  check_cuda(cudaEventCreateWithFlags(&impl->ready_event, cudaEventDisableTiming),
             "create codec stage completion event");
  check_cuda(cudaEventRecord(impl->ready_event, stream), "record codec preflight completion");

  PendingBatchedDecompression pending;
  pending.impl = std::move(impl);
  return pending;
}

bool progress_decompress_device_buffers_batched_low_level(
    PendingBatchedDecompressionImpl& impl,
    cudaStream_t stream,
    bool wait,
    bool stream_already_synchronized) {
  if (stream != impl.stream) throw_invalid("pending decompression stream mismatch");
  if (impl.finalized) return true;
  if (!impl.low_level_pending || impl.low_level_num_chunks == 0) {
    impl.finalized = true;
    impl.stage = DecompressionStage::COMPLETE;
    return true;
  }
  auto& controls = impl.low_level_session ? impl.low_level_session->controls_ : impl.low_level_owned_controls;
  for (;;) {
    if (!stream_already_synchronized) {
      if (wait) {
        check_cuda(cudaEventSynchronize(impl.ready_event), "complete codec decode stage");
      } else {
        const auto status = cudaEventQuery(impl.ready_event);
        if (status == cudaErrorNotReady) return false;
        check_cuda(status, "query codec decode stage");
      }
    }
    // Host status storage may only be read/recycled after its DMA completed.
    controls.complete_host_transfer();
    check_low_level_statuses(impl.low_level_h_statuses_ptr, impl.low_level_num_chunks);
    switch (impl.stage) {
      case DecompressionStage::PREFLIGHT: {
        const auto& temp = impl.low_level_session ? impl.low_level_session->d_temp_.buf
                                                : impl.low_level_owned_temp->buf;
        launch_low_level_decompress_async(
            impl.low_level_opts.codec_opts, controls.input_ptrs(), controls.input_sizes(),
            controls.output_ptrs(), controls.output_sizes(), controls.actual_sizes(),
            impl.max_chunk_bytes, impl.low_level_num_chunks, temp, impl.temp_bytes,
            controls.statuses(), stream);
        controls.download_statuses();
        check_cuda(cudaEventRecord(impl.ready_event, stream), "record codec decode completion");
        impl.stage = DecompressionStage::DECODE;
        // Readiness of preflight is never evidence of decode completion.
        if (!wait) return false;
        stream_already_synchronized = false;
        break;
      }
      case DecompressionStage::DECODE: {
        ScratchStats* scratch = impl.low_level_opts.collect_scratch_metrics ? &impl.low_level_scratch : nullptr;
        record_owned_decompression_scratch_frees(impl, scratch);
        impl.stage = DecompressionStage::COMPLETE;
        impl.finalized = true;
        return true;
      }
      case DecompressionStage::COMPLETE:
        return true;
    }
  }
}

void finalize_decompress_device_buffers_batched_low_level(
    PendingBatchedDecompressionImpl& impl, cudaStream_t stream, bool stream_already_synchronized) {
  progress_decompress_device_buffers_batched_low_level(impl, stream, true, stream_already_synchronized);
}

} // namespace tlrc::nvcomp_codec::low_level
