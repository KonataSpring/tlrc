#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/common/codec_internal.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace tensor_cucomp::nvcomp_codec::batched {
namespace {

struct BatchedDecompressOnceResult {
  ScratchStats scratch{};
};

bool is_high_level_compressed_input_aligned(
    const void* ptr,
    std::size_t required_alignment) {
  if (required_alignment <= 1) {
    return true;
  }
  return (reinterpret_cast<std::uintptr_t>(ptr) % required_alignment) == 0;
}

PendingBatchedDecompression launch_decompress_device_buffers_batched_high_level(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session) {
  if (high_level_session == nullptr || !high_level_session->valid()) {
    nvcomp_codec::throw_runtime(
        "internal error: HIGH_LEVEL batched decompression requires HighLevelManagerSession");
  }
  auto impl = std::make_shared<nvcomp_codec::PendingBatchedDecompressionImpl>();
  impl->stream = stream;
  impl->manager = high_level_session->manager();
  impl->release_manager_scratch_on_finalize = false;
  if (const auto& tracker = high_level_session->scratch_tracker()) {
    tracker->reset_interval();
    impl->high_level_scratch_tracker = tracker;
    impl->has_high_level_scratch_interval = true;
  }
  impl->nonzero_indices.reserve(compressed.device_chunks.size());
  for (std::size_t i = 0; i < compressed.device_chunks.size(); ++i) {
    if (uncompressed_bytes[i] == 0) {
      continue;
    }
    impl->nonzero_indices.push_back(i);
  }

  if (impl->nonzero_indices.empty()) {
    impl->completed_sync = true;
    impl->finalized = true;

    PendingBatchedDecompression pending;
    pending.impl = std::move(impl);
    return pending;
  }

  std::vector<const uint8_t*>* host_comp_ptrs = &impl->host_comp_ptrs;
  std::vector<uint8_t*>* host_decomp_ptrs = &impl->host_decomp_ptrs;
  if (high_level_session->reuse_staging()) {
    high_level_session->begin_staging();
    impl->high_level_session = high_level_session;
    impl->high_level_session_staging_active = true;
    host_comp_ptrs = &high_level_session->host_input_ptrs();
    host_decomp_ptrs = &high_level_session->host_output_ptrs();
  }
  host_comp_ptrs->reserve(impl->nonzero_indices.size());
  host_decomp_ptrs->reserve(impl->nonzero_indices.size());
  impl->staged_comp_chunks.reserve(impl->nonzero_indices.size() + 1);
  const std::size_t required_alignment = required_decompression_alignment(opts.codec_opts);
  for (const std::size_t i : impl->nonzero_indices) {
    const auto* input_ptr = static_cast<const uint8_t*>(compressed.device_chunks[i].ptr);
    if (compressed.compressed_bytes[i] != 0 &&
        !is_high_level_compressed_input_aligned(input_ptr, required_alignment)) {
      impl->staged_comp_chunks.emplace_back(compressed.compressed_bytes[i], stream, true);
      auto* staged_ptr = static_cast<uint8_t*>(impl->staged_comp_chunks.back().buf.ptr);
      nvcomp_codec::check_cuda(
          cudaMemcpyAsync(
              staged_ptr,
              input_ptr,
              compressed.compressed_bytes[i],
              cudaMemcpyDeviceToDevice,
              stream),
          "cudaMemcpyAsync failed for aligned batched decompression staging");
      input_ptr = staged_ptr;
    }

    host_comp_ptrs->push_back(input_ptr);
    host_decomp_ptrs->push_back(outputs[i].ptr);
  }

  const std::size_t batch_size = host_comp_ptrs->size();
  const size_t* d_comp_sizes_ptr = nullptr;
  size_t* d_comp_sizes_mut_ptr = nullptr;
  if (opts.codec_opts.bitstream_mode == BitstreamKind::RAW) {
    std::size_t* h_comp_sizes_ptr = nullptr;
    if (high_level_session->reuse_staging()) {
      auto& h_comp_sizes = high_level_session->ensure_pinned_size_buffer(batch_size);
      h_comp_sizes_ptr = h_comp_sizes.ptr;
    } else {
      impl->h_comp_sizes = nvcomp_codec::PinnedSizeBuffer(batch_size);
      h_comp_sizes_ptr = impl->h_comp_sizes.ptr;
    }
    for (std::size_t local = 0; local < batch_size; ++local) {
      h_comp_sizes_ptr[local] =
          compressed.compressed_bytes[impl->nonzero_indices[local]];
    }
    void* d_comp_sizes_storage = nullptr;
    if (high_level_session->reuse_staging()) {
      auto& d_comp_sizes =
          high_level_session->ensure_device_size_buffer(batch_size * sizeof(std::size_t));
      d_comp_sizes_storage = d_comp_sizes.buf.ptr;
    } else {
      impl->staged_comp_chunks.emplace_back(
          batch_size * sizeof(std::size_t),
          stream,
          true);
      d_comp_sizes_storage = impl->staged_comp_chunks.back().buf.ptr;
    }
    nvcomp_codec::check_cuda(
        cudaMemcpyAsync(
            d_comp_sizes_storage,
            h_comp_sizes_ptr,
            batch_size * sizeof(std::size_t),
            cudaMemcpyHostToDevice,
            stream),
        "cudaMemcpyAsync failed for HIGH_LEVEL batched compressed sizes");
    d_comp_sizes_mut_ptr =
        static_cast<size_t*>(d_comp_sizes_storage);
    d_comp_sizes_ptr = d_comp_sizes_mut_ptr;
  }

  auto check_config_size =
      [&](const nvcomp::DecompressionConfig& config, std::size_t local) {
    const std::size_t task_index = impl->nonzero_indices[local];
    if (config.decomp_data_size != uncompressed_bytes[task_index]) {
      nvcomp_codec::throw_runtime(
          "HIGH_LEVEL batched decompressed size mismatch at batch index " +
          std::to_string(local) + ": expected " +
          std::to_string(uncompressed_bytes[task_index]) + ", got " +
          std::to_string(config.decomp_data_size));
    }
  };

  impl->high_level_decomp_configs.reserve(batch_size);
  impl->high_level_decomp_config_groups.reserve(
      opts.force_high_level_single_buffer_decompress != 0 ? 0 : 1);

  auto launch_single_run = [&](std::size_t local) {
    size_t* single_comp_size =
        (d_comp_sizes_mut_ptr == nullptr) ? nullptr : (d_comp_sizes_mut_ptr + local);
    auto config = impl->manager->configure_decompression(
        (*host_comp_ptrs)[local],
        single_comp_size);
    check_config_size(config, local);
    impl->high_level_decomp_configs.push_back(std::move(config));
    auto& stored_config = impl->high_level_decomp_configs.back();
    impl->manager->decompress(
        (*host_decomp_ptrs)[local],
        (*host_comp_ptrs)[local],
        stored_config,
        single_comp_size);
  };

  // Retained alternate path: callers may set
  // force_high_level_single_buffer_decompress to route every tensor through
  // launch_single_run(). Otherwise, HIGH_LEVEL decompression uses the nvCOMP batched
  // overload for all tensors in the batch.
  auto launch_batched_run = [&](std::size_t begin, std::size_t end) {
    const std::size_t count = end - begin;
    if (count == 0) {
      return;
    }
    const size_t* run_comp_sizes =
        (d_comp_sizes_ptr == nullptr) ? nullptr : (d_comp_sizes_ptr + begin);
    auto configs = impl->manager->configure_decompression(
        host_comp_ptrs->data() + begin,
        count,
        run_comp_sizes);
    if (configs.size() != count) {
      nvcomp_codec::throw_runtime(
          "HIGH_LEVEL configure_decompression returned unexpected batch size");
    }
    for (std::size_t j = 0; j < count; ++j) {
      check_config_size(configs[j], begin + j);
    }
    impl->high_level_decomp_config_groups.push_back(std::move(configs));
    auto& group = impl->high_level_decomp_config_groups.back();
    impl->manager->decompress(
        host_decomp_ptrs->data() + begin,
        host_comp_ptrs->data() + begin,
        group,
        run_comp_sizes);
  };

  if (opts.force_high_level_single_buffer_decompress != 0) {
    for (std::size_t local = 0; local < batch_size; ++local) {
      launch_single_run(local);
    }
  } else {
    launch_batched_run(0, batch_size);
  }

  PendingBatchedDecompression pending;
  pending.impl = std::move(impl);
  return pending;
}

BatchedDecompressOnceResult decompress_device_buffers_batched_once(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    HighLevelManagerSession* high_level_session,
    LowLevelBatchedSession* low_level_session) {
  auto pending = launch_decompress_device_buffers_batched(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      high_level_session,
      low_level_session);
  BatchedDecompressOnceResult result;
  result.scratch =
      finalize_decompress_device_buffers_batched(
          pending,
          stream,
          false);
  return result;
}

void record_retry_leaf(
    BatchedCodecRetryStats* stats,
    std::size_t base,
    std::size_t count,
    std::size_t depth,
    int from_oom_retry,
    const ScratchStats& scratch) {
  if (stats == nullptr) {
    return;
  }
  stats->leaves.push_back(BatchedCodecRetryLeaf{
      base,
      base + count,
      depth,
      from_oom_retry,
      scratch});
}

BatchedCompressedBuffer slice_compressed_buffer(
    const BatchedCompressedBuffer& compressed,
    std::size_t begin,
    std::size_t end) {
  BatchedCompressedBuffer out;
  out.device_chunks.reserve(end - begin);
  out.compressed_bytes.reserve(end - begin);
  if (!compressed.low_level_subchunk_compressed_sizes.empty()) {
    out.low_level_subchunk_compressed_sizes.reserve(end - begin);
  }
  for (std::size_t i = begin; i < end; ++i) {
    out.device_chunks.push_back(compressed.device_chunks[i]);
    out.compressed_bytes.push_back(compressed.compressed_bytes[i]);
    if (!compressed.low_level_subchunk_compressed_sizes.empty()) {
      out.low_level_subchunk_compressed_sizes.push_back(
          compressed.low_level_subchunk_compressed_sizes[i]);
    }
  }
  return out;
}

std::vector<BatchedOutputBufferView> slice_outputs(
    const std::vector<BatchedOutputBufferView>& outputs,
    std::size_t begin,
    std::size_t end) {
  return std::vector<BatchedOutputBufferView>(
      outputs.begin() + static_cast<std::ptrdiff_t>(begin),
      outputs.begin() + static_cast<std::ptrdiff_t>(end));
}

std::vector<std::size_t> slice_sizes(
    const std::vector<std::size_t>& sizes,
    std::size_t begin,
    std::size_t end) {
  return std::vector<std::size_t>(
      sizes.begin() + static_cast<std::ptrdiff_t>(begin),
      sizes.begin() + static_cast<std::ptrdiff_t>(end));
}

void decompress_device_buffers_batched_retry_impl(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    std::size_t base,
    std::size_t depth,
    int from_oom_retry,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  try {
    const BatchedDecompressOnceResult result = decompress_device_buffers_batched_once(
        compressed,
        outputs,
        uncompressed_bytes,
        opts,
        stream,
        high_level_session,
        low_level_session);
    record_retry_leaf(
        retry_stats,
        base,
        compressed.device_chunks.size(),
        depth,
        from_oom_retry,
        result.scratch);
    return;
  } catch (const std::exception& e) {
    if (!nvcomp_codec::is_probable_cuda_oom_exception(e) ||
        compressed.device_chunks.size() <= 1) {
      throw;
    }

    nvcomp_codec::clear_cuda_error_after_oom();
    if (retry_stats != nullptr) {
      retry_stats->oom_retry_count += 1;
      retry_stats->oom_retry_split_count += 1;
      retry_stats->oom_retry_max_depth =
          std::max(retry_stats->oom_retry_max_depth, depth + 1);
    }

    const std::size_t mid = compressed.device_chunks.size() / 2;
    BatchedCompressedBuffer left_compressed =
        slice_compressed_buffer(compressed, 0, mid);
    BatchedCompressedBuffer right_compressed =
        slice_compressed_buffer(compressed, mid, compressed.device_chunks.size());
    std::vector<BatchedOutputBufferView> left_outputs =
        slice_outputs(outputs, 0, mid);
    std::vector<BatchedOutputBufferView> right_outputs =
        slice_outputs(outputs, mid, outputs.size());
    std::vector<std::size_t> left_uncompressed =
        slice_sizes(uncompressed_bytes, 0, mid);
    std::vector<std::size_t> right_uncompressed =
        slice_sizes(uncompressed_bytes, mid, uncompressed_bytes.size());

    decompress_device_buffers_batched_retry_impl(
        left_compressed,
        left_outputs,
        left_uncompressed,
        opts,
        stream,
        retry_stats,
        base,
        depth + 1,
        1,
        high_level_session,
        low_level_session);
    decompress_device_buffers_batched_retry_impl(
        right_compressed,
        right_outputs,
        right_uncompressed,
        opts,
        stream,
        retry_stats,
        base + mid,
        depth + 1,
        1,
        high_level_session,
        low_level_session);
  }
}

} // namespace

PendingBatchedDecompression launch_decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  nvcomp_codec::validate_batched_outputs(compressed, outputs, uncompressed_bytes);
  const auto backend = nvcomp_codec::resolve_batched_codec_backend_checked(opts);
  switch (backend) {
    case BatchedCodecBackend::HIGH_LEVEL:
      return launch_decompress_device_buffers_batched_high_level(
          compressed,
          outputs,
          uncompressed_bytes,
          opts,
          stream,
          high_level_session);
    case BatchedCodecBackend::LOW_LEVEL:
      return nvcomp_codec::launch_decompress_device_buffers_batched_low_level(
          compressed,
          outputs,
          uncompressed_bytes,
          opts,
          stream,
          low_level_session);
    default:
      nvcomp_codec::throw_runtime("internal error: unknown batched codec backend");
  }
}

ScratchStats finalize_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!pending.impl) {
    nvcomp_codec::throw_invalid(
        "finalize_decompress_device_buffers_batched called with empty pending state");
  }

  auto impl = std::static_pointer_cast<nvcomp_codec::PendingBatchedDecompressionImpl>(pending.impl);
  pending.impl.reset();

  if (impl->completed_sync) {
    return {};
  }

  if (impl->low_level_pending) {
    nvcomp_codec::finalize_decompress_device_buffers_batched_low_level(
        *impl,
        stream,
        stream_already_synchronized);
    impl->finalized = true;
    return impl->low_level_scratch;
  }

  if (!stream_already_synchronized) {
    nvcomp_codec::check_cuda(
        cudaStreamSynchronize(stream),
        "HIGH_LEVEL batched decompression sync failed");
  }
  nvcomp_codec::check_high_level_decompress_statuses(impl->high_level_decomp_configs);
  for (const auto& group : impl->high_level_decomp_config_groups) {
    nvcomp_codec::check_high_level_decompress_statuses(group);
  }
  ScratchStats scratch{};
  if (impl->release_manager_scratch_on_finalize) {
    scratch = nvcomp_codec::finalize_high_level_scratch_tracker(
        impl->manager.get(),
        impl->high_level_scratch_tracker);
  } else if (impl->high_level_scratch_tracker != nullptr) {
    if (impl->has_high_level_scratch_interval) {
      scratch = impl->high_level_scratch_tracker->interval_snapshot();
    } else {
      scratch = impl->high_level_scratch_tracker->snapshot();
    }
  }
  impl->finalized = true;
  if (impl->high_level_session_staging_active && impl->high_level_session != nullptr) {
    impl->high_level_session->end_staging();
    impl->high_level_session_staging_active = false;
  }
  return scratch;
}

void decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream) {
  decompress_device_buffers_batched_with_oom_retry(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      nullptr);
}

void decompress_device_buffers_batched_with_oom_retry(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    HighLevelManagerSession* high_level_session,
    LowLevelBatchedSession* low_level_session) {
  if (retry_stats != nullptr) {
    *retry_stats = BatchedCodecRetryStats{};
  }
  int device = -1;
  nvcomp_codec::check_cuda(
      cudaGetDevice(&device),
      "cudaGetDevice failed for batched decompression retry");
  std::optional<nvcomp_codec::HighLevelManagerSession> owned_high_level_session;
  if (high_level_session == nullptr &&
      nvcomp_codec::high_level_manager_session_needed(opts)) {
    owned_high_level_session.emplace(opts, stream, device);
    high_level_session = &*owned_high_level_session;
  }
  std::optional<nvcomp_codec::LowLevelBatchedSession> owned_low_level_session;
  if (low_level_session == nullptr &&
      nvcomp_codec::low_level_manager_session_needed(opts)) {
    owned_low_level_session.emplace(opts, stream, device);
    low_level_session = &*owned_low_level_session;
  }
  decompress_device_buffers_batched_retry_impl(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      retry_stats,
      0,
      0,
      0,
      high_level_session,
      low_level_session);
}

} // namespace tensor_cucomp::nvcomp_codec::batched

namespace tensor_cucomp::nvcomp_codec {

PendingBatchedDecompression launch_decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::launch_decompress_device_buffers_batched(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      high_level_session,
      low_level_session);
}

ScratchStats finalize_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  return batched::finalize_decompress_device_buffers_batched(
      pending,
      stream,
      stream_already_synchronized);
}

void decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream) {
  batched::decompress_device_buffers_batched(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream);
}

void decompress_device_buffers_batched_with_oom_retry(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  batched::decompress_device_buffers_batched_with_oom_retry(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      retry_stats,
      high_level_session,
      low_level_session);
}

} // namespace tensor_cucomp::nvcomp_codec
