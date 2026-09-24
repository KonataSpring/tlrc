#include "nvcomp_codec/common/batched_error.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/low_level/batched_state.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace tlrc::nvcomp_codec::batched {
namespace {
struct BatchedDecompressOnceResult { ScratchStats scratch{}; };
BatchedDecompressOnceResult decompress_device_buffers_batched_once(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* low_level_session) {
  auto pending = launch_decompress_device_buffers_batched(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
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
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  try {
    const BatchedDecompressOnceResult result = decompress_device_buffers_batched_once(
        compressed,
        outputs,
        uncompressed_bytes,
        opts,
        stream,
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
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  nvcomp_codec::validate_batched_outputs(compressed, outputs, uncompressed_bytes);
  nvcomp_codec::resolve_batched_codec_backend_checked(opts);
  return nvcomp_codec::launch_decompress_device_buffers_batched_low_level(
      compressed, outputs, uncompressed_bytes, opts, stream, low_level_session);
}

ScratchStats finalize_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!pending.impl) nvcomp_codec::throw_invalid("empty pending decompress state");
  auto impl = std::static_pointer_cast<nvcomp_codec::PendingBatchedDecompressionImpl>(pending.impl);
  pending.impl.reset();
  if (impl->completed_sync) return {};
  nvcomp_codec::finalize_decompress_device_buffers_batched_low_level(*impl, stream, stream_already_synchronized);
  impl->finalized = true;
  return impl->low_level_scratch;
}

void decompress_device_buffers_batched_with_oom_retry(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    LowLevelBatchedSession* low_level_session) {
  if (retry_stats != nullptr) {
    *retry_stats = BatchedCodecRetryStats{};
  }
  int device = -1;
  nvcomp_codec::check_cuda(
      cudaGetDevice(&device),
      "cudaGetDevice failed for batched decompression retry");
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
      low_level_session);
}

} // namespace tlrc::nvcomp_codec::batched

namespace tlrc::nvcomp_codec {

bool progress_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending, cudaStream_t stream) {
  if (!pending.impl) throw_invalid("empty pending decompress state");
  auto& impl = *std::static_pointer_cast<PendingBatchedDecompressionImpl>(pending.impl);
  if (impl.completed_sync) return true;
  return low_level::progress_decompress_device_buffers_batched_low_level(impl, stream, false);
}

PendingBatchedDecompression launch_decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::launch_decompress_device_buffers_batched(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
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

void decompress_device_buffers_batched_with_oom_retry(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  batched::decompress_device_buffers_batched_with_oom_retry(
      compressed,
      outputs,
      uncompressed_bytes,
      opts,
      stream,
      retry_stats,
      low_level_session);
}

} // namespace tlrc::nvcomp_codec
