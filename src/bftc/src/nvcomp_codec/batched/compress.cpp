#include "common/workspace_pool.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/low_level/batched_state.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include <nvcomp/ans.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace bftc::nvcomp_codec::batched {
namespace {
std::size_t checked_scratch_add(
    std::size_t a,
    std::size_t b,
    const char* field_name) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    nvcomp_codec::throw_runtime(
        std::string("scratch stat overflow in ") + field_name);
  }
  return a + b;
}

ScratchStats combine_scratch_stats(
    const ScratchStats& a,
    const ScratchStats& b) {
  ScratchStats out;
  out.current_bytes = checked_scratch_add(
      a.current_bytes,
      b.current_bytes,
      "combined scratch current bytes");
  out.peak_bytes = std::max(a.peak_bytes, b.peak_bytes);
  out.total_allocated_bytes = checked_scratch_add(
      a.total_allocated_bytes,
      b.total_allocated_bytes,
      "combined scratch total allocated bytes");
  out.allocation_count = checked_scratch_add(
      a.allocation_count,
      b.allocation_count,
      "combined scratch allocation count");
  out.free_count = checked_scratch_add(
      a.free_count,
      b.free_count,
      "combined scratch free count");
  out.max_single_allocation_bytes =
      std::max(a.max_single_allocation_bytes, b.max_single_allocation_bytes);
  return out;
}

BatchedCodecResult compress_device_buffers_batched_once(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    LowLevelBatchedSession* low_level_session) {
  auto pending = launch_compress_device_buffers_batched(
      inputs,
      opts,
      stream,
      low_level_session);
  return finalize_compress_device_buffers_batched(pending, stream, false);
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

BatchedCodecResult merge_compress_retry_results(
    BatchedCodecResult& left,
    BatchedCodecResult& right,
    std::size_t expected_count,
    cudaStream_t stream) {
  const std::size_t merged_count =
      left.compressed.device_chunks.size() + right.compressed.device_chunks.size();
  const std::size_t left_count = left.compressed.device_chunks.size();
  if (merged_count != expected_count ||
      left.compressed.device_chunks.size() != left.compressed.compressed_bytes.size() ||
      right.compressed.device_chunks.size() != right.compressed.compressed_bytes.size() ||
      (!left.compressed.low_level_subchunk_compressed_sizes.empty() &&
       left.compressed.low_level_subchunk_compressed_sizes.size() !=
           left.compressed.device_chunks.size()) ||
      (!right.compressed.low_level_subchunk_compressed_sizes.empty() &&
       right.compressed.low_level_subchunk_compressed_sizes.size() !=
           right.compressed.device_chunks.size())) {
    nvcomp_codec::throw_runtime(
        "OOM retry compression produced an unexpected batch result size");
  }

  BatchedCodecResult out;
  BatchedCompressedBufferCleanupGuard cleanup(out.compressed, stream);
  out.compressed.device_chunks.reserve(expected_count);
  out.compressed.compressed_bytes.reserve(expected_count);
  const bool has_low_level_metadata =
      !left.compressed.low_level_subchunk_compressed_sizes.empty() ||
      !right.compressed.low_level_subchunk_compressed_sizes.empty();
  if (has_low_level_metadata) {
    out.compressed.low_level_subchunk_compressed_sizes.reserve(expected_count);
  }
  out.compressed.owned_device_allocations.reserve(
      left.compressed.owned_device_allocations.size() +
      right.compressed.owned_device_allocations.size());

  for (auto& allocation : left.compressed.owned_device_allocations) {
    out.compressed.owned_device_allocations.push_back(allocation);
    allocation.buffer = DeviceBuffer{};
  }
  left.compressed.owned_device_allocations.clear();

  for (auto& chunk : left.compressed.device_chunks) {
    out.compressed.device_chunks.push_back(chunk);
    chunk = DeviceBuffer{};
  }
  for (const auto bytes : left.compressed.compressed_bytes) {
    out.compressed.compressed_bytes.push_back(bytes);
  }
  if (has_low_level_metadata) {
    if (left.compressed.low_level_subchunk_compressed_sizes.empty()) {
      out.compressed.low_level_subchunk_compressed_sizes.resize(
          out.compressed.low_level_subchunk_compressed_sizes.size() +
          left.compressed.device_chunks.size());
    } else {
      for (auto& sizes : left.compressed.low_level_subchunk_compressed_sizes) {
        out.compressed.low_level_subchunk_compressed_sizes.push_back(std::move(sizes));
      }
    }
  }
  left.compressed.device_chunks.clear();
  left.compressed.compressed_bytes.clear();
  left.compressed.low_level_subchunk_compressed_sizes.clear();

  for (auto& allocation : right.compressed.owned_device_allocations) {
    BatchedOwnedDeviceAllocation shifted = allocation;
    shifted.tensor_begin += left_count;
    shifted.tensor_end += left_count;
    out.compressed.owned_device_allocations.push_back(shifted);
    allocation.buffer = DeviceBuffer{};
  }
  right.compressed.owned_device_allocations.clear();

  for (auto& chunk : right.compressed.device_chunks) {
    out.compressed.device_chunks.push_back(chunk);
    chunk = DeviceBuffer{};
  }
  for (const auto bytes : right.compressed.compressed_bytes) {
    out.compressed.compressed_bytes.push_back(bytes);
  }
  if (has_low_level_metadata) {
    if (right.compressed.low_level_subchunk_compressed_sizes.empty()) {
      out.compressed.low_level_subchunk_compressed_sizes.resize(
          out.compressed.low_level_subchunk_compressed_sizes.size() +
          right.compressed.device_chunks.size());
    } else {
      for (auto& sizes : right.compressed.low_level_subchunk_compressed_sizes) {
        out.compressed.low_level_subchunk_compressed_sizes.push_back(std::move(sizes));
      }
    }
  }
  right.compressed.device_chunks.clear();
  right.compressed.compressed_bytes.clear();
  right.compressed.low_level_subchunk_compressed_sizes.clear();
  out.scratch = combine_scratch_stats(left.scratch, right.scratch);
  out.finalize_sync_ms = left.finalize_sync_ms + right.finalize_sync_ms;

  nvcomp_codec::validate_batched_compression_result(
      out.compressed,
      expected_count);
  cleanup.dismiss();
  return out;
}

BatchedCodecResult compress_device_buffers_batched_retry_impl(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    std::size_t base,
    std::size_t depth,
    int from_oom_retry,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  try {
    BatchedCodecResult result = compress_device_buffers_batched_once(
        inputs,
        opts,
        stream,
        low_level_session);
    BatchedCompressedBufferCleanupGuard cleanup(result.compressed, stream);
    nvcomp_codec::validate_batched_compression_result(
        result.compressed,
        inputs.size());
    record_retry_leaf(
        retry_stats,
        base,
        inputs.size(),
        depth,
        from_oom_retry,
        result.scratch);
    cleanup.dismiss();
    return result;
  } catch (const std::exception& e) {
    if (!nvcomp_codec::is_probable_cuda_oom_exception(e) ||
        inputs.size() <= 1) {
      throw;
    }

    nvcomp_codec::clear_cuda_error_after_oom();
    if (retry_stats != nullptr) {
      retry_stats->oom_retry_count += 1;
      retry_stats->oom_retry_split_count += 1;
      retry_stats->oom_retry_max_depth =
          std::max(retry_stats->oom_retry_max_depth, depth + 1);
    }

    const std::size_t mid = inputs.size() / 2;
    std::vector<BatchedInputBufferView> left_inputs(
        inputs.begin(),
        inputs.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<BatchedInputBufferView> right_inputs(
        inputs.begin() + static_cast<std::ptrdiff_t>(mid),
        inputs.end());

    BatchedCodecResult left_result;
    BatchedCodecResult right_result;
    bool have_left = false;
    bool have_right = false;
    try {
      left_result = compress_device_buffers_batched_retry_impl(
          left_inputs,
          opts,
          stream,
          retry_stats,
          base,
          depth + 1,
          1,
          low_level_session);
      have_left = true;
      right_result = compress_device_buffers_batched_retry_impl(
          right_inputs,
          opts,
          stream,
          retry_stats,
          base + mid,
          depth + 1,
          1,
          low_level_session);
      have_right = true;
      return merge_compress_retry_results(
          left_result,
          right_result,
          inputs.size(),
          stream);
    } catch (...) {
      if (have_left) {
        free_batched_compressed_buffer(left_result.compressed, stream);
      }
      if (have_right) {
        free_batched_compressed_buffer(right_result.compressed, stream);
      }
      throw;
    }
  }
}

} // namespace

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  nvcomp_codec::validate_batched_inputs(inputs);
  nvcomp_codec::resolve_batched_codec_backend_checked(opts);
  return nvcomp_codec::launch_compress_device_buffers_batched_low_level(inputs, opts, stream, low_level_session);
}

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!pending.impl) nvcomp_codec::throw_invalid("empty pending compress state");
  auto impl = std::static_pointer_cast<nvcomp_codec::PendingBatchedCompressionImpl>(pending.impl);
  pending.impl.reset();
  if (impl->completed_sync) return std::move(impl->completed_result);
  return nvcomp_codec::finalize_compress_device_buffers_batched_low_level(*impl, stream, stream_already_synchronized);
}

BatchedCodecResult compress_device_buffers_batched_with_oom_retry(
    const std::vector<BatchedInputBufferView>& inputs,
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
      "cudaGetDevice failed for batched compression retry");
  std::optional<nvcomp_codec::LowLevelBatchedSession> owned_low_level_session;
  if (low_level_session == nullptr &&
      nvcomp_codec::low_level_manager_session_needed(opts)) {
    owned_low_level_session.emplace(opts, stream, device);
    low_level_session = &*owned_low_level_session;
  }
  return compress_device_buffers_batched_retry_impl(
      inputs,
      opts,
      stream,
      retry_stats,
      0,
      0,
      0,
      low_level_session);
}

} // namespace bftc::nvcomp_codec::batched

namespace bftc::nvcomp_codec {

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::launch_compress_device_buffers_batched(
      inputs,
      opts,
      stream,
      low_level_session);
}

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  return batched::finalize_compress_device_buffers_batched(
      pending,
      stream,
      stream_already_synchronized);
}

BatchedCodecResult compress_device_buffers_batched_with_oom_retry(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::compress_device_buffers_batched_with_oom_retry(
      inputs,
      opts,
      stream,
      retry_stats,
      low_level_session);
}

} // namespace bftc::nvcomp_codec
