#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/low_level/batched_state.h"

namespace tlrc::nvcomp_codec {
namespace {
BatchedCodecResult append_compressed_results(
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

struct CompressionOperation {
  std::vector<BatchedInputBufferView> inputs;
  BatchedCodecOptions options;
  cudaStream_t stream;
  std::unique_ptr<LowLevelBatchedSession> owned_session;
  LowLevelBatchedSession* session;
  std::shared_ptr<PendingBatchedCompressionImpl> submitted;
  CodecBatchProgress progress;
  BatchedCodecResult result;
  bool have_result = false;

  CompressionOperation(const std::vector<BatchedInputBufferView>& views,
                       const BatchedCodecOptions& opts, cudaStream_t s,
                       LowLevelBatchedSession* borrowed)
      : inputs(views), options(opts), stream(s), session(borrowed), progress(views.size()) {
    if (!session && low_level_manager_session_needed(options)) {
      int device = -1;
      check_cuda(cudaGetDevice(&device), "codec operation device");
      owned_session = std::make_unique<LowLevelBatchedSession>(options, stream, device);
      session = owned_session.get();
    }
  }
  ~CompressionOperation() noexcept {
    // Failed submissions drain before session controls or input owners can retire.
    submitted.reset();
    try { free_batched_compressed_buffer(result.compressed, stream); } catch (...) {}
  }

  void submit() {
    while (!submitted && !progress.pending.empty()) {
      const auto range = progress.pending.back();
      try {
        submitted = launch_compress_device_buffers_batched_low_level(
            {inputs.begin() + range.begin, inputs.begin() + range.end}, options, stream, session);
      } catch (const common::CudaError& error) {
        if (error.status() != cudaErrorMemoryAllocation || !progress.bisect()) throw;
        cudaGetLastError();
      }
    }
  }
};
} // namespace

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs, const BatchedCodecOptions& opts,
    cudaStream_t stream, LowLevelBatchedSession* session) {
  validate_batched_inputs(inputs);
  resolve_batched_codec_backend_checked(opts);
  auto operation = std::make_shared<CompressionOperation>(inputs, opts, stream, session);
  operation->submit();
  return {std::move(operation)};
}

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending, cudaStream_t stream,
    bool stream_already_synchronized, BatchedCodecRetryStats* retry_stats) {
  if (!pending.impl) throw_invalid("empty pending compress state");
  auto operation = std::static_pointer_cast<CompressionOperation>(pending.impl);
  if (operation->stream != stream) throw_invalid("pending compression stream mismatch");
  pending.impl.reset();
  while (!operation->progress.pending.empty()) {
    if (!operation->submitted) {
      operation->submit();
      stream_already_synchronized = false;
    }
    BatchedCodecResult leaf;
    BatchedCompressedBufferCleanupGuard cleanup(leaf.compressed, stream);
    try {
      auto& submitted = *operation->submitted;
      leaf = submitted.completed_sync ? std::move(submitted.completed_result)
          : finalize_compress_device_buffers_batched_low_level(
                submitted, stream, stream_already_synchronized);
    } catch (const common::CudaError& error) {
      // Release failed state before reusing the session and submitting a child.
      operation->submitted.reset();
      if (error.status() != cudaErrorMemoryAllocation || !operation->progress.bisect()) throw;
      cudaGetLastError();
      stream_already_synchronized = false;
      continue;
    }
    operation->submitted.reset();
    operation->progress.complete(leaf.scratch);
    if (operation->have_result) {
      const auto count = operation->result.compressed.device_chunks.size() + leaf.compressed.device_chunks.size();
      operation->result = append_compressed_results(operation->result, leaf, count, stream);
    } else {
      operation->result = std::move(leaf);
      operation->have_result = true;
    }
    cleanup.dismiss();
    stream_already_synchronized = false;
  }
  if (retry_stats) *retry_stats = std::move(operation->progress.retries);
  auto result = std::move(operation->result);
  operation->result = {};
  return result;
}
} // namespace tlrc::nvcomp_codec
