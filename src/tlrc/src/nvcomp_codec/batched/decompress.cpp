#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/low_level/batched_state.h"

namespace tlrc::nvcomp_codec {
namespace {
struct DecompressionOperation {
  BatchedCompressedBuffer compressed;
  std::vector<BatchedOutputBufferView> outputs;
  std::vector<std::size_t> sizes;
  BatchedCodecOptions options;
  cudaStream_t stream;
  std::unique_ptr<LowLevelBatchedSession> owned_session;
  LowLevelBatchedSession* session;
  std::shared_ptr<PendingBatchedDecompressionImpl> submitted;
  CodecBatchProgress progress;
  ScratchStats scratch;

  DecompressionOperation(const BatchedCompressedBuffer& source,
                         const std::vector<BatchedOutputBufferView>& targets,
                         const std::vector<std::size_t>& bytes,
                         const BatchedCodecOptions& opts, cudaStream_t s,
                         LowLevelBatchedSession* borrowed)
      : outputs(targets), sizes(bytes), options(opts), stream(s), session(borrowed),
        progress(source.device_chunks.size()) {
    // Borrow the payload; retain only the immutable views and sidecars here.
    compressed.device_chunks = source.device_chunks;
    compressed.compressed_bytes = source.compressed_bytes;
    compressed.low_level_subchunk_compressed_sizes = source.low_level_subchunk_compressed_sizes;
    if (!session && low_level_manager_session_needed(options)) {
      int device = -1;
      check_cuda(cudaGetDevice(&device), "codec operation device");
      owned_session = std::make_unique<LowLevelBatchedSession>(options, stream, device);
      session = owned_session.get();
    }
  }
  ~DecompressionOperation() noexcept { submitted.reset(); }

  void submit() {
    while (!submitted && !progress.pending.empty()) {
      const auto range = progress.pending.back();
      BatchedCompressedBuffer view;
      view.device_chunks.assign(compressed.device_chunks.begin() + range.begin,
                                compressed.device_chunks.begin() + range.end);
      view.compressed_bytes.assign(compressed.compressed_bytes.begin() + range.begin,
                                   compressed.compressed_bytes.begin() + range.end);
      if (!compressed.low_level_subchunk_compressed_sizes.empty())
        view.low_level_subchunk_compressed_sizes.assign(
            compressed.low_level_subchunk_compressed_sizes.begin() + range.begin,
            compressed.low_level_subchunk_compressed_sizes.begin() + range.end);
      try {
        submitted = launch_decompress_device_buffers_batched_low_level(
            view, {outputs.begin() + range.begin, outputs.begin() + range.end},
            {sizes.begin() + range.begin, sizes.begin() + range.end}, options, stream, session);
      } catch (const common::CudaError& error) {
        if (error.status() != cudaErrorMemoryAllocation || !progress.bisect()) throw;
        cudaGetLastError();
      }
    }
  }

  bool advance(bool wait, bool stream_already_synchronized) {
    while (!progress.pending.empty()) {
      if (!submitted) {
        submit();
        stream_already_synchronized = false;
      }
      try {
        if (!low_level::progress_decompress_device_buffers_batched_low_level(
                *submitted, stream, wait, stream_already_synchronized)) return false;
      } catch (const common::CudaError& error) {
        submitted.reset();
        if (error.status() != cudaErrorMemoryAllocation || !progress.bisect()) throw;
        cudaGetLastError();
        stream_already_synchronized = false;
        // A poll never waits for a newly submitted preflight/decode stage.
        if (!wait) return false;
        continue;
      }
      scratch = combine_scratch_stats(scratch, submitted->low_level_scratch);
      progress.complete(submitted->low_level_scratch);
      submitted.reset();
      stream_already_synchronized = false;
      if (!wait && !progress.pending.empty()) {
        submit();
        return false;
      }
    }
    return true;
  }
};
} // namespace

PendingBatchedDecompression launch_decompress_device_buffers_batched(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes, const BatchedCodecOptions& opts,
    cudaStream_t stream, LowLevelBatchedSession* session) {
  validate_batched_outputs(compressed, outputs, uncompressed_bytes);
  resolve_batched_codec_backend_checked(opts);
  auto operation = std::make_shared<DecompressionOperation>(
      compressed, outputs, uncompressed_bytes, opts, stream, session);
  operation->submit();
  return {std::move(operation)};
}

bool progress_decompress_device_buffers_batched(PendingBatchedDecompression& pending,
                                               cudaStream_t stream) {
  if (!pending.impl) throw_invalid("empty pending decompress state");
  auto operation = std::static_pointer_cast<DecompressionOperation>(pending.impl);
  if (operation->stream != stream) throw_invalid("pending decompression stream mismatch");
  try {
    return operation->advance(false, false);
  } catch (...) {
    pending.impl.reset();
    throw;
  }
}

ScratchStats finalize_decompress_device_buffers_batched(
    PendingBatchedDecompression& pending, cudaStream_t stream,
    bool stream_already_synchronized, BatchedCodecRetryStats* retry_stats) {
  if (!pending.impl) throw_invalid("empty pending decompress state");
  auto operation = std::static_pointer_cast<DecompressionOperation>(pending.impl);
  if (operation->stream != stream) throw_invalid("pending decompression stream mismatch");
  pending.impl.reset();
  operation->advance(true, stream_already_synchronized);
  if (retry_stats) *retry_stats = std::move(operation->progress.retries);
  return operation->scratch;
}
} // namespace tlrc::nvcomp_codec
