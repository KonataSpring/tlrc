#include "nvcomp_codec/batched/pending_internal.h"
#include "common/workspace_pool.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include <algorithm>
namespace tlrc::nvcomp_codec {
CodecBatchProgress::CodecBatchProgress(std::size_t count) : pending{{0, count, 0}} {}

bool CodecBatchProgress::bisect() {
  const auto range = pending.back();
  if (range.end - range.begin <= 1) return false;
  const auto middle = range.begin + (range.end - range.begin) / 2;
  // Allocate the additional queue entry before changing the current range.
  pending.push_back({range.begin, middle, range.depth + 1});
  pending[pending.size() - 2] = {middle, range.end, range.depth + 1};
  ++retries.oom_retry_count;
  ++retries.oom_retry_split_count;
  retries.oom_retry_max_depth = std::max(retries.oom_retry_max_depth, range.depth + 1);
  return true;
}

void CodecBatchProgress::complete(const ScratchStats& scratch) {
  const auto range = pending.back();
  retries.leaves.push_back({range.begin, range.end, range.depth, range.depth != 0, scratch});
  pending.pop_back();
}

ScratchStats combine_scratch_stats(const ScratchStats& a, const ScratchStats& b) {
  ScratchStats out;
  out.current_bytes = common::checked_add(a.current_bytes, b.current_bytes, "scratch current bytes");
  out.peak_bytes = std::max(a.peak_bytes, b.peak_bytes);
  out.total_allocated_bytes = common::checked_add(a.total_allocated_bytes, b.total_allocated_bytes, "scratch allocated bytes");
  out.allocation_count = common::checked_add(a.allocation_count, b.allocation_count, "scratch allocation count");
  out.free_count = common::checked_add(a.free_count, b.free_count, "scratch free count");
  out.max_single_allocation_bytes = std::max(a.max_single_allocation_bytes, b.max_single_allocation_bytes);
  return out;
}

namespace {
void drain_noexcept(int device, cudaStream_t stream) noexcept {
  common::ScopedDeviceNoThrow guard(device);
  if (guard.ready() && cudaStreamSynchronize(stream) != cudaSuccess) cudaGetLastError();
}
}
PendingBatchedCompressionImpl::~PendingBatchedCompressionImpl() {
  if (finalized) return;
  drain_noexcept(device, stream);
  if (low_level_owned_chunk_output_slab.ptr) {
    if (reusable_outputs)
      common::release_workspace_reuse_buffer(low_level_owned_chunk_output_slab, device, stream);
    else {
      std::vector<DeviceBuffer> slab{low_level_owned_chunk_output_slab};
      free_device_buffers(slab, device);
    }
  }
  low_level_owned_chunk_outputs.clear();
  try { free_batched_compressed_buffer(completed_result.compressed, stream); } catch (...) {}
}
PendingBatchedDecompressionImpl::~PendingBatchedDecompressionImpl() {
  if (!finalized) drain_noexcept(device, stream);
  common::ScopedDeviceNoThrow guard(device);
  if (ready_event && guard.ready()) cudaEventDestroy(ready_event);
}
}
