#include "nvcomp_codec/batched/pending_internal.h"
#include "common/workspace_pool.h"
#include "nvcomp_codec/common/batched_cleanup.h"
namespace bftc::nvcomp_codec {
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
