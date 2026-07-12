#include "nvcomp_codec/batched/pending_internal.h"

#include "common/workspace_pool.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/high_level/session.h"

namespace tensor_cucomp::nvcomp_codec {

namespace {

void synchronize_pending_stream_noexcept(
    int device,
    cudaStream_t stream) noexcept {
  common::ScopedDeviceNoThrow scoped_device(device);
  if (!scoped_device.ready()) {
    return;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaGetLastError();
  }
}

} // namespace

PendingBatchedCompressionImpl::~PendingBatchedCompressionImpl() {
  if (!finalized) {
    if (low_level_pending) {
      // LOW_LEVEL queues D2H copies into pinned staging owned either by this
      // object or its session. On exceptional teardown, finish those copies
      // before member destruction can release the host memory.
      synchronize_pending_stream_noexcept(device, stream);
      if (low_level_owned_chunk_output_slab.ptr != nullptr) {
        if (reusable_outputs) {
          common::release_workspace_reuse_buffer(low_level_owned_chunk_output_slab, device, stream);
        } else {
          std::vector<DeviceBuffer> slab;
          slab.push_back(low_level_owned_chunk_output_slab);
          low_level_owned_chunk_output_slab = DeviceBuffer{};
          free_device_buffers(slab, device);
        }
      }
      low_level_owned_chunk_outputs.clear();
    } else {
      // HIGH_LEVEL config/status objects and pointer staging must outlive the
      // asynchronous operation even when the caller did not provide a shared
      // manager session.
      synchronize_pending_stream_noexcept(device, stream);
      if (high_level_session != nullptr) {
        high_level_session->note_stream_synchronized();
      }
      if (reusable_outputs) {
        for (auto& buf : owned_outputs) {
          common::release_workspace_reuse_buffer(buf, device, stream);
        }
      } else {
        free_device_buffers(owned_outputs, device);
      }
    }
    free_device_buffers(completed_result.compressed.device_chunks, device);
    completed_result.compressed.compressed_bytes.clear();
    completed_result.compressed.low_level_subchunk_compressed_sizes.clear();
  }
  if (high_level_session_staging_active && high_level_session != nullptr) {
    high_level_session->end_staging();
    high_level_session_staging_active = false;
  }
}

PendingBatchedDecompressionImpl::~PendingBatchedDecompressionImpl() {
  if (!finalized) {
    if (low_level_pending) {
      synchronize_pending_stream_noexcept(device, stream);
    } else {
      // Decompression configs and aligned input staging must outlive the
      // asynchronous nvCOMP work they describe.
      synchronize_pending_stream_noexcept(device, stream);
      if (high_level_session != nullptr) {
        high_level_session->note_stream_synchronized();
      }
    }
  }
  if (high_level_session_staging_active && high_level_session != nullptr) {
    high_level_session->end_staging();
    high_level_session_staging_active = false;
  }
}

} // namespace tensor_cucomp::nvcomp_codec
