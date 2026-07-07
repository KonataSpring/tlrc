#include "nvcomp_codec/batched/pending_internal.h"

#include "common/workspace_pool.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/high_level/session.h"

namespace tensor_cucomp::nvcomp_codec {

PendingBatchedCompressionImpl::~PendingBatchedCompressionImpl() {
  if (high_level_session_staging_active && high_level_session != nullptr) {
    high_level_session->end_staging();
    high_level_session_staging_active = false;
  }
  if (!finalized) {
    if (low_level_pending) {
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
    } else if (reusable_outputs) {
      for (auto& buf : owned_outputs) {
        common::release_workspace_reuse_buffer(buf, device, stream);
      }
    } else {
      free_device_buffers(owned_outputs, device);
    }
    free_device_buffers(completed_result.compressed.device_chunks, device);
    completed_result.compressed.compressed_bytes.clear();
    completed_result.compressed.low_level_subchunk_compressed_sizes.clear();
  }
}

PendingBatchedDecompressionImpl::~PendingBatchedDecompressionImpl() {
  if (high_level_session_staging_active && high_level_session != nullptr) {
    high_level_session->end_staging();
    high_level_session_staging_active = false;
  }
}

} // namespace tensor_cucomp::nvcomp_codec
