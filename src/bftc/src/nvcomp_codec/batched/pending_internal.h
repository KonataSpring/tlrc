#pragma once

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "common/cuda_utils.h"

#include <cuda_runtime.h>
#include <nvcomp.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>


namespace bftc::nvcomp_codec {

namespace low_level {
class LowLevelBatchedSession;
} // namespace low_level
using LowLevelBatchedSession = low_level::LowLevelBatchedSession;
struct PendingBatchedCompressionImpl {
  bool completed_sync = false;
  bool finalized = false;
  bool reusable_outputs = false;
  int device = -1;
  cudaStream_t stream = nullptr;
  std::size_t result_count = 0;
  std::vector<std::size_t> nonzero_indices;

  BatchedCodecResult completed_result;

  int low_level_pending = 0;
  BatchedCodecOptions low_level_opts{};
  ScratchStats low_level_scratch{};
  std::vector<std::pair<std::size_t, std::size_t>> low_level_tensor_ranges;
  std::size_t low_level_subchunk_count = 0;
  PinnedSizeBuffer low_level_h_output_sizes;
  std::size_t* low_level_h_output_sizes_ptr = nullptr;
  PinnedByteBuffer low_level_h_statuses;
  nvcompStatus_t* low_level_h_statuses_ptr = nullptr;
  // Non-session LOW_LEVEL owns one contiguous intermediate output slab;
  // low_level_owned_chunk_outputs contains non-owning per-subchunk views.
  DeviceBuffer low_level_owned_chunk_output_slab;
  std::vector<DeviceBuffer> low_level_owned_chunk_outputs;
  LowLevelBatchedSession* low_level_session = nullptr;
  std::optional<CodecDeviceBufferOwner> low_level_owned_temp;
  std::optional<CodecDeviceBufferOwner> low_level_owned_input_ptrs;
  std::optional<CodecDeviceBufferOwner> low_level_owned_input_sizes;
  std::optional<CodecDeviceBufferOwner> low_level_owned_output_ptrs;
  std::optional<CodecDeviceBufferOwner> low_level_owned_output_sizes;
  std::optional<CodecDeviceBufferOwner> low_level_owned_statuses;
  std::optional<PinnedByteBuffer> low_level_owned_descriptors;

  ~PendingBatchedCompressionImpl();
};

struct PendingBatchedDecompressionImpl {
  bool completed_sync = false;
  bool finalized = false;
  int device = -1;
  cudaStream_t stream = nullptr;
  std::vector<std::size_t> nonzero_indices;

  ~PendingBatchedDecompressionImpl();

  int low_level_pending = 0;
  std::size_t low_level_num_chunks = 0;
  BatchedCodecOptions low_level_opts{};
  ScratchStats low_level_scratch{};
  LowLevelBatchedSession* low_level_session = nullptr;
  std::optional<CodecDeviceBufferOwner> low_level_owned_temp;
  std::optional<CodecDeviceBufferOwner> low_level_owned_comp_ptrs;
  std::optional<CodecDeviceBufferOwner> low_level_owned_comp_sizes;
  std::optional<CodecDeviceBufferOwner> low_level_owned_uncomp_ptrs;
  std::optional<CodecDeviceBufferOwner> low_level_owned_uncomp_sizes;
  std::optional<CodecDeviceBufferOwner> low_level_owned_actual_uncomp_sizes;
  std::optional<CodecDeviceBufferOwner> low_level_owned_statuses;
  std::optional<PinnedByteBuffer> low_level_owned_descriptors;
  PinnedByteBuffer low_level_h_statuses;
  nvcompStatus_t* low_level_h_statuses_ptr = nullptr;
};

} // namespace bftc::nvcomp_codec
