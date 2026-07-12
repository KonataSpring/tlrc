#pragma once

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "nvcomp_codec/high_level/manager_types.h"
#include "common/cuda_utils.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>


namespace tensor_cucomp::nvcomp_codec {

namespace low_level {
class LowLevelBatchedSession;
} // namespace low_level
using LowLevelBatchedSession = low_level::LowLevelBatchedSession;
namespace high_level {
class HighLevelScratchTracker;
} // namespace high_level
using HighLevelScratchTracker = high_level::HighLevelScratchTracker;

struct PendingBatchedCompressionImpl {
  bool completed_sync = false;
  bool finalized = false;
  bool reusable_outputs = false;
  bool release_manager_scratch_on_finalize = true;
  int device = -1;
  cudaStream_t stream = nullptr;
  std::size_t result_count = 0;
  std::vector<std::size_t> nonzero_indices;

  BatchedCodecResult completed_result;

  std::shared_ptr<HighLevelScratchTracker> high_level_scratch_tracker;
  bool has_high_level_scratch_interval = false;
  std::shared_ptr<nvcomp::nvcompManagerBase> manager;
  std::vector<nvcomp::CompressionConfig> high_level_configs;
  std::vector<const uint8_t*> host_uncomp_ptrs;
  std::vector<uint8_t*> host_comp_ptrs;
  std::vector<DeviceBuffer> owned_outputs;
  common::DeviceBufferOwner high_level_bound_output_arena;
  DeviceBuffer high_level_bound_output_arena_view{};
  std::vector<std::size_t> high_level_bound_output_offsets;
  bool high_level_bound_output_arena_session_owned = false;
  bool high_level_aggregate_outputs = false;
  CodecDeviceBufferOwner d_comp_sizes;
  PinnedSizeBuffer h_comp_sizes;
  HighLevelManagerSession* high_level_session = nullptr;
  bool high_level_session_staging_active = false;
  std::size_t* high_level_h_comp_sizes_ptr = nullptr;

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
  bool release_manager_scratch_on_finalize = true;
  int device = -1;
  cudaStream_t stream = nullptr;
  std::vector<std::size_t> nonzero_indices;

  std::shared_ptr<HighLevelScratchTracker> high_level_scratch_tracker;
  bool has_high_level_scratch_interval = false;
  std::shared_ptr<nvcomp::nvcompManagerBase> manager;
  std::vector<nvcomp::CompressionConfig> high_level_comp_configs;
  std::vector<nvcomp::DecompressionConfig> high_level_decomp_configs;
  std::vector<const uint8_t*> host_comp_ptrs;
  std::vector<uint8_t*> host_decomp_ptrs;
  std::vector<CodecDeviceBufferOwner> staged_comp_chunks;
  PinnedSizeBuffer h_comp_sizes;
  HighLevelManagerSession* high_level_session = nullptr;
  bool high_level_session_staging_active = false;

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

} // namespace tensor_cucomp::nvcomp_codec
