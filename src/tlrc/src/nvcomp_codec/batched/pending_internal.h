#pragma once

#include "nvcomp_codec/common/alloc_internal.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/low_level/control_buffers.h"

#include <cuda_runtime.h>
#include <nvcomp.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>


namespace tlrc::nvcomp_codec {

namespace low_level {
class LowLevelBatchedSession;
} // namespace low_level
using LowLevelBatchedSession = low_level::LowLevelBatchedSession;

struct CodecBatchRange {
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t depth = 0;
};

// Depth-first leaves preserve input order and bound queued work by split depth.
struct CodecBatchProgress {
  std::vector<CodecBatchRange> pending;
  BatchedCodecRetryStats retries;

  explicit CodecBatchProgress(std::size_t count);
  bool bisect();
  void complete(const ScratchStats& scratch);
};

ScratchStats combine_scratch_stats(const ScratchStats& a, const ScratchStats& b);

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
  std::size_t* low_level_h_output_sizes_ptr = nullptr;
  nvcompStatus_t* low_level_h_statuses_ptr = nullptr;
  // Non-session LOW_LEVEL owns one contiguous intermediate output slab;
  // low_level_owned_chunk_outputs contains non-owning per-subchunk views.
  DeviceBuffer low_level_owned_chunk_output_slab;
  std::vector<DeviceBuffer> low_level_owned_chunk_outputs;
  LowLevelBatchedSession* low_level_session = nullptr;
  std::optional<CodecDeviceBufferOwner> low_level_owned_temp;
  low_level::ControlBuffers low_level_owned_controls;

  ~PendingBatchedCompressionImpl();
};

enum class DecompressionStage { PREFLIGHT, DECODE, COMPLETE };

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
  low_level::ControlBuffers low_level_owned_controls;
  nvcompStatus_t* low_level_h_statuses_ptr = nullptr;
  DecompressionStage stage = DecompressionStage::PREFLIGHT;
  cudaEvent_t ready_event = nullptr;
  std::size_t max_chunk_bytes = 0;
  std::size_t temp_bytes = 0;
};

} // namespace tlrc::nvcomp_codec
