#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"

#include <memory>
#include <vector>

namespace tensor_cucomp::top::planner {

struct PreparedDecompressTaskTemplate {
  TensorPartDescriptor desc{};
  std::size_t compact_output_byte_offset = 0;
};

struct PreparedDecompressPlanTemplate {
  std::vector<PreparedDecompressTaskTemplate> tasks;
  std::size_t compact_output_bytes = 0;
};

struct TensorTask {
  TensorInfo info{};
  const uint8_t* packed_input_base = nullptr;
  uint8_t* packed_output_base = nullptr;
  const TensorPartDescriptor* package_desc = nullptr;
  std::size_t original_storage_byte_offset = 0;
  std::size_t compact_output_byte_offset = 0;
  std::size_t exp_logical_bytes = 0;
  std::size_t sm_logical_bytes = 0;
  BatchedCodecBackend exp_codec_backend = BatchedCodecBackend::LOW_LEVEL;
  CompressedBuffer exp_compressed{};
};

struct InternalSplitCompressPlan {
  std::vector<TensorTask> tasks;
  double plan_ms = 0.0;
};

struct InternalDecompressMergePlan {
  std::vector<TensorTask> tasks;
  std::size_t compact_output_bytes = 0;
  std::shared_ptr<const PreparedDecompressPlanTemplate> prepared_template;
  double selection_ms = 0.0;
  double plan_ms = 0.0;
};

struct SerialSplitState {
  common::DeviceBufferOwner exp_tmp;
  common::DeviceBufferOwner sm_tmp;
  CompressedBuffer exp_comp{};
};

struct SelectionMatchSummary {
  std::vector<const TensorPartDescriptor*> selected_descs;
  std::size_t compact_output_bytes = 0;
};

} // namespace tensor_cucomp::top::planner
