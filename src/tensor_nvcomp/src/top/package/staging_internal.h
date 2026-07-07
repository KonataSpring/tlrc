#pragma once

#include "tensor_nvcomp.h"
#include "common/cuda_utils.h"
#include <unordered_map>

namespace tensor_nvcomp::top::package {

struct StagedDeviceBuffer {
  OwnedBuffer buffer{};
  common::DeviceBufferOwner owner{};
  bool copied_to_device = false;
};

StagedDeviceBuffer stage_input_buffer_to_device(
    const OwnedBuffer& input,
    const char* field_name,
    int gpu,
    int workspace_reuse,
    cudaStream_t stream,
    bool collect_io_metrics,
    double& read_ms_accumulator,
    std::unordered_map<const void*, MemoryLocation>* location_cache = nullptr);

} // namespace tensor_nvcomp::top::package
