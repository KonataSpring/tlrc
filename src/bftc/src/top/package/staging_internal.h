#pragma once

#include "bftc/bftc.h"
#include "common/cuda_utils.h"
#include <unordered_map>

namespace bftc::top::package {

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
    std::unordered_map<const void*, MemoryLocation>* location_cache = nullptr);

} // namespace bftc::top::package
