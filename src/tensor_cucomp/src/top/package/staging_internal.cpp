#include "top/package/staging_internal.h"

#include "common/common_internal.h"
#include "common/memory.h"

#include <chrono>
#include <string>

namespace tensor_cucomp::top::package {

StagedDeviceBuffer stage_input_buffer_to_device(
    const OwnedBuffer& input,
    const char* field_name,
    int gpu,
    int workspace_reuse,
    cudaStream_t stream,
    bool collect_io_metrics,
    double& read_ms_accumulator,
    std::unordered_map<const void*, MemoryLocation>* location_cache) {
  const MemoryLocation input_location =
      common::detect_memory_location(input.ptr, input.bytes, field_name, gpu, location_cache);

  if (input_location == MemoryLocation::DEVICE) {
    StagedDeviceBuffer staged;
    staged.buffer = input;
    staged.buffer.location = MemoryLocation::DEVICE;
    staged.buffer.ownership = BufferOwnership::EXTERNAL;
    staged.buffer.device = gpu;
    return staged;
  }

  StagedDeviceBuffer staged;
  if (workspace_reuse != 0) {
    staged.owner = common::DeviceBufferOwner(input.bytes, gpu, stream, true);
  } else {
    staged.owner = common::DeviceBufferOwner(input.bytes);
  }
  staged.buffer.ptr = staged.owner.ptr;
  staged.buffer.bytes = input.bytes;
  staged.buffer.location = MemoryLocation::DEVICE;
  staged.buffer.ownership = BufferOwnership::EXTERNAL;
  staged.buffer.device = gpu;

  if (input.bytes != 0) {
    const auto copy_t0 = collect_io_metrics
                             ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    common::copy_buffer_to_device_async(
        staged.buffer.ptr,
        input.ptr,
        input.bytes,
        stream,
        (std::string("cudaMemcpy H2D staging failed for ") + field_name).c_str());
    staged.copied_to_device = true;
    if (collect_io_metrics) {
      common::check_cuda(cudaStreamSynchronize(stream), "H2D staging sync failed for metrics");
      const auto copy_t1 = std::chrono::steady_clock::now();
      read_ms_accumulator += common::wall_elapsed_ms(copy_t0, copy_t1);
    }
  }
  return staged;
}

} // namespace tensor_cucomp::top::package
