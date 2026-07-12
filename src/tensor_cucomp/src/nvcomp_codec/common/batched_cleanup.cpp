#include "nvcomp_codec/common/batched_cleanup.h"

#include "common/cuda_utils.h"

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec {

void free_device_buffers(std::vector<DeviceBuffer>& bufs, int device) noexcept {
  common::ScopedDeviceNoThrow scoped_device(device);
  if (scoped_device.ready()) {
    for (auto& b : bufs) {
      common::free_raw_device_buffer_noexcept(b, nullptr, false);
    }
  }
  bufs.clear();
}

} // namespace tensor_cucomp::nvcomp_codec
