#include "nvcomp_codec/common/batched_cleanup.h"

#include "common/cuda_utils.h"

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec {

void free_device_buffers(std::vector<DeviceBuffer>& bufs, int device) noexcept {
  int current_device = -1;
  bool restore_device = false;
  if (device >= 0) {
    if (cudaGetDevice(&current_device) == cudaSuccess && current_device != device) {
      if (cudaSetDevice(device) == cudaSuccess) {
        restore_device = true;
      } else {
        current_device = -1;
      }
    }
  }
  for (auto& b : bufs) {
    common::free_raw_device_buffer_noexcept(b, nullptr, false);
  }
  bufs.clear();
  if (restore_device) {
    cudaSetDevice(current_device);
  }
}

} // namespace tensor_cucomp::nvcomp_codec
