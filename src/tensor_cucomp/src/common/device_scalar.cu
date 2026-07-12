#include "common/device_scalar.h"

#include "common/common_internal.h"

namespace tensor_cucomp::common {
namespace {

__global__ void write_size_value_kernel(
    std::size_t* destination,
    std::size_t value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *destination = value;
  }
}

} // namespace

void write_device_size_value_async(
    std::size_t* destination,
    std::size_t value,
    cudaStream_t stream) {
  if (destination == nullptr) {
    throw_invalid("device size-value destination must not be null");
  }
  write_size_value_kernel<<<1, 1, 0, stream>>>(destination, value);
  check_cuda(cudaGetLastError(), "device size-value kernel launch failed");
}

} // namespace tensor_cucomp::common
