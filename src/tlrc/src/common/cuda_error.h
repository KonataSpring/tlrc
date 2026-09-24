#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace tlrc::common {

// Preserve the returned status across cleanup, which may consume CUDA's last error.
class CudaError : public std::runtime_error {
 public:
  CudaError(cudaError_t status, const std::string& stage)
      : std::runtime_error(stage + ": " + cudaGetErrorString(status)), status_(status) {}

  cudaError_t status() const noexcept { return status_; }

 private:
  cudaError_t status_;
};

} // namespace tlrc::common
