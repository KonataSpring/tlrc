#include "nvcomp_codec/common/batched_error.h"
#include "common/cuda_error.h"

#include <stdexcept>

namespace tlrc::nvcomp_codec {

[[noreturn]] void throw_invalid(const std::string& msg) {
  throw std::invalid_argument("[nvcomp_codec_batched] " + msg);
}

[[noreturn]] void throw_runtime(const std::string& msg) {
  throw std::runtime_error("[nvcomp_codec_batched] " + msg);
}

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw common::CudaError(err, std::string("[nvcomp_codec_batched] ") + msg);
  }
}

std::string nvcomp_status_message(nvcompStatus_t status) {
  const char* text = nvcompGetStatusString(status);
  return "nvCOMP status " + std::to_string(static_cast<int>(status)) + ": " +
         (text ? text : "unknown status");
}

void check_nvcomp(nvcompStatus_t status, const char* stage) {
  if (status != nvcompSuccess) throw_runtime(std::string(stage) + ": " + nvcomp_status_message(status));
}

} // namespace tlrc::nvcomp_codec
