#include "nvcomp_codec/common/batched_error.h"

#include "nvcomp_codec/common/batched_options.h"

#include <stdexcept>

namespace bftc::nvcomp_codec {

[[noreturn]] void throw_invalid(const std::string& msg) {
  throw std::invalid_argument("[nvcomp_codec_batched] " + msg);
}

[[noreturn]] void throw_runtime(const std::string& msg) {
  throw std::runtime_error("[nvcomp_codec_batched] " + msg);
}

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw_runtime(std::string(msg) + ": " + cudaGetErrorString(err));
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

bool is_probable_cuda_oom_exception(const std::exception& e) {
  const cudaError_t last_err = cudaPeekAtLastError();
  if (last_err == cudaErrorMemoryAllocation) {
    return true;
  }
  const std::string msg = lower_ascii(e.what());
  return msg.find("out of memory") != std::string::npos ||
         msg.find("cudaerrormemoryallocation") != std::string::npos ||
         msg.find("memory allocation") != std::string::npos ||
         msg.find("cudamalloc") != std::string::npos ||
         msg.find("cuda malloc") != std::string::npos;
}

void clear_cuda_error_after_oom() {
  cudaGetLastError();
}

} // namespace bftc::nvcomp_codec
