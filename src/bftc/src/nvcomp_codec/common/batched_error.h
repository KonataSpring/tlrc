#pragma once

#include <cuda_runtime.h>
#include <nvcomp.h>

#include <exception>
#include <string>

namespace bftc::nvcomp_codec {

[[noreturn]] void throw_invalid(const std::string& msg);
[[noreturn]] void throw_runtime(const std::string& msg);
void check_cuda(cudaError_t err, const char* msg);
std::string nvcomp_status_message(nvcompStatus_t status);
void check_nvcomp(nvcompStatus_t status, const char* stage);
bool is_probable_cuda_oom_exception(const std::exception& e);
void clear_cuda_error_after_oom();

} // namespace bftc::nvcomp_codec
