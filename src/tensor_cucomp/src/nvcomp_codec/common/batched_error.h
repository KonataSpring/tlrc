#pragma once

#include <cuda_runtime.h>

#include <exception>
#include <string>

namespace tensor_cucomp::nvcomp_codec {

[[noreturn]] void throw_invalid(const std::string& msg);
[[noreturn]] void throw_runtime(const std::string& msg);
void check_cuda(cudaError_t err, const char* msg);
bool is_probable_cuda_oom_exception(const std::exception& e);
void clear_cuda_error_after_oom();

} // namespace tensor_cucomp::nvcomp_codec
