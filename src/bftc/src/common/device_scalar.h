#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace bftc::common {

void write_device_size_value_async(
    std::size_t* destination,
    std::size_t value,
    cudaStream_t stream);

} // namespace bftc::common
