#pragma once

#include "nvcomp_codec.h"
#include "nvcomp_codec/high_level/manager_types.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace tensor_cucomp::nvcomp_codec::high_level {

CodecResult compress_device_buffer_with_manager(
    nvcomp::nvcompManagerBase& manager,
    const std::uint8_t* device_input,
    std::size_t input_bytes,
    const CodecOptions& opts,
    cudaStream_t stream,
    int workspace_reuse,
    bool shrink_output);

nvcomp::DecompressionConfig launch_decompress_device_buffer_with_manager(
    nvcomp::nvcompManagerBase& manager,
    const void* device_compressed,
    std::size_t compressed_bytes,
    std::uint8_t* device_output,
    std::size_t output_bytes,
    const CodecOptions& opts,
    cudaStream_t stream);

} // namespace tensor_cucomp::nvcomp_codec::high_level
