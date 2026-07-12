#pragma once

#include "nvcomp_codec/common/batched_internal.h"

#include <cstddef>
#include <vector>

namespace tensor_cucomp::nvcomp_codec {

void validate_batched_inputs(const std::vector<BatchedInputBufferView>& inputs);
void validate_batched_compression_result(
    const BatchedCompressedBuffer& compressed,
    std::size_t expected_count);
void validate_batched_outputs(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes);

} // namespace tensor_cucomp::nvcomp_codec
