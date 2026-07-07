#include "nvcomp_codec/common/batched_validation.h"

#include "nvcomp_codec/common/batched_error.h"

#include <string>

namespace tensor_nvcomp::nvcomp_codec {

void validate_batched_inputs(const std::vector<BatchedInputBufferView>& inputs) {
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].bytes == 0) {
      continue;
    }
    if (!inputs[i].ptr) {
      throw_invalid("inputs[" + std::to_string(i) + "].ptr is null while bytes > 0");
    }
  }
}

void validate_batched_outputs(
    const BatchedCompressedBuffer& compressed,
    const std::vector<BatchedOutputBufferView>& outputs,
    const std::vector<std::size_t>& uncompressed_bytes) {
  if (compressed.device_chunks.size() != compressed.compressed_bytes.size()) {
    throw_invalid("compressed batch size mismatch");
  }
  if (!compressed.low_level_subchunk_compressed_sizes.empty() &&
      compressed.low_level_subchunk_compressed_sizes.size() != compressed.device_chunks.size()) {
    throw_invalid("compressed low-level metadata batch size mismatch");
  }
  if (outputs.size() != compressed.device_chunks.size() ||
      uncompressed_bytes.size() != compressed.device_chunks.size()) {
    throw_invalid("output vector size mismatch");
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const bool output_empty = (outputs[i].bytes == 0) || (uncompressed_bytes[i] == 0);
    if (output_empty) {
      if (outputs[i].bytes != 0 || uncompressed_bytes[i] != 0 || compressed.compressed_bytes[i] != 0) {
        throw_invalid(
            "zero-size batched decompression entries must have output bytes, uncompressed bytes, and compressed bytes all equal to 0");
      }
      continue;
    }
    if (outputs[i].ptr == nullptr) {
      throw_invalid("outputs[" + std::to_string(i) + "].ptr is null while bytes > 0");
    }
    if (compressed.device_chunks[i].ptr == nullptr) {
      throw_invalid("compressed.device_chunks[" + std::to_string(i) + "].ptr is null while bytes > 0");
    }
    if (compressed.compressed_bytes[i] == 0) {
      throw_invalid(
          "compressed.compressed_bytes[" + std::to_string(i) + "] is 0 while output bytes > 0");
    }
  }
}

} // namespace tensor_nvcomp::nvcomp_codec
