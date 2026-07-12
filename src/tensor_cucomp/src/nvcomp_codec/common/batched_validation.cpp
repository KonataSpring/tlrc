#include "nvcomp_codec/common/batched_validation.h"

#include "nvcomp_codec/common/batched_error.h"

#include <cstdint>
#include <string>

namespace tensor_cucomp::nvcomp_codec {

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

void validate_batched_compression_result(
    const BatchedCompressedBuffer& compressed,
    std::size_t expected_count) {
  if (compressed.device_chunks.size() != expected_count ||
      compressed.compressed_bytes.size() != expected_count) {
    throw_runtime("batched compression produced an unexpected result count");
  }
  if (!compressed.low_level_subchunk_compressed_sizes.empty() &&
      compressed.low_level_subchunk_compressed_sizes.size() != expected_count) {
    throw_runtime(
        "batched compression produced an unexpected low-level metadata count");
  }

  for (std::size_t i = 0; i < expected_count; ++i) {
    const auto& chunk = compressed.device_chunks[i];
    const std::size_t actual_bytes = compressed.compressed_bytes[i];
    if (actual_bytes == 0) {
      if (chunk.ptr != nullptr || chunk.bytes != 0) {
        throw_runtime(
            "zero-size batched compression result owns a non-empty device chunk");
      }
      continue;
    }
    if (chunk.ptr == nullptr || chunk.bytes < actual_bytes) {
      throw_runtime(
          "batched compression result is null or smaller than its recorded size");
    }
  }

  std::size_t previous_end = 0;
  for (const auto& allocation : compressed.owned_device_allocations) {
    if (allocation.tensor_begin < previous_end ||
        allocation.tensor_begin >= allocation.tensor_end ||
        allocation.tensor_end > expected_count ||
        allocation.buffer.ptr == nullptr || allocation.buffer.bytes == 0) {
      throw_runtime("batched compression produced an invalid owning allocation");
    }
    for (std::size_t i = previous_end; i < allocation.tensor_begin; ++i) {
      if (compressed.compressed_bytes[i] != 0) {
        throw_runtime(
            "batched compression result has a non-empty chunk outside every owning allocation");
      }
    }
    const auto owner_address =
        reinterpret_cast<std::uintptr_t>(allocation.buffer.ptr);
    for (std::size_t i = allocation.tensor_begin;
         i < allocation.tensor_end;
         ++i) {
      const auto& chunk = compressed.device_chunks[i];
      if (chunk.ptr == nullptr) {
        continue;
      }
      const auto chunk_address = reinterpret_cast<std::uintptr_t>(chunk.ptr);
      if (chunk_address < owner_address ||
          chunk.bytes > allocation.buffer.bytes ||
          chunk_address - owner_address >
              allocation.buffer.bytes - chunk.bytes) {
        throw_runtime(
            "batched compression tensor view lies outside its owning allocation");
      }
    }
    previous_end = allocation.tensor_end;
  }
  if (!compressed.owned_device_allocations.empty()) {
    for (std::size_t i = previous_end; i < expected_count; ++i) {
      if (compressed.compressed_bytes[i] != 0) {
        throw_runtime(
            "batched compression result has a non-empty trailing chunk without an owner");
      }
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
      if (outputs[i].bytes != 0 || uncompressed_bytes[i] != 0 ||
          compressed.compressed_bytes[i] != 0 ||
          compressed.device_chunks[i].ptr != nullptr ||
          compressed.device_chunks[i].bytes != 0) {
        throw_invalid(
            "zero-size batched decompression entries must have empty output and compressed views");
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
    if (outputs[i].bytes < uncompressed_bytes[i]) {
      throw_invalid(
          "outputs[" + std::to_string(i) + "] is smaller than the requested uncompressed size");
    }
    if (compressed.device_chunks[i].bytes < compressed.compressed_bytes[i]) {
      throw_invalid(
          "compressed.device_chunks[" + std::to_string(i) +
          "] is smaller than its recorded compressed size");
    }
  }
}

} // namespace tensor_cucomp::nvcomp_codec
