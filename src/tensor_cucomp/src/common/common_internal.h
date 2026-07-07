#pragma once

#include "tensor_cucomp.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tensor_cucomp::common {

[[noreturn]] inline void throw_invalid(const std::string& msg) {
  throw std::invalid_argument("[tensor_cucomp_api] " + msg);
}

[[noreturn]] inline void throw_runtime(const std::string& msg) {
  throw std::runtime_error("[tensor_cucomp_api] " + msg);
}

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw_runtime(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

inline std::string lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

inline bool add_overflows(std::size_t a, std::size_t b) {
  return a > std::numeric_limits<std::size_t>::max() - b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
  if (add_overflows(a, b)) {
    throw_invalid(std::string(what) + " overflows size_t");
  }
  return a + b;
}

inline std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw_invalid(std::string(what) + " overflows size_t");
  }
  return a * b;
}

inline const uint8_t* add_byte_offset(const uint8_t* base, std::size_t offset) {
  if (base == nullptr) {
    if (offset != 0) {
      throw_invalid("null base pointer cannot be advanced by a non-zero offset");
    }
    return nullptr;
  }
  return base + offset;
}

inline uint8_t* add_byte_offset(uint8_t* base, std::size_t offset) {
  if (base == nullptr) {
    if (offset != 0) {
      throw_invalid("null base pointer cannot be advanced by a non-zero offset");
    }
    return nullptr;
  }
  return base + offset;
}

inline void validate_range_within(
    std::size_t offset,
    std::size_t size,
    std::size_t limit,
    const char* field_name) {
  if (offset > limit) {
    throw_invalid(std::string(field_name) + " offset exceeds enclosing size");
  }
  if (size > limit - offset) {
    throw_invalid(std::string(field_name) + " range exceeds enclosing size");
  }
}

inline void validate_external_device_pointer(void* ptr, const char* field_name, int expected_gpu) {
  if (ptr == nullptr) return;
  cudaPointerAttributes attr{};
  cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err != cudaSuccess) {
    cudaGetLastError();
    throw_invalid(std::string(field_name) + " must be a valid DEVICE pointer");
  }
#if CUDART_VERSION >= 10000
  if (attr.type != cudaMemoryTypeDevice) {
    throw_invalid(std::string(field_name) + " must be a DEVICE pointer");
  }
#else
  if (attr.memoryType != cudaMemoryTypeDevice) {
    throw_invalid(std::string(field_name) + " must be a DEVICE pointer");
  }
#endif
  if (expected_gpu >= 0 && attr.device != expected_gpu) {
    throw_invalid(
        std::string(field_name) + " must belong to DEVICE ordinal " +
        std::to_string(expected_gpu) + ", but got ordinal " +
        std::to_string(attr.device));
  }
}

inline bool metrics_enabled(const ReportOptions& opts) {
  return opts.generate_report != 0;
}

inline bool per_tensor_metrics_enabled(const ReportOptions& opts) {
  return opts.generate_report != 0;
}

inline bool is_valid_memory_location(MemoryLocation loc) {
  return loc == MemoryLocation::HOST || loc == MemoryLocation::DEVICE;
}

inline double elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.0f;
  check_cuda(cudaEventElapsedTime(&ms, a, b), "cudaEventElapsedTime failed");
  return static_cast<double>(ms);
}

} // namespace tensor_cucomp::common
