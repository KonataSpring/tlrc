#pragma once

#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_internal.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

#include <nvcomp.h>

namespace bftc::nvcomp_codec::low_level {

inline void check_nvcomp_status(nvcompStatus_t status, const char* msg) {
  if (status != nvcompSuccess) {
    throw_runtime(std::string(msg) + ": nvcomp status " + std::to_string(static_cast<int>(status)));
  }
}

inline std::size_t ceil_div_nonzero(std::size_t bytes, std::size_t divisor) {
  if (bytes == 0) {
    return 0;
  }
  return 1 + ((bytes - 1) / divisor);
}

inline std::size_t data_type_size(DataType t) {
  switch (t) {
    case DataType::CHAR:
    case DataType::UCHAR:
    case DataType::FLOAT8_E4M3:
      return 1;
    case DataType::SHORT:
    case DataType::USHORT:
    case DataType::FLOAT16:
      return 2;
    case DataType::INT:
    case DataType::UINT:
      return 4;
    case DataType::LONGLONG:
    case DataType::ULONGLONG:
      return 8;
  }
  throw_invalid("unsupported data type size");
}

inline std::size_t checked_size_add(
    std::size_t a,
    std::size_t b,
    const char* field_name) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    throw_runtime(std::string("size overflow in ") + field_name);
  }
  return a + b;
}

inline std::size_t checked_size_mul(
    std::size_t a,
    std::size_t b,
    const char* field_name) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw_runtime(std::string("size overflow in ") + field_name);
  }
  return a * b;
}

inline void record_scratch_allocation(ScratchStats* stats, std::size_t bytes) {
  if (stats == nullptr || bytes == 0) {
    return;
  }
  stats->current_bytes = checked_size_add(
      stats->current_bytes,
      bytes,
      "scratch current bytes");
  stats->peak_bytes = std::max(stats->peak_bytes, stats->current_bytes);
  stats->total_allocated_bytes = checked_size_add(
      stats->total_allocated_bytes,
      bytes,
      "scratch total allocated bytes");
  stats->allocation_count = checked_size_add(
      stats->allocation_count,
      std::size_t{1},
      "scratch allocation count");
  stats->max_single_allocation_bytes =
      std::max(stats->max_single_allocation_bytes, bytes);
}

inline void record_scratch_free(ScratchStats* stats, std::size_t bytes) {
  if (stats == nullptr || bytes == 0) {
    return;
  }
  stats->current_bytes =
      (stats->current_bytes >= bytes) ? (stats->current_bytes - bytes) : 0;
  stats->free_count = checked_size_add(
      stats->free_count,
      std::size_t{1},
      "scratch free count");
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
  if (alignment <= 1) {
    return value;
  }
  const std::size_t remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  return checked_size_add(value, alignment - remainder, "LOW_LEVEL aligned offset");
}

inline std::size_t low_level_payload_alignment(const CodecOptions& opts) {
  static_cast<void>(opts);
  return 8;
}

} // namespace bftc::nvcomp_codec::low_level
