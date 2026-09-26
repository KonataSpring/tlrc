#pragma once

#include "tlrc/tlrc.h"
#include "common/common_internal.h"
#include "top/option_domains.h"

namespace tlrc::top::planner {

inline bool uses_split(CompressionMode mode) {
  return mode == CompressionMode::EXP || mode == CompressionMode::SM ||
         mode == CompressionMode::BOTH;
}

inline std::size_t raw_part_bytes(TensorPrecision precision, const TensorLayout& layout,
                                  std::size_t storage_bytes) {
  if (layout.is_contiguous && layout.numel() != 0) {
    std::size_t stride = 1;
    for (int axis = layout.rank - 1; axis >= 0; --axis) {
      if (layout.sizes[axis] > 1 && static_cast<std::size_t>(layout.strides[axis]) != stride)
        common::throw_invalid("raw contiguous representation requires consistent strides");
      stride = common::checked_mul(stride, static_cast<std::size_t>(layout.sizes[axis]),
                                   "raw tensor stride");
    }
  }
  return layout.is_contiguous ? common::checked_mul(layout.numel(), storage_element_size(precision),
                                                    "raw logical tensor bytes")
                              : storage_bytes;
}

inline std::size_t raw_part_offset(TensorPrecision precision, const TensorLayout& layout) {
  if (layout.numel() == 0) return 0;
  return layout.is_contiguous
             ? common::checked_mul(static_cast<std::size_t>(layout.storage_offset),
                                   storage_element_size(precision), "raw tensor storage offset")
             : 0;
}

inline bool compresses_part(CompressionMode mode, PackagePayloadKind part) {
  return mode == CompressionMode::BOTH ||
         (part == PackagePayloadKind::EXP &&
          (mode == CompressionMode::EXP || mode == CompressionMode::DIRECT)) ||
         (part == PackagePayloadKind::SM && mode == CompressionMode::SM);
}

inline void validate_compression_mode(CompressionMode mode) {
  common::require_enum(kCompressionModes, mode, "compression_mode");
}

inline void validate_tensor_compression_mode(CompressionMode mode, TensorPrecision precision) {
  (void)storage_element_size(precision);
  if (precision == TensorPrecision::INT8 && uses_split(mode))
    common::throw_invalid("INT8 supports NONE and DIRECT; EXP, SM and BOTH require floating-point tensors");
}

// nvCOMP 5.3 ans.h: FLOAT16 covers all 16-bit floating formats; E4M3
// has its own mode. Neither FP32 nor E5M2 has a native ANS mode.
// Bitcomp/Cascaded operate on same-width integer bit patterns, not a
// numeric cast. Byte codecs see the unchanged byte sequence (no shuffle).
inline DataType direct_codec_data_type(CodecAlgorithm algorithm, TensorPrecision precision) {
  if (precision == TensorPrecision::INT8) return DataType::CHAR;
  if (algorithm == CodecAlgorithm::ANS) {
    switch (precision) {
      case TensorPrecision::BF16:
      case TensorPrecision::FP16:
        return DataType::FLOAT16;
      case TensorPrecision::FP8_E4M3FN:
        return DataType::FLOAT8_E4M3;
      default:
        return DataType::CHAR;
    }
  }
  if (algorithm == CodecAlgorithm::BITCOMP || algorithm == CodecAlgorithm::CASCADED) {
    switch (precision) {
      case TensorPrecision::FP32:
        return DataType::UINT;
      case TensorPrecision::FP16:
      case TensorPrecision::BF16:
        return DataType::USHORT;
      default:
        return DataType::UCHAR;
    }
  }
  return DataType::CHAR;
}

inline bool direct_byte_fallback(CodecAlgorithm algorithm, TensorPrecision precision) {
  return algorithm == CodecAlgorithm::ANS &&
         direct_codec_data_type(algorithm, precision) == DataType::CHAR;
}

}  // namespace tlrc::top::planner
