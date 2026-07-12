#include "nvcomp_codec/common/batched_options.h"

#include "nvcomp_codec/common/batched_error.h"

#include <cctype>

namespace tensor_cucomp::nvcomp_codec {

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

nvcompType_t to_nvcomp_type(DataType t) {
  switch (t) {
    case DataType::CHAR: return NVCOMP_TYPE_CHAR;
#ifdef NVCOMP_TYPE_UCHAR
    case DataType::UCHAR: return NVCOMP_TYPE_UCHAR;
#else
    case DataType::UCHAR: return NVCOMP_TYPE_CHAR;
#endif
    case DataType::SHORT: return NVCOMP_TYPE_SHORT;
#ifdef NVCOMP_TYPE_USHORT
    case DataType::USHORT: return NVCOMP_TYPE_USHORT;
#else
    case DataType::USHORT: return NVCOMP_TYPE_SHORT;
#endif
    case DataType::INT: return NVCOMP_TYPE_INT;
#ifdef NVCOMP_TYPE_UINT
    case DataType::UINT: return NVCOMP_TYPE_UINT;
#else
    case DataType::UINT: return NVCOMP_TYPE_INT;
#endif
    case DataType::LONGLONG: return NVCOMP_TYPE_LONGLONG;
#ifdef NVCOMP_TYPE_ULONGLONG
    case DataType::ULONGLONG: return NVCOMP_TYPE_ULONGLONG;
#else
    case DataType::ULONGLONG: return NVCOMP_TYPE_LONGLONG;
#endif
#ifdef NVCOMP_TYPE_FLOAT16
    case DataType::FLOAT16: return NVCOMP_TYPE_FLOAT16;
#else
    case DataType::FLOAT16: return NVCOMP_TYPE_BITS;
#endif
  }
  throw_runtime("unsupported DataType -> nvcompType_t mapping");
}

nvcompANSType_t to_nvcomp_ans_type(ANSCompressionType t) {
  switch (t) {
    case ANSCompressionType::AUTO:
    case ANSCompressionType::RANS: return nvcomp_rANS;
    default: return nvcomp_rANS;
  }
}

nvcompDecompressBackend_t to_nvcomp_decompress_backend(const std::string& backend_str) {
  const std::string s = lower_ascii(backend_str);
  if (s.empty() || s == "default" || s == "cuda" || s == "gpu") {
    return NVCOMP_DECOMPRESS_BACKEND_DEFAULT;
  }
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
  if (s == "hw" || s == "hardware" || s == "de") return NVCOMP_DECOMPRESS_BACKEND_HARDWARE;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_CPU
  if (s == "cpu") return NVCOMP_DECOMPRESS_BACKEND_CPU;
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HYBRID
  if (s == "hybrid") return NVCOMP_DECOMPRESS_BACKEND_HYBRID;
#endif
  throw_invalid(
      "unsupported decompress_backend string: " + backend_str +
      " (expected default/cuda/gpu"
#ifdef NVCOMP_DECOMPRESS_BACKEND_HARDWARE
      ", hardware/hw/de"
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_CPU
      ", cpu"
#endif
#ifdef NVCOMP_DECOMPRESS_BACKEND_HYBRID
      ", hybrid"
#endif
      ")");
}

bool high_level_batched_bitstream_supported(const BatchedCodecOptions& opts) {
  return opts.codec_opts.bitstream_mode == BitstreamKind::NVCOMP_NATIVE;
}

BatchedCodecBackend resolve_batched_codec_backend_checked(const BatchedCodecOptions& opts) {
  if (opts.backend == BatchedCodecBackend::HIGH_LEVEL &&
      !high_level_batched_bitstream_supported(opts)) {
    throw_invalid("HIGH_LEVEL batched codec backend requires bitstream_mode=NVCOMP_NATIVE");
  }
  return opts.backend;
}

bool low_level_manager_session_needed(const BatchedCodecOptions& opts) {
  // LOW_LEVEL sessions own reusable device descriptors/workspaces and host
  // pinned staging buffers. Keep them tied to workspace_reuse so callers that
  // opt out do not retain pinned host memory beyond a single batch operation.
  return opts.workspace_reuse != 0 &&
         resolve_batched_codec_backend_checked(opts) ==
             BatchedCodecBackend::LOW_LEVEL;
}

} // namespace tensor_cucomp::nvcomp_codec
