#include "nvcomp_codec/common/batched_options.h"

#include "nvcomp_codec/common/batched_error.h"

#include <cctype>

namespace bftc::nvcomp_codec {

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

nvcompType_t to_nvcomp_type(DataType t) {
  switch (t) {
    case DataType::CHAR: return NVCOMP_TYPE_CHAR;
    case DataType::UCHAR: return NVCOMP_TYPE_UCHAR;
    case DataType::SHORT: return NVCOMP_TYPE_SHORT;
    case DataType::USHORT: return NVCOMP_TYPE_USHORT;
    case DataType::INT: return NVCOMP_TYPE_INT;
    case DataType::UINT: return NVCOMP_TYPE_UINT;
    case DataType::LONGLONG: return NVCOMP_TYPE_LONGLONG;
    case DataType::ULONGLONG: return NVCOMP_TYPE_ULONGLONG;
    case DataType::FLOAT16: return NVCOMP_TYPE_FLOAT16;
    case DataType::FLOAT8_E4M3: return NVCOMP_TYPE_FLOAT8_E4M3;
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
  if (s.empty() || s == "default") {
    return NVCOMP_DECOMPRESS_BACKEND_DEFAULT;
  }
  if (s == "cuda" || s == "gpu") {
    return NVCOMP_DECOMPRESS_BACKEND_CUDA;
  }
  if (s == "hw" || s == "hardware" || s == "de") return NVCOMP_DECOMPRESS_BACKEND_HARDWARE;
  throw_invalid(
      "unsupported decompress_backend string: " + backend_str +
      " (expected default/cuda/gpu or hardware/hw/de)");
}



BatchedCodecBackend resolve_batched_codec_backend_checked(const BatchedCodecOptions& opts) {
  if (opts.backend != BatchedCodecBackend::LOW_LEVEL)
    throw_invalid("unsupported codec backend (retired backend values are not accepted)");
  if (opts.codec_opts.bitstream_mode != BitstreamKind::NVCOMP_NATIVE)
    throw_invalid("LOW_LEVEL requires bitstream_mode=NVCOMP_NATIVE");
  if (opts.codec_opts.checksum_mode != ChecksumPolicy::NO_CHECKSUM)
    throw_invalid("LOW_LEVEL does not support checksum computation/verification");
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

} // namespace bftc::nvcomp_codec
