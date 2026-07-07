#include "tensor_nvcomp_runtime_info.h"

#include <sstream>
#include <string>

namespace tensor_nvcomp {
namespace {
std::string codec_execution_kind_to_string_local(CodecExecutionKind k) {
  switch (k) {
    case CodecExecutionKind::SINGLE_BUFFER: return "single_buffer";
    case CodecExecutionKind::BATCHED: return "batched";
    default: return "unknown";
  }
}


std::string escape_json(const std::string& s) {
  std::ostringstream oss;
  for (char c : s) {
    switch (c) {
      case '\"': oss << "\\\""; break;
      case '\\': oss << "\\\\"; break;
      case '\b': oss << "\\b"; break;
      case '\f': oss << "\\f"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        oss << c;
        break;
    }
  }
  return oss.str();
}

} // namespace

std::string codec_runtime_info_to_json(const CodecRuntimeInfo& info) {
  std::ostringstream oss;
  oss << "{";
  oss << "\"algorithm\":\"" << escape_json(codec_algorithm_to_string(info.algorithm)) << "\",";
  oss << "\"execution_kind\":\""
      << escape_json(codec_execution_kind_to_string_local(info.execution_kind)) << "\",";
  oss << "\"requested_batched_backend\":\""
      << escape_json(batched_codec_backend_to_string(info.requested_batched_backend)) << "\",";
  oss << "\"effective_batched_backend\":\""
      << escape_json(batched_codec_backend_to_string(info.effective_batched_backend)) << "\",";
  oss << "\"bitstream_mode\":\""
      << escape_json(bitstream_kind_to_string(info.bitstream_mode)) << "\",";
  oss << "\"decompress_backend\":\""
      << escape_json(info.decompress_backend) << "\",";
  oss << "\"used_batched_codec\":" << info.used_batched_codec << ",";
  oss << "\"note\":\"" << escape_json(info.note) << "\"";
  oss << "}";
  return oss.str();
}

CodecRuntimeInfo make_codec_runtime_info_for_serial(
    const CodecOptions& opts,
    BatchedCodecBackend requested_backend) {
  const bool uses_low_level_batched_api =
      requested_backend == BatchedCodecBackend::LOW_LEVEL;
  CodecRuntimeInfo info = make_default_codec_runtime_info(
      opts,
      uses_low_level_batched_api ? CodecExecutionKind::BATCHED
                                 : CodecExecutionKind::SINGLE_BUFFER,
      requested_backend);
  info.effective_batched_backend = requested_backend;
  info.used_batched_codec = uses_low_level_batched_api ? 1 : 0;
  info.note = uses_low_level_batched_api
      ? "sequential path uses nvCOMP low-level batched API one tensor at a time"
      : "sequential path uses nvCOMP high-level single-buffer codec primitives";
  return info;
}

CodecRuntimeInfo make_codec_runtime_info_for_batched(
    const CodecOptions& opts,
    BatchedCodecBackend requested_backend,
    BatchedCodecBackend effective_backend) {
  CodecRuntimeInfo info = make_default_codec_runtime_info(
      opts, CodecExecutionKind::BATCHED, requested_backend);
  info.effective_batched_backend = effective_backend;
  info.used_batched_codec = 1;

  switch (effective_backend) {
    case BatchedCodecBackend::HIGH_LEVEL:
      info.note = "batched adapter used nvCOMP high-level manager batched path";
      break;
    case BatchedCodecBackend::LOW_LEVEL:
      info.note = "batched adapter used nvCOMP low-level batched API";
      break;
    default:
      info.note = "batched adapter backend is unknown";
      break;
  }

  return info;
}

} // namespace tensor_nvcomp

