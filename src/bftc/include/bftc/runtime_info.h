#pragma once

#include "bftc/nvcomp_codec.h"

#include <cstdint>
#include <string>

namespace bftc {

enum class CodecExecutionKind {
  SINGLE_BUFFER = 0,
  BATCHED = 1
};

struct CodecRuntimeInfo {
  CodecAlgorithm algorithm = CodecAlgorithm::ANS;
  CodecExecutionKind execution_kind = CodecExecutionKind::SINGLE_BUFFER;

  BatchedCodecBackend requested_batched_backend = BatchedCodecBackend::LOW_LEVEL;
  BatchedCodecBackend effective_batched_backend = BatchedCodecBackend::LOW_LEVEL;

  BitstreamKind bitstream_mode = BitstreamKind::NVCOMP_NATIVE;
  std::string decompress_backend = "default";

  int used_batched_codec = 0;
  // Loaded library properties, not the compiler/toolkit version. Zero for NONE.
  std::uint32_t nvcomp_version = 0;
  std::uint32_t nvcomp_cudart_version = 0;

  std::string note;
};

inline CodecRuntimeInfo make_default_codec_runtime_info(
    const CodecOptions& opts,
    CodecExecutionKind execution_kind,
    BatchedCodecBackend requested_backend) {
  CodecRuntimeInfo info;
  info.algorithm = opts.algorithm;
  info.execution_kind = execution_kind;
  info.requested_batched_backend = requested_backend;
  info.effective_batched_backend = requested_backend;
  info.bitstream_mode = opts.bitstream_mode;
  info.decompress_backend = opts.decompress_backend;
  info.used_batched_codec = (execution_kind == CodecExecutionKind::BATCHED) ? 1 : 0;
  return info;
}

CodecRuntimeInfo make_codec_runtime_info_for_serial(
    const CodecOptions& opts,
    BatchedCodecBackend requested_backend = BatchedCodecBackend::LOW_LEVEL);
CodecRuntimeInfo make_codec_runtime_info_for_batched(
    const CodecOptions& opts,
    BatchedCodecBackend requested_backend,
    BatchedCodecBackend effective_backend);

std::string codec_runtime_info_to_json(const CodecRuntimeInfo& info);

} // namespace bftc

