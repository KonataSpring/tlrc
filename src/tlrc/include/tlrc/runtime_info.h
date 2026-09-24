#pragma once

#include "tlrc/nvcomp_codec.h"

#include <cstdint>
#include <string>

namespace tlrc {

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

} // namespace tlrc
