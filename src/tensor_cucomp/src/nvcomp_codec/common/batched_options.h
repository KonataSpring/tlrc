#pragma once

#include "nvcomp_codec/common/batched_internal.h"

#include <string>

#include <nvcomp.h>
#include <nvcomp/ans.h>

namespace tensor_cucomp::nvcomp_codec {

std::string lower_ascii(std::string s);
nvcompType_t to_nvcomp_type(DataType t);
nvcompANSType_t to_nvcomp_ans_type(ANSCompressionType t);
nvcompDecompressBackend_t to_nvcomp_decompress_backend(const std::string& backend_str);
bool high_level_batched_bitstream_supported(const BatchedCodecOptions& opts);
bool low_level_manager_session_needed(const BatchedCodecOptions& opts);
BatchedCodecBackend resolve_batched_codec_backend_checked(const BatchedCodecOptions& opts);

} // namespace tensor_cucomp::nvcomp_codec
