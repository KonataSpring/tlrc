#pragma once

#include "bftc/bftc.h"
#include "common/enum_domain.h"
#include <array>

namespace bftc::top {

inline constexpr std::pair<const char*, CompressionMode> kCompressionModes[] = {
    {"NONE", CompressionMode::NONE}, {"EXP", CompressionMode::EXP},
    {"SM", CompressionMode::SM}, {"BOTH", CompressionMode::BOTH},
    {"DIRECT", CompressionMode::DIRECT}};
inline constexpr std::pair<const char*, ExecutionMode> kExecutionModes[] = {
    {"SEQUENTIAL", ExecutionMode::SEQUENTIAL}, {"MULTI_STREAM", ExecutionMode::MULTI_STREAM}};
inline constexpr std::array<std::size_t, 4> kInputStagingWindowBytes = {
    64ull << 20, 128ull << 20, 256ull << 20, 512ull << 20};

}  // namespace bftc::top
