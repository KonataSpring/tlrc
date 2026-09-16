#pragma once

#include "bftc/bftc.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bftc::top::package {

std::vector<std::uint8_t> serialize_compression_package_meta_binary_impl(
    const CompressionPackageMeta& meta);

CompressionPackageMeta deserialize_compression_package_meta_binary_impl(
    const void* data,
    std::size_t size);

} // namespace bftc::top::package
