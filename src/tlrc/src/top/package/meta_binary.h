#pragma once

#include "tlrc/tlrc.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tlrc::top::package {

std::vector<std::uint8_t> serialize_tlr_package_meta_binary_impl(
    const TlrPackageMeta& meta);

TlrPackageMeta deserialize_tlr_package_meta_binary_impl(
    const void* data,
    std::size_t size);

} // namespace tlrc::top::package
