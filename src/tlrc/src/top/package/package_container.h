#pragma once

#include "tlrc/tlrc.h"
#include "top/package/container_format.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tlrc::top::package {

struct SerializedPackageContainerPrefix {
  PackageContainerHeader header;
  std::size_t total_bytes = 0;
  std::vector<std::uint8_t> bytes;
};

SerializedPackageContainerPrefix serialize_package_container_prefix_impl(
    const TlrPackageMeta& meta);

std::size_t validate_package_container_layout_impl(
    const PackageContainerHeader& header,
    std::size_t available_container_bytes,
    bool require_exact_size);

TlrPackageContainerInfo inspect_package_container_metadata_impl(
    const PackageContainerHeader& header,
    const void* meta_data,
    std::size_t meta_bytes,
    std::size_t total_bytes);

TlrPackageContainerInfo inspect_package_container_impl(
    const void* host_data,
    std::size_t available_bytes,
    bool require_exact_size);

std::size_t package_container_declared_size_impl(
    const void* host_data,
    std::size_t available_bytes,
    bool require_exact_size);

} // namespace tlrc::top::package
