#include "top/package/package_container.h"

#include "common/common_internal.h"
#include "top/package/meta_binary.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace tensor_cucomp::top::package {

namespace {

std::size_t validate_container_layout(
    const PackageContainerHeader& header,
    std::size_t available_container_bytes,
    bool require_exact_size) {
  if (header.meta_offset != kPackageContainerHeaderBytes) {
    common::throw_invalid(
        "package container metadata must begin immediately after the header");
  }
  const std::size_t expected_exp_offset = common::checked_add(
      header.meta_offset,
      header.meta_bytes,
      "package container canonical EXP offset");
  const std::size_t expected_sm_offset = common::checked_add(
      expected_exp_offset,
      header.exp_bytes,
      "package container canonical SM offset");
  const std::size_t total_bytes = common::checked_add(
      expected_sm_offset,
      header.sm_bytes,
      "package container canonical total bytes");
  if (header.exp_offset != expected_exp_offset ||
      header.sm_offset != expected_sm_offset) {
    common::throw_invalid(
        "package container sections must be contiguous and ordered");
  }
  if (total_bytes > available_container_bytes) {
    common::throw_invalid(
        "package container declares " + std::to_string(total_bytes) +
        " bytes but backing storage has only " +
        std::to_string(available_container_bytes));
  }
  if (require_exact_size && total_bytes != available_container_bytes) {
    common::throw_invalid(
        "package container sections must cover the backing storage exactly");
  }

  validate_container_range(
      header.meta_offset,
      header.meta_bytes,
      total_bytes,
      "package container metadata range");
  validate_container_range(
      header.exp_offset,
      header.exp_bytes,
      total_bytes,
      "package container EXP range");
  validate_container_range(
      header.sm_offset,
      header.sm_bytes,
      total_bytes,
      "package container SM range");
  return total_bytes;
}

CompressionPackageContainerInfo validate_and_build_container_info(
    const PackageContainerHeader& header,
    CompressionPackageMeta meta,
    std::size_t total_bytes) {
  if (meta.exp_payload_bytes != header.exp_bytes) {
    common::throw_invalid(
        "package container EXP payload size does not match metadata: container=" +
        std::to_string(header.exp_bytes) +
        " meta=" + std::to_string(meta.exp_payload_bytes));
  }
  if (meta.sm_payload_bytes != header.sm_bytes) {
    common::throw_invalid(
        "package container SM payload size does not match metadata: container=" +
        std::to_string(header.sm_bytes) +
        " meta=" + std::to_string(meta.sm_payload_bytes));
  }

  CompressionPackageContainerInfo info;
  info.meta = std::move(meta);
  info.meta_offset = header.meta_offset;
  info.meta_bytes = header.meta_bytes;
  info.exp_offset = header.exp_offset;
  info.exp_bytes = header.exp_bytes;
  info.sm_offset = header.sm_offset;
  info.sm_bytes = header.sm_bytes;
  info.total_bytes = total_bytes;
  return info;
}

CompressionPackageContainerInfo inspect_validated_container_metadata(
    const PackageContainerHeader& header,
    const void* meta_data,
    std::size_t meta_bytes,
    std::size_t total_bytes) {
  if (meta_bytes != header.meta_bytes) {
    common::throw_invalid(
        "package container metadata byte count does not match its header");
  }
  if (meta_bytes == 0) {
    common::throw_invalid("package container metadata must not be empty");
  }
  if (meta_data == nullptr) {
    common::throw_invalid(
        "package container metadata data must not be null when non-empty");
  }
  auto meta = deserialize_compression_package_meta_binary_impl(meta_data, meta_bytes);
  return validate_and_build_container_info(
      header,
      std::move(meta),
      total_bytes);
}

} // namespace

std::size_t validate_package_container_layout_impl(
    const PackageContainerHeader& header,
    std::size_t available_container_bytes,
    bool require_exact_size) {
  return validate_container_layout(
      header,
      available_container_bytes,
      require_exact_size);
}

CompressionPackageContainerInfo inspect_package_container_metadata_impl(
    const PackageContainerHeader& header,
    const void* meta_data,
    std::size_t meta_bytes,
    std::size_t total_bytes) {
  return inspect_validated_container_metadata(
      header,
      meta_data,
      meta_bytes,
      total_bytes);
}

SerializedPackageContainerPrefix serialize_package_container_prefix_impl(
    const CompressionPackageMeta& meta) {
  auto meta_bytes = serialize_compression_package_meta_binary_impl(meta);

  PackageContainerHeader header;
  header.meta_offset = kPackageContainerHeaderBytes;
  header.meta_bytes = meta_bytes.size();
  header.exp_offset = common::checked_add(
      header.meta_offset,
      header.meta_bytes,
      "package container EXP offset");
  header.exp_bytes = meta.exp_payload_bytes;
  header.sm_offset = common::checked_add(
      header.exp_offset,
      header.exp_bytes,
      "package container SM offset");
  header.sm_bytes = meta.sm_payload_bytes;
  const std::size_t total_bytes = common::checked_add(
      header.sm_offset,
      header.sm_bytes,
      "package container total bytes");

  auto header_bytes = make_package_container_header(header);
  std::vector<std::uint8_t> prefix(header.exp_offset);
  std::memcpy(prefix.data(), header_bytes.data(), header_bytes.size());
  if (!meta_bytes.empty()) {
    std::memcpy(
        prefix.data() + header.meta_offset,
        meta_bytes.data(),
        meta_bytes.size());
  }

  SerializedPackageContainerPrefix result;
  result.header = header;
  result.total_bytes = total_bytes;
  result.bytes = std::move(prefix);
  return result;
}

CompressionPackageContainerInfo inspect_package_container_impl(
    const void* host_data,
    std::size_t available_bytes,
    bool require_exact_size) {
  const auto header = parse_package_container_header(host_data, available_bytes);
  const std::size_t total_bytes = validate_package_container_layout_impl(
      header,
      available_bytes,
      require_exact_size);
  const auto* bytes = static_cast<const std::uint8_t*>(host_data);
  return inspect_package_container_metadata_impl(
      header,
      bytes + header.meta_offset,
      header.meta_bytes,
      total_bytes);
}

std::size_t package_container_declared_size_impl(
    const void* host_data,
    std::size_t available_bytes,
    bool require_exact_size) {
  const auto header = parse_package_container_header(host_data, available_bytes);
  return validate_package_container_layout_impl(
      header,
      available_bytes,
      require_exact_size);
}

} // namespace tensor_cucomp::top::package

namespace tensor_cucomp {

std::vector<std::uint8_t> serialize_compression_package_container_prefix(
    const CompressionPackageMeta& meta) {
  return top::package::serialize_package_container_prefix_impl(meta).bytes;
}

std::size_t compression_package_container_declared_size(
    const void* host_data,
    std::size_t available_bytes) {
  return top::package::package_container_declared_size_impl(
      host_data,
      available_bytes,
      false);
}

CompressionPackageContainerInfo inspect_compression_package_container(
    const void* host_data,
    std::size_t available_bytes) {
  return top::package::inspect_package_container_impl(
      host_data,
      available_bytes,
      false);
}

} // namespace tensor_cucomp
