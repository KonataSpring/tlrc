#pragma once

#include "common/common_internal.h"
#include "common/memory.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

namespace tensor_cucomp::top::package {

constexpr std::uint8_t kPackageContainerMagic[8] = {
    'T', 'C', 'C', 'P', 'K', 'G', '0', '1'};
constexpr std::uint32_t kPackageContainerVersion = 1;
constexpr std::uint32_t kPackageContainerHeaderBytes = 64;

struct PackageContainerHeader {
  std::size_t meta_offset = 0;
  std::size_t meta_bytes = 0;
  std::size_t exp_offset = 0;
  std::size_t exp_bytes = 0;
  std::size_t sm_offset = 0;
  std::size_t sm_bytes = 0;
};

inline std::uint32_t read_le_u32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

inline std::uint64_t read_le_u64(const std::uint8_t* p) {
  std::uint64_t value = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    value |= static_cast<std::uint64_t>(*p++) << shift;
  }
  return value;
}

inline void write_le_u32(std::uint8_t* p, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    *p++ = static_cast<std::uint8_t>((value >> shift) & 0xffu);
  }
}

inline void write_le_u64(std::uint8_t* p, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    *p++ = static_cast<std::uint8_t>((value >> shift) & 0xffu);
  }
}

inline std::size_t u64_to_size_checked(std::uint64_t value, const char* field) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    common::throw_invalid(std::string(field) + " exceeds size_t range");
  }
  return static_cast<std::size_t>(value);
}

inline PackageContainerHeader parse_package_container_header(
    const void* data,
    std::size_t bytes) {
  if (data == nullptr) {
    common::throw_invalid("package container header data must not be null");
  }
  if (bytes < kPackageContainerHeaderBytes) {
    common::throw_invalid("package container is smaller than its fixed header");
  }
  const auto* raw = static_cast<const std::uint8_t*>(data);
  if (std::memcmp(raw, kPackageContainerMagic, sizeof(kPackageContainerMagic)) != 0) {
    common::throw_invalid("package container magic does not match tensor_cucomp format");
  }
  const std::uint32_t version = read_le_u32(raw + 8);
  const std::uint32_t header_bytes = read_le_u32(raw + 12);
  if (version != kPackageContainerVersion) {
    common::throw_invalid("package container version is unsupported");
  }
  if (header_bytes != kPackageContainerHeaderBytes) {
    common::throw_invalid("package container header size is unsupported");
  }

  PackageContainerHeader header;
  header.meta_offset = u64_to_size_checked(read_le_u64(raw + 16), "container meta offset");
  header.meta_bytes = u64_to_size_checked(read_le_u64(raw + 24), "container meta bytes");
  header.exp_offset = u64_to_size_checked(read_le_u64(raw + 32), "container EXP offset");
  header.exp_bytes = u64_to_size_checked(read_le_u64(raw + 40), "container EXP bytes");
  header.sm_offset = u64_to_size_checked(read_le_u64(raw + 48), "container SM offset");
  header.sm_bytes = u64_to_size_checked(read_le_u64(raw + 56), "container SM bytes");
  return header;
}

inline std::size_t checked_file_size(const std::filesystem::path& path) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  if (ec) {
    common::throw_runtime(
        "failed to stat package file " + path.string() + ": " + ec.message());
  }
  if (size > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
    common::throw_invalid("package file is too large for this platform: " + path.string());
  }
  return static_cast<std::size_t>(size);
}

inline void validate_container_range(
    std::size_t offset,
    std::size_t bytes,
    std::size_t container_bytes,
    const char* field) {
  common::validate_range_within(offset, bytes, container_bytes, field);
}

inline PackageContainerHeader read_package_container_header(
    const std::filesystem::path& path,
    double& elapsed_ms,
    bool collect_io_metrics = true) {
  const auto start = collect_io_metrics
                         ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    common::throw_runtime("failed to open package container for read: " + path.string());
  }

  std::uint8_t raw[kPackageContainerHeaderBytes]{};
  input.read(
      reinterpret_cast<char*>(raw),
      static_cast<std::streamsize>(sizeof(raw)));
  if (!input || input.gcount() != static_cast<std::streamsize>(sizeof(raw))) {
    common::throw_runtime("short read while reading package container header: " + path.string());
  }
  if (collect_io_metrics) {
    elapsed_ms += common::wall_elapsed_ms(start, std::chrono::steady_clock::now());
  }

  return parse_package_container_header(raw, sizeof(raw));
}

inline std::vector<std::uint8_t> make_package_container_header(
    const PackageContainerHeader& header) {
  std::vector<std::uint8_t> raw(kPackageContainerHeaderBytes, 0);
  std::memcpy(raw.data(), kPackageContainerMagic, sizeof(kPackageContainerMagic));
  write_le_u32(raw.data() + 8, kPackageContainerVersion);
  write_le_u32(raw.data() + 12, kPackageContainerHeaderBytes);
  write_le_u64(raw.data() + 16, static_cast<std::uint64_t>(header.meta_offset));
  write_le_u64(raw.data() + 24, static_cast<std::uint64_t>(header.meta_bytes));
  write_le_u64(raw.data() + 32, static_cast<std::uint64_t>(header.exp_offset));
  write_le_u64(raw.data() + 40, static_cast<std::uint64_t>(header.exp_bytes));
  write_le_u64(raw.data() + 48, static_cast<std::uint64_t>(header.sm_offset));
  write_le_u64(raw.data() + 56, static_cast<std::uint64_t>(header.sm_bytes));
  return raw;
}

inline std::vector<char> read_file_range(
    const std::filesystem::path& path,
    std::size_t offset,
    std::size_t bytes,
    double& elapsed_ms,
    bool collect_io_metrics = true) {
  const auto start = collect_io_metrics
                         ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
  std::vector<char> out(bytes);
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    common::throw_runtime("failed to open package file for read: " + path.string());
  }
  if (offset > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max())) {
    common::throw_invalid("package file offset is too large for std::ifstream::seekg");
  }
  input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  if (!input) {
    common::throw_runtime("failed to seek package file: " + path.string());
  }
  if (bytes != 0) {
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
      common::throw_invalid("package file range is too large to read: " + path.string());
    }
    input.read(out.data(), static_cast<std::streamsize>(bytes));
    if (!input || input.gcount() != static_cast<std::streamsize>(bytes)) {
      common::throw_runtime("short read while reading package file range: " + path.string());
    }
  }
  if (collect_io_metrics) {
    elapsed_ms += common::wall_elapsed_ms(start, std::chrono::steady_clock::now());
  }
  return out;
}

} // namespace tensor_cucomp::top::package
