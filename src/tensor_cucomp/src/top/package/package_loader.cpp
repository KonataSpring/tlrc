#include "tensor_cucomp.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "top/execution/execution_internal.h"
#include "top/package/container_format.h"
#include "top/package/loader_options.h"
#include "top/package/meta_binary.h"
#include "top/package/validation.h"
#include "top/tensor_view_ops.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tensor_cucomp {

namespace top::package {

namespace {

// Use the shared common::ScopedDevice from common/cuda_utils.h.

class StreamGuard {
 public:
  explicit StreamGuard(const PackageLoadOptions& opts) {
    init(opts.external_stream, opts.use_default_stream);
  }

  explicit StreamGuard(const PackageSaveOptions& opts) {
    init(opts.external_stream, opts.use_default_stream);
  }

  ~StreamGuard() {
    if (owned_ && stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  cudaStream_t get() const { return stream_; }

 private:
  void init(cudaStream_t external_stream, int use_default_stream) {
    if (external_stream != nullptr) {
      stream_ = external_stream;
      return;
    }
    if (use_default_stream != 0) {
      stream_ = nullptr;
      return;
    }
    common::check_cuda(
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags failed in package loader");
    owned_ = true;
  }

  cudaStream_t stream_ = nullptr;
  bool owned_ = false;
};

#if defined(_WIN32)
struct MappedFile {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  HANDLE mapping = nullptr;

  ~MappedFile() {
    if (ptr != nullptr) {
      UnmapViewOfFile(ptr);
    }
    if (mapping != nullptr) {
      CloseHandle(mapping);
    }
  }
};

std::shared_ptr<MappedFile> map_file_private(
    const std::filesystem::path& path,
    std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }

  HANDLE file = CreateFileW(
      path.wstring().c_str(),
      GENERIC_READ,
      FILE_SHARE_READ,
      nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL,
      nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    common::throw_runtime(
        "CreateFileW failed for package payload " + path.string() +
        ": error=" + std::to_string(GetLastError()));
  }

  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_WRITECOPY, 0, 0, nullptr);
  const DWORD mapping_error = GetLastError();
  CloseHandle(file);
  if (mapping == nullptr) {
    common::throw_runtime(
        "CreateFileMappingW failed for package payload " + path.string() +
        ": error=" + std::to_string(mapping_error));
  }

  void* view = MapViewOfFile(mapping, FILE_MAP_COPY, 0, 0, 0);
  if (view == nullptr) {
    const DWORD view_error = GetLastError();
    CloseHandle(mapping);
    common::throw_runtime(
        "MapViewOfFile failed for package payload " + path.string() +
        ": error=" + std::to_string(view_error));
  }

  auto out = std::make_shared<MappedFile>();
  out->ptr = view;
  out->bytes = bytes;
  out->mapping = mapping;
  return out;
}
#else
struct MappedFile {
  void* ptr = nullptr;
  std::size_t bytes = 0;

  ~MappedFile() {
    if (ptr != nullptr && bytes != 0) {
      munmap(ptr, bytes);
    }
  }
};

std::shared_ptr<MappedFile> map_file_private(
    const std::filesystem::path& path,
    std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }

  const std::string native_path = path.string();
  const int fd = open(native_path.c_str(), O_RDONLY);
  if (fd < 0) {
    common::throw_runtime(
        "open failed for package payload " + native_path +
        ": " + std::strerror(errno));
  }

  void* view = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  const int saved_errno = errno;
  close(fd);
  if (view == MAP_FAILED) {
    common::throw_runtime(
        "mmap failed for package payload " + native_path +
        ": " + std::strerror(saved_errno));
  }

  auto out = std::make_shared<MappedFile>();
  out->ptr = view;
  out->bytes = bytes;
  return out;
}
#endif

OwnedBuffer make_mmap_view_buffer(
    const std::shared_ptr<MappedFile>& mapping,
    std::size_t offset,
    std::size_t bytes) {
  OwnedBuffer out;
  out.bytes = bytes;
  out.location = MemoryLocation::HOST;
  out.ownership = BufferOwnership::EXTERNAL;
  out.host_pinned = 0;
  if (bytes != 0) {
    if (!mapping || mapping->ptr == nullptr) {
      common::throw_invalid("package container mmap view requires a non-empty mapping");
    }
    common::validate_range_within(offset, bytes, mapping->bytes, "package container mmap view");
    out.ptr = static_cast<std::uint8_t*>(mapping->ptr) + offset;
    out.owner = mapping;
  }
  return out;
}

struct PackageLoadStagingSlot {
  OwnedBuffer buffer;
  cudaEvent_t copy_start = nullptr;
  cudaEvent_t copy_done = nullptr;
  bool pending = false;
};

struct PackageLoadStagingSlots {
  PackageLoadStagingSlot slots[2];
  std::size_t count = 0;
};

void destroy_event_noexcept(cudaEvent_t& event) {
  if (event != nullptr) {
    if (cudaEventDestroy(event) != cudaSuccess) {
      cudaGetLastError();
    }
    event = nullptr;
  }
}

void free_staging_slots(
    PackageLoadStagingSlots& staging,
    double* staging_free_ms = nullptr,
    double* event_destroy_ms = nullptr) {
  for (std::size_t i = 0; i < staging.count; ++i) {
    staging.slots[i].pending = false;
    const auto free_start = staging_free_ms != nullptr
                                ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
    free_owned_buffer(staging.slots[i].buffer);
    if (staging_free_ms != nullptr) {
      *staging_free_ms += common::wall_elapsed_ms(
          free_start, std::chrono::steady_clock::now());
    }
    const auto destroy_start = event_destroy_ms != nullptr
                                   ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    destroy_event_noexcept(staging.slots[i].copy_start);
    destroy_event_noexcept(staging.slots[i].copy_done);
    if (event_destroy_ms != nullptr) {
      *event_destroy_ms += common::wall_elapsed_ms(
          destroy_start, std::chrono::steady_clock::now());
    }
  }
  staging.count = 0;
}

class PackageLoadStagingOwner {
 public:
  PackageLoadStagingOwner() = default;
  ~PackageLoadStagingOwner() { reset_noexcept(); }

  PackageLoadStagingOwner(const PackageLoadStagingOwner&) = delete;
  PackageLoadStagingOwner& operator=(const PackageLoadStagingOwner&) = delete;

  PackageLoadStagingSlots& get() { return staging_; }

  void reset(
      double* staging_free_ms = nullptr,
      double* event_destroy_ms = nullptr) {
    free_staging_slots(staging_, staging_free_ms, event_destroy_ms);
  }

  void reset_noexcept() noexcept {
    try {
      free_staging_slots(staging_);
    } catch (...) {
    }
  }

 private:
  PackageLoadStagingSlots staging_;
};

void initialize_staging_slots(
    PackageLoadStagingSlots& staging,
    std::size_t slot_count,
    std::size_t staging_bytes,
    bool pinned,
    bool collect_io_metrics,
    double& staging_alloc_ms,
    double& event_create_ms) {
  if (slot_count > 2) {
    common::throw_invalid("package loader supports at most two staging slots");
  }
  if (slot_count != 0 && staging_bytes == 0) {
    common::throw_invalid("package loader staging slot count requires non-zero bytes");
  }

  try {
    staging.count = slot_count;
    for (std::size_t i = 0; i < staging.count; ++i) {
      const auto alloc_start = collect_io_metrics
                                   ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
      staging.slots[i].buffer = common::allocate_host_buffer(staging_bytes, pinned);
      if (collect_io_metrics) {
        staging_alloc_ms += common::wall_elapsed_ms(
            alloc_start, std::chrono::steady_clock::now());
      }
      const auto create_start = collect_io_metrics
                                    ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
      const unsigned int event_flags =
          collect_io_metrics ? cudaEventDefault : cudaEventDisableTiming;
      common::check_cuda(
          cudaEventCreateWithFlags(&staging.slots[i].copy_start, event_flags),
          "cudaEventCreateWithFlags failed for package loader copy start event");
      common::check_cuda(
          cudaEventCreateWithFlags(&staging.slots[i].copy_done, event_flags),
          "cudaEventCreateWithFlags failed for package loader copy done event");
      if (collect_io_metrics) {
        event_create_ms += common::wall_elapsed_ms(
            create_start, std::chrono::steady_clock::now());
      }
    }
  } catch (...) {
    free_staging_slots(staging);
    throw;
  }
}

void finalize_pending_copy(
    PackageLoadStagingSlot& slot,
    bool collect_io_metrics,
    double& host_to_device_ms,
    double& payload_host_to_device_ms) {
  if (!slot.pending) {
    return;
  }

  common::check_cuda(
      cudaEventSynchronize(slot.copy_done),
      "cudaEventSynchronize failed while waiting for package payload H2D");
  if (collect_io_metrics) {
    float copy_ms = 0.0f;
    common::check_cuda(
        cudaEventElapsedTime(&copy_ms, slot.copy_start, slot.copy_done),
        "cudaEventElapsedTime failed for package payload H2D");
    host_to_device_ms += static_cast<double>(copy_ms);
    payload_host_to_device_ms += static_cast<double>(copy_ms);
  }
  slot.pending = false;
}

void finalize_all_pending_copies(
    PackageLoadStagingSlots& staging,
    bool collect_io_metrics,
    double& host_to_device_ms,
    double& payload_host_to_device_ms) {
  for (std::size_t i = 0; i < staging.count; ++i) {
    finalize_pending_copy(
        staging.slots[i],
        collect_io_metrics,
        host_to_device_ms,
        payload_host_to_device_ms);
  }
}

void synchronize_stream_noexcept(cudaStream_t stream) {
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaGetLastError();
  }
}

void load_payload_to_device(
    const std::filesystem::path& path,
    std::size_t file_offset,
    OwnedBuffer& dst,
    PackageLoadStagingSlots& staging,
    std::size_t staging_chunk_bytes,
    cudaStream_t stream,
    double& payload_read_ms,
    double& payload_specific_read_ms,
    double& host_to_device_ms,
    double& payload_specific_host_to_device_ms,
    double& payload_open_ms,
    std::size_t& payload_chunk_count,
    std::size_t& payload_specific_chunk_count,
    bool collect_io_metrics) {
  if (dst.bytes == 0) {
    return;
  }
  if (staging.count == 0) {
    common::throw_invalid("package loader staging buffer is empty for non-empty payload");
  }

  const auto open_start = collect_io_metrics
                              ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
  std::ifstream input(path, std::ios::binary);
  if (collect_io_metrics) {
    payload_open_ms += common::wall_elapsed_ms(
        open_start, std::chrono::steady_clock::now());
  }
  if (!input) {
    common::throw_runtime("failed to open package payload for read: " + path.string());
  }

  if (file_offset > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max())) {
    common::throw_invalid("package payload file offset is too large for std::ifstream::seekg");
  }
  input.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
  if (!input) {
    common::throw_runtime("failed to seek package payload: " + path.string());
  }

  std::size_t offset = 0;
  std::size_t chunk_index = 0;
  while (offset < dst.bytes) {
    const auto remaining = dst.bytes - offset;
    auto& slot = staging.slots[chunk_index % staging.count];
    finalize_pending_copy(
        slot,
        collect_io_metrics,
        host_to_device_ms,
        payload_specific_host_to_device_ms);

    const auto chunk =
        std::min({remaining, staging_chunk_bytes, slot.buffer.bytes});
    if (chunk == 0) {
      common::throw_invalid("PackageLoadOptions.staging_chunk_bytes must be > 0");
    }
    if (chunk > static_cast<std::size_t>(
                    std::numeric_limits<std::streamsize>::max())) {
      common::throw_invalid("package loader chunk is too large for std::ifstream::read");
    }

    const auto read_start = collect_io_metrics
                                ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
    input.read(
        static_cast<char*>(slot.buffer.ptr),
        static_cast<std::streamsize>(chunk));
    if (!input || input.gcount() != static_cast<std::streamsize>(chunk)) {
      common::throw_runtime("short read while reading package payload: " + path.string());
    }
    if (collect_io_metrics) {
      const double chunk_read_ms =
          common::wall_elapsed_ms(read_start, std::chrono::steady_clock::now());
      payload_read_ms += chunk_read_ms;
      payload_specific_read_ms += chunk_read_ms;
    }

    common::check_cuda(
        cudaEventRecord(slot.copy_start, stream),
        "cudaEventRecord failed for package payload H2D start");
    common::copy_buffer_to_device_async(
        static_cast<std::uint8_t*>(dst.ptr) + offset,
        slot.buffer.ptr,
        chunk,
        stream,
        "cudaMemcpyAsync failed while staging package payload to device");
    common::check_cuda(
        cudaEventRecord(slot.copy_done, stream),
        "cudaEventRecord failed for package payload H2D done");
    slot.pending = true;

    offset += chunk;
    ++chunk_index;
    ++payload_chunk_count;
    ++payload_specific_chunk_count;
  }

  finalize_all_pending_copies(
      staging,
      collect_io_metrics,
      host_to_device_ms,
      payload_specific_host_to_device_ms);
}

CompressionPackageMeta read_container_meta(
    const std::filesystem::path& path,
    const PackageContainerHeader& header,
    std::size_t file_bytes,
    double& meta_read_ms,
    std::size_t& meta_bytes,
    bool collect_io_metrics) {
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
  const std::size_t expected_file_bytes = common::checked_add(
      expected_sm_offset,
      header.sm_bytes,
      "package container canonical file bytes");
  if (header.exp_offset != expected_exp_offset ||
      header.sm_offset != expected_sm_offset ||
      file_bytes != expected_file_bytes) {
    common::throw_invalid(
        "package container sections must be contiguous, ordered, and cover the file exactly");
  }
  validate_container_range(
      header.meta_offset,
      header.meta_bytes,
      file_bytes,
      "package container metadata range");
  validate_container_range(
      header.exp_offset,
      header.exp_bytes,
      file_bytes,
      "package container EXP range");
  validate_container_range(
      header.sm_offset,
      header.sm_bytes,
      file_bytes,
      "package container SM range");

  auto bytes = read_file_range(
      path,
      header.meta_offset,
      header.meta_bytes,
      meta_read_ms,
      collect_io_metrics);
  meta_bytes = bytes.size();
  auto meta = deserialize_compression_package_meta_binary_impl(bytes.data(), bytes.size());
  validate_compression_package_meta(meta);
  if (meta.exp_payload_bytes != header.exp_bytes) {
    common::throw_invalid(
        "package container EXP payload size does not match metadata: file=" +
        std::to_string(header.exp_bytes) +
        " meta=" + std::to_string(meta.exp_payload_bytes));
  }
  if (meta.sm_payload_bytes != header.sm_bytes) {
    common::throw_invalid(
        "package container SM payload size does not match metadata: file=" +
        std::to_string(header.sm_bytes) +
        " meta=" + std::to_string(meta.sm_payload_bytes));
  }
  return meta;
}

void write_file_bytes(
    std::ofstream& output,
    const void* data,
    std::size_t bytes,
    double& elapsed_ms,
    bool collect_io_metrics) {
  if (bytes == 0) {
    return;
  }
  if (data == nullptr) {
    common::throw_invalid("package container write received null data with non-zero bytes");
  }

  const auto start = collect_io_metrics
                         ? std::chrono::steady_clock::now()
                         : std::chrono::steady_clock::time_point{};
  const auto* cursor = static_cast<const char*>(data);
  std::size_t remaining = bytes;
  while (remaining != 0) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining,
        static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()));
    output.write(cursor, static_cast<std::streamsize>(chunk));
    if (!output) {
      common::throw_runtime("failed while writing package container");
    }
    cursor += chunk;
    remaining -= chunk;
  }
  if (collect_io_metrics) {
    elapsed_ms += common::wall_elapsed_ms(start, std::chrono::steady_clock::now());
  }
}

void validate_package_payloads_for_save(
    const CompressionPackage& package,
    MemoryLocation& exp_location,
    MemoryLocation& sm_location,
    int gpu) {
  validate_compression_package_meta(package.meta);
  if (package.exp_payload.bytes != package.meta.exp_payload_bytes) {
    common::throw_invalid("package EXP payload size does not match metadata before save");
  }
  if (package.sm_payload.bytes != package.meta.sm_payload_bytes) {
    common::throw_invalid("package SM payload size does not match metadata before save");
  }
  exp_location = common::detect_memory_location(
      package.exp_payload.ptr,
      package.exp_payload.bytes,
      "package.exp_payload",
      gpu);
  sm_location = common::detect_memory_location(
      package.sm_payload.ptr,
      package.sm_payload.bytes,
      "package.sm_payload",
      gpu);
}

void write_host_payload(
    std::ofstream& output,
    const OwnedBuffer& payload,
    double& payload_write_ms,
    bool collect_io_metrics) {
  write_file_bytes(
      output,
      payload.ptr,
      payload.bytes,
      payload_write_ms,
      collect_io_metrics);
}

void write_device_payload(
    std::ofstream& output,
    const OwnedBuffer& payload,
    const PackageSaveOptions& opts,
    cudaStream_t stream,
    double& payload_write_ms,
    double& device_to_host_ms,
    std::size_t& payload_chunk_count,
    bool collect_io_metrics) {
  if (payload.bytes == 0) {
    return;
  }

  const std::size_t staging_bytes = std::min(opts.staging_chunk_bytes, payload.bytes);
  OwnedBufferOwner staging_owner(common::allocate_host_buffer(staging_bytes, true));
  const auto& staging = staging_owner.get();
  std::size_t offset = 0;
  while (offset < payload.bytes) {
    const std::size_t chunk = std::min(staging_bytes, payload.bytes - offset);
    const auto copy_start = collect_io_metrics
                                ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
    common::copy_buffer_to_host_async(
        staging.ptr,
        common::add_byte_offset(reinterpret_cast<const std::uint8_t*>(payload.ptr), offset),
        chunk,
        stream,
        "cudaMemcpyAsync D2H failed while saving package container");
    common::check_cuda(
        cudaStreamSynchronize(stream),
        "package container D2H save synchronization failed");
    if (collect_io_metrics) {
      device_to_host_ms += common::wall_elapsed_ms(
          copy_start, std::chrono::steady_clock::now());
    }

    write_file_bytes(
        output,
        staging.ptr,
        chunk,
        payload_write_ms,
        collect_io_metrics);
    offset += chunk;
    ++payload_chunk_count;
  }
}

PackageSaveResult save_package_container(
    const CompressionPackage& package,
    const std::filesystem::path& path,
    const PackageSaveOptions& opts) {
  const bool collect_io_metrics = opts.collect_io_metrics != 0;
  const auto total_start = collect_io_metrics
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  PackageSaveResult result;

  MemoryLocation exp_location = MemoryLocation::HOST;
  MemoryLocation sm_location = MemoryLocation::HOST;
  validate_package_payloads_for_save(package, exp_location, sm_location, opts.gpu);

  const auto meta_bytes = serialize_compression_package_meta_binary_impl(package.meta);
  result.meta_bytes = meta_bytes.size();
  result.exp_bytes = package.exp_payload.bytes;
  result.sm_bytes = package.sm_payload.bytes;

  PackageContainerHeader header;
  header.meta_offset = kPackageContainerHeaderBytes;
  header.meta_bytes = meta_bytes.size();
  header.exp_offset = common::checked_add(
      header.meta_offset,
      header.meta_bytes,
      "package container EXP offset");
  header.exp_bytes = result.exp_bytes;
  header.sm_offset = common::checked_add(
      header.exp_offset,
      header.exp_bytes,
      "package container SM offset");
  header.sm_bytes = result.sm_bytes;
  result.file_bytes = common::checked_add(
      header.sm_offset,
      header.sm_bytes,
      "package container file bytes");
  const auto header_bytes = make_package_container_header(header);

  const bool needs_cuda = exp_location == MemoryLocation::DEVICE ||
                          sm_location == MemoryLocation::DEVICE;
  common::ScopedDevice device_guard(needs_cuda ? opts.gpu : -1);
  std::unique_ptr<StreamGuard> stream_guard;
  if (needs_cuda) {
    stream_guard = std::make_unique<StreamGuard>(opts);
  }
  const cudaStream_t stream =
      stream_guard ? stream_guard->get() : static_cast<cudaStream_t>(nullptr);

  std::error_code remove_ec;
  try {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
      common::throw_runtime("failed to open package container for write: " + path.string());
    }

    write_file_bytes(
        output,
        header_bytes.data(),
        header_bytes.size(),
        result.meta_write_ms,
        collect_io_metrics);
    write_file_bytes(
        output,
        meta_bytes.data(),
        meta_bytes.size(),
        result.meta_write_ms,
        collect_io_metrics);

    if (exp_location == MemoryLocation::DEVICE) {
      write_device_payload(
          output,
          package.exp_payload,
          opts,
          stream,
          result.payload_write_ms,
          result.device_to_host_ms,
          result.payload_chunk_count,
          collect_io_metrics);
    } else {
      write_host_payload(
          output,
          package.exp_payload,
          result.payload_write_ms,
          collect_io_metrics);
    }

    if (sm_location == MemoryLocation::DEVICE) {
      write_device_payload(
          output,
          package.sm_payload,
          opts,
          stream,
          result.payload_write_ms,
          result.device_to_host_ms,
          result.payload_chunk_count,
          collect_io_metrics);
    } else {
      write_host_payload(
          output,
          package.sm_payload,
          result.payload_write_ms,
          collect_io_metrics);
    }

    output.close();
    if (!output) {
      common::throw_runtime("failed to finalize package container: " + path.string());
    }
  } catch (...) {
    std::filesystem::remove(path, remove_ec);
    throw;
  }

  if (collect_io_metrics) {
    result.total_wall_ms =
        common::wall_elapsed_ms(total_start, std::chrono::steady_clock::now());
  } else {
    clear_package_save_metrics(result);
  }
  return result;
}

PackageLoadResult load_host_mmap_container(
    const std::filesystem::path& path,
    const PackageLoadOptions& opts) {
  const bool collect_io_metrics = opts.collect_io_metrics != 0;
  const auto total_start = collect_io_metrics
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  PackageLoadResult result;
  CompressionPackageOwner package_owner;
  const std::size_t file_bytes = checked_file_size(path);
  const auto header =
      read_package_container_header(path, result.meta_read_ms, collect_io_metrics);
  auto& package = package_owner.get();
  package.meta =
      read_container_meta(
          path,
          header,
          file_bytes,
          result.meta_read_ms,
          result.meta_bytes,
          collect_io_metrics);
  result.exp_bytes = header.exp_bytes;
  result.sm_bytes = header.sm_bytes;

  const auto map_start = collect_io_metrics
                             ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  auto mapping = map_file_private(path, file_bytes);
  if (collect_io_metrics) {
    const double map_ms =
        common::wall_elapsed_ms(map_start, std::chrono::steady_clock::now());
    result.payload_read_ms += map_ms;
  }
  package.exp_payload =
      make_mmap_view_buffer(mapping, header.exp_offset, header.exp_bytes);
  package.sm_payload =
      make_mmap_view_buffer(mapping, header.sm_offset, header.sm_bytes);

  if (collect_io_metrics) {
    result.total_wall_ms =
        common::wall_elapsed_ms(total_start, std::chrono::steady_clock::now());
  } else {
    clear_package_load_metrics(result);
  }
  result.package = package_owner.release();
  return result;
}

PackageLoadResult load_device_staged_container(
    const std::filesystem::path& path,
    const PackageLoadOptions& opts) {
  const bool collect_io_metrics = opts.collect_io_metrics != 0;
  const auto total_start = collect_io_metrics
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  if (opts.staging_chunk_bytes == 0) {
    common::throw_invalid("PackageLoadOptions.staging_chunk_bytes must be > 0");
  }
  if (opts.gpu < 0) {
    common::throw_invalid("PackageLoadOptions.gpu must be >= 0");
  }

  common::ScopedDevice device_guard(opts.gpu);
  StreamGuard stream_guard(opts);
  const cudaStream_t stream = stream_guard.get();

  PackageLoadResult result;
  CompressionPackageOwner package_owner;
  PackageLoadStagingOwner staging_owner;
  PackageLoadStagingSlots& staging = staging_owner.get();
  const std::size_t file_bytes = checked_file_size(path);
  const auto header =
      read_package_container_header(path, result.meta_read_ms, collect_io_metrics);
  auto& package = package_owner.get();
  package.meta =
      read_container_meta(
          path,
          header,
          file_bytes,
          result.meta_read_ms,
          result.meta_bytes,
          collect_io_metrics);
  result.exp_bytes = header.exp_bytes;
  result.sm_bytes = header.sm_bytes;

  try {
    const auto device_alloc_start = collect_io_metrics
                                        ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
    package.exp_payload = common::allocate_package_payload_buffer(
        opts.package_buffer_allocator,
        PackagePayloadKind::EXP,
        result.exp_bytes,
        MemoryLocation::DEVICE,
        stream,
        opts.gpu,
        false);
    package.sm_payload = common::allocate_package_payload_buffer(
        opts.package_buffer_allocator,
        PackagePayloadKind::SM,
        result.sm_bytes,
        MemoryLocation::DEVICE,
        stream,
        opts.gpu,
        false);
    if (collect_io_metrics) {
      result.device_alloc_ms += common::wall_elapsed_ms(
          device_alloc_start, std::chrono::steady_clock::now());
    }

    const std::size_t max_payload_bytes = std::max(result.exp_bytes, result.sm_bytes);
    const std::size_t staging_bytes =
        std::min(opts.staging_chunk_bytes, max_payload_bytes);
    if (staging_bytes != 0) {
      const std::size_t staging_slot_count =
          max_payload_bytes > opts.staging_chunk_bytes ? 2 : 1;
      result.effective_staging_chunk_bytes = staging_bytes;
      result.staging_slot_count = staging_slot_count;
      initialize_staging_slots(
          staging,
          staging_slot_count,
          staging_bytes,
          opts.staging_memory == PackageLoadStagingMemory::PINNED,
          collect_io_metrics,
          result.staging_alloc_ms,
          result.event_create_ms);
    }

    load_payload_to_device(
        path,
        header.exp_offset,
        package.exp_payload,
        staging,
        opts.staging_chunk_bytes,
        stream,
        result.payload_read_ms,
        result.exp_payload_read_ms,
        result.host_to_device_ms,
        result.exp_host_to_device_ms,
        result.payload_open_ms,
        result.payload_chunk_count,
        result.exp_payload_chunk_count,
        collect_io_metrics);
    load_payload_to_device(
        path,
        header.sm_offset,
        package.sm_payload,
        staging,
        opts.staging_chunk_bytes,
        stream,
        result.payload_read_ms,
        result.sm_payload_read_ms,
        result.host_to_device_ms,
        result.sm_host_to_device_ms,
        result.payload_open_ms,
        result.payload_chunk_count,
        result.sm_payload_chunk_count,
        collect_io_metrics);

    staging_owner.reset(
        collect_io_metrics ? &result.staging_free_ms : nullptr,
        collect_io_metrics ? &result.event_destroy_ms : nullptr);
  } catch (...) {
    synchronize_stream_noexcept(stream);
    staging_owner.reset_noexcept();
    throw;
  }

  if (collect_io_metrics) {
    result.total_wall_ms =
        common::wall_elapsed_ms(total_start, std::chrono::steady_clock::now());
  } else {
    clear_package_load_metrics(result);
  }
  result.package = package_owner.release();
  return result;
}

} // namespace

PackageLoadResult load_compression_package_from_file(
    const std::string& package_path,
    const PackageLoadOptions& opts) {
  validate_package_load_options(opts);

  const std::filesystem::path package_fs_path(package_path);
  switch (opts.target) {
    case PackageLoadTarget::HOST_MMAP:
      return load_host_mmap_container(package_fs_path, opts);
    case PackageLoadTarget::DEVICE_STAGED:
      return load_device_staged_container(package_fs_path, opts);
  }
  common::throw_invalid("unsupported PackageLoadTarget value");
}

PackageSaveResult save_compression_package_to_file(
    const CompressionPackage& package,
    const std::string& package_path,
    const PackageSaveOptions& opts) {
  validate_package_save_options(opts);
  return save_package_container(
      package,
      std::filesystem::path(package_path),
      opts);
}

} // namespace top::package

PackageLoadResult load_compression_package_from_file(
    const std::string& package_path,
    const PackageLoadOptions& opts) {
  return top::package::load_compression_package_from_file(package_path, opts);
}

PackageSaveResult save_compression_package_to_file(
    const CompressionPackage& package,
    const std::string& package_path,
    const PackageSaveOptions& opts) {
  return top::package::save_compression_package_to_file(package, package_path, opts);
}

} // namespace tensor_cucomp
