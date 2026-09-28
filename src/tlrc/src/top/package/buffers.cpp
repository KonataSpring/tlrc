#include "top/package/buffers.h"
#include "common/memory.h"
#include "common/host_memory.h"
#include "common/workspace_pool.h"
#include <utility>
#include <algorithm>
#include <cstring>
namespace tlrc::top::package {
void copy_payload_to_host(const std::vector<PayloadCopy>& copies, OwnedBuffer& output,
                           cudaStream_t stream, std::size_t registration_offset,
                           std::size_t registration_bytes, PayloadTransferStats* stats) {
  auto ordered = copies;
  std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
  std::vector<PayloadCopy> runs;
  for (const auto& copy : ordered) {
    if (!copy.bytes) continue;
    common::validate_range_within(copy.offset, copy.bytes, output.bytes, "HOST payload copy");
    if (!runs.empty()) {
      auto& last = runs.back();
      if (copy.offset < last.offset + last.bytes) common::throw_invalid("overlapping HOST payload copies");
      if (last.allocation && copy.allocation == last.allocation &&
          copy.source == last.source + (copy.offset - last.offset)) {
        last.bytes = common::checked_add(copy.offset - last.offset, copy.bytes, "HOST copy run");
        continue;
      }
    }
    runs.push_back(copy);
  }
  auto* destination = static_cast<std::uint8_t*>(output.ptr);
  std::size_t end = 0;
  for (const auto& run : runs) {
    if (run.offset > end) std::memset(destination + end, 0, run.offset - end);
    end = run.offset + run.bytes;
  }
  if (end < output.bytes) std::memset(destination + end, 0, output.bytes - end);
  for (const auto& run : runs) {
    for (std::size_t offset = 0; offset < run.bytes;) {
      auto bytes = run.bytes - offset;
      if (registration_bytes) {
        const auto position = common::checked_add(registration_offset, run.offset + offset, "D2H registration offset");
        bytes = std::min(bytes, registration_bytes - position % registration_bytes);
      }
      common::copy_buffer_to_host_async(destination + run.offset + offset, run.source + offset, bytes,
                                       stream, "package payload direct D2H");
      if (stats) { stats->bytes += bytes; ++stats->calls; }
      offset += bytes;
    }
  }
}
namespace {
void validate_external_package_buffer(
    const OwnedBuffer& buf,
    std::size_t bytes,
    MemoryLocation location,
    int expected_gpu) {
  if (buf.bytes != bytes) {
    common::throw_invalid("external package buffer allocator returned an unexpected byte size");
  }
  if (buf.location != location) {
    common::throw_invalid("external package buffer allocator returned an unexpected memory location");
  }
  if (bytes != 0 && buf.ptr == nullptr) {
    common::throw_invalid("external package buffer allocator returned a null pointer");
  }
  if (bytes != 0) {
    const MemoryLocation actual_location = common::detect_memory_location(
        buf.ptr,
        bytes,
        "external package buffer",
        location == MemoryLocation::DEVICE ? expected_gpu : -1);
    if (actual_location != location) {
      common::throw_invalid(
          "external package buffer allocator returned a pointer in the wrong memory location");
    }
  }
  if (location == MemoryLocation::DEVICE &&
      buf.device >= 0 && buf.device != expected_gpu) {
    common::throw_invalid(
        "external package buffer allocator returned an unexpected device ordinal");
  }
}

}

OwnedBuffer allocate_package_device_buffer(
    std::size_t bytes,
    cudaStream_t stream,
    int gpu) {
  OwnedBuffer out;
  out.bytes = bytes;
  out.location = MemoryLocation::DEVICE;
  out.ownership = BufferOwnership::LIBRARY;
  out.device = gpu;

  if (bytes != 0) {
    common::ScopedDevice scoped(gpu);
    auto holder = std::make_shared<common::DeviceBufferOwner>(
        common::DeviceBufferOwner::make_long_lived_stream_allocation(bytes, stream));
    out.ptr = holder->ptr;
    // free_owned_buffer() resets `owner` first. This owner releases with
    // cudaFree after the top-level terminal sync and therefore never depends
    // on the caller keeping `stream` alive for the package lifetime.
    out.owner = std::move(holder);
  }
  return out;
}

OwnedBuffer allocate_package_payload_buffer(
    const PackageBufferAllocator& allocator,
    PackagePayloadKind kind,
    std::size_t bytes,
    MemoryLocation location,
    cudaStream_t stream,
    int gpu,
    bool stream_ordered_device_allocation,
    bool pinned_host) {
  if (allocator) {
    OwnedBuffer out = allocator(kind, bytes, location);
    validate_external_package_buffer(out, bytes, location, gpu);
    if (out.location == MemoryLocation::DEVICE && out.device < 0) {
      out.device = gpu;
    }
    return out;
  }

  if (location == MemoryLocation::DEVICE) {
    return stream_ordered_device_allocation
               ? allocate_package_device_buffer(bytes, stream, gpu)
               : common::allocate_device_buffer(bytes);
  }
  if (location == MemoryLocation::HOST) {
    return common::allocate_host_buffer(bytes, pinned_host);
  }
  common::throw_invalid("unsupported package payload buffer location");
}

OwnedBuffer adopt_package_device_buffer(DeviceBuffer& allocation, std::size_t logical_bytes, int gpu) {
  if (logical_bytes > allocation.bytes || (logical_bytes && !allocation.ptr))
    common::throw_invalid("adopted package payload exceeds its allocation");
  auto holder = std::make_shared<common::DeviceBufferOwner>();
  // Allocate the host owner before detaching; allocation failure leaves the
  // original codec/pool ownership unchanged. No GPU allocation or copy follows.
  const auto detached = common::detach_workspace_reuse_buffer(allocation, gpu);
  holder->ptr = detached.ptr;
  holder->bytes = detached.bytes;
  holder->device = gpu;
  OwnedBuffer out;
  out.ptr = detached.ptr;
  out.bytes = logical_bytes;
  out.location = MemoryLocation::DEVICE;
  out.ownership = BufferOwnership::LIBRARY;
  out.device = gpu;
  out.owner = std::move(holder);
  allocation = {};
  return out;
}

}
namespace tlrc {
void free_tlr_package(TlrPackage& pkg) noexcept {
  free_owned_buffer(pkg.exp_payload);
  free_owned_buffer(pkg.sm_payload);
  pkg.exp_segments.reset();
  pkg.sm_segments.reset();
  pkg.discarded_tensor_indices.clear();
  pkg.meta = TlrPackageMeta{};
}

}
