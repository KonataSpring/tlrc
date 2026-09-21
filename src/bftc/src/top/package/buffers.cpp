#include "top/package/buffers.h"
#include "common/memory.h"
#include <utility>
namespace bftc::top::package {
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
CompressionPackage move_compression_package_to_location(
    CompressionPackage&& pkg,
    MemoryLocation dst_location,
    cudaStream_t stream,
    bool pinned_host,
    bool collect_metrics,
    double& write_ms_accumulator) {
  if (dst_location == MemoryLocation::DEVICE) {
    return std::move(pkg);
  }

  CompressionPackageOwner src_owner(std::move(pkg));
  CompressionPackageOwner out_owner;
  auto& src = src_owner.get();
  auto& out = out_owner.get();

  out.meta = std::move(src.meta);
  out.exp_payload = common::allocate_host_buffer(src.exp_payload.bytes, pinned_host);
  out.sm_payload = common::allocate_host_buffer(src.sm_payload.bytes, pinned_host);

  const bool copy_exp = src.exp_payload.bytes != 0;
  const bool copy_sm = src.sm_payload.bytes != 0;
  const bool need_sync = copy_exp || copy_sm;
  const auto copy_t0 = (collect_metrics && need_sync)
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  bool pending_copy = false;
  try {
    if (copy_exp) {
      common::copy_buffer_to_host_async(
          out.exp_payload.ptr,
          src.exp_payload.ptr,
          src.exp_payload.bytes,
          stream,
          "cudaMemcpyAsync D2H exp payload staging failed");
      pending_copy = true;
    }
    if (copy_sm) {
      common::copy_buffer_to_host_async(
          out.sm_payload.ptr,
          src.sm_payload.ptr,
          src.sm_payload.bytes,
          stream,
          "cudaMemcpyAsync D2H sm payload staging failed");
      pending_copy = true;
    }
    if (need_sync) {
      common::check_cuda(cudaStreamSynchronize(stream), "compression package D2H staging sync failed");
      pending_copy = false;
      if (collect_metrics) {
        const auto copy_t1 = std::chrono::steady_clock::now();
        write_ms_accumulator += common::wall_elapsed_ms(copy_t0, copy_t1);
      }
    }
  } catch (...) {
    if (pending_copy && cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
    }
    throw;
  }
  return out_owner.release();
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
    bool stream_ordered_device_allocation) {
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
    return common::allocate_host_buffer(bytes, false);
  }
  common::throw_invalid("unsupported package payload buffer location");
}

}
namespace bftc {
void free_compression_package(CompressionPackage& pkg) noexcept {
  free_owned_buffer(pkg.exp_payload);
  free_owned_buffer(pkg.sm_payload);
  pkg.meta = CompressionPackageMeta{};
}

}
