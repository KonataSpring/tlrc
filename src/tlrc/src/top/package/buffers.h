#pragma once
#include "tlrc/tlrc.h"
namespace tlrc::top::package {
struct PayloadCopy {
  const std::uint8_t* source = nullptr;
  std::size_t bytes = 0, offset = 0;
  const void* allocation = nullptr;
};
// Adjacent copies may include initialized codec alignment gaps only when they
// share the same owning allocation and the source/destination layouts match.
struct PayloadTransferStats { std::size_t bytes = 0, calls = 0; };
void copy_payload_to_host(const std::vector<PayloadCopy>&, OwnedBuffer&, cudaStream_t,
    std::size_t registration_offset = 0, std::size_t registration_bytes = 0,
    PayloadTransferStats* stats = nullptr);
// Final payload ownership never enters the stream-ordered workspace pool.
OwnedBuffer allocate_package_device_buffer(std::size_t bytes, cudaStream_t stream, int gpu);
OwnedBuffer adopt_package_device_buffer(DeviceBuffer& allocation, std::size_t logical_bytes, int gpu);
// External allocators own memory type. The pinned policy applies only to
// library-owned HOST payloads; it never registers/replaces external buffers.
OwnedBuffer allocate_package_payload_buffer(
    const PackageBufferAllocator& allocator, PackagePayloadKind kind,
    std::size_t bytes, MemoryLocation location, cudaStream_t stream, int gpu,
    bool stream_ordered_device_allocation, bool pinned_host);
}
