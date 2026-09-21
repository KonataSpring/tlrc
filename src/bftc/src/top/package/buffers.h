#pragma once
#include "bftc/bftc.h"
namespace bftc::top::package {
CompressionPackage move_compression_package_to_location(
    CompressionPackage&& pkg, MemoryLocation dst_location, cudaStream_t stream,
    bool pinned_host, bool collect_metrics, double& write_ms_accumulator);
// Final payload ownership never enters the stream-ordered workspace pool.
OwnedBuffer allocate_package_device_buffer(std::size_t bytes, cudaStream_t stream, int gpu);
OwnedBuffer allocate_package_payload_buffer(
    const PackageBufferAllocator& allocator, PackagePayloadKind kind,
    std::size_t bytes, MemoryLocation location, cudaStream_t stream, int gpu,
    bool stream_ordered_device_allocation);
}
