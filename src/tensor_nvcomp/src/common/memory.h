#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"

#include <chrono>
#include <cstddef>
#include <unordered_map>

namespace tensor_nvcomp::common {

MemoryLocation detect_memory_location(
    const void* ptr,
    std::size_t bytes,
    const char* field_name,
    int expected_gpu,
    std::unordered_map<const void*, MemoryLocation>* cache = nullptr);
OwnedBuffer allocate_host_buffer(std::size_t bytes, bool pinned = false);
OwnedBuffer allocate_device_buffer(std::size_t bytes);
void copy_buffer_to_device_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg);
void copy_buffer_to_host_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg);
void memset_device_buffer_async(
    void* ptr,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg);
void copy_device_to_device_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg);

double wall_elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop);

CompressionPackage move_compression_package_to_location(
    CompressionPackage&& pkg,
    MemoryLocation dst_location,
    cudaStream_t stream,
    bool pinned_host,
    bool collect_metrics,
    double& write_ms_accumulator);

OwnedBuffer allocate_buffer_for_location(
    std::size_t bytes,
    MemoryLocation location,
    bool pinned_host = false);

DeviceBufferOwner allocate_split_scratch(
    std::size_t bytes,
    cudaStream_t stream,
    int gpu,
    bool reuse_workspace);

// Stream-ordered device buffer for library-owned package payload
// intermediates whose lifetime is confined to one top-level call (allocated,
// written, staged out, and freed while `stream` is alive). The returned
// OwnedBuffer carries a DeviceBufferOwner owner, so free_owned_buffer() releases it
// through cudaFreeAsync instead of the device-wide synchronizing cudaFree
// reserved for FFI-escaping buffers. Final package payloads are never inserted
// into the workspace reuse pool.
//
// Do NOT use this for buffers that may outlive the call or the stream (e.g.
// DEVICE packages returned to Python); those must keep using
// allocate_device_buffer().
OwnedBuffer allocate_package_device_buffer(
    std::size_t bytes,
    cudaStream_t stream,
    int gpu);

OwnedBuffer allocate_package_payload_buffer(
    const PackageBufferAllocator& allocator,
    PackagePayloadKind kind,
    std::size_t bytes,
    MemoryLocation location,
    cudaStream_t stream,
    int gpu,
    bool stream_ordered_device_buffer);

void free_compressed_buffer_safe(CompressedBuffer& buf);

} // namespace tensor_nvcomp::common
