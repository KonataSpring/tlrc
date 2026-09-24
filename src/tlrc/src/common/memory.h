#pragma once

#include "common/common_internal.h"
#include "common/cuda_utils.h"

#include <chrono>
#include <cstddef>
#include <unordered_map>

namespace tlrc::common {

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


OwnedBuffer allocate_buffer_for_location(
    std::size_t bytes,
    MemoryLocation location,
    bool pinned_host = false);

DeviceBufferOwner allocate_split_scratch(
    std::size_t bytes,
    cudaStream_t stream,
    int gpu,
    bool reuse_workspace);




} // namespace tlrc::common
