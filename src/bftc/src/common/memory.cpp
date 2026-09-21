#include "bftc/bftc.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "common/memory.h"
#include "common/workspace_pool.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>



namespace bftc {

void shutdown_workspace_pool() {
  common::shutdown_workspace_reuse_pool();
}

void free_owned_buffer(OwnedBuffer& buf) noexcept {
  // OwnedBuffer is the public-API container for buffers that may outlive any
  // particular stream (e.g., compression results returned to Python). For
  // that reason we deliberately use cudaFree (synchronous) rather than
  // cudaFreeAsync here: the latter would require a stream that is guaranteed
  // alive at deletion time, which we cannot promise for buffers that travel
  // through the FFI boundary. The implicit device-wide sync of cudaFree is
  // benign in normal flow because all relevant streams are already drained
  // before this runs (all top-level entry points sync before returning).
  //
  // Internal short-lived device buffers should use DeviceBufferOwner / the
  // workspace buffer pool, which are stream-ordered.
  const int device = buf.device;
  common::ScopedDeviceNoThrow scoped_device(
      (buf.location == MemoryLocation::DEVICE) ? device : -1);
  if (buf.owner) {
    buf.owner.reset();
  } else if (buf.ownership == BufferOwnership::LIBRARY && buf.ptr != nullptr) {
    if (buf.location == MemoryLocation::DEVICE) {
      if (scoped_device.ready()) {
        if (cudaFree(buf.ptr) != cudaSuccess) {
          cudaGetLastError();
        }
      }
    } else if (buf.location == MemoryLocation::HOST) {
      if (buf.host_pinned != 0) {
        if (cudaFreeHost(buf.ptr) != cudaSuccess) {
          cudaGetLastError();
        }
      } else {
        std::free(buf.ptr);
      }
    }
  }
  buf.ptr = nullptr;
  buf.bytes = 0;
  buf.location = MemoryLocation::HOST;
  buf.ownership = BufferOwnership::EXTERNAL;
  buf.device = -1;
  buf.host_pinned = 0;
  buf.owner.reset();
}


} // namespace bftc

namespace bftc::common {

double wall_elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

MemoryLocation detect_memory_location(
    const void* ptr,
    std::size_t bytes,
    const char* field_name,
    int expected_gpu,
    std::unordered_map<const void*, MemoryLocation>* cache) {
  if (bytes != 0 && ptr == nullptr) {
    throw_invalid(std::string(field_name) + " is null while bytes > 0");
  }
  if (ptr == nullptr) {
    return MemoryLocation::HOST;
  }
  if (cache != nullptr) {
    const auto it = cache->find(ptr);
    if (it != cache->end()) {
      return it->second;
    }
  }

  cudaPointerAttributes attr{};
  cudaError_t err = cudaPointerGetAttributes(&attr, const_cast<void*>(ptr));
  if (err != cudaSuccess) {
    if (err == cudaErrorInvalidValue || err == cudaErrorInvalidDevicePointer) {
      cudaGetLastError();
      if (cache != nullptr) {
        (*cache)[ptr] = MemoryLocation::HOST;
      }
      return MemoryLocation::HOST;
    }
    cudaGetLastError();
    throw_runtime(std::string("cudaPointerGetAttributes failed for ") + field_name +
                  ": " + cudaGetErrorString(err));
  }

#if CUDART_VERSION >= 10000
  if (attr.type == cudaMemoryTypeDevice) {
    if (expected_gpu >= 0 && attr.device != expected_gpu) {
      throw_invalid(
          std::string(field_name) + " must belong to DEVICE ordinal " +
          std::to_string(expected_gpu) + ", but got ordinal " +
          std::to_string(attr.device));
    }
    if (cache != nullptr) {
      (*cache)[ptr] = MemoryLocation::DEVICE;
    }
    return MemoryLocation::DEVICE;
  }
  if (cache != nullptr) {
    (*cache)[ptr] = MemoryLocation::HOST;
  }
  return MemoryLocation::HOST;
#else
  if (attr.memoryType == cudaMemoryTypeDevice) {
    if (expected_gpu >= 0 && attr.device != expected_gpu) {
      throw_invalid(
          std::string(field_name) + " must belong to DEVICE ordinal " +
          std::to_string(expected_gpu) + ", but got ordinal " +
          std::to_string(attr.device));
    }
    if (cache != nullptr) {
      (*cache)[ptr] = MemoryLocation::DEVICE;
    }
    return MemoryLocation::DEVICE;
  }
  if (cache != nullptr) {
    (*cache)[ptr] = MemoryLocation::HOST;
  }
  return MemoryLocation::HOST;
#endif
}

OwnedBuffer allocate_host_buffer(std::size_t bytes, bool pinned) {
  OwnedBuffer out;
  out.bytes = bytes;
  out.location = MemoryLocation::HOST;
  out.ownership = BufferOwnership::LIBRARY;
  out.device = -1;
  out.host_pinned = pinned ? 1 : 0;

  if (bytes != 0) {
    if (pinned) {
      check_cuda(
          cudaMallocHost(&out.ptr, bytes),
          "cudaMallocHost failed while allocating library-owned HOST buffer");
    } else {
      out.ptr = std::malloc(bytes);
      if (out.ptr == nullptr) {
        throw_runtime("malloc failed while allocating library-owned HOST buffer");
      }
    }
  }
  return out;
}

OwnedBuffer allocate_device_buffer(std::size_t bytes) {
  OwnedBuffer out;
  out.bytes = bytes;
  out.location = MemoryLocation::DEVICE;
  out.ownership = BufferOwnership::LIBRARY;
  check_cuda(
      cudaGetDevice(&out.device),
      "cudaGetDevice failed while allocating library-owned device buffer");

  if (bytes != 0) {
    check_cuda(
        cudaMalloc(&out.ptr, bytes),
        "cudaMalloc failed while allocating library-owned buffer");
  }
  return out;
}

void copy_buffer_to_device_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg) {
  if (bytes == 0) return;
  if (dst == nullptr || src == nullptr) {
    throw_invalid(std::string(msg) + ": null pointer with non-zero byte count");
  }
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), msg);
}

void copy_buffer_to_host_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg) {
  if (bytes == 0) return;
  if (dst == nullptr || src == nullptr) {
    throw_invalid(std::string(msg) + ": null pointer with non-zero byte count");
  }
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), msg);
}

void memset_device_buffer_async(
    void* ptr,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg) {
  if (bytes == 0) return;
  if (ptr == nullptr) {
    throw_invalid(std::string(msg) + ": null buffer with non-zero byte count");
  }
  check_cuda(cudaMemsetAsync(ptr, 0, bytes, stream), msg);
}

void copy_device_to_device_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* msg) {
  if (bytes == 0) return;
  if (dst == nullptr || src == nullptr) {
    throw_invalid(std::string(msg) + ": null pointer with non-zero byte count");
  }
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), msg);
}


OwnedBuffer allocate_buffer_for_location(
    std::size_t bytes,
    MemoryLocation location,
    bool pinned_host) {
  if (location == MemoryLocation::DEVICE) {
    return allocate_device_buffer(bytes);
  }
  if (location == MemoryLocation::HOST) {
    return allocate_host_buffer(bytes, pinned_host);
  }
  throw_invalid("buffer location must be HOST or DEVICE");
}

DeviceBufferOwner allocate_split_scratch(
    std::size_t bytes,
    cudaStream_t stream,
    int gpu,
    bool reuse_workspace) {
  if (reuse_workspace) {
    return DeviceBufferOwner(bytes, gpu, stream, true);
  }
  return DeviceBufferOwner(bytes, stream, true);
}




} // namespace bftc::common
