#include "tensor_nvcomp.h"
#include "common/common_internal.h"
#include "common/cuda_utils.h"
#include "common/memory.h"
#include "common/workspace_pool.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>

namespace tensor_nvcomp::common {
namespace {

int current_device_or_negative() {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  return device;
}

} // namespace

class ScopedDeviceNoThrow {
 public:
  explicit ScopedDeviceNoThrow(int target_device) {
    if (target_device < 0) {
      return;
    }
    if (cudaGetDevice(&restore_device_) != cudaSuccess) {
      cudaGetLastError();
      restore_device_ = -1;
      return;
    }
    if (restore_device_ == target_device) {
      return;
    }
    if (cudaSetDevice(target_device) == cudaSuccess) {
      active_ = true;
    } else {
      cudaGetLastError();
      restore_device_ = -1;
    }
  }

  ~ScopedDeviceNoThrow() {
    if (active_) {
      if (cudaSetDevice(restore_device_) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  ScopedDeviceNoThrow(const ScopedDeviceNoThrow&) = delete;
  ScopedDeviceNoThrow& operator=(const ScopedDeviceNoThrow&) = delete;

 private:
  int restore_device_ = -1;
  bool active_ = false;
};

namespace {

void validate_external_package_buffer(
    const OwnedBuffer& buf,
    std::size_t bytes,
    MemoryLocation location) {
  if (buf.bytes != bytes) {
    throw_invalid("external package buffer allocator returned an unexpected byte size");
  }
  if (buf.location != location) {
    throw_invalid("external package buffer allocator returned an unexpected memory location");
  }
  if (bytes != 0 && buf.ptr == nullptr) {
    throw_invalid("external package buffer allocator returned a null pointer");
  }
}

} // namespace

} // namespace tensor_nvcomp::common

namespace tensor_nvcomp {

void shutdown_workspace_pool() {
  common::shutdown_workspace_reuse_pool();
}

void free_owned_buffer(OwnedBuffer& buf) {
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
      cudaFree(buf.ptr);
    } else if (buf.location == MemoryLocation::HOST) {
      if (buf.host_pinned != 0) {
        cudaFreeHost(buf.ptr);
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

void free_compression_package(CompressionPackage& pkg) {
  free_owned_buffer(pkg.exp_payload);
  free_owned_buffer(pkg.sm_payload);
  pkg.meta = CompressionPackageMeta{};
}

} // namespace tensor_nvcomp

namespace tensor_nvcomp::common {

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
  out.device = current_device_or_negative();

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
  out.exp_payload = allocate_host_buffer(src.exp_payload.bytes, pinned_host);
  out.sm_payload = allocate_host_buffer(src.sm_payload.bytes, pinned_host);

  const bool copy_exp = src.exp_payload.bytes != 0;
  const bool copy_sm = src.sm_payload.bytes != 0;
  const bool need_sync = copy_exp || copy_sm;
  const auto copy_t0 = (collect_metrics && need_sync)
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  bool pending_copy = false;
  try {
    if (copy_exp) {
      copy_buffer_to_host_async(
          out.exp_payload.ptr,
          src.exp_payload.ptr,
          src.exp_payload.bytes,
          stream,
          "cudaMemcpyAsync D2H exp payload staging failed");
      pending_copy = true;
    }
    if (copy_sm) {
      copy_buffer_to_host_async(
          out.sm_payload.ptr,
          src.sm_payload.ptr,
          src.sm_payload.bytes,
          stream,
          "cudaMemcpyAsync D2H sm payload staging failed");
      pending_copy = true;
    }
    if (need_sync) {
      check_cuda(cudaStreamSynchronize(stream), "compression package D2H staging sync failed");
      pending_copy = false;
      if (collect_metrics) {
        const auto copy_t1 = std::chrono::steady_clock::now();
        write_ms_accumulator += wall_elapsed_ms(copy_t0, copy_t1);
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
    ScopedDevice scoped(gpu);
    auto holder = std::make_shared<DeviceBufferOwner>(bytes, stream, true);
    out.ptr = holder->ptr;
    // free_owned_buffer() resets `owner` first, which releases the buffer
    // through DeviceBufferOwner's stream-ordered deallocation path.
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
    bool stream_ordered_device_buffer) {
  if (allocator) {
    OwnedBuffer out = allocator(kind, bytes, location);
    validate_external_package_buffer(out, bytes, location);
    if (out.location == MemoryLocation::DEVICE && out.device < 0) {
      out.device = gpu;
    }
    return out;
  }

  if (location == MemoryLocation::DEVICE) {
    return stream_ordered_device_buffer
               ? allocate_package_device_buffer(bytes, stream, gpu)
               : allocate_device_buffer(bytes);
  }
  if (location == MemoryLocation::HOST) {
    return allocate_host_buffer(bytes, false);
  }
  throw_invalid("unsupported package payload buffer location");
}

void free_compressed_buffer_safe(CompressedBuffer& buf) {
  if (buf.d_buffer.ptr != nullptr) {
    free_compressed_buffer(buf);
  }
  buf = CompressedBuffer{};
}

} // namespace tensor_nvcomp::common
