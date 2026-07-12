#pragma once

#include "common/common_internal.h"
#include "common/workspace_pool.h"

#include <vector>

namespace tensor_cucomp::common {

// RAII helper that switches the calling thread to target_device for the
// duration of a scope. Restores the previous current device on destruction.
// Constructor is a no-op when target_device < 0 or already current.
//
// Use this at every public/library entry that needs a specific GPU. It is
// MUCH safer than a bare cudaSetDevice() because the latter leaks the device
// change to the caller, which is a real correctness bug for multi-GPU users.
class ScopedDevice {
 public:
  explicit ScopedDevice(int target_device) : restore_device_(-1), active_(false) {
    if (target_device < 0) {
      return;
    }
    check_cuda(cudaGetDevice(&restore_device_), "cudaGetDevice failed in ScopedDevice");
    if (restore_device_ == target_device) {
      return;
    }
    check_cuda(cudaSetDevice(target_device), "cudaSetDevice failed in ScopedDevice");
    active_ = true;
  }

  ~ScopedDevice() {
    if (active_) {
      // Best-effort restore. We cannot throw from a destructor.
      if (cudaSetDevice(restore_device_) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;

 private:
  int restore_device_;
  bool active_;
};

// Destructor-safe counterpart used by resource owners. If CUDA can no longer
// select the allocation device, ready() is false and callers must skip the
// device operation rather than freeing through an unrelated current context.
class ScopedDeviceNoThrow {
 public:
  explicit ScopedDeviceNoThrow(int target_device) noexcept {
    if (target_device < 0) {
      ready_ = true;
      return;
    }
    if (cudaGetDevice(&restore_device_) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    if (restore_device_ == target_device) {
      ready_ = true;
      return;
    }
    if (cudaSetDevice(target_device) == cudaSuccess) {
      ready_ = true;
      restore_on_exit_ = true;
    } else {
      cudaGetLastError();
    }
  }

  ~ScopedDeviceNoThrow() {
    if (restore_on_exit_ &&
        cudaSetDevice(restore_device_) != cudaSuccess) {
      cudaGetLastError();
    }
  }

  ScopedDeviceNoThrow(const ScopedDeviceNoThrow&) = delete;
  ScopedDeviceNoThrow& operator=(const ScopedDeviceNoThrow&) = delete;

  bool ready() const noexcept { return ready_; }

 private:
  int restore_device_ = -1;
  bool ready_ = false;
  bool restore_on_exit_ = false;
};

struct ScopedEventPair {
  cudaEvent_t start{};
  cudaEvent_t stop{};

  ScopedEventPair() {
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start) failed");
    try {
      check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop) failed");
    } catch (...) {
      cudaEventDestroy(start);
      start = nullptr;
      throw;
    }
  }

  ~ScopedEventPair() {
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
  }

  ScopedEventPair(const ScopedEventPair&) = delete;
  ScopedEventPair& operator=(const ScopedEventPair&) = delete;

  ScopedEventPair(ScopedEventPair&& other) noexcept
      : start(other.start), stop(other.stop) {
    other.start = nullptr;
    other.stop = nullptr;
  }

  ScopedEventPair& operator=(ScopedEventPair&& other) noexcept {
    if (this != &other) {
      if (start) cudaEventDestroy(start);
      if (stop) cudaEventDestroy(stop);
      start = other.start;
      stop = other.stop;
      other.start = nullptr;
      other.stop = nullptr;
    }
    return *this;
  }
};

inline void free_raw_device_buffer_noexcept(
    DeviceBuffer& buf,
    cudaStream_t stream,
    bool async_alloc) noexcept {
  if (buf.ptr == nullptr) {
    buf.bytes = 0;
    return;
  }

  const cudaError_t status =
      async_alloc ? cudaFreeAsync(buf.ptr, stream) : cudaFree(buf.ptr);
  if (status != cudaSuccess) {
    cudaGetLastError();
  }
  buf = {};
}

struct DeviceBufferOwner {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  cudaStream_t stream = nullptr;
  bool async_alloc = false;
  bool pooled_alloc = false;
  int device = -1;

  DeviceBufferOwner() = default;

  explicit DeviceBufferOwner(std::size_t nbytes) : bytes(nbytes) {
    if (nbytes > 0) {
      check_cuda(cudaGetDevice(&device), "cudaGetDevice failed before cudaMalloc");
      check_cuda(cudaMalloc(&ptr, nbytes), "cudaMalloc failed");
    }
  }

  DeviceBufferOwner(std::size_t nbytes, cudaStream_t alloc_stream, bool use_async_alloc)
      : bytes(nbytes), stream(alloc_stream), async_alloc(use_async_alloc) {
    if (nbytes > 0) {
      check_cuda(cudaGetDevice(&device), "cudaGetDevice failed before device allocation");
      if (async_alloc) {
        check_cuda(cudaMallocAsync(&ptr, nbytes, stream), "cudaMallocAsync failed");
      } else {
        check_cuda(cudaMalloc(&ptr, nbytes), "cudaMalloc failed");
      }
    }
  }

  DeviceBufferOwner(
      std::size_t nbytes,
      int alloc_device,
      cudaStream_t alloc_stream,
      bool use_workspace_pool)
      : stream(alloc_stream), pooled_alloc(use_workspace_pool), device(alloc_device) {
    if (nbytes > 0) {
      bytes = nbytes;
      if (pooled_alloc) {
        DeviceBuffer buf = acquire_workspace_reuse_buffer(device, nbytes, stream);
        ptr = buf.ptr;
        bytes = buf.bytes;
      } else {
        ScopedDevice scoped(alloc_device);
        check_cuda(cudaMalloc(&ptr, nbytes), "cudaMalloc failed");
      }
    }
  }

  DeviceBufferOwner(std::size_t nbytes, int alloc_device, bool use_workspace_pool)
      : DeviceBufferOwner(nbytes, alloc_device, nullptr, use_workspace_pool) {}

  // Allocate in stream order while retaining a stream-independent release
  // contract. The caller must complete all uses before this owner is
  // destroyed; top-level package paths satisfy that with their terminal
  // synchronization. CUDA explicitly permits cudaFree for cudaMallocAsync
  // allocations once all accesses have completed.
  static DeviceBufferOwner make_long_lived_stream_allocation(
      std::size_t nbytes,
      cudaStream_t alloc_stream) {
    DeviceBufferOwner out;
    out.bytes = nbytes;
    if (nbytes > 0) {
      check_cuda(
          cudaGetDevice(&out.device),
          "cudaGetDevice failed before long-lived device allocation");
      check_cuda(
          cudaMallocAsync(&out.ptr, nbytes, alloc_stream),
          "cudaMallocAsync failed for long-lived device allocation");
    }
    // Keep async_alloc=false: reset() uses cudaFree and therefore does not
    // retain alloc_stream past the public package return boundary.
    return out;
  }

  ~DeviceBufferOwner() {
    reset();
  }

  DeviceBufferOwner(const DeviceBufferOwner&) = delete;
  DeviceBufferOwner& operator=(const DeviceBufferOwner&) = delete;

  DeviceBufferOwner(DeviceBufferOwner&& other) noexcept
      : ptr(other.ptr),
        bytes(other.bytes),
        stream(other.stream),
        async_alloc(other.async_alloc),
        pooled_alloc(other.pooled_alloc),
        device(other.device) {
    other.ptr = nullptr;
    other.bytes = 0;
    other.stream = nullptr;
    other.async_alloc = false;
    other.pooled_alloc = false;
    other.device = -1;
  }

  DeviceBufferOwner& operator=(DeviceBufferOwner&& other) noexcept {
    if (this != &other) {
      reset();
      ptr = other.ptr;
      bytes = other.bytes;
      stream = other.stream;
      async_alloc = other.async_alloc;
      pooled_alloc = other.pooled_alloc;
      device = other.device;
      other.ptr = nullptr;
      other.bytes = 0;
      other.stream = nullptr;
      other.async_alloc = false;
      other.pooled_alloc = false;
      other.device = -1;
    }
    return *this;
  }

  DeviceBuffer buffer() const {
    return DeviceBuffer{ptr, bytes};
  }

  void reset() noexcept {
    if (ptr) {
      if (pooled_alloc) {
        DeviceBuffer buf{ptr, bytes};
        release_workspace_reuse_buffer(buf, device, stream);
      } else {
        ScopedDeviceNoThrow scoped_device(device);
        if (scoped_device.ready()) {
          DeviceBuffer buf{ptr, bytes};
          free_raw_device_buffer_noexcept(buf, stream, async_alloc);
        }
      }
    }
    ptr = nullptr;
    bytes = 0;
    stream = nullptr;
    async_alloc = false;
    pooled_alloc = false;
    device = -1;
  }
};

struct StreamHandle {
  cudaStream_t stream = nullptr;
  bool own = false;

  StreamHandle(cudaStream_t external_stream, bool use_default_stream) {
    if (external_stream != nullptr) {
      stream = external_stream;
      own = false;
    } else if (use_default_stream) {
      stream = 0;
      own = false;
    } else {
      check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate failed");
      own = true;
    }
  }

  ~StreamHandle() {
    if (own && stream) {
      cudaStreamDestroy(stream);
    }
  }

  StreamHandle(const StreamHandle&) = delete;
  StreamHandle& operator=(const StreamHandle&) = delete;
};

struct WorkerStreams {
  std::vector<cudaStream_t> streams;
  bool own = false;
  cudaEvent_t dependency_event = nullptr;

  WorkerStreams(std::size_t count, cudaStream_t external_stream, bool use_default_stream) {
    if (count == 0) return;

    if (count == 1) {
      if (external_stream != nullptr) {
        streams.push_back(external_stream);
        own = false;
        return;
      }
      if (use_default_stream) {
        streams.push_back(0);
        own = false;
        return;
      }
    }

    own = true;
    try {
      streams.resize(count, nullptr);
      for (std::size_t i = 0; i < count; ++i) {
        check_cuda(cudaStreamCreate(&streams[i]), "cudaStreamCreate(worker) failed");
      }

      const bool have_dependency_stream = (external_stream != nullptr) || use_default_stream;
      if (have_dependency_stream) {
        const cudaStream_t dependency_stream =
            (external_stream != nullptr) ? external_stream : static_cast<cudaStream_t>(0);
        check_cuda(
            cudaEventCreateWithFlags(&dependency_event, cudaEventDisableTiming),
            "cudaEventCreateWithFlags(worker dependency) failed");
        check_cuda(
            cudaEventRecord(dependency_event, dependency_stream),
            "cudaEventRecord(worker dependency) failed");
        for (auto s : streams) {
          check_cuda(
              cudaStreamWaitEvent(s, dependency_event, 0),
              "cudaStreamWaitEvent(worker dependency) failed");
        }
      }
    } catch (...) {
      reset();
      throw;
    }
  }

  ~WorkerStreams() { reset(); }

  void reset() noexcept {
    if (own) {
      for (auto s : streams) {
        if (s) cudaStreamDestroy(s);
      }
    }
    streams.clear();
    own = false;
    if (dependency_event) {
      cudaEventDestroy(dependency_event);
      dependency_event = nullptr;
    }
  }

  WorkerStreams(const WorkerStreams&) = delete;
  WorkerStreams& operator=(const WorkerStreams&) = delete;
};

// Defensively synchronizes all worker streams on scope exit unless explicitly
// dismissed. Intended to be paired with WorkerStreams in any function that
// enqueues stream-ordered work via a manager whose teardown might otherwise
// race with in-flight kernels on those streams during exception unwind.
//
// On the happy path, callers should call dismiss() before normal return so
// the sync only fires on exception paths.
class WorkerStreamExceptionSyncGuard {
 public:
  explicit WorkerStreamExceptionSyncGuard(WorkerStreams& workers)
      : workers_(workers) {}

  ~WorkerStreamExceptionSyncGuard() {
    if (!active_) {
      return;
    }
    for (auto stream : workers_.streams) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  WorkerStreamExceptionSyncGuard(const WorkerStreamExceptionSyncGuard&) = delete;
  WorkerStreamExceptionSyncGuard& operator=(const WorkerStreamExceptionSyncGuard&) = delete;

  void dismiss() { active_ = false; }

 private:
  WorkerStreams& workers_;
  bool active_ = true;
};

// Keeps host-side objects referenced by asynchronous work alive during
// exception unwinding. Normal paths dismiss the guard after their explicit
// terminal synchronization; exceptional paths drain the stream before later
// locals (for example nvCOMP configuration objects) are destroyed.
class StreamExceptionSyncGuard {
 public:
  explicit StreamExceptionSyncGuard(cudaStream_t stream) : stream_(stream) {}

  ~StreamExceptionSyncGuard() {
    if (active_ && cudaStreamSynchronize(stream_) != cudaSuccess) {
      cudaGetLastError();
    }
  }

  StreamExceptionSyncGuard(const StreamExceptionSyncGuard&) = delete;
  StreamExceptionSyncGuard& operator=(const StreamExceptionSyncGuard&) = delete;

  void dismiss() { active_ = false; }

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = true;
};

} // namespace tensor_cucomp::common
