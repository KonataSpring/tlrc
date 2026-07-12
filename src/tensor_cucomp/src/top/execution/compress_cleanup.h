#pragma once

#include "tensor_cucomp.h"
#include "common/cuda_utils.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/batched_internal.h"
#include "top/tensor_view_internal.h"

#include <vector>

#include <cuda_runtime.h>

namespace tensor_cucomp::top::execution {

inline void release_stream_ordered_sm_scratch(common::DeviceBufferOwner& sm_tmp) {
  sm_tmp = common::DeviceBufferOwner{};
}

inline void synchronize_stream_noexcept(cudaStream_t stream) {
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaGetLastError();
  }
}

inline void synchronize_streams_noexcept(const std::vector<cudaStream_t>& streams) {
  for (auto stream : streams) {
    synchronize_stream_noexcept(stream);
  }
}

inline void cleanup_serial_states_noexcept(std::vector<top::planner::SerialSplitState>* states) noexcept {
  if (states == nullptr) {
    return;
  }
  for (auto& st : *states) {
    try {
      if (st.exp_comp_owned) {
        common::free_compressed_buffer_safe(st.exp_comp);
      } else {
        st.exp_comp = CompressedBuffer{};
      }
    } catch (...) {
    }
  }
}

inline void cleanup_batched_compressed_buffers_noexcept(
    std::vector<nvcomp_codec::BatchedCompressedBuffer>* buffers,
    cudaStream_t stream) noexcept {
  if (buffers == nullptr) {
    return;
  }
  for (auto& buffer : *buffers) {
    try {
      nvcomp_codec::free_batched_compressed_buffer(buffer, stream);
    } catch (...) {
    }
  }
  buffers->clear();
}

inline void cleanup_compressed_buffers_noexcept(std::vector<CompressedBuffer>* buffers) noexcept {
  if (buffers == nullptr) {
    return;
  }
  for (auto& c : *buffers) {
    try {
      common::free_compressed_buffer_safe(c);
    } catch (...) {
    }
  }
}

class CompressExecutorCleanupGuard {
 public:
  CompressExecutorCleanupGuard(
      CompressTensorViewsResult& result,
      std::vector<top::planner::SerialSplitState>* states,
      std::vector<CompressedBuffer>* compressed_buffers,
      std::vector<nvcomp_codec::BatchedCompressedBuffer>* batched_compressed_buffers,
      cudaStream_t stream)
      : result_(result),
        states_(states),
        compressed_buffers_(compressed_buffers),
        batched_compressed_buffers_(batched_compressed_buffers),
        stream_(stream) {}

  CompressExecutorCleanupGuard(
      CompressTensorViewsResult& result,
      std::vector<top::planner::SerialSplitState>* states,
      std::vector<CompressedBuffer>* compressed_buffers,
      cudaStream_t stream)
      : CompressExecutorCleanupGuard(
            result,
            states,
            compressed_buffers,
            nullptr,
            stream) {}

  CompressExecutorCleanupGuard(
      CompressTensorViewsResult& result,
      std::vector<top::planner::SerialSplitState>& states,
      cudaStream_t stream)
      : CompressExecutorCleanupGuard(result, &states, nullptr, stream) {}

  ~CompressExecutorCleanupGuard() {
    if (!active_) {
      return;
    }
    synchronize_stream_noexcept(stream_);
    synchronize_streams_noexcept(streams_);
    cleanup_serial_states_noexcept(states_);
    cleanup_compressed_buffers_noexcept(compressed_buffers_);
    cleanup_batched_compressed_buffers_noexcept(
        batched_compressed_buffers_,
        stream_);
    try {
      free_compression_package(result_.package);
      result_.report.reset();
    } catch (...) {
    }
  }

  CompressExecutorCleanupGuard(const CompressExecutorCleanupGuard&) = delete;
  CompressExecutorCleanupGuard& operator=(const CompressExecutorCleanupGuard&) = delete;

  void set_streams(const std::vector<cudaStream_t>& streams) {
    streams_ = streams;
  }

  void dismiss() { active_ = false; }

 private:
  CompressTensorViewsResult& result_;
  std::vector<top::planner::SerialSplitState>* states_ = nullptr;
  std::vector<CompressedBuffer>* compressed_buffers_ = nullptr;
  std::vector<nvcomp_codec::BatchedCompressedBuffer>* batched_compressed_buffers_ = nullptr;
  cudaStream_t stream_ = nullptr;
  std::vector<cudaStream_t> streams_;
  bool active_ = true;
};

} // namespace tensor_cucomp::top::execution
