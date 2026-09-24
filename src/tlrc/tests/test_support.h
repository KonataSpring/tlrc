#pragma once

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

namespace tlrc::test {
extern bool require_cuda;

inline void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class CudaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0) {
      cudaGetLastError();
      if (require_cuda) FAIL() << "CUDA acceptance requires a usable GPU";
      GTEST_SKIP() << "No usable CUDA device: " << cudaGetErrorString(status);
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  }
  void TearDown() override {
    if (!IsSkipped()) EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
};

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) {
    if (bytes) check_cuda(cudaMalloc(&ptr_, bytes));
  }
  ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const { return ptr_; }
 private:
  void* ptr_ = nullptr;
};
} // namespace tlrc::test
