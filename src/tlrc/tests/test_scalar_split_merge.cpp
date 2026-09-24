#include "tlrc/split_merge.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tlrc;
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
  ~Buffer() { if (ptr) cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::uint8_t* bytes() { return static_cast<std::uint8_t*>(ptr); }
};
void layouts() {
  const auto scalar = make_tensor_layout({}, {}, 3);
  require(scalar.rank == 0 && scalar.numel() == 1, "scalar is one element with rank zero");
  require(scalar.required_storage_elems() == 4, "scalar offset contributes to storage extent");
  require(make_tensor_layout({0}, {1}, 0).numel() == 0, "empty tensor is not scalar");
  require(make_tensor_layout({1}, {1}, 0).rank == 1, "singleton remains rank one");
  for (int invalid : {0, 1, 2}) {
    bool rejected = false;
    try {
      if (invalid == 0) make_tensor_layout({}, {1}, 0);
      if (invalid == 1) make_tensor_layout({}, {}, -1);
      if (invalid == 2) make_tensor_layout({}, {}, std::numeric_limits<std::int64_t>::max());
    } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid scalar layout must be rejected");
  }
}
void primitives() {
  for (auto precision : {TensorPrecision::FP32, TensorPrecision::BF16, TensorPrecision::FP16,
                         TensorPrecision::FP8_E5M2, TensorPrecision::FP8_E4M3FN}) {
    const auto width = storage_element_size(precision);
    const auto layout = make_tensor_layout({}, {}, 3);
    const auto encoding = split_encoding_for_precision(precision);
    const auto storage_bytes = layout.required_storage_elems() * width;
    std::vector<std::uint8_t> source(storage_bytes);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<std::uint8_t>(i * 37 + 13);
    Buffer input(storage_bytes), first(storage_bytes), second(storage_bytes);
    Buffer exp0(encoding.exp_bytes(1)), sm0(encoding.sm_bytes(1));
    Buffer exp1(encoding.exp_bytes(1)), sm1(encoding.sm_bytes(1));
    check(cudaMemcpy(input.ptr, source.data(), storage_bytes, cudaMemcpyHostToDevice));
    for (bool batched : {false, true}) {
      check(cudaMemset(first.ptr, 0xa5, storage_bytes));
      check(cudaMemset(second.ptr, 0xa5, storage_bytes));
      if (batched) {
        split_tensors_cuda_batched({
            {input.ptr, exp0.bytes(), sm0.bytes(), precision, layout},
            {input.ptr, exp1.bytes(), sm1.bytes(), precision, layout}}, nullptr);
        merge_tensors_cuda_batched({
            {exp0.bytes(), sm0.bytes(), first.ptr, precision, layout},
            {exp1.bytes(), sm1.bytes(), second.ptr, precision, layout}}, nullptr);
      } else {
        split_tensor_cuda(input.ptr, exp0.bytes(), sm0.bytes(), precision, layout, nullptr);
        merge_tensor_cuda(exp0.bytes(), sm0.bytes(), first.ptr, precision, layout, nullptr);
      }
      check(cudaStreamSynchronize(nullptr));
      std::vector<std::uint8_t> expected(storage_bytes, 0xa5), got(storage_bytes);
      std::copy(source.begin() + 3 * width, source.end(), expected.begin() + 3 * width);
      check(cudaMemcpy(got.data(), first.ptr, storage_bytes, cudaMemcpyDeviceToHost));
      require(got == expected, "scalar primitive changed bits or storage prefix");
      if (batched) {
        check(cudaMemcpy(got.data(), second.ptr, storage_bytes, cudaMemcpyDeviceToHost));
        require(got == expected, "batched scalar primitive changed bits or storage prefix");
      }
    }
  }
}
}
int main(int argc, char** argv) {
  try {
    layouts();
    if (argc < 2 || std::string(argv[1]) != "--layout-only") primitives();
    std::cout << "Scalar layouts and standalone split/merge checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
