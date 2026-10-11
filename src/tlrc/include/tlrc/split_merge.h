#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace tlrc {

enum class TensorPrecision {
  FP32 = 0,
  FP16 = 1,
  BF16 = 2,
  FP8_E5M2 = 3,
  FP8_E4M3FN = 4,
  INT8 = 5  // Signed quantized values; tensor NONE/DIRECT only, no split encoding.
};

struct TensorLayout {
  static constexpr int kMaxRank = 8;

  // Rank 0 is a scalar (numel == 1, no axes), distinct from an empty [0] tensor.
  // Scalar storage extent includes storage_offset and exactly one element.
  int rank = 1;
  std::array<int64_t, kMaxRank> sizes{};
  std::array<int64_t, kMaxRank> strides{};
  int64_t storage_offset = 0;
  bool is_contiguous = true;

  std::size_t numel() const;
  std::size_t required_storage_elems() const;
};

struct SplitEncoding {
  std::size_t exp_bits_per_elem = 0;
  std::size_t sm_bits_per_elem = 0;
  std::size_t elements_per_cluster = 1;

  // Exact tight-packed sizes, including only final-byte padding per tensor.
  std::size_t exp_bytes(std::size_t numel) const;
  std::size_t sm_bytes(std::size_t numel) const;
};

struct SplitTensorDescriptor {
  const void* d_input = nullptr;
  uint8_t* d_exp = nullptr;
  uint8_t* d_sm = nullptr;
  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};
};

struct MergeTensorDescriptor {
  const uint8_t* d_exp = nullptr;
  const uint8_t* d_sm = nullptr;
  void* d_output = nullptr;
  TensorPrecision precision = TensorPrecision::BF16;
  TensorLayout layout{};
};

struct SplitMergeRetryStats {
  std::size_t oom_retry_count = 0;
  std::size_t oom_retry_split_count = 0;
  std::size_t oom_retry_max_depth = 0;
};

SplitEncoding split_encoding_for_precision(TensorPrecision precision);
std::size_t storage_element_size(TensorPrecision precision);
std::string tensor_precision_to_string(TensorPrecision precision);
TensorPrecision tensor_precision_from_string(const std::string& s);

TensorLayout make_contiguous_layout(std::size_t storage_numel);
TensorLayout make_tensor_layout(
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& strides,
    int64_t storage_offset);

void split_tensor_cuda(
    const void* d_input,
    uint8_t* d_exp,
    uint8_t* d_sm,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream);

void merge_tensor_cuda(
    const uint8_t* d_exp,
    const uint8_t* d_sm,
    void* d_output,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream);

// Enqueue precision groups with implicit tile ranges. Empty tensors take no
// range; small groups use launch parameters and larger groups share a descriptor
// slab. Only allocation failures before kernel submission bisect the batch.
// Statistics are optional and never control recovery. No terminal wait is added.
void split_tensors_cuda_batched(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats = nullptr);

void merge_tensors_cuda_batched(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats = nullptr);

} // namespace tlrc
