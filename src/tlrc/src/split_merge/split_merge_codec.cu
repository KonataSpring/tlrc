#include "common/cuda_error.h"
#include "tlrc/split_merge.h"
#include "split_merge/cluster_packing.cuh"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tlrc {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw common::CudaError(err, msg);
  }
}

constexpr int kBlockSize = 256;

inline std::size_t product_sizes(const TensorLayout& layout) {
  if (layout.rank < 0 || layout.rank > TensorLayout::kMaxRank) {
    throw std::invalid_argument("TensorLayout has an invalid rank");
  }
  for (int i = 0; i < layout.rank; ++i) {
    if (layout.sizes[i] < 0) {
      throw std::invalid_argument("TensorLayout has a negative size");
    }
  }
  std::size_t out = 1;
  for (int i = 0; i < layout.rank; ++i) {
    const auto size = static_cast<std::size_t>(layout.sizes[i]);
    if (size == 0) {
      return 0;
    }
    if (out > std::numeric_limits<std::size_t>::max() / size) {
      throw std::overflow_error("TensorLayout element count overflows size_t");
    }
    out *= size;
    if (out > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::overflow_error("TensorLayout element count exceeds int64 range");
    }
  }
  return out;
}

inline int64_t checked_nonnegative_i64_mul(
    int64_t lhs,
    int64_t rhs,
    const char* what) {
  if (lhs < 0 || rhs < 0) {
    throw std::invalid_argument(std::string(what) + " requires non-negative operands");
  }
  if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
    throw std::overflow_error(std::string(what) + " exceeds int64 range");
  }
  return lhs * rhs;
}

inline dim3 make_1d_grid(int64_t numel, int64_t elements_per_thread) {
  if (numel <= 0 || elements_per_thread <= 0) {
    throw std::invalid_argument("CUDA grid dimensions require positive element counts");
  }
  const std::uint64_t elements_per_block =
      static_cast<std::uint64_t>(kBlockSize) *
      static_cast<std::uint64_t>(elements_per_thread);
  const std::uint64_t blocks =
      1u + (static_cast<std::uint64_t>(numel) - 1u) / elements_per_block;
  if (blocks > static_cast<std::uint64_t>(
                   std::numeric_limits<unsigned int>::max())) {
    throw std::overflow_error("CUDA grid.x exceeds dim3 range");
  }
  return dim3(static_cast<unsigned int>(blocks));
}

template <int N>
struct StridedIndex {
  int64_t sizes[N];
  int64_t strides[N];
  int64_t storage_offset;
  bool is_contig;
  int64_t inner_run;
  std::uint32_t alignment_elements;

  __device__ __forceinline__ bool contiguous_group(int64_t start, int count) const {
    return is_contig || (inner_run >= count && start % inner_run <= inner_run - count);
  }

  __device__ __forceinline__ int64_t offset(int64_t linear) const {
    if (is_contig) return storage_offset + linear;
    int64_t off = storage_offset;
#pragma unroll
    for (int i = N - 1; i >= 0; --i) {
      const int64_t cur = linear % sizes[i];
      linear /= sizes[i];
      off += cur * strides[i];
    }
    return off;
  }
};

template <int N>
StridedIndex<N> make_indexer(const TensorLayout& layout) {
  StridedIndex<N> ix{};
  ix.storage_offset = layout.storage_offset;
  ix.is_contig = layout.is_contiguous;
  const auto access = split_merge::describe_layout_access(layout);
  ix.inner_run = access.inner_run;
  ix.alignment_elements = access.alignment_elements;
  for (int i = 0; i < N; ++i) {
    ix.sizes[i] = (i < layout.rank) ? layout.sizes[i] : 1;
    ix.strides[i] = (i < layout.rank) ? layout.strides[i] : 1;
  }
  return ix;
}

template <typename Format, int N>
__global__ void pack_cluster_kernel(
    const typename Format::StorageType* input, StridedIndex<N> index,
    uint8_t* exp, uint8_t* sm, int64_t numel) {
  const int64_t group = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= 1 + (numel - 1) / Format::kWidth) return;
  const int64_t start = group * Format::kWidth;
  const int count = static_cast<int>(
      numel - start < Format::kWidth ? numel - start : Format::kWidth);
  split_merge::split_cluster<Format>(
      input, index, index.contiguous_group(start, count), start, count, exp, sm);
}

template <typename Format, int N>
__global__ void unpack_cluster_kernel(
    const uint8_t* exp, const uint8_t* sm, StridedIndex<N> index,
    typename Format::StorageType* output, int64_t numel) {
  const int64_t group = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= 1 + (numel - 1) / Format::kWidth) return;
  const int64_t start = group * Format::kWidth;
  const int count = static_cast<int>(
      numel - start < Format::kWidth ? numel - start : Format::kWidth);
  split_merge::merge_cluster<Format>(
      exp, sm, output, index, index.contiguous_group(start, count), start, count);
}

template <int N>
void split_dispatch(
    const void* d_input,
    uint8_t* d_exp,
    uint8_t* d_sm,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream) {
  const auto ix = make_indexer<N>(layout);
  const int64_t numel = static_cast<int64_t>(layout.numel());

  switch (precision) {
    case TensorPrecision::BF16:
      pack_cluster_kernel<split_merge::Bf16Cluster, N>
          <<<make_1d_grid(numel, split_merge::Bf16Cluster::kWidth), kBlockSize, 0, stream>>>(
              static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
    case TensorPrecision::FP16:
      pack_cluster_kernel<split_merge::Fp16Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp16Cluster::kWidth), kBlockSize, 0, stream>>>(
              static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
    case TensorPrecision::FP8_E5M2:
      pack_cluster_kernel<split_merge::Fp8E5M2Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp8E5M2Cluster::kWidth), kBlockSize, 0, stream>>>(
              static_cast<const uint8_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
    case TensorPrecision::FP8_E4M3FN:
      pack_cluster_kernel<split_merge::Fp8E4M3FNCluster, N>
          <<<make_1d_grid(numel, split_merge::Fp8E4M3FNCluster::kWidth), kBlockSize, 0, stream>>>(
              static_cast<const uint8_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
    case TensorPrecision::FP32:
      pack_cluster_kernel<split_merge::Fp32Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp32Cluster::kWidth), kBlockSize, 0, stream>>>(
              static_cast<const uint32_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
  }
}

template <int N>
void merge_dispatch(
    const uint8_t* d_exp,
    const uint8_t* d_sm,
    void* d_output,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream) {
  const auto ix = make_indexer<N>(layout);
  const int64_t numel = static_cast<int64_t>(layout.numel());

  switch (precision) {
    case TensorPrecision::BF16:
      unpack_cluster_kernel<split_merge::Bf16Cluster, N>
          <<<make_1d_grid(numel, split_merge::Bf16Cluster::kWidth), kBlockSize, 0, stream>>>(
              d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      break;
    case TensorPrecision::FP16:
      unpack_cluster_kernel<split_merge::Fp16Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp16Cluster::kWidth), kBlockSize, 0, stream>>>(
              d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      break;
    case TensorPrecision::FP8_E5M2:
      unpack_cluster_kernel<split_merge::Fp8E5M2Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp8E5M2Cluster::kWidth), kBlockSize, 0, stream>>>(
              d_exp, d_sm, ix, static_cast<uint8_t*>(d_output), numel);
      break;
    case TensorPrecision::FP8_E4M3FN:
      unpack_cluster_kernel<split_merge::Fp8E4M3FNCluster, N>
          <<<make_1d_grid(numel, split_merge::Fp8E4M3FNCluster::kWidth), kBlockSize, 0, stream>>>(
              d_exp, d_sm, ix, static_cast<uint8_t*>(d_output), numel);
      break;
    case TensorPrecision::FP32:
      unpack_cluster_kernel<split_merge::Fp32Cluster, N>
          <<<make_1d_grid(numel, split_merge::Fp32Cluster::kWidth), kBlockSize, 0, stream>>>(
              d_exp, d_sm, ix, static_cast<uint32_t*>(d_output), numel);
      break;
  }
}

} // namespace

std::size_t TensorLayout::numel() const {
  return product_sizes(*this);
}

std::size_t TensorLayout::required_storage_elems() const {
  if (rank < 0 || rank > TensorLayout::kMaxRank) {
    throw std::invalid_argument("TensorLayout has an invalid rank");
  }
  if (storage_offset < 0) {
    throw std::invalid_argument("TensorLayout has a negative storage_offset");
  }
  if (rank == 0) {
    if (!is_contiguous) throw std::invalid_argument("Scalar TensorLayout must be contiguous");
    if (storage_offset == std::numeric_limits<int64_t>::max())
      throw std::overflow_error("Scalar storage extent exceeds int64 range");
    return static_cast<std::size_t>(storage_offset) + 1;
  }
  for (int i = 0; i < rank; ++i) {
    if (sizes[i] < 0 || strides[i] < 0) {
      throw std::invalid_argument("TensorLayout has a negative size or stride");
    }
    if (sizes[i] == 0) {
      return 0;
    }
  }
  if (is_contiguous) {
    int64_t expected_stride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      // PyTorch contiguous semantics ignore size-one dimensions because
      // their stride cannot affect an address. Preserve that contract while
      // still validating every dimension that contributes to indexing.
      if (sizes[i] != 1 && strides[i] != expected_stride) {
        throw std::invalid_argument(
            "TensorLayout is marked contiguous but has incompatible strides");
      }
      expected_stride = checked_nonnegative_i64_mul(
          expected_stride,
          sizes[i],
          "TensorLayout contiguous stride");
    }
  }
  std::size_t max_off = static_cast<std::size_t>(storage_offset);
  for (int i = 0; i < rank; ++i) {
    const auto extent = static_cast<std::size_t>(sizes[i] - 1);
    const auto stride = static_cast<std::size_t>(strides[i]);
    if (stride != 0 &&
        extent > std::numeric_limits<std::size_t>::max() / stride) {
      throw std::overflow_error("TensorLayout storage extent overflows size_t");
    }
    const std::size_t axis_offset = extent * stride;
    if (max_off > std::numeric_limits<std::size_t>::max() - axis_offset) {
      throw std::overflow_error("TensorLayout storage offset overflows size_t");
    }
    max_off += axis_offset;
    if (max_off >
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::overflow_error("TensorLayout storage offset exceeds int64 range");
    }
  }
  if (max_off == std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("TensorLayout storage element count overflows size_t");
  }
  return max_off + 1;
}

namespace {

std::size_t packed_field_bytes(std::size_t numel, std::size_t bits) {
  if (bits == 0 || bits > 32) {
    throw std::invalid_argument("Invalid split field bit width");
  }
  const std::size_t tail = ((numel % 8) * bits + 7) / 8;
  if (numel / 8 > (std::numeric_limits<std::size_t>::max() - tail) / bits) {
    throw std::overflow_error("Packed split field size overflows size_t");
  }
  return (numel / 8) * bits + tail;
}

template <typename Format>
constexpr SplitEncoding cluster_encoding() {
  return {Format::kExponentBits, Format::kSmBits, Format::kClusterElements};
}

} // namespace

std::size_t SplitEncoding::exp_bytes(std::size_t numel) const {
  return packed_field_bytes(numel, exp_bits_per_elem);
}

std::size_t SplitEncoding::sm_bytes(std::size_t numel) const {
  return packed_field_bytes(numel, sm_bits_per_elem);
}

SplitEncoding split_encoding_for_precision(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return cluster_encoding<split_merge::Fp32Cluster>();
    case TensorPrecision::FP16: return cluster_encoding<split_merge::Fp16Cluster>();
    case TensorPrecision::BF16: return cluster_encoding<split_merge::Bf16Cluster>();
    case TensorPrecision::FP8_E5M2: return cluster_encoding<split_merge::Fp8E5M2Cluster>();
    case TensorPrecision::FP8_E4M3FN: return cluster_encoding<split_merge::Fp8E4M3FNCluster>();
    case TensorPrecision::INT8:
      throw std::invalid_argument("INT8 has no floating-point split encoding; use NONE or DIRECT");
  }
  throw std::runtime_error("Unsupported precision");
}

std::size_t storage_element_size(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return 4;
    case TensorPrecision::FP16: return 2;
    case TensorPrecision::BF16: return 2;
    case TensorPrecision::FP8_E5M2:
    case TensorPrecision::FP8_E4M3FN:
    case TensorPrecision::INT8: return 1;
  }
  throw std::runtime_error("Unsupported precision");
}

std::string tensor_precision_to_string(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return "fp32";
    case TensorPrecision::FP16: return "fp16";
    case TensorPrecision::BF16: return "bf16";
    case TensorPrecision::FP8_E5M2: return "fp8_e5m2";
    case TensorPrecision::FP8_E4M3FN: return "fp8_e4m3fn";
    case TensorPrecision::INT8: return "int8";
  }
  throw std::runtime_error("Unsupported precision");
}

TensorPrecision tensor_precision_from_string(const std::string& s) {
  if (s == "fp32") return TensorPrecision::FP32;
  if (s == "fp16") return TensorPrecision::FP16;
  if (s == "bf16") return TensorPrecision::BF16;
  if (s == "fp8_e5m2") return TensorPrecision::FP8_E5M2;
  if (s == "fp8_e4m3fn") return TensorPrecision::FP8_E4M3FN;
  if (s == "int8") return TensorPrecision::INT8;
  throw std::runtime_error("Unsupported precision string: " + s);
}

TensorLayout make_contiguous_layout(std::size_t storage_numel) {
  if (storage_numel >
      static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::overflow_error("contiguous TensorLayout size exceeds int64 range");
  }
  TensorLayout layout{};
  layout.rank = 1;
  layout.sizes[0] = static_cast<int64_t>(storage_numel);
  layout.strides[0] = 1;
  layout.storage_offset = 0;
  layout.is_contiguous = true;
  return layout;
}

TensorLayout make_tensor_layout(
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& strides,
    int64_t storage_offset) {
  if (!strides.empty() && sizes.size() != strides.size()) {
    throw std::runtime_error("sizes/strides rank mismatch");
  }
  if (sizes.size() > static_cast<std::size_t>(TensorLayout::kMaxRank)) {
    throw std::runtime_error("rank exceeds kMaxRank");
  }
  if (storage_offset < 0) {
    throw std::invalid_argument("storage_offset must be non-negative");
  }
  for (const int64_t size : sizes) {
    if (size < 0) {
      throw std::invalid_argument("tensor sizes must be non-negative");
    }
  }
  for (const int64_t stride : strides) {
    if (stride < 0) {
      throw std::invalid_argument("tensor strides must be non-negative");
    }
  }

  TensorLayout layout{};
  layout.rank = static_cast<int>(sizes.size());
  layout.storage_offset = storage_offset;

  std::vector<int64_t> used_strides = strides;
  if (used_strides.empty()) {
    used_strides.resize(sizes.size(), 1);
    int64_t running = 1;
    for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
      used_strides[static_cast<std::size_t>(i)] = running;
      running = checked_nonnegative_i64_mul(
          running,
          sizes[static_cast<std::size_t>(i)],
          "contiguous TensorLayout stride");
    }
  }

  layout.is_contiguous = true;
  int64_t expect = 1;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
    layout.sizes[i] = sizes[static_cast<std::size_t>(i)];
    layout.strides[i] = used_strides[static_cast<std::size_t>(i)];
    if (layout.strides[i] != expect) layout.is_contiguous = false;
    expect = checked_nonnegative_i64_mul(
        expect,
        layout.sizes[i],
        "TensorLayout contiguous check");
  }
  static_cast<void>(layout.numel());
  static_cast<void>(layout.required_storage_elems());
  return layout;
}

void split_tensor_cuda(
    const void* d_input,
    uint8_t* d_exp,
    uint8_t* d_sm,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream) {
  const std::size_t numel = layout.numel();
  static_cast<void>(layout.required_storage_elems());
  static_cast<void>(split_encoding_for_precision(precision));
  if (numel == 0) return;
  if (!d_input || !d_exp || !d_sm) {
    throw std::runtime_error("split_tensor_cuda: null pointer");
  }

  switch (layout.rank) {
    // make_indexer<1> maps rank 0 to one element without changing public layout.
    case 0:
    case 1: split_dispatch<1>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 2: split_dispatch<2>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 3: split_dispatch<3>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 4: split_dispatch<4>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 5: split_dispatch<5>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 6: split_dispatch<6>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 7: split_dispatch<7>(d_input, d_exp, d_sm, precision, layout, stream); break;
    case 8: split_dispatch<8>(d_input, d_exp, d_sm, precision, layout, stream); break;
    default: throw std::runtime_error("Unsupported tensor rank: " + std::to_string(layout.rank));
  }
  check_cuda(cudaGetLastError(), "split_tensor_cuda launch failed");
}

void merge_tensor_cuda(
    const uint8_t* d_exp,
    const uint8_t* d_sm,
    void* d_output,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream) {
  const std::size_t numel = layout.numel();
  static_cast<void>(layout.required_storage_elems());
  static_cast<void>(split_encoding_for_precision(precision));
  if (numel == 0) return;
  if (!d_exp || !d_sm || !d_output) {
    throw std::runtime_error("merge_tensor_cuda: null pointer");
  }

  switch (layout.rank) {
    case 0:
    case 1: merge_dispatch<1>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 2: merge_dispatch<2>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 3: merge_dispatch<3>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 4: merge_dispatch<4>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 5: merge_dispatch<5>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 6: merge_dispatch<6>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 7: merge_dispatch<7>(d_exp, d_sm, d_output, precision, layout, stream); break;
    case 8: merge_dispatch<8>(d_exp, d_sm, d_output, precision, layout, stream); break;
    default: throw std::runtime_error("Unsupported tensor rank: " + std::to_string(layout.rank));
  }
  check_cuda(cudaGetLastError(), "merge_tensor_cuda launch failed");
}


} // namespace tlrc
