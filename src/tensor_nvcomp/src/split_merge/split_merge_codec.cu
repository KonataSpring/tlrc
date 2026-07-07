#include "tensor_split_merge_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace tensor_nvcomp {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

constexpr int kBlockSize = 256;

inline std::size_t product_sizes(const TensorLayout& layout) {
  std::size_t out = 1;
  for (int i = 0; i < layout.rank; ++i) {
    out *= static_cast<std::size_t>(layout.sizes[i]);
  }
  return out;
}

template <int N>
struct StridedIndex {
  int64_t sizes[N];
  int64_t strides[N];
  int64_t storage_offset;
  bool is_contig;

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
  for (int i = 0; i < N; ++i) {
    ix.sizes[i] = (i < layout.rank) ? layout.sizes[i] : 1;
    ix.strides[i] = (i < layout.rank) ? layout.strides[i] : 1;
  }
  return ix;
}

__device__ __forceinline__ void store_u16_le(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

__device__ __forceinline__ uint16_t load_u16_le(const uint8_t* src) {
  return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

template <int N>
__global__ void pack_bf16_kernel(
    const uint16_t* __restrict__ in,
    StridedIndex<N> ix,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint16_t bits = __ldg(&in[ix.offset(idx)]);
  exp_out[idx] = static_cast<uint8_t>((bits >> 7) & 0xFFu);
  sm_out[idx] = static_cast<uint8_t>((((bits >> 15) & 0x1u) << 7) | (bits & 0x7Fu));
}

template <int N>
__global__ void pack_bf16_kernel_vec2(
    const uint16_t* __restrict__ in,
    StridedIndex<N> ix,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
  if (idx >= numel) return;
  const int64_t off0 = ix.offset(idx);
  const uint16_t bits0 = __ldg(&in[off0]);
  exp_out[idx] = static_cast<uint8_t>((bits0 >> 7) & 0xFFu);
  sm_out[idx] = static_cast<uint8_t>((((bits0 >> 15) & 0x1u) << 7) | (bits0 & 0x7Fu));
  if (idx + 1 < numel) {
    const uint16_t bits1 = __ldg(&in[off0 + 1]);
    exp_out[idx + 1] = static_cast<uint8_t>((bits1 >> 7) & 0xFFu);
    sm_out[idx + 1] = static_cast<uint8_t>((((bits1 >> 15) & 0x1u) << 7) | (bits1 & 0x7Fu));
  }
}

template <int N>
__global__ void unpack_bf16_kernel(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    StridedIndex<N> ix,
    uint16_t* __restrict__ out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint8_t sm = __ldg(&sm_in[idx]);
  const uint16_t sign = static_cast<uint16_t>((sm >> 7) & 0x1u);
  const uint16_t mant = static_cast<uint16_t>(sm & 0x7Fu);
  const uint16_t exp = static_cast<uint16_t>(__ldg(&exp_in[idx]));
  out[ix.offset(idx)] = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
}

template <int N>
__global__ void unpack_bf16_kernel_vec2(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    StridedIndex<N> ix,
    uint16_t* __restrict__ out,
    int64_t numel) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
  if (idx >= numel) return;
  const uint8_t sm0 = __ldg(&sm_in[idx]);
  const uint16_t sign0 = static_cast<uint16_t>((sm0 >> 7) & 0x1u);
  const uint16_t mant0 = static_cast<uint16_t>(sm0 & 0x7Fu);
  const uint16_t exp0 = static_cast<uint16_t>(__ldg(&exp_in[idx]));
  const int64_t off0 = ix.offset(idx);
  out[off0] = static_cast<uint16_t>((sign0 << 15) | (exp0 << 7) | mant0);
  if (idx + 1 < numel) {
    const uint8_t sm1 = __ldg(&sm_in[idx + 1]);
    const uint16_t sign1 = static_cast<uint16_t>((sm1 >> 7) & 0x1u);
    const uint16_t mant1 = static_cast<uint16_t>(sm1 & 0x7Fu);
    const uint16_t exp1 = static_cast<uint16_t>(__ldg(&exp_in[idx + 1]));
    out[off0 + 1] = static_cast<uint16_t>((sign1 << 15) | (exp1 << 7) | mant1);
  }
}

template <int N>
__global__ void pack_fp16_kernel(
    const uint16_t* __restrict__ in,
    StridedIndex<N> ix,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint16_t bits = __ldg(&in[ix.offset(idx)]);
  exp_out[idx] = static_cast<uint8_t>((bits >> 10) & 0x1Fu);
  store_u16_le(&sm_out[idx * 2], static_cast<uint16_t>((((bits >> 15) & 0x1u) << 10) | (bits & 0x03FFu)));
}

template <int N>
__global__ void unpack_fp16_kernel(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    StridedIndex<N> ix,
    uint16_t* __restrict__ out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint16_t sm = load_u16_le(&sm_in[idx * 2]);
  const uint16_t sign = static_cast<uint16_t>((sm >> 10) & 0x1u);
  const uint16_t mant = static_cast<uint16_t>(sm & 0x03FFu);
  const uint16_t exp = static_cast<uint16_t>(__ldg(&exp_in[idx]) & 0x1Fu);
  out[ix.offset(idx)] = static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
}

template <int N>
__global__ void pack_fp32_kernel(
    const float* __restrict__ in,
    StridedIndex<N> ix,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(&in[ix.offset(idx)]));
  exp_out[idx] = static_cast<uint8_t>((bits >> 23) & 0xFFu);
  const uint32_t sm24 = (((bits >> 31) & 0x1u) << 23) | (bits & 0x7FFFFFu);
  sm_out[idx * 3 + 0] = static_cast<uint8_t>(sm24 & 0xFFu);
  sm_out[idx * 3 + 1] = static_cast<uint8_t>((sm24 >> 8) & 0xFFu);
  sm_out[idx * 3 + 2] = static_cast<uint8_t>((sm24 >> 16) & 0xFFu);
}

template <int N>
__global__ void unpack_fp32_kernel(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    StridedIndex<N> ix,
    float* __restrict__ out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint32_t sm24 = static_cast<uint32_t>(__ldg(&sm_in[idx * 3 + 0])) |
                        (static_cast<uint32_t>(__ldg(&sm_in[idx * 3 + 1])) << 8) |
                        (static_cast<uint32_t>(__ldg(&sm_in[idx * 3 + 2])) << 16);
  const uint32_t sign = (sm24 >> 23) & 0x1u;
  const uint32_t mant = sm24 & 0x7FFFFFu;
  const uint32_t exp = static_cast<uint32_t>(__ldg(&exp_in[idx]));
  const uint32_t bits = (sign << 31) | (exp << 23) | mant;
  reinterpret_cast<uint32_t*>(out)[ix.offset(idx)] = bits;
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
  const dim3 grid(static_cast<unsigned int>((numel + kBlockSize - 1) / kBlockSize));
  const dim3 grid2(static_cast<unsigned int>(((numel + 1) / 2 + kBlockSize - 1) / kBlockSize));

  switch (precision) {
    case TensorPrecision::BF16:
      if (layout.is_contiguous && numel >= 2) {
        pack_bf16_kernel_vec2<N><<<grid2, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      } else {
        pack_bf16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      }
      break;
    case TensorPrecision::FP16:
      pack_fp16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
          static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      break;
    case TensorPrecision::FP32:
      pack_fp32_kernel<N><<<grid, kBlockSize, 0, stream>>>(
          static_cast<const float*>(d_input), ix, d_exp, d_sm, numel);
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
  const dim3 grid(static_cast<unsigned int>((numel + kBlockSize - 1) / kBlockSize));
  const dim3 grid2(static_cast<unsigned int>(((numel + 1) / 2 + kBlockSize - 1) / kBlockSize));

  switch (precision) {
    case TensorPrecision::BF16:
      if (layout.is_contiguous && numel >= 2) {
        unpack_bf16_kernel_vec2<N><<<grid2, kBlockSize, 0, stream>>>(
            d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      } else {
        unpack_bf16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      }
      break;
    case TensorPrecision::FP16:
      unpack_fp16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
          d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      break;
    case TensorPrecision::FP32:
      unpack_fp32_kernel<N><<<grid, kBlockSize, 0, stream>>>(
          d_exp, d_sm, ix, static_cast<float*>(d_output), numel);
      break;
  }
}

} // namespace

std::size_t TensorLayout::numel() const {
  return product_sizes(*this);
}

std::size_t TensorLayout::required_storage_elems() const {
  int64_t max_off = storage_offset;
  for (int i = 0; i < rank; ++i) {
    if (sizes[i] <= 0) return 0;
    max_off += (sizes[i] - 1) * strides[i];
  }
  return static_cast<std::size_t>(max_off + 1);
}

SplitEncoding split_encoding_for_precision(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return {1, 3};
    case TensorPrecision::FP16: return {1, 2};
    case TensorPrecision::BF16: return {1, 1};
  }
  throw std::runtime_error("Unsupported precision");
}

std::size_t storage_element_size(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return 4;
    case TensorPrecision::FP16: return 2;
    case TensorPrecision::BF16: return 2;
  }
  throw std::runtime_error("Unsupported precision");
}

std::string tensor_precision_to_string(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: return "fp32";
    case TensorPrecision::FP16: return "fp16";
    case TensorPrecision::BF16: return "bf16";
  }
  throw std::runtime_error("Unsupported precision");
}

TensorPrecision tensor_precision_from_string(const std::string& s) {
  if (s == "fp32") return TensorPrecision::FP32;
  if (s == "fp16") return TensorPrecision::FP16;
  if (s == "bf16") return TensorPrecision::BF16;
  throw std::runtime_error("Unsupported precision string: " + s);
}

TensorLayout make_contiguous_layout(std::size_t storage_numel) {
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
  if (sizes.empty()) {
    throw std::runtime_error("sizes must not be empty");
  }
  if (!strides.empty() && sizes.size() != strides.size()) {
    throw std::runtime_error("sizes/strides rank mismatch");
  }
  if (sizes.size() > static_cast<std::size_t>(TensorLayout::kMaxRank)) {
    throw std::runtime_error("rank exceeds kMaxRank");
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
      running *= sizes[static_cast<std::size_t>(i)];
    }
  }

  layout.is_contiguous = true;
  int64_t expect = 1;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
    layout.sizes[i] = sizes[static_cast<std::size_t>(i)];
    layout.strides[i] = used_strides[static_cast<std::size_t>(i)];
    if (layout.strides[i] != expect) layout.is_contiguous = false;
    expect *= layout.sizes[i];
  }
  return layout;
}

void split_tensor_cuda(
    const void* d_input,
    uint8_t* d_exp,
    uint8_t* d_sm,
    TensorPrecision precision,
    const TensorLayout& layout,
    cudaStream_t stream) {
  if (!d_input || !d_exp || !d_sm) {
    throw std::runtime_error("split_tensor_cuda: null pointer");
  }
  if (layout.numel() == 0) return;

  switch (layout.rank) {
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
  if (!d_exp || !d_sm || !d_output) {
    throw std::runtime_error("merge_tensor_cuda: null pointer");
  }
  if (layout.numel() == 0) return;

  switch (layout.rank) {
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


} // namespace tensor_nvcomp
