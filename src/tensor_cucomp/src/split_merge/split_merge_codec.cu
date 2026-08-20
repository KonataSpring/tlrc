#include "tensor_split_merge_codec.h"
#include "split_merge/vectorized_io.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tensor_cucomp {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

constexpr int kBlockSize = 256;

inline std::size_t product_sizes(const TensorLayout& layout) {
  if (layout.rank <= 0 || layout.rank > TensorLayout::kMaxRank) {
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

__global__ void pack_bf16_kernel_vec8(
    const uint16_t* __restrict__ in,
    int64_t storage_offset,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kBf16VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const auto input = split_merge::load_u128_aligned(
        in + storage_offset + idx);
    const auto result = split_merge::split_bf16_pack8(input);
    split_merge::store_u64_aligned(exp_out + idx, result.exp);
    split_merge::store_u64_aligned(sm_out + idx, result.sm);
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint16_t bits = __ldg(&in[storage_offset + tail_idx]);
      exp_out[tail_idx] = static_cast<uint8_t>((bits >> 7) & 0xFFu);
      sm_out[tail_idx] = static_cast<uint8_t>(
          (((bits >> 15) & 0x1u) << 7) | (bits & 0x7Fu));
    }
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

__global__ void unpack_bf16_kernel_vec8(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    int64_t storage_offset,
    uint16_t* __restrict__ out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kBf16VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const auto exp = split_merge::load_u64_aligned(exp_in + idx);
    const auto sm = split_merge::load_u64_aligned(sm_in + idx);
    split_merge::store_u128_aligned(
        out + storage_offset + idx,
        split_merge::merge_bf16_pack8(exp, sm));
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint8_t sm = __ldg(&sm_in[tail_idx]);
      const uint16_t sign = static_cast<uint16_t>((sm >> 7) & 0x1u);
      const uint16_t mant = static_cast<uint16_t>(sm & 0x7Fu);
      const uint16_t exp = static_cast<uint16_t>(__ldg(&exp_in[tail_idx]));
      out[storage_offset + tail_idx] =
          static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
    }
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

__global__ void pack_fp16_kernel_vec8(
    const uint16_t* __restrict__ in,
    int64_t storage_offset,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kFp16VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const auto input = split_merge::load_u128_aligned(
        in + storage_offset + idx);
    const auto result = split_merge::split_fp16_pack8(input);
    split_merge::store_u64_aligned(exp_out + idx, result.exp);
    split_merge::store_u128_aligned(sm_out + idx * 2, result.sm);
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint16_t bits = __ldg(&in[storage_offset + tail_idx]);
      exp_out[tail_idx] = static_cast<uint8_t>((bits >> 10) & 0x1Fu);
      store_u16_le(
          &sm_out[tail_idx * 2],
          static_cast<uint16_t>(
              (((bits >> 15) & 0x1u) << 10) | (bits & 0x03FFu)));
    }
  }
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

__global__ void unpack_fp16_kernel_vec8(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    int64_t storage_offset,
    uint16_t* __restrict__ out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kFp16VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const auto exp = split_merge::load_u64_aligned(exp_in + idx);
    const auto sm = split_merge::load_u128_aligned(sm_in + idx * 2);
    split_merge::store_u128_aligned(
        out + storage_offset + idx,
        split_merge::merge_fp16_pack8(exp, sm));
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint16_t sm = load_u16_le(&sm_in[tail_idx * 2]);
      const uint16_t sign = static_cast<uint16_t>((sm >> 10) & 0x1u);
      const uint16_t mant = static_cast<uint16_t>(sm & 0x03FFu);
      const uint16_t exp =
          static_cast<uint16_t>(__ldg(&exp_in[tail_idx]) & 0x1Fu);
      out[storage_offset + tail_idx] =
          static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
    }
  }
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

__global__ void pack_fp32_kernel_vec4(
    const float* __restrict__ in,
    int64_t storage_offset,
    uint8_t* __restrict__ exp_out,
    uint8_t* __restrict__ sm_out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kFp32VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const auto input = split_merge::load_u128_aligned(
        in + storage_offset + idx);
    const auto result = split_merge::split_fp32_pack4(input);
    reinterpret_cast<uint32_t*>(exp_out)[pack_idx] = result.exp;
    auto* sm_words = reinterpret_cast<uint32_t*>(sm_out + idx * 3);
    sm_words[0] = result.sm0;
    sm_words[1] = result.sm1;
    sm_words[2] = result.sm2;
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint32_t bits = __ldg(
          reinterpret_cast<const uint32_t*>(
              &in[storage_offset + tail_idx]));
      exp_out[tail_idx] = static_cast<uint8_t>((bits >> 23) & 0xFFu);
      const uint32_t sm24 =
          (((bits >> 31) & 0x1u) << 23) | (bits & 0x7FFFFFu);
      sm_out[tail_idx * 3 + 0] = static_cast<uint8_t>(sm24 & 0xFFu);
      sm_out[tail_idx * 3 + 1] =
          static_cast<uint8_t>((sm24 >> 8) & 0xFFu);
      sm_out[tail_idx * 3 + 2] =
          static_cast<uint8_t>((sm24 >> 16) & 0xFFu);
    }
  }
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

__global__ void unpack_fp32_kernel_vec4(
    const uint8_t* __restrict__ exp_in,
    const uint8_t* __restrict__ sm_in,
    int64_t storage_offset,
    float* __restrict__ out,
    int64_t numel) {
  constexpr int64_t kWidth = split_merge::kFp32VectorWidth;
  const int64_t pack_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t idx = pack_idx * kWidth;
  if (idx >= numel) return;

  if (idx <= numel - kWidth) {
    const uint32_t exp = reinterpret_cast<const uint32_t*>(exp_in)[pack_idx];
    const auto* sm_words =
        reinterpret_cast<const uint32_t*>(sm_in + idx * 3);
    split_merge::store_u128_aligned(
        out + storage_offset + idx,
        split_merge::merge_fp32_pack4(
            exp, sm_words[0], sm_words[1], sm_words[2]));
    return;
  }

#pragma unroll
  for (int64_t lane = 0; lane < kWidth; ++lane) {
    const int64_t tail_idx = idx + lane;
    if (tail_idx < numel) {
      const uint32_t sm24 =
          static_cast<uint32_t>(__ldg(&sm_in[tail_idx * 3 + 0])) |
          (static_cast<uint32_t>(__ldg(&sm_in[tail_idx * 3 + 1])) << 8) |
          (static_cast<uint32_t>(__ldg(&sm_in[tail_idx * 3 + 2])) << 16);
      const uint32_t sign = (sm24 >> 23) & 0x1u;
      const uint32_t mant = sm24 & 0x7FFFFFu;
      const uint32_t exp =
          static_cast<uint32_t>(__ldg(&exp_in[tail_idx]));
      const uint32_t bits = (sign << 31) | (exp << 23) | mant;
      reinterpret_cast<uint32_t*>(out)[storage_offset + tail_idx] = bits;
    }
  }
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
  const dim3 grid = make_1d_grid(numel, 1);

  switch (precision) {
    case TensorPrecision::BF16:
      if (layout.is_contiguous &&
          numel >= split_merge::kBf16VectorWidth &&
          split_merge::can_vectorize_bf16_split(
              static_cast<const uint16_t*>(d_input) + layout.storage_offset,
              d_exp,
              d_sm)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kBf16VectorWidth);
        pack_bf16_kernel_vec8<<<vector_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input),
            layout.storage_offset,
            d_exp,
            d_sm,
            numel);
      } else {
        pack_bf16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      }
      break;
    case TensorPrecision::FP16:
      if (layout.is_contiguous &&
          numel >= split_merge::kFp16VectorWidth &&
          split_merge::can_vectorize_fp16_split(
              static_cast<const uint16_t*>(d_input) + layout.storage_offset,
              d_exp,
              d_sm)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kFp16VectorWidth);
        pack_fp16_kernel_vec8<<<vector_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input),
            layout.storage_offset,
            d_exp,
            d_sm,
            numel);
      } else {
        pack_fp16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const uint16_t*>(d_input), ix, d_exp, d_sm, numel);
      }
      break;
    case TensorPrecision::FP32:
      if (layout.is_contiguous &&
          numel >= split_merge::kFp32VectorWidth &&
          split_merge::can_vectorize_fp32_split(
              static_cast<const float*>(d_input) + layout.storage_offset,
              d_exp,
              d_sm)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kFp32VectorWidth);
        pack_fp32_kernel_vec4<<<vector_grid, kBlockSize, 0, stream>>>(
            static_cast<const float*>(d_input),
            layout.storage_offset,
            d_exp,
            d_sm,
            numel);
      } else {
        pack_fp32_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const float*>(d_input), ix, d_exp, d_sm, numel);
      }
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
  const dim3 grid = make_1d_grid(numel, 1);

  switch (precision) {
    case TensorPrecision::BF16:
      if (layout.is_contiguous &&
          numel >= split_merge::kBf16VectorWidth &&
          split_merge::can_vectorize_bf16_merge(
              d_exp,
              d_sm,
              static_cast<uint16_t*>(d_output) + layout.storage_offset)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kBf16VectorWidth);
        unpack_bf16_kernel_vec8<<<vector_grid, kBlockSize, 0, stream>>>(
            d_exp,
            d_sm,
            layout.storage_offset,
            static_cast<uint16_t*>(d_output),
            numel);
      } else {
        unpack_bf16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      }
      break;
    case TensorPrecision::FP16:
      if (layout.is_contiguous &&
          numel >= split_merge::kFp16VectorWidth &&
          split_merge::can_vectorize_fp16_merge(
              d_exp,
              d_sm,
              static_cast<uint16_t*>(d_output) + layout.storage_offset)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kFp16VectorWidth);
        unpack_fp16_kernel_vec8<<<vector_grid, kBlockSize, 0, stream>>>(
            d_exp,
            d_sm,
            layout.storage_offset,
            static_cast<uint16_t*>(d_output),
            numel);
      } else {
        unpack_fp16_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            d_exp, d_sm, ix, static_cast<uint16_t*>(d_output), numel);
      }
      break;
    case TensorPrecision::FP32:
      if (layout.is_contiguous &&
          numel >= split_merge::kFp32VectorWidth &&
          split_merge::can_vectorize_fp32_merge(
              d_exp,
              d_sm,
              static_cast<float*>(d_output) + layout.storage_offset)) {
        const dim3 vector_grid =
            make_1d_grid(numel, split_merge::kFp32VectorWidth);
        unpack_fp32_kernel_vec4<<<vector_grid, kBlockSize, 0, stream>>>(
            d_exp,
            d_sm,
            layout.storage_offset,
            static_cast<float*>(d_output),
            numel);
      } else {
        unpack_fp32_kernel<N><<<grid, kBlockSize, 0, stream>>>(
            d_exp, d_sm, ix, static_cast<float*>(d_output), numel);
      }
      break;
  }
}

} // namespace

std::size_t TensorLayout::numel() const {
  return product_sizes(*this);
}

std::size_t TensorLayout::required_storage_elems() const {
  if (rank <= 0 || rank > TensorLayout::kMaxRank) {
    throw std::invalid_argument("TensorLayout has an invalid rank");
  }
  if (storage_offset < 0) {
    throw std::invalid_argument("TensorLayout has a negative storage_offset");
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
  if (sizes.empty()) {
    throw std::runtime_error("sizes must not be empty");
  }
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
  if (numel == 0) return;
  if (!d_input || !d_exp || !d_sm) {
    throw std::runtime_error("split_tensor_cuda: null pointer");
  }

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
  const std::size_t numel = layout.numel();
  static_cast<void>(layout.required_storage_elems());
  if (numel == 0) return;
  if (!d_exp || !d_sm || !d_output) {
    throw std::runtime_error("merge_tensor_cuda: null pointer");
  }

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


} // namespace tensor_cucomp
