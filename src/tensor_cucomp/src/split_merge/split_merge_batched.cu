#include "tensor_split_merge_codec.h"
#include "common/common_internal.h"
#include "split_merge/vectorized_io.cuh"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensor_cucomp::split_merge {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

struct AsyncDeviceAllocationGuard {
  void* ptr = nullptr;
  cudaStream_t stream = nullptr;

  AsyncDeviceAllocationGuard() = default;

  AsyncDeviceAllocationGuard(void* allocation, cudaStream_t allocation_stream)
      : ptr(allocation), stream(allocation_stream) {}

  ~AsyncDeviceAllocationGuard() {
    if (ptr != nullptr) {
      if (cudaFreeAsync(ptr, stream) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  AsyncDeviceAllocationGuard(const AsyncDeviceAllocationGuard&) = delete;
  AsyncDeviceAllocationGuard& operator=(const AsyncDeviceAllocationGuard&) = delete;

  void release() {
    ptr = nullptr;
  }
};

constexpr int kBlockSize = 256;
constexpr int64_t kScalarTileElements = kBlockSize * 4;
constexpr int64_t kBf16VectorTileElements =
    kBlockSize * kBf16VectorWidth;
constexpr int64_t kFp16VectorTileElements =
    kBlockSize * kFp16VectorWidth;
constexpr int64_t kFp32VectorTileElements =
    kBlockSize * kFp32VectorWidth;

__device__ __forceinline__ void store_u16_le(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

__device__ __forceinline__ uint16_t load_u16_le(const uint8_t* src) {
  return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

struct DeviceSplitTensorDescriptor {
  const void* input = nullptr;
  uint8_t* exp = nullptr;
  uint8_t* sm = nullptr;
  int rank = 0;
  int64_t sizes[TensorLayout::kMaxRank]{};
  int64_t strides[TensorLayout::kMaxRank]{};
  int64_t storage_offset = 0;
  int is_contiguous = 0;
  int64_t numel = 0;
};

struct DeviceMergeTensorDescriptor {
  const uint8_t* exp = nullptr;
  const uint8_t* sm = nullptr;
  void* output = nullptr;
  int rank = 0;
  int64_t sizes[TensorLayout::kMaxRank]{};
  int64_t strides[TensorLayout::kMaxRank]{};
  int64_t storage_offset = 0;
  int is_contiguous = 0;
  int64_t numel = 0;
};

struct DeviceTileDescriptor {
  std::uint32_t tensor_index = 0;
  int64_t start = 0;
  int64_t count = 0;
};

template <typename DescT>
struct TiledHostGroup {
  std::vector<DescT> descs;
  std::vector<DeviceTileDescriptor> tiles;
};

template <typename DescT>
__device__ __forceinline__ int64_t offset_for_linear(const DescT& d, int64_t linear) {
  if (d.is_contiguous != 0) {
    return d.storage_offset + linear;
  }
  int64_t off = d.storage_offset;
#pragma unroll
  for (int i = TensorLayout::kMaxRank - 1; i >= 0; --i) {
    if (i >= d.rank) {
      continue;
    }
    const int64_t size = d.sizes[i];
    const int64_t cur = linear % size;
    linear /= size;
    off += cur * d.strides[i];
  }
  return off;
}

__global__ void split_batched_fp32_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const float*>(d.input);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(&in[offset_for_linear(d, idx)]));
    d.exp[idx] = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    const uint32_t sm24 = (((bits >> 31) & 0x1u) << 23) | (bits & 0x7FFFFFu);
    d.sm[idx * 3 + 0] = static_cast<uint8_t>(sm24 & 0xFFu);
    d.sm[idx * 3 + 1] = static_cast<uint8_t>((sm24 >> 8) & 0xFFu);
    d.sm[idx * 3 + 2] = static_cast<uint8_t>((sm24 >> 16) & 0xFFu);
  }
}

__global__ void split_batched_fp16_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const uint16_t*>(d.input);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint16_t bits = __ldg(&in[offset_for_linear(d, idx)]);
    d.exp[idx] = static_cast<uint8_t>((bits >> 10) & 0x1Fu);
    store_u16_le(&d.sm[idx * 2], static_cast<uint16_t>((((bits >> 15) & 0x1u) << 10) | (bits & 0x03FFu)));
  }
}

__global__ void split_batched_bf16_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const uint16_t*>(d.input);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint16_t bits = __ldg(&in[offset_for_linear(d, idx)]);
    d.exp[idx] = static_cast<uint8_t>((bits >> 7) & 0xFFu);
    d.sm[idx] = static_cast<uint8_t>((((bits >> 15) & 0x1u) << 7) | (bits & 0x7Fu));
  }
}

__global__ void split_batched_bf16_contig_pack8_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const uint16_t*>(d.input);
  const int64_t pack_count = tile.count / kBf16VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kBf16VectorWidth);
    const uint4 input = load_u128_aligned(
        in + d.storage_offset + idx);
    const Bf16SplitPack8 split = split_bf16_pack8(input);
    store_u64_aligned(d.exp + idx, split.exp);
    store_u64_aligned(d.sm + idx, split.sm);
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kBf16VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint16_t bits = __ldg(&in[d.storage_offset + idx]);
    d.exp[idx] = static_cast<uint8_t>((bits >> 7) & 0xFFu);
    d.sm[idx] = static_cast<uint8_t>(
        (((bits >> 15) & 0x1u) << 7) | (bits & 0x7Fu));
  }
}

__global__ void split_batched_fp16_contig_pack8_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const uint16_t*>(d.input);
  const int64_t pack_count = tile.count / kFp16VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kFp16VectorWidth);
    const uint4 input = load_u128_aligned(
        in + d.storage_offset + idx);
    const Fp16SplitPack8 split = split_fp16_pack8(input);
    store_u64_aligned(d.exp + idx, split.exp);
    store_u128_aligned(d.sm + idx * 2, split.sm);
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kFp16VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint16_t bits = __ldg(&in[d.storage_offset + idx]);
    d.exp[idx] = static_cast<uint8_t>((bits >> 10) & 0x1Fu);
    store_u16_le(
        &d.sm[idx * 2],
        static_cast<uint16_t>(
            (((bits >> 15) & 0x1u) << 10) | (bits & 0x03FFu)));
  }
}

__global__ void split_batched_fp32_contig_pack4_tiled_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  const auto* in = static_cast<const float*>(d.input);
  const int64_t pack_count = tile.count / kFp32VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kFp32VectorWidth);
    const uint4 input = load_u128_aligned(
        in + d.storage_offset + idx);
    const Fp32SplitPack4 split = split_fp32_pack4(input);
    *reinterpret_cast<std::uint32_t*>(d.exp + idx) = split.exp;
    auto* sm_words =
        reinterpret_cast<std::uint32_t*>(d.sm + idx * 3);
    sm_words[0] = split.sm0;
    sm_words[1] = split.sm1;
    sm_words[2] = split.sm2;
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kFp32VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint32_t bits = __ldg(
        reinterpret_cast<const uint32_t*>(&in[d.storage_offset + idx]));
    d.exp[idx] = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    const uint32_t sm24 =
        (((bits >> 31) & 0x1u) << 23) | (bits & 0x7FFFFFu);
    d.sm[idx * 3 + 0] = static_cast<uint8_t>(sm24 & 0xFFu);
    d.sm[idx * 3 + 1] = static_cast<uint8_t>((sm24 >> 8) & 0xFFu);
    d.sm[idx * 3 + 2] = static_cast<uint8_t>((sm24 >> 16) & 0xFFu);
  }
}

__global__ void merge_batched_fp32_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<float*>(d.output);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint32_t sm24 = static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 0])) |
                          (static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 1])) << 8) |
                          (static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 2])) << 16);
    const uint32_t sign = (sm24 >> 23) & 0x1u;
    const uint32_t mant = sm24 & 0x7FFFFFu;
    const uint32_t exp = static_cast<uint32_t>(__ldg(&d.exp[idx]));
    const uint32_t bits = (sign << 31) | (exp << 23) | mant;
    reinterpret_cast<uint32_t*>(out)[offset_for_linear(d, idx)] = bits;
  }
}

__global__ void merge_batched_fp16_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<uint16_t*>(d.output);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint16_t sm = load_u16_le(&d.sm[idx * 2]);
    const uint16_t sign = static_cast<uint16_t>((sm >> 10) & 0x1u);
    const uint16_t mant = static_cast<uint16_t>(sm & 0x03FFu);
    const uint16_t exp = static_cast<uint16_t>(__ldg(&d.exp[idx]) & 0x1Fu);
    out[offset_for_linear(d, idx)] = static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
  }
}

__global__ void merge_batched_bf16_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<uint16_t*>(d.output);
  for (int64_t local = static_cast<int64_t>(threadIdx.x);
       local < tile.count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t idx = tile.start + local;
    const uint8_t sm = __ldg(&d.sm[idx]);
    const uint16_t sign = static_cast<uint16_t>((sm >> 7) & 0x1u);
    const uint16_t mant = static_cast<uint16_t>(sm & 0x7Fu);
    const uint16_t exp = static_cast<uint16_t>(__ldg(&d.exp[idx]));
    out[offset_for_linear(d, idx)] = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
  }
}

__global__ void merge_batched_bf16_contig_pack8_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<uint16_t*>(d.output);
  const int64_t pack_count = tile.count / kBf16VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kBf16VectorWidth);
    const uint2 exp = load_u64_aligned(d.exp + idx);
    const uint2 sm = load_u64_aligned(d.sm + idx);
    const uint4 output = merge_bf16_pack8(exp, sm);
    store_u128_aligned(out + d.storage_offset + idx, output);
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kBf16VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint8_t sm = __ldg(&d.sm[idx]);
    const uint16_t sign = static_cast<uint16_t>((sm >> 7) & 0x1u);
    const uint16_t mant = static_cast<uint16_t>(sm & 0x7Fu);
    const uint16_t exp = static_cast<uint16_t>(__ldg(&d.exp[idx]));
    out[d.storage_offset + idx] =
        static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
  }
}

__global__ void merge_batched_fp16_contig_pack8_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<uint16_t*>(d.output);
  const int64_t pack_count = tile.count / kFp16VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kFp16VectorWidth);
    const uint2 exp = load_u64_aligned(d.exp + idx);
    const uint4 sm = load_u128_aligned(d.sm + idx * 2);
    const uint4 output = merge_fp16_pack8(exp, sm);
    store_u128_aligned(out + d.storage_offset + idx, output);
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kFp16VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint16_t sm = load_u16_le(&d.sm[idx * 2]);
    const uint16_t sign = static_cast<uint16_t>((sm >> 10) & 0x1u);
    const uint16_t mant = static_cast<uint16_t>(sm & 0x03FFu);
    const uint16_t exp =
        static_cast<uint16_t>(__ldg(&d.exp[idx]) & 0x1Fu);
    out[d.storage_offset + idx] =
        static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
  }
}

__global__ void merge_batched_fp32_contig_pack4_tiled_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles,
    std::size_t tile_count) {
  const std::size_t tile_idx = static_cast<std::size_t>(blockIdx.x);
  if (tile_idx >= tile_count) return;
  const auto tile = tiles[tile_idx];
  const auto d = descs[tile.tensor_index];
  auto* out = static_cast<float*>(d.output);
  const int64_t pack_count = tile.count / kFp32VectorWidth;
  const int64_t pack_idx = static_cast<int64_t>(threadIdx.x);
  if (pack_idx < pack_count) {
    const int64_t idx =
        tile.start + pack_idx * static_cast<int64_t>(kFp32VectorWidth);
    const std::uint32_t exp =
        *reinterpret_cast<const std::uint32_t*>(d.exp + idx);
    const auto* sm_words =
        reinterpret_cast<const std::uint32_t*>(d.sm + idx * 3);
    const uint4 output =
        merge_fp32_pack4(exp, sm_words[0], sm_words[1], sm_words[2]);
    store_u128_aligned(out + d.storage_offset + idx, output);
  }

  const int64_t tail_local =
      pack_count * static_cast<int64_t>(kFp32VectorWidth) +
      static_cast<int64_t>(threadIdx.x);
  if (tail_local < tile.count) {
    const int64_t idx = tile.start + tail_local;
    const uint32_t sm24 =
        static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 0])) |
        (static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 1])) << 8) |
        (static_cast<uint32_t>(__ldg(&d.sm[idx * 3 + 2])) << 16);
    const uint32_t sign = (sm24 >> 23) & 0x1u;
    const uint32_t mant = sm24 & 0x7FFFFFu;
    const uint32_t exp = static_cast<uint32_t>(__ldg(&d.exp[idx]));
    const uint32_t bits = (sign << 31) | (exp << 23) | mant;
    reinterpret_cast<uint32_t*>(out)[d.storage_offset + idx] = bits;
  }
}

template <typename DescT>
void append_tiles_for_desc(
    TiledHostGroup<DescT>& group,
    std::uint32_t tensor_index,
    int64_t numel,
    int64_t tile_elements) {
  for (int64_t start = 0; start < numel;) {
    DeviceTileDescriptor tile{};
    tile.tensor_index = tensor_index;
    tile.start = start;
    tile.count = std::min(tile_elements, numel - start);
    group.tiles.push_back(tile);
    start += tile.count;
  }
}

template <typename DescT>
void add_descriptor_to_group(
    TiledHostGroup<DescT>& group,
    const DescT& desc,
    int64_t tile_elements) {
  if (group.descs.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::runtime_error("batched split/merge descriptor count exceeds uint32 range");
  }
  const std::uint32_t tensor_index = static_cast<std::uint32_t>(group.descs.size());
  group.descs.push_back(desc);
  append_tiles_for_desc(group, tensor_index, desc.numel, tile_elements);
}

template <typename DescT>
std::size_t max_desc_bytes(
    const TiledHostGroup<DescT>& a,
    const TiledHostGroup<DescT>& b,
    const TiledHostGroup<DescT>& c,
    const TiledHostGroup<DescT>& d,
    const TiledHostGroup<DescT>& e,
    const TiledHostGroup<DescT>& f) {
  return common::checked_mul(
      std::max(
          std::max(std::max(a.descs.size(), b.descs.size()),
                   std::max(c.descs.size(), d.descs.size())),
          std::max(e.descs.size(), f.descs.size())),
      sizeof(DescT),
      "batched split/merge descriptor bytes");
}

template <typename DescT>
std::size_t max_tile_bytes(
    const TiledHostGroup<DescT>& a,
    const TiledHostGroup<DescT>& b,
    const TiledHostGroup<DescT>& c,
    const TiledHostGroup<DescT>& d,
    const TiledHostGroup<DescT>& e,
    const TiledHostGroup<DescT>& f) {
  return common::checked_mul(
      std::max(
          std::max(std::max(a.tiles.size(), b.tiles.size()),
                   std::max(c.tiles.size(), d.tiles.size())),
          std::max(e.tiles.size(), f.tiles.size())),
      sizeof(DeviceTileDescriptor),
      "batched split/merge tile bytes");
}

template <typename DescT>
void upload_tiled_group_and_launch(
    const TiledHostGroup<DescT>& group,
    DescT* d_descs,
    DeviceTileDescriptor* d_tiles,
    cudaStream_t stream,
    void (*launch_fn)(const DescT*, const DeviceTileDescriptor*, std::size_t, dim3, cudaStream_t)) {
  if (group.descs.empty() || group.tiles.empty()) return;
  if (group.tiles.size() > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
    throw std::runtime_error("batched split/merge tile count exceeds CUDA grid.x range");
  }
  const std::size_t desc_bytes = common::checked_mul(
      group.descs.size(),
      sizeof(DescT),
      "batched split/merge descriptor upload bytes");
  const std::size_t tile_bytes = common::checked_mul(
      group.tiles.size(),
      sizeof(DeviceTileDescriptor),
      "batched split/merge tile upload bytes");
  check_cuda(
      cudaMemcpyAsync(
          d_descs,
          group.descs.data(),
          desc_bytes,
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync batched descriptor upload failed");
  check_cuda(
      cudaMemcpyAsync(
          d_tiles,
          group.tiles.data(),
          tile_bytes,
          cudaMemcpyHostToDevice,
          stream),
      "cudaMemcpyAsync batched tile upload failed");
  const dim3 grid(static_cast<unsigned int>(group.tiles.size()));
  launch_fn(d_descs, d_tiles, group.tiles.size(), grid, stream);
  check_cuda(cudaGetLastError(), "batched split/merge kernel launch failed");
}

bool is_probable_cuda_oom_exception(const std::exception& e) {
  const cudaError_t last_err = cudaPeekAtLastError();
  if (last_err == cudaErrorMemoryAllocation) {
    return true;
  }
  std::string msg = e.what();
  std::transform(msg.begin(), msg.end(), msg.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return msg.find("out of memory") != std::string::npos ||
         msg.find("cudaerrormemoryallocation") != std::string::npos ||
         msg.find("memory allocation") != std::string::npos ||
         msg.find("cudamalloc") != std::string::npos ||
         msg.find("cuda malloc") != std::string::npos;
}

void clear_cuda_error_after_oom() {
  cudaGetLastError();
}

void launch_split_fp32(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_fp32_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_split_fp16(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_fp16_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_split_bf16(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_bf16_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_split_fp32_contig_pack4(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_fp32_contig_pack4_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_split_fp16_contig_pack8(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_fp16_contig_pack8_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_split_bf16_contig_pack8(
    const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  split_batched_bf16_contig_pack8_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_fp32(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_fp32_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_fp16(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_fp16_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_bf16(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_bf16_tiled_kernel<<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_fp32_contig_pack4(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_fp32_contig_pack4_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_fp16_contig_pack8(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_fp16_contig_pack8_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void launch_merge_bf16_contig_pack8(
    const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t,
    std::size_t c,
    dim3 g,
    cudaStream_t s) {
  merge_batched_bf16_contig_pack8_tiled_kernel
      <<<g, kBlockSize, 0, s>>>(d, t, c);
}

void split_tensors_cuda_batched_retry_impl(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats,
    std::size_t depth) {
  try {
    split_tensors_cuda_batched(tensors, stream);
  } catch (const std::exception& e) {
    if (!is_probable_cuda_oom_exception(e) || tensors.size() <= 1) {
      throw;
    }
    clear_cuda_error_after_oom();
    if (retry_stats != nullptr) {
      retry_stats->oom_retry_count += 1;
      retry_stats->oom_retry_split_count += 1;
      retry_stats->oom_retry_max_depth =
          std::max(retry_stats->oom_retry_max_depth, depth + 1);
    }
    const std::size_t mid = tensors.size() / 2;
    std::vector<SplitTensorDescriptor> left(tensors.begin(), tensors.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<SplitTensorDescriptor> right(tensors.begin() + static_cast<std::ptrdiff_t>(mid), tensors.end());
    split_tensors_cuda_batched_retry_impl(left, stream, retry_stats, depth + 1);
    split_tensors_cuda_batched_retry_impl(right, stream, retry_stats, depth + 1);
  }
}

void merge_tensors_cuda_batched_retry_impl(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats,
    std::size_t depth) {
  try {
    merge_tensors_cuda_batched(tensors, stream);
  } catch (const std::exception& e) {
    if (!is_probable_cuda_oom_exception(e) || tensors.size() <= 1) {
      throw;
    }
    clear_cuda_error_after_oom();
    if (retry_stats != nullptr) {
      retry_stats->oom_retry_count += 1;
      retry_stats->oom_retry_split_count += 1;
      retry_stats->oom_retry_max_depth =
          std::max(retry_stats->oom_retry_max_depth, depth + 1);
    }
    const std::size_t mid = tensors.size() / 2;
    std::vector<MergeTensorDescriptor> left(tensors.begin(), tensors.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<MergeTensorDescriptor> right(tensors.begin() + static_cast<std::ptrdiff_t>(mid), tensors.end());
    merge_tensors_cuda_batched_retry_impl(left, stream, retry_stats, depth + 1);
    merge_tensors_cuda_batched_retry_impl(right, stream, retry_stats, depth + 1);
  }
}

} // namespace

void split_tensors_cuda_batched(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream) {
  TiledHostGroup<DeviceSplitTensorDescriptor> fp32;
  TiledHostGroup<DeviceSplitTensorDescriptor> fp16;
  TiledHostGroup<DeviceSplitTensorDescriptor> bf16;
  TiledHostGroup<DeviceSplitTensorDescriptor> fp32_contig_pack4;
  TiledHostGroup<DeviceSplitTensorDescriptor> fp16_contig_pack8;
  TiledHostGroup<DeviceSplitTensorDescriptor> bf16_contig_pack8;
  for (const auto& t : tensors) {
    const int64_t numel = static_cast<int64_t>(t.layout.numel());
    static_cast<void>(t.layout.required_storage_elems());
    if (numel == 0) continue;
    if (!t.d_input || !t.d_exp || !t.d_sm) {
      throw std::runtime_error("split_tensors_cuda_batched: null pointer");
    }
    DeviceSplitTensorDescriptor d{};
    d.input = t.d_input;
    d.exp = t.d_exp;
    d.sm = t.d_sm;
    d.rank = t.layout.rank;
    d.storage_offset = t.layout.storage_offset;
    d.is_contiguous = t.layout.is_contiguous ? 1 : 0;
    d.numel = numel;
    for (int i = 0; i < TensorLayout::kMaxRank; ++i) {
      d.sizes[i] = t.layout.sizes[i];
      d.strides[i] = t.layout.strides[i];
    }
    switch (t.precision) {
      case TensorPrecision::FP32:
        if (d.is_contiguous != 0 &&
            d.numel >= kFp32VectorWidth &&
            can_vectorize_fp32_split(
                static_cast<const float*>(d.input) + d.storage_offset,
                d.exp,
                d.sm)) {
          add_descriptor_to_group(
              fp32_contig_pack4,
              d,
              kFp32VectorTileElements);
        } else {
          add_descriptor_to_group(fp32, d, kScalarTileElements);
        }
        break;
      case TensorPrecision::FP16:
        if (d.is_contiguous != 0 &&
            d.numel >= kFp16VectorWidth &&
            can_vectorize_fp16_split(
                static_cast<const uint16_t*>(d.input) + d.storage_offset,
                d.exp,
                d.sm)) {
          add_descriptor_to_group(
              fp16_contig_pack8,
              d,
              kFp16VectorTileElements);
        } else {
          add_descriptor_to_group(fp16, d, kScalarTileElements);
        }
        break;
      case TensorPrecision::BF16:
        if (d.is_contiguous != 0 &&
            d.numel >= kBf16VectorWidth &&
            can_vectorize_bf16_split(
                static_cast<const uint16_t*>(d.input) + d.storage_offset,
                d.exp,
                d.sm)) {
          add_descriptor_to_group(
              bf16_contig_pack8,
              d,
              kBf16VectorTileElements);
        } else {
          add_descriptor_to_group(bf16, d, kScalarTileElements);
        }
        break;
    }
  }

  const std::size_t desc_bytes = max_desc_bytes(
      fp32,
      fp16,
      bf16,
      fp32_contig_pack4,
      fp16_contig_pack8,
      bf16_contig_pack8);
  const std::size_t tile_bytes = max_tile_bytes(
      fp32,
      fp16,
      bf16,
      fp32_contig_pack4,
      fp16_contig_pack8,
      bf16_contig_pack8);
  if (desc_bytes == 0 || tile_bytes == 0) return;

  DeviceSplitTensorDescriptor* d_descs = nullptr;
  DeviceTileDescriptor* d_tiles = nullptr;
  check_cuda(
      cudaMallocAsync(reinterpret_cast<void**>(&d_descs), desc_bytes, stream),
      "cudaMallocAsync batched split descriptors failed");
  AsyncDeviceAllocationGuard desc_guard{d_descs, stream};
  check_cuda(
      cudaMallocAsync(reinterpret_cast<void**>(&d_tiles), tile_bytes, stream),
      "cudaMallocAsync batched split tiles failed");
  AsyncDeviceAllocationGuard tile_guard{d_tiles, stream};

  upload_tiled_group_and_launch(
      fp32, d_descs, d_tiles, stream, launch_split_fp32);
  upload_tiled_group_and_launch(
      fp16, d_descs, d_tiles, stream, launch_split_fp16);
  upload_tiled_group_and_launch(
      bf16, d_descs, d_tiles, stream, launch_split_bf16);
  upload_tiled_group_and_launch(
      fp32_contig_pack4,
      d_descs,
      d_tiles,
      stream,
      launch_split_fp32_contig_pack4);
  upload_tiled_group_and_launch(
      fp16_contig_pack8,
      d_descs,
      d_tiles,
      stream,
      launch_split_fp16_contig_pack8);
  upload_tiled_group_and_launch(
      bf16_contig_pack8,
      d_descs,
      d_tiles,
      stream,
      launch_split_bf16_contig_pack8);

  check_cuda(
      cudaFreeAsync(d_tiles, stream),
      "cudaFreeAsync batched split tiles failed");
  tile_guard.release();
  check_cuda(
      cudaFreeAsync(d_descs, stream),
      "cudaFreeAsync batched split descriptors failed");
  desc_guard.release();
}

void merge_tensors_cuda_batched(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream) {
  TiledHostGroup<DeviceMergeTensorDescriptor> fp32;
  TiledHostGroup<DeviceMergeTensorDescriptor> fp16;
  TiledHostGroup<DeviceMergeTensorDescriptor> bf16;
  TiledHostGroup<DeviceMergeTensorDescriptor> fp32_contig_pack4;
  TiledHostGroup<DeviceMergeTensorDescriptor> fp16_contig_pack8;
  TiledHostGroup<DeviceMergeTensorDescriptor> bf16_contig_pack8;
  for (const auto& t : tensors) {
    const int64_t numel = static_cast<int64_t>(t.layout.numel());
    static_cast<void>(t.layout.required_storage_elems());
    if (numel == 0) continue;
    if (!t.d_exp || !t.d_sm || !t.d_output) {
      throw std::runtime_error("merge_tensors_cuda_batched: null pointer");
    }
    DeviceMergeTensorDescriptor d{};
    d.exp = t.d_exp;
    d.sm = t.d_sm;
    d.output = t.d_output;
    d.rank = t.layout.rank;
    d.storage_offset = t.layout.storage_offset;
    d.is_contiguous = t.layout.is_contiguous ? 1 : 0;
    d.numel = numel;
    for (int i = 0; i < TensorLayout::kMaxRank; ++i) {
      d.sizes[i] = t.layout.sizes[i];
      d.strides[i] = t.layout.strides[i];
    }
    switch (t.precision) {
      case TensorPrecision::FP32:
        if (d.is_contiguous != 0 &&
            d.numel >= kFp32VectorWidth &&
            can_vectorize_fp32_merge(
                d.exp,
                d.sm,
                static_cast<float*>(d.output) + d.storage_offset)) {
          add_descriptor_to_group(
              fp32_contig_pack4,
              d,
              kFp32VectorTileElements);
        } else {
          add_descriptor_to_group(fp32, d, kScalarTileElements);
        }
        break;
      case TensorPrecision::FP16:
        if (d.is_contiguous != 0 &&
            d.numel >= kFp16VectorWidth &&
            can_vectorize_fp16_merge(
                d.exp,
                d.sm,
                static_cast<uint16_t*>(d.output) + d.storage_offset)) {
          add_descriptor_to_group(
              fp16_contig_pack8,
              d,
              kFp16VectorTileElements);
        } else {
          add_descriptor_to_group(fp16, d, kScalarTileElements);
        }
        break;
      case TensorPrecision::BF16:
        if (d.is_contiguous != 0 &&
            d.numel >= kBf16VectorWidth &&
            can_vectorize_bf16_merge(
                d.exp,
                d.sm,
                static_cast<uint16_t*>(d.output) + d.storage_offset)) {
          add_descriptor_to_group(
              bf16_contig_pack8,
              d,
              kBf16VectorTileElements);
        } else {
          add_descriptor_to_group(bf16, d, kScalarTileElements);
        }
        break;
    }
  }

  const std::size_t desc_bytes = max_desc_bytes(
      fp32,
      fp16,
      bf16,
      fp32_contig_pack4,
      fp16_contig_pack8,
      bf16_contig_pack8);
  const std::size_t tile_bytes = max_tile_bytes(
      fp32,
      fp16,
      bf16,
      fp32_contig_pack4,
      fp16_contig_pack8,
      bf16_contig_pack8);
  if (desc_bytes == 0 || tile_bytes == 0) return;

  DeviceMergeTensorDescriptor* d_descs = nullptr;
  DeviceTileDescriptor* d_tiles = nullptr;
  check_cuda(
      cudaMallocAsync(reinterpret_cast<void**>(&d_descs), desc_bytes, stream),
      "cudaMallocAsync batched merge descriptors failed");
  AsyncDeviceAllocationGuard desc_guard{d_descs, stream};
  check_cuda(
      cudaMallocAsync(reinterpret_cast<void**>(&d_tiles), tile_bytes, stream),
      "cudaMallocAsync batched merge tiles failed");
  AsyncDeviceAllocationGuard tile_guard{d_tiles, stream};

  upload_tiled_group_and_launch(
      fp32, d_descs, d_tiles, stream, launch_merge_fp32);
  upload_tiled_group_and_launch(
      fp16, d_descs, d_tiles, stream, launch_merge_fp16);
  upload_tiled_group_and_launch(
      bf16, d_descs, d_tiles, stream, launch_merge_bf16);
  upload_tiled_group_and_launch(
      fp32_contig_pack4,
      d_descs,
      d_tiles,
      stream,
      launch_merge_fp32_contig_pack4);
  upload_tiled_group_and_launch(
      fp16_contig_pack8,
      d_descs,
      d_tiles,
      stream,
      launch_merge_fp16_contig_pack8);
  upload_tiled_group_and_launch(
      bf16_contig_pack8,
      d_descs,
      d_tiles,
      stream,
      launch_merge_bf16_contig_pack8);

  check_cuda(
      cudaFreeAsync(d_tiles, stream),
      "cudaFreeAsync batched merge tiles failed");
  tile_guard.release();
  check_cuda(
      cudaFreeAsync(d_descs, stream),
      "cudaFreeAsync batched merge descriptors failed");
  desc_guard.release();
}

void split_tensors_cuda_batched_with_oom_retry(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats) {
  if (retry_stats != nullptr) {
    *retry_stats = SplitMergeRetryStats{};
  }
  split_tensors_cuda_batched_retry_impl(tensors, stream, retry_stats, 0);
}

void merge_tensors_cuda_batched_with_oom_retry(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats) {
  if (retry_stats != nullptr) {
    *retry_stats = SplitMergeRetryStats{};
  }
  merge_tensors_cuda_batched_retry_impl(tensors, stream, retry_stats, 0);
}


} // namespace tensor_cucomp::split_merge

namespace tensor_cucomp {

void split_tensors_cuda_batched(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream) {
  split_merge::split_tensors_cuda_batched(tensors, stream);
}

void merge_tensors_cuda_batched(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream) {
  split_merge::merge_tensors_cuda_batched(tensors, stream);
}

void split_tensors_cuda_batched_with_oom_retry(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats) {
  split_merge::split_tensors_cuda_batched_with_oom_retry(tensors, stream, retry_stats);
}

void merge_tensors_cuda_batched_with_oom_retry(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream,
    SplitMergeRetryStats* retry_stats) {
  split_merge::merge_tensors_cuda_batched_with_oom_retry(tensors, stream, retry_stats);
}

} // namespace tensor_cucomp
