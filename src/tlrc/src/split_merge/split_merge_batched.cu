#include "tlrc/split_merge.h"
#include "split_merge/capabilities.h"
#include "common/common_internal.h"
#include "split_merge/cluster_packing.cuh"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tlrc::split_merge {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw common::CudaError(err, msg);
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

struct DeviceSplitTensorDescriptor {
  const void* input = nullptr;
  uint8_t* exp = nullptr;
  uint8_t* sm = nullptr;
  int rank = 0;
  int64_t sizes[TensorLayout::kMaxRank]{};
  int64_t strides[TensorLayout::kMaxRank]{};
  int64_t storage_offset = 0;
  int is_contiguous = 0;
  int64_t inner_run = 1;
  std::uint32_t alignment_elements = 0;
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
  int64_t inner_run = 1;
  std::uint32_t alignment_elements = 0;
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

template <typename Desc>
struct ClusterIndex {
  const Desc& desc;
  std::uint32_t alignment_elements;
  __device__ explicit ClusterIndex(const Desc& value)
      : desc(value), alignment_elements(value.alignment_elements) {}
  __device__ __forceinline__ bool contiguous_group(int64_t start, int count) const {
    return desc.is_contiguous || (desc.inner_run >= count && start % desc.inner_run <= desc.inner_run - count);
  }
  __device__ __forceinline__ int64_t offset(int64_t linear) const {
    return offset_for_linear(desc, linear);
  }
};

template <typename Format>
__global__ void split_batched_cluster_kernel(
    const DeviceSplitTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles, std::size_t tile_count) {
  if (static_cast<std::size_t>(blockIdx.x) >= tile_count) return;
  const auto tile = tiles[blockIdx.x];
  const auto d = descs[tile.tensor_index];
  const int64_t local = static_cast<int64_t>(threadIdx.x) * Format::kWidth;
  if (local >= tile.count) return;
  const int count = static_cast<int>(
      tile.count - local < Format::kWidth ? tile.count - local : Format::kWidth);
  split_cluster<Format>(
      static_cast<const typename Format::StorageType*>(d.input),
      ClusterIndex<DeviceSplitTensorDescriptor>{d},
      ClusterIndex<DeviceSplitTensorDescriptor>{d}.contiguous_group(tile.start + local, count),
      tile.start + local, count, d.exp, d.sm);
}

template <typename Format>
__global__ void merge_batched_cluster_kernel(
    const DeviceMergeTensorDescriptor* descs,
    const DeviceTileDescriptor* tiles, std::size_t tile_count) {
  if (static_cast<std::size_t>(blockIdx.x) >= tile_count) return;
  const auto tile = tiles[blockIdx.x];
  const auto d = descs[tile.tensor_index];
  const int64_t local = static_cast<int64_t>(threadIdx.x) * Format::kWidth;
  if (local >= tile.count) return;
  const int count = static_cast<int>(
      tile.count - local < Format::kWidth ? tile.count - local : Format::kWidth);
  merge_cluster<Format>(
      d.exp, d.sm, static_cast<typename Format::StorageType*>(d.output),
      ClusterIndex<DeviceMergeTensorDescriptor>{d},
      ClusterIndex<DeviceMergeTensorDescriptor>{d}.contiguous_group(tile.start + local, count),
      tile.start + local, count);
}

template <typename Format>
void launch_split_cluster(const DeviceSplitTensorDescriptor* d,
    const DeviceTileDescriptor* t, std::size_t c, dim3 g, cudaStream_t s) {
  split_batched_cluster_kernel<Format><<<g, kBlockSize, 0, s>>>(d, t, c);
}

template <typename Format>
void launch_merge_cluster(const DeviceMergeTensorDescriptor* d,
    const DeviceTileDescriptor* t, std::size_t c, dim3 g, cudaStream_t s) {
  merge_batched_cluster_kernel<Format><<<g, kBlockSize, 0, s>>>(d, t, c);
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

template <typename DescT, typename... Groups>
std::size_t max_desc_bytes(const TiledHostGroup<DescT>& first, const Groups&... rest) {
  return common::checked_mul(
      std::max({first.descs.size(), rest.descs.size()...}),
      sizeof(DescT), "batched split/merge descriptor bytes");
}

template <typename DescT, typename... Groups>
std::size_t max_tile_bytes(const TiledHostGroup<DescT>& first, const Groups&... rest) {
  return common::checked_mul(
      std::max({first.tiles.size(), rest.tiles.size()...}),
      sizeof(DeviceTileDescriptor), "batched split/merge tile bytes");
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

struct TransformRange { std::size_t begin, end, depth; };

} // namespace

void split_tensors_cuda_batched(
    const std::vector<SplitTensorDescriptor>& input,
    cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  if (retry_stats) *retry_stats = {};
  std::vector<TransformRange> pending{{0, input.size(), 0}};
  while (!pending.empty()) {
    const auto range = pending.back();
    pending.pop_back();
    const std::vector<SplitTensorDescriptor> tensors(
        input.begin() + range.begin, input.begin() + range.end);
    bool submitted = false;
    try {
      TiledHostGroup<DeviceSplitTensorDescriptor> fp32;
      TiledHostGroup<DeviceSplitTensorDescriptor> fp16;
      TiledHostGroup<DeviceSplitTensorDescriptor> bf16;
      TiledHostGroup<DeviceSplitTensorDescriptor> fp8_e5m2;
      TiledHostGroup<DeviceSplitTensorDescriptor> fp8_e4m3fn;
      for (const auto& t : tensors) {
        const int64_t numel = static_cast<int64_t>(t.layout.numel());
        static_cast<void>(t.layout.required_storage_elems());
        static_cast<void>(split_encoding_for_precision(t.precision));
        if (numel == 0) continue;
        if (!t.d_input || !t.d_exp || !t.d_sm) {
          throw std::runtime_error("split_tensors_cuda_batched: null pointer");
        }
        DeviceSplitTensorDescriptor d{};
        d.input = t.d_input;
        d.exp = t.d_exp;
        d.sm = t.d_sm;
        d.rank = t.layout.rank == 0 ? 1 : t.layout.rank;
        d.storage_offset = t.layout.storage_offset;
        d.is_contiguous = t.layout.is_contiguous ? 1 : 0;
        const auto access = describe_layout_access(t.layout);
        d.inner_run = access.inner_run;
        d.alignment_elements = access.alignment_elements;
        d.numel = numel;
        for (int i = 0; i < TensorLayout::kMaxRank; ++i) {
          d.sizes[i] = t.layout.sizes[i];
          d.strides[i] = t.layout.strides[i];
        }
        // Execution-only scalar mapping; persisted rank, shape and storage offset stay unchanged.
        if (t.layout.rank == 0) {
          d.sizes[0] = 1;
          d.strides[0] = 1;
        }
        switch (t.precision) {
          case TensorPrecision::FP32:
            add_descriptor_to_group(fp32, d, kBlockSize * Fp32Cluster::kWidth);
            break;
          case TensorPrecision::FP16:
            add_descriptor_to_group(fp16, d, kBlockSize * Fp16Cluster::kWidth);
            break;
          case TensorPrecision::FP8_E5M2:
            add_descriptor_to_group(fp8_e5m2, d, kBlockSize * Fp8E5M2Cluster::kWidth);
            break;
          case TensorPrecision::FP8_E4M3FN:
            add_descriptor_to_group(fp8_e4m3fn, d, kBlockSize * Fp8E4M3FNCluster::kWidth);
            break;
          case TensorPrecision::BF16:
            add_descriptor_to_group(bf16, d, kBlockSize * Bf16Cluster::kWidth);
            break;
        }
      }

      const std::size_t desc_bytes = max_desc_bytes(
          fp32, fp16, bf16, fp8_e5m2, fp8_e4m3fn);
      const std::size_t tile_bytes = max_tile_bytes(
          fp32, fp16, bf16, fp8_e5m2, fp8_e4m3fn);
      if (desc_bytes == 0 || tile_bytes == 0) continue;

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

      submitted = true;
      upload_tiled_group_and_launch(
          fp32, d_descs, d_tiles, stream, launch_split_cluster<Fp32Cluster>);
      upload_tiled_group_and_launch(
          fp16, d_descs, d_tiles, stream, launch_split_cluster<Fp16Cluster>);
      upload_tiled_group_and_launch(
          bf16, d_descs, d_tiles, stream, launch_split_cluster<Bf16Cluster>);
      upload_tiled_group_and_launch(
          fp8_e5m2, d_descs, d_tiles, stream, launch_split_cluster<Fp8E5M2Cluster>);
      upload_tiled_group_and_launch(
          fp8_e4m3fn, d_descs, d_tiles, stream, launch_split_cluster<Fp8E4M3FNCluster>);

      check_cuda(
          cudaFreeAsync(d_tiles, stream),
          "cudaFreeAsync batched split tiles failed");
      tile_guard.release();
      check_cuda(
          cudaFreeAsync(d_descs, stream),
          "cudaFreeAsync batched split descriptors failed");
      desc_guard.release();
    } catch (const common::CudaError& error) {
      if (submitted || error.status() != cudaErrorMemoryAllocation || range.end - range.begin <= 1) throw;
      cudaGetLastError();
      const auto middle = range.begin + (range.end - range.begin) / 2;
      pending.push_back({middle, range.end, range.depth + 1});
      pending.push_back({range.begin, middle, range.depth + 1});
      if (retry_stats) {
        ++retry_stats->oom_retry_count;
        ++retry_stats->oom_retry_split_count;
        retry_stats->oom_retry_max_depth = std::max(retry_stats->oom_retry_max_depth, range.depth + 1);
      }
    }
  }
}

void merge_tensors_cuda_batched(
    const std::vector<MergeTensorDescriptor>& input,
    cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  if (retry_stats) *retry_stats = {};
  std::vector<TransformRange> pending{{0, input.size(), 0}};
  while (!pending.empty()) {
    const auto range = pending.back();
    pending.pop_back();
    const std::vector<MergeTensorDescriptor> tensors(
        input.begin() + range.begin, input.begin() + range.end);
    bool submitted = false;
    try {
      TiledHostGroup<DeviceMergeTensorDescriptor> fp32;
      TiledHostGroup<DeviceMergeTensorDescriptor> fp16;
      TiledHostGroup<DeviceMergeTensorDescriptor> bf16;
      TiledHostGroup<DeviceMergeTensorDescriptor> fp8_e5m2;
      TiledHostGroup<DeviceMergeTensorDescriptor> fp8_e4m3fn;
      for (const auto& t : tensors) {
        const int64_t numel = static_cast<int64_t>(t.layout.numel());
        static_cast<void>(t.layout.required_storage_elems());
        static_cast<void>(split_encoding_for_precision(t.precision));
        if (numel == 0) continue;
        if (!t.d_exp || !t.d_sm || !t.d_output) {
          throw std::runtime_error("merge_tensors_cuda_batched: null pointer");
        }
        DeviceMergeTensorDescriptor d{};
        d.exp = t.d_exp;
        d.sm = t.d_sm;
        d.output = t.d_output;
        d.rank = t.layout.rank == 0 ? 1 : t.layout.rank;
        d.storage_offset = t.layout.storage_offset;
        d.is_contiguous = t.layout.is_contiguous ? 1 : 0;
        const auto access = describe_layout_access(t.layout);
        d.inner_run = access.inner_run;
        d.alignment_elements = access.alignment_elements;
        d.numel = numel;
        for (int i = 0; i < TensorLayout::kMaxRank; ++i) {
          d.sizes[i] = t.layout.sizes[i];
          d.strides[i] = t.layout.strides[i];
        }
        // Execution-only scalar mapping; persisted rank, shape and storage offset stay unchanged.
        if (t.layout.rank == 0) {
          d.sizes[0] = 1;
          d.strides[0] = 1;
        }
        switch (t.precision) {
          case TensorPrecision::FP32:
            add_descriptor_to_group(fp32, d, kBlockSize * Fp32Cluster::kWidth);
            break;
          case TensorPrecision::FP16:
            add_descriptor_to_group(fp16, d, kBlockSize * Fp16Cluster::kWidth);
            break;
          case TensorPrecision::FP8_E5M2:
            add_descriptor_to_group(fp8_e5m2, d, kBlockSize * Fp8E5M2Cluster::kWidth);
            break;
          case TensorPrecision::FP8_E4M3FN:
            add_descriptor_to_group(fp8_e4m3fn, d, kBlockSize * Fp8E4M3FNCluster::kWidth);
            break;
          case TensorPrecision::BF16:
            add_descriptor_to_group(bf16, d, kBlockSize * Bf16Cluster::kWidth);
            break;
        }
      }

      const std::size_t desc_bytes = max_desc_bytes(
          fp32, fp16, bf16, fp8_e5m2, fp8_e4m3fn);
      const std::size_t tile_bytes = max_tile_bytes(
          fp32, fp16, bf16, fp8_e5m2, fp8_e4m3fn);
      if (desc_bytes == 0 || tile_bytes == 0) continue;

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

      submitted = true;
      upload_tiled_group_and_launch(
          fp32, d_descs, d_tiles, stream, launch_merge_cluster<Fp32Cluster>);
      upload_tiled_group_and_launch(
          fp16, d_descs, d_tiles, stream, launch_merge_cluster<Fp16Cluster>);
      upload_tiled_group_and_launch(
          bf16, d_descs, d_tiles, stream, launch_merge_cluster<Bf16Cluster>);
      upload_tiled_group_and_launch(
          fp8_e5m2, d_descs, d_tiles, stream, launch_merge_cluster<Fp8E5M2Cluster>);
      upload_tiled_group_and_launch(
          fp8_e4m3fn, d_descs, d_tiles, stream, launch_merge_cluster<Fp8E4M3FNCluster>);

      check_cuda(
          cudaFreeAsync(d_tiles, stream),
          "cudaFreeAsync batched merge tiles failed");
      tile_guard.release();
      check_cuda(
          cudaFreeAsync(d_descs, stream),
          "cudaFreeAsync batched merge descriptors failed");
      desc_guard.release();
    } catch (const common::CudaError& error) {
      if (submitted || error.status() != cudaErrorMemoryAllocation || range.end - range.begin <= 1) throw;
      cudaGetLastError();
      const auto middle = range.begin + (range.end - range.begin) / 2;
      pending.push_back({middle, range.end, range.depth + 1});
      pending.push_back({range.begin, middle, range.depth + 1});
      if (retry_stats) {
        ++retry_stats->oom_retry_count;
        ++retry_stats->oom_retry_split_count;
        retry_stats->oom_retry_max_depth = std::max(retry_stats->oom_retry_max_depth, range.depth + 1);
      }
    }
  }
}

} // namespace tlrc::split_merge

namespace tlrc {

void split_tensors_cuda_batched(
    const std::vector<SplitTensorDescriptor>& tensors,
    cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  split_merge::split_tensors_cuda_batched(tensors, stream, retry_stats);
}

void merge_tensors_cuda_batched(
    const std::vector<MergeTensorDescriptor>& tensors,
    cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  split_merge::merge_tensors_cuda_batched(tensors, stream, retry_stats);
}

} // namespace tlrc

namespace tlrc::split_merge {
std::size_t batched_transform_workspace_bound(std::size_t numel) {
  if (numel == 0) return 0;
  const auto min_tile = static_cast<std::size_t>(std::min({
      int64_t{kBlockSize * Bf16Cluster::kWidth},
      int64_t{kBlockSize * Fp32Cluster::kWidth},
      int64_t{kBlockSize * Fp16Cluster::kWidth},
      int64_t{kBlockSize * Fp8E5M2Cluster::kWidth},
      int64_t{kBlockSize * Fp8E4M3FNCluster::kWidth}}));
  const auto tiles = numel / min_tile + (numel % min_tile != 0);
  return common::checked_add(
      std::max(sizeof(DeviceSplitTensorDescriptor), sizeof(DeviceMergeTensorDescriptor)),
      common::checked_mul(tiles, sizeof(DeviceTileDescriptor), "transform tile bound"),
      "transform descriptor bound");
}
}
