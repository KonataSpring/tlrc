#include "tlrc/split_merge.h"
#include "split_merge/capabilities.h"
#include "common/common_internal.h"
#include "split_merge/cluster_packing.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace tlrc::split_merge {
namespace {

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) throw common::CudaError(err, msg);
}

struct AsyncDeviceAllocationGuard {
  void* ptr;
  cudaStream_t stream;

  AsyncDeviceAllocationGuard(void* allocation, cudaStream_t allocation_stream)
      : ptr(allocation), stream(allocation_stream) {}
  ~AsyncDeviceAllocationGuard() {
    if (ptr && cudaFreeAsync(ptr, stream) != cudaSuccess) cudaGetLastError();
  }
  AsyncDeviceAllocationGuard(const AsyncDeviceAllocationGuard&) = delete;
  AsyncDeviceAllocationGuard& operator=(const AsyncDeviceAllocationGuard&) = delete;
  void release() { ptr = nullptr; }
};

constexpr int kBlockSize = 256;
static_assert(kBlockSize % 32 == 0, "descriptor lookup requires complete warps");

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
  std::size_t tile_end = 0;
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
  std::size_t tile_end = 0;
};

constexpr std::size_t kDescriptorBytes =
    std::max(sizeof(DeviceSplitTensorDescriptor), sizeof(DeviceMergeTensorDescriptor));
constexpr std::size_t kKernelParameterBytes = 4096;
constexpr std::size_t kSmallBatchCapacity =
    (kKernelParameterBytes - sizeof(std::size_t)) / kDescriptorBytes;
static_assert(kSmallBatchCapacity > 0);

template <typename Desc>
struct SmallBatchPacket {
  Desc descriptors[kSmallBatchCapacity]{};
  std::size_t count = 0;
  __device__ const Desc* data() const { return descriptors; }
};
static_assert(sizeof(SmallBatchPacket<DeviceSplitTensorDescriptor>) <= kKernelParameterBytes);
static_assert(sizeof(SmallBatchPacket<DeviceMergeTensorDescriptor>) <= kKernelParameterBytes);
static_assert(std::is_trivially_copyable_v<SmallBatchPacket<DeviceSplitTensorDescriptor>>);
static_assert(std::is_trivially_copyable_v<SmallBatchPacket<DeviceMergeTensorDescriptor>>);

template <typename Desc>
struct DescriptorSpan {
  const Desc* descriptors;
  std::size_t count;
  __device__ const Desc* data() const { return descriptors; }
};

template <typename Desc>
struct HostGroup {
  std::vector<Desc> descriptors;
  std::size_t tile_count() const {
    return descriptors.empty() ? 0 : descriptors.back().tile_end;
  }
};

template <typename Desc>
struct HostGroups {
  HostGroup<Desc> fp32, fp16, bf16, fp8_e5m2, fp8_e4m3fn;

  std::size_t max_tensor_count() const {
    return std::max({fp32.descriptors.size(), fp16.descriptors.size(),
                     bf16.descriptors.size(), fp8_e5m2.descriptors.size(),
                     fp8_e4m3fn.descriptors.size()});
  }
};

template <typename Desc>
__device__ __forceinline__ int64_t offset_for_linear(const Desc& d, int64_t linear) {
  if (d.is_contiguous != 0) return d.storage_offset + linear;
  int64_t off = d.storage_offset;
#pragma unroll
  for (int i = TensorLayout::kMaxRank - 1; i >= 0; --i) {
    if (i >= d.rank) continue;
    const int64_t cur = linear % d.sizes[i];
    linear /= d.sizes[i];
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

template <typename Desc>
__device__ __forceinline__ unsigned int tensor_for_block(
    const Desc* descriptors, std::size_t count) {
  unsigned int tensor = 0;
  // Every block is a whole number of warps. Resolve before any tail thread exits.
  if ((threadIdx.x & 31) == 0) {
    std::size_t begin = 0, end = count;
    while (begin < end) {
      const auto middle = begin + (end - begin) / 2;
      if (descriptors[middle].tile_end <= static_cast<std::size_t>(blockIdx.x))
        begin = middle + 1;
      else
        end = middle;
    }
    tensor = static_cast<unsigned int>(begin);
  }
  return __shfl_sync(0xffffffffu, tensor, 0);
}

template <typename Format, typename Descriptors>
__global__ void split_batched_cluster_kernel(__grid_constant__ const Descriptors batch) {
  const auto* descriptors = batch.data();
  const auto tensor = tensor_for_block(descriptors, batch.count);
  const auto& d = descriptors[tensor];
  const auto first_tile = tensor ? descriptors[tensor - 1].tile_end : 0;
  const int64_t start = static_cast<int64_t>(static_cast<std::size_t>(blockIdx.x) - first_tile) *
      (kBlockSize * Format::kWidth) + static_cast<int64_t>(threadIdx.x) * Format::kWidth;
  if (start >= d.numel) return;
  const int count = static_cast<int>(
      d.numel - start < Format::kWidth ? d.numel - start : Format::kWidth);
  const ClusterIndex<DeviceSplitTensorDescriptor> index{d};
  split_cluster<Format>(static_cast<const typename Format::StorageType*>(d.input),
      index, index.contiguous_group(start, count), start, count, d.exp, d.sm);
}

template <typename Format, typename Descriptors>
__global__ void merge_batched_cluster_kernel(__grid_constant__ const Descriptors batch) {
  const auto* descriptors = batch.data();
  const auto tensor = tensor_for_block(descriptors, batch.count);
  const auto& d = descriptors[tensor];
  const auto first_tile = tensor ? descriptors[tensor - 1].tile_end : 0;
  const int64_t start = static_cast<int64_t>(static_cast<std::size_t>(blockIdx.x) - first_tile) *
      (kBlockSize * Format::kWidth) + static_cast<int64_t>(threadIdx.x) * Format::kWidth;
  if (start >= d.numel) return;
  const int count = static_cast<int>(
      d.numel - start < Format::kWidth ? d.numel - start : Format::kWidth);
  const ClusterIndex<DeviceMergeTensorDescriptor> index{d};
  merge_cluster<Format>(d.exp, d.sm, static_cast<typename Format::StorageType*>(d.output),
      index, index.contiguous_group(start, count), start, count);
}

template <typename Desc>
Desc layout_descriptor(const TensorLayout& layout, int64_t numel) {
  Desc d{};
  d.rank = layout.rank == 0 ? 1 : layout.rank;
  d.storage_offset = layout.storage_offset;
  d.is_contiguous = layout.is_contiguous ? 1 : 0;
  const auto access = describe_layout_access(layout);
  d.inner_run = access.inner_run;
  d.alignment_elements = access.alignment_elements;
  d.numel = numel;
  for (int i = 0; i < TensorLayout::kMaxRank; ++i) {
    d.sizes[i] = layout.sizes[i];
    d.strides[i] = layout.strides[i];
  }
  // Only the execution descriptor maps scalars to a one-element axis.
  if (layout.rank == 0) d.sizes[0] = d.strides[0] = 1;
  return d;
}

struct SplitOperation {
  using DeviceDescriptor = DeviceSplitTensorDescriptor;
  static DeviceDescriptor descriptor(const SplitTensorDescriptor& t, int64_t numel) {
    if (!t.d_input || !t.d_exp || !t.d_sm)
      throw std::runtime_error("split_tensors_cuda_batched: null pointer");
    auto d = layout_descriptor<DeviceDescriptor>(t.layout, numel);
    d.input = t.d_input;
    d.exp = t.d_exp;
    d.sm = t.d_sm;
    return d;
  }
  template <typename Format, typename Descriptors>
  static void launch(const Descriptors& batch, dim3 grid, cudaStream_t stream) {
    split_batched_cluster_kernel<Format><<<grid, kBlockSize, 0, stream>>>(batch);
  }
};

struct MergeOperation {
  using DeviceDescriptor = DeviceMergeTensorDescriptor;
  static DeviceDescriptor descriptor(const MergeTensorDescriptor& t, int64_t numel) {
    if (!t.d_exp || !t.d_sm || !t.d_output)
      throw std::runtime_error("merge_tensors_cuda_batched: null pointer");
    auto d = layout_descriptor<DeviceDescriptor>(t.layout, numel);
    d.exp = t.d_exp;
    d.sm = t.d_sm;
    d.output = t.d_output;
    return d;
  }
  template <typename Format, typename Descriptors>
  static void launch(const Descriptors& batch, dim3 grid, cudaStream_t stream) {
    merge_batched_cluster_kernel<Format><<<grid, kBlockSize, 0, stream>>>(batch);
  }
};

template <typename Format, typename Desc>
void append_descriptor(HostGroup<Desc>& group, Desc descriptor) {
  const auto numel = static_cast<std::size_t>(descriptor.numel);
  constexpr std::size_t tile_elements = kBlockSize * Format::kWidth;
  const auto tiles = numel / tile_elements + (numel % tile_elements != 0);
  descriptor.tile_end = common::checked_add(group.tile_count(), tiles, "batched transform block count");
  // CUDA grid.x is limited to 2^31 - 1 on the supported architectures.
  if (descriptor.tile_end > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("batched split/merge block count exceeds CUDA grid.x range");
  group.descriptors.push_back(descriptor);
}

template <typename Desc>
void append_descriptor(HostGroups<Desc>& groups, const Desc& d, TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::FP32: append_descriptor<Fp32Cluster>(groups.fp32, d); break;
    case TensorPrecision::FP16: append_descriptor<Fp16Cluster>(groups.fp16, d); break;
    case TensorPrecision::BF16: append_descriptor<Bf16Cluster>(groups.bf16, d); break;
    case TensorPrecision::FP8_E5M2: append_descriptor<Fp8E5M2Cluster>(groups.fp8_e5m2, d); break;
    case TensorPrecision::FP8_E4M3FN: append_descriptor<Fp8E4M3FNCluster>(groups.fp8_e4m3fn, d); break;
    default: throw std::invalid_argument("Unsupported split/merge precision");
  }
}

template <typename Operation, typename Format>
void launch_group(const HostGroup<typename Operation::DeviceDescriptor>& group,
                  typename Operation::DeviceDescriptor* device_descriptors, cudaStream_t stream) {
  using Desc = typename Operation::DeviceDescriptor;
  const auto count = group.descriptors.size();
  if (!count) return;
  const dim3 grid(static_cast<unsigned int>(group.tile_count()));
  if (count <= kSmallBatchCapacity) {
    SmallBatchPacket<Desc> packet{};
    std::copy(group.descriptors.begin(), group.descriptors.end(), packet.descriptors);
    packet.count = count;
    Operation::template launch<Format>(packet, grid, stream);
  } else {
    check_cuda(cudaMemcpyAsync(device_descriptors, group.descriptors.data(),
        common::checked_mul(count, sizeof(Desc), "batched descriptor upload bytes"),
        cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync batched descriptor upload failed");
    Operation::template launch<Format>(DescriptorSpan<Desc>{device_descriptors, count}, grid, stream);
  }
  check_cuda(cudaGetLastError(), "batched split/merge kernel launch failed");
}

template <typename Desc>
void CUDART_CB release_host_groups(cudaStream_t, cudaError_t, void* user_data) {
  // CPU-only cleanup. Unlike a host function, a stream callback also runs on
  // a failed stream; it must not invoke any CUDA API.
  delete static_cast<HostGroups<Desc>*>(user_data);
}

struct TransformRange { std::size_t begin, end, depth; };

template <typename Operation, typename InputDescriptor>
void transform_tensors(const std::vector<InputDescriptor>& input,
                       cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  using Desc = typename Operation::DeviceDescriptor;
  if (retry_stats) *retry_stats = {};
  std::vector<TransformRange> pending{{0, input.size(), 0}};
  while (!pending.empty()) {
    const auto range = pending.back();
    pending.pop_back();
    bool submitted = false;
    try {
      HostGroups<Desc> local_groups;
      for (auto i = range.begin; i < range.end; ++i) {
        const auto& t = input[i];
        const auto numel = t.layout.numel();
        static_cast<void>(t.layout.required_storage_elems());
        static_cast<void>(split_encoding_for_precision(t.precision));
        if (!numel) continue;
        if (numel > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
          throw std::overflow_error("batched split/merge element count exceeds int64 range");
        append_descriptor(local_groups, Operation::descriptor(t, static_cast<int64_t>(numel)), t.precision);
      }
      const auto max_count = local_groups.max_tensor_count();
      if (!max_count) continue;
      const auto descriptor_bytes = batched_transform_descriptor_bytes(max_count);
      // Allocate every fallible upload resource before any group is submitted.
      // Keep pageable upload sources alive until their stream has consumed them.
      auto upload_owner = descriptor_bytes
          ? std::make_unique<HostGroups<Desc>>(std::move(local_groups)) : nullptr;
      const auto& groups = upload_owner ? *upload_owner : local_groups;
      Desc* device_descriptors = nullptr;
      if (descriptor_bytes)
        check_cuda(cudaMallocAsync(reinterpret_cast<void**>(&device_descriptors), descriptor_bytes, stream),
                   "cudaMallocAsync batched transform descriptors failed");
      AsyncDeviceAllocationGuard device_guard(device_descriptors, stream);
      submitted = true;
      try {
        launch_group<Operation, Fp32Cluster>(groups.fp32, device_descriptors, stream);
        launch_group<Operation, Fp16Cluster>(groups.fp16, device_descriptors, stream);
        launch_group<Operation, Bf16Cluster>(groups.bf16, device_descriptors, stream);
        launch_group<Operation, Fp8E5M2Cluster>(groups.fp8_e5m2, device_descriptors, stream);
        launch_group<Operation, Fp8E4M3FNCluster>(groups.fp8_e4m3fn, device_descriptors, stream);
        if (device_descriptors) {
          check_cuda(cudaFreeAsync(device_descriptors, stream), "cudaFreeAsync batched transform descriptors failed");
          device_guard.release();
          check_cuda(cudaStreamAddCallback(stream, release_host_groups<Desc>, upload_owner.get(), 0),
                     "retire batched transform host descriptors");
          upload_owner.release();
        }
      } catch (...) {
        // Only the failure path waits. Never release an outstanding H2D source
        // or retry an already partially submitted transform batch.
        if (upload_owner) cudaStreamSynchronize(stream);
        throw;
      }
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

} // namespace

void split_tensors_cuda_batched(const std::vector<SplitTensorDescriptor>& input,
                               cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  transform_tensors<SplitOperation>(input, stream, retry_stats);
}

void merge_tensors_cuda_batched(const std::vector<MergeTensorDescriptor>& input,
                               cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  transform_tensors<MergeOperation>(input, stream, retry_stats);
}

std::size_t batched_transform_descriptor_bytes(std::size_t max_dtype_tensor_count) {
  return max_dtype_tensor_count <= kSmallBatchCapacity ? 0 :
      common::checked_mul(max_dtype_tensor_count, kDescriptorBytes, "batched transform descriptor bytes");
}
} // namespace tlrc::split_merge

namespace tlrc {
void split_tensors_cuda_batched(const std::vector<SplitTensorDescriptor>& tensors,
                               cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  split_merge::split_tensors_cuda_batched(tensors, stream, retry_stats);
}

void merge_tensors_cuda_batched(const std::vector<MergeTensorDescriptor>& tensors,
                               cudaStream_t stream, SplitMergeRetryStats* retry_stats) {
  split_merge::merge_tensors_cuda_batched(tensors, stream, retry_stats);
}
} // namespace tlrc
