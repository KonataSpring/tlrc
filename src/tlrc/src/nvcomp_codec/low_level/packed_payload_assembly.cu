#include "nvcomp_codec/low_level/batched_state.h"
#include "nvcomp_codec/low_level/utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <cub/cub.cuh>

namespace tlrc::nvcomp_codec::low_level {
namespace {

constexpr int kPackBlockSize = 256;

CodecDeviceBufferOwner& ensure_pack_alloc(CodecDeviceBufferOwner& alloc, std::size_t bytes,
                                          ScratchStats* scratch_stats, cudaStream_t stream) {
  if (alloc.buf.bytes < bytes) {
    record_scratch_allocation(scratch_stats, bytes);
    record_scratch_free(scratch_stats, alloc.buf.bytes);
    alloc = CodecDeviceBufferOwner(bytes, stream, true);
  }
  return alloc;
}

__device__ __forceinline__ std::size_t align_up_device(std::size_t value, std::size_t alignment) {
  if (alignment <= 1) {
    return value;
  }
  const std::size_t remainder = value % alignment;
  return remainder == 0 ? value : value + (alignment - remainder);
}

__global__ void low_level_pack_aligned_sizes_kernel(const std::size_t* chunk_sizes,
                                                    std::size_t* aligned_chunk_sizes,
                                                    std::size_t subchunk_count,
                                                    std::size_t payload_alignment) {
  const std::size_t chunk_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (chunk_index >= subchunk_count) {
    return;
  }
  aligned_chunk_sizes[chunk_index] = align_up_device(chunk_sizes[chunk_index], payload_alignment);
}

__device__ std::size_t find_pack_segment(const std::size_t* segment_begins,
                                         std::size_t segment_count, std::size_t chunk_index) {
  std::size_t lo = 0;
  std::size_t hi = segment_count;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) / 2);
    if (segment_begins[mid] <= chunk_index) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__global__ void low_level_pack_payload_kernel(
    const LowLevelPackTensorDescriptor* descs, const std::size_t* segment_begins,
    std::size_t segment_count, const void* const* chunk_outputs, const std::size_t* chunk_sizes,
    const std::size_t* chunk_prefix_offsets, std::size_t subchunk_count) {
  const std::size_t chunk_index = static_cast<std::size_t>(blockIdx.x);
  if (chunk_index >= subchunk_count) {
    return;
  }

  const std::size_t chunk_bytes = chunk_sizes[chunk_index];
  if (chunk_bytes == 0) {
    return;
  }

  const std::size_t segment_index = find_pack_segment(segment_begins, segment_count, chunk_index);
  const LowLevelPackTensorDescriptor desc = descs[segment_index];
  const std::size_t segment_base_offset = chunk_prefix_offsets[segment_begins[segment_index]];
  const std::size_t local_offset = chunk_prefix_offsets[chunk_index] - segment_base_offset;
  std::uint8_t* dst = desc.output + desc.header_bytes + local_offset;
  const auto* src = static_cast<const std::uint8_t*>(chunk_outputs[chunk_index]);
  constexpr std::size_t kVectorBytes = sizeof(uint2);
  const std::size_t vector_bytes = (chunk_bytes / kVectorBytes) * kVectorBytes;
  const std::size_t vector_count = vector_bytes / kVectorBytes;
  auto* dst_vec = reinterpret_cast<uint2*>(dst);
  const auto* src_vec = reinterpret_cast<const uint2*>(src);
  for (std::size_t i = threadIdx.x; i < vector_count; i += blockDim.x) {
    dst_vec[i] = src_vec[i];
  }
  for (std::size_t i = vector_bytes + threadIdx.x; i < chunk_bytes; i += blockDim.x) {
    dst[i] = src[i];
  }
  if (chunk_index == desc.begin) {
    for (std::size_t i = threadIdx.x; i < desc.header_bytes; i += blockDim.x) desc.output[i] = 0;
  }
  const auto span = chunk_index + 1 < desc.end
                        ? chunk_prefix_offsets[chunk_index + 1] - segment_base_offset - local_offset
                        : desc.span_bytes - desc.header_bytes - local_offset;
  for (std::size_t i = chunk_bytes + threadIdx.x; i < span; i += blockDim.x) dst[i] = 0;
}

}  // namespace

std::size_t pack_scan_workspace_bytes(std::size_t subchunk_count, cudaStream_t stream) {
  if (subchunk_count == 0) return 0;
  if (subchunk_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw_invalid("LOW_LEVEL GPU pack exceeds CUB item limit");
  std::size_t bytes = 0;
  check_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes,
      static_cast<std::size_t*>(nullptr), static_cast<std::size_t*>(nullptr),
      static_cast<int>(subchunk_count), stream), "CUB pack scan workspace query failed");
  return bytes;
}

std::size_t low_level_pack_subchunk_workspace_bound_bytes(std::size_t subchunk_count) {
  if (subchunk_count <= 1) return 0; // Production packs a single subchunk by direct copy.
  return checked_size_add(checked_size_mul(subchunk_count, 2 * sizeof(std::size_t),
      "LOW_LEVEL pack aligned size/prefix bytes"), pack_scan_workspace_bytes(subchunk_count, nullptr),
      "LOW_LEVEL pack workspace bytes");
}

void launch_low_level_gpu_pack_async(
    const std::vector<LowLevelPackTensorDescriptor>& host_tensor_descs,
    const DeviceBuffer& d_chunk_output_ptrs, const DeviceBuffer& d_chunk_output_sizes,
    std::size_t subchunk_count, std::size_t payload_alignment, LowLevelPackWorkspace* workspace,
    ScratchStats* scratch_stats, cudaStream_t stream) {
  if (host_tensor_descs.empty() || subchunk_count == 0) {
    return;
  }
  if (d_chunk_output_ptrs.ptr == nullptr || d_chunk_output_sizes.ptr == nullptr) {
    throw_runtime("internal error: LOW_LEVEL GPU pack missing chunk descriptor buffers");
  }
  if (host_tensor_descs.size() >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) ||
      subchunk_count > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
    throw_runtime("internal error: LOW_LEVEL GPU pack exceeds CUDA grid limit");
  }
  if (host_tensor_descs.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      subchunk_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw_runtime("internal error: LOW_LEVEL GPU pack exceeds CUB item limit");
  }
  if (host_tensor_descs.size() >
      std::numeric_limits<std::size_t>::max() / sizeof(LowLevelPackTensorDescriptor)) {
    throw_runtime("internal error: LOW_LEVEL pack descriptor size overflow");
  }
  if (subchunk_count > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t)) {
    throw_runtime("internal error: LOW_LEVEL pack offset size overflow");
  }

  const std::size_t desc_bytes = host_tensor_descs.size() * sizeof(LowLevelPackTensorDescriptor);
  const std::size_t offsets_bytes = subchunk_count * sizeof(std::size_t);
  const std::size_t segment_offsets_bytes = host_tensor_descs.size() * sizeof(std::size_t);

  LowLevelPackWorkspace local_workspace;
  const bool owns_workspace = (workspace == nullptr);
  LowLevelPackWorkspace& ws = workspace != nullptr ? *workspace : local_workspace;
  ws.host_segment_begins.clear();
  ws.host_segment_begins.reserve(host_tensor_descs.size());
  for (const auto& desc : host_tensor_descs) {
    ws.host_segment_begins.push_back(desc.begin);
  }

  CodecDeviceBufferOwner& d_descs =
      ensure_pack_alloc(ws.d_descs, desc_bytes, scratch_stats, stream);
  CodecDeviceBufferOwner& d_segment_begins =
      ensure_pack_alloc(ws.d_segment_begins, segment_offsets_bytes, scratch_stats, stream);
  ensure_pack_alloc(ws.d_aligned_chunk_sizes, offsets_bytes, scratch_stats, stream);
  ensure_pack_alloc(ws.d_chunk_prefix_offsets, offsets_bytes, scratch_stats, stream);

  check_cuda(cudaMemcpyAsync(d_descs.buf.ptr, host_tensor_descs.data(), desc_bytes,
                             cudaMemcpyHostToDevice, stream),
             "cudaMemcpyAsync failed for LOW_LEVEL pack descriptors");
  check_cuda(cudaMemcpyAsync(d_segment_begins.buf.ptr, ws.host_segment_begins.data(),
                             segment_offsets_bytes, cudaMemcpyHostToDevice, stream),
             "cudaMemcpyAsync failed for LOW_LEVEL pack segment begins");
  const dim3 block(kPackBlockSize);
  const dim3 size_grid(
      static_cast<unsigned int>((subchunk_count + static_cast<std::size_t>(kPackBlockSize) - 1) /
                                static_cast<std::size_t>(kPackBlockSize)));
  low_level_pack_aligned_sizes_kernel<<<size_grid, block, 0, stream>>>(
      static_cast<const std::size_t*>(d_chunk_output_sizes.ptr),
      static_cast<std::size_t*>(ws.d_aligned_chunk_sizes.buf.ptr), subchunk_count,
      payload_alignment);
  check_cuda(cudaGetLastError(), "LOW_LEVEL pack aligned-size kernel launch failed");

  auto cub_temp_bytes = pack_scan_workspace_bytes(subchunk_count, stream);
  if (cub_temp_bytes > ws.cub_temp_bytes) {
    record_scratch_allocation(scratch_stats, cub_temp_bytes);
    record_scratch_free(scratch_stats, ws.cub_temp_bytes);
    ws.d_cub_temp = CodecDeviceBufferOwner(cub_temp_bytes, stream, true);
    ws.cub_temp_bytes = cub_temp_bytes;
  }
  check_cuda(
      cub::DeviceScan::ExclusiveSum(ws.d_cub_temp.buf.ptr, cub_temp_bytes,
                                    static_cast<std::size_t*>(ws.d_aligned_chunk_sizes.buf.ptr),
                                    static_cast<std::size_t*>(ws.d_chunk_prefix_offsets.buf.ptr),
                                    static_cast<int>(subchunk_count), stream),
      "CUB prefix scan failed for LOW_LEVEL pack prefix offsets");

  const dim3 payload_grid(static_cast<unsigned int>(subchunk_count));
  low_level_pack_payload_kernel<<<payload_grid, block, 0, stream>>>(
      static_cast<const LowLevelPackTensorDescriptor*>(d_descs.buf.ptr),
      static_cast<const std::size_t*>(d_segment_begins.buf.ptr), host_tensor_descs.size(),
      reinterpret_cast<const void* const*>(d_chunk_output_ptrs.ptr),
      static_cast<const std::size_t*>(d_chunk_output_sizes.ptr),
      static_cast<const std::size_t*>(ws.d_chunk_prefix_offsets.buf.ptr), subchunk_count);
  check_cuda(cudaGetLastError(), "LOW_LEVEL pack payload kernel launch failed");
  if (owns_workspace) {
    record_scratch_free(scratch_stats, ws.d_descs.buf.bytes);
    record_scratch_free(scratch_stats, ws.d_segment_begins.buf.bytes);
    record_scratch_free(scratch_stats, ws.d_aligned_chunk_sizes.buf.bytes);
    record_scratch_free(scratch_stats, ws.d_chunk_prefix_offsets.buf.bytes);
    record_scratch_free(scratch_stats, ws.d_cub_temp.buf.bytes);
  }
}

}  // namespace tlrc::nvcomp_codec::low_level
