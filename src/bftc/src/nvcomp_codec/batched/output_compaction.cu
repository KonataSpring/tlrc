#include "nvcomp_codec/batched/output_compaction.h"

#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_error.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace bftc::nvcomp_codec::batched {
namespace {

constexpr int kCompactionBlockSize = 256;
constexpr std::size_t kCompactionTileBytes = 64 * 1024;

struct BatchCopyDescriptor {
  const std::uint8_t* source = nullptr;
  std::uint8_t* destination = nullptr;
  std::size_t bytes = 0;
  std::size_t span_bytes = 0;  // data plus following alignment padding
  std::size_t tile_end = 0;  // exclusive cumulative tile index
};

std::size_t align_up_output_offset(std::size_t cursor) {
  const std::size_t remainder = cursor % kBatchOutputAlignment;
  if (remainder == 0) {
    return cursor;
  }
  return common::checked_add(cursor, kBatchOutputAlignment - remainder,
                             "codec batch output alignment");
}

void ensure_compaction_workspace(BatchCompactionWorkspace& workspace,
                                 std::size_t descriptor_bytes, cudaStream_t stream) {
  if (workspace.host_descriptors.bytes < descriptor_bytes) {
    workspace.host_descriptors = PinnedByteBuffer(descriptor_bytes);
  }
  if (workspace.device_descriptors.buf.bytes < descriptor_bytes) {
    workspace.device_descriptors = CodecDeviceBufferOwner(descriptor_bytes, stream, true);
  }
}

__global__ void batch_compaction_kernel(const BatchCopyDescriptor* descriptors,
                                         std::size_t descriptor_count, std::size_t tile_count) {
  __shared__ BatchCopyDescriptor desc;
  __shared__ std::size_t first_tile;
  for (std::size_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    if (threadIdx.x == 0) {
      std::size_t lo = 0, hi = descriptor_count;
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (descriptors[mid].tile_end <= tile) lo = mid + 1;
        else hi = mid;
      }
      desc = descriptors[lo];
      first_tile = lo ? descriptors[lo - 1].tile_end : 0;
    }
    __syncthreads();
    const auto offset = (tile - first_tile) * kCompactionTileBytes;
    const auto span = min(kCompactionTileBytes, desc.span_bytes - offset);
    const auto bytes = offset < desc.bytes ? min(span, desc.bytes - offset) : 0;
    auto* dst = desc.destination + offset;
    const auto* src = bytes ? desc.source + offset : desc.source;
    const auto alignment = reinterpret_cast<std::uintptr_t>(src) |
                           reinterpret_cast<std::uintptr_t>(dst);
    std::size_t copied = 0;
    if (alignment % sizeof(uint4) == 0) {
      copied = bytes / sizeof(uint4) * sizeof(uint4);
      for (std::size_t i = threadIdx.x; i < bytes / sizeof(uint4); i += blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else if (alignment % sizeof(std::uint64_t) == 0) {
      copied = bytes / sizeof(std::uint64_t) * sizeof(std::uint64_t);
      for (std::size_t i = threadIdx.x; i < bytes / sizeof(std::uint64_t); i += blockDim.x)
        reinterpret_cast<std::uint64_t*>(dst)[i] = reinterpret_cast<const std::uint64_t*>(src)[i];
    }
    for (std::size_t i = copied + threadIdx.x; i < bytes; i += blockDim.x) dst[i] = src[i];
    for (std::size_t i = bytes + threadIdx.x; i < span; i += blockDim.x) dst[i] = 0;
    __syncthreads();
  }
}

}  // namespace

BatchOutputLayout build_batch_output_layout(
    const std::vector<std::size_t>& output_sizes) {
  BatchOutputLayout layout;
  layout.offsets.reserve(output_sizes.size());

  std::size_t cursor = 0;
  for (const std::size_t bytes : output_sizes) {
    if (bytes == 0) {
      layout.offsets.push_back(cursor);
      continue;
    }
    const std::size_t aligned_cursor = align_up_output_offset(cursor);
    layout.has_holes = layout.has_holes || (aligned_cursor != cursor);
    layout.offsets.push_back(aligned_cursor);
    cursor = common::checked_add(aligned_cursor, bytes, "codec batch output bytes");
  }
  layout.bytes = cursor;
  return layout;
}

std::size_t batch_compaction_device_workspace_bytes(std::size_t output_count) {
  return common::checked_mul(output_count, sizeof(BatchCopyDescriptor),
                             "codec compaction descriptor bytes");
}

void compact_batch_outputs_async(const std::vector<const std::uint8_t*>& sources,
                                            const std::vector<std::size_t>& output_sizes,
                                            const BatchOutputLayout& layout,
                                            std::uint8_t* destination,
                                            BatchCompactionWorkspace* reusable_workspace,
                                            cudaStream_t stream) {
  if (sources.size() != output_sizes.size() || layout.offsets.size() != output_sizes.size()) {
    throw_invalid("codec batch compaction input sizes do not match");
  }
  if (layout.bytes != 0 && destination == nullptr) {
    throw_invalid("codec batch compaction requires a destination slab");
  }

  std::vector<std::size_t> order;
  order.reserve(output_sizes.size());
  std::size_t descriptor_count = 0;
  for (std::size_t i = 0; i < output_sizes.size(); ++i) {
    if (output_sizes[i] == 0) {
      continue;
    }
    if (sources[i] == nullptr || layout.offsets[i] > layout.bytes ||
        output_sizes[i] > layout.bytes - layout.offsets[i]) {
      throw_runtime("codec batch compaction descriptor is out of bounds");
    }
    order.push_back(i);
    descriptor_count += 1;
  }
  if (descriptor_count == 0) {
    if (layout.bytes != 0)
      check_cuda(cudaMemsetAsync(destination, 0, layout.bytes, stream), "zero empty output layout");
    return;
  }
  if (descriptor_count > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
    throw_runtime("codec batch compaction exceeds CUDA grid limit");
  }

  const auto by_offset = [&](auto a, auto b) { return layout.offsets[a] < layout.offsets[b]; };
  if (!std::is_sorted(order.begin(), order.end(), by_offset))
    std::sort(order.begin(), order.end(), by_offset);
  for (std::size_t j = 0; j < order.size(); ++j) {
    const auto i = order[j];
    const auto next = j + 1 < order.size() ? layout.offsets[order[j + 1]] : layout.bytes;
    if (next < layout.offsets[i] + output_sizes[i])
      throw_invalid("compaction output ranges overlap");
  }
  // A single copy needs neither a descriptor upload nor a compaction kernel.
  if (descriptor_count == 1) {
    const auto i = order.front();
    const auto end = layout.offsets[i] + output_sizes[i];
    if (layout.offsets[i] != 0)
      check_cuda(cudaMemsetAsync(destination, 0, layout.offsets[i], stream), "zero copy prefix");
    if (sources[i] != destination + layout.offsets[i])
      check_cuda(cudaMemcpyAsync(destination + layout.offsets[i], sources[i], output_sizes[i],
                                 cudaMemcpyDeviceToDevice, stream),
                 "compact single output");
    if (end != layout.bytes)
      check_cuda(cudaMemsetAsync(destination + end, 0, layout.bytes - end, stream),
                 "zero copy suffix");
    return;
  }

  const std::size_t descriptor_bytes =
      batch_compaction_device_workspace_bytes(descriptor_count);
  BatchCompactionWorkspace local_workspace;
  BatchCompactionWorkspace& workspace =
      reusable_workspace != nullptr ? *reusable_workspace : local_workspace;
  if (workspace.in_flight) {
    throw_runtime("codec compaction workspace reused before stream synchronization");
  }
  ensure_compaction_workspace(workspace, descriptor_bytes, stream);
  auto* host_descriptors =
      static_cast<BatchCopyDescriptor*>(workspace.host_descriptors.ptr);
  std::size_t tile_count = 0;
  for (std::size_t j = 0; j < order.size(); ++j) {
    const auto i = order[j];
    const auto next = j + 1 < order.size() ? layout.offsets[order[j + 1]] : layout.bytes;
    const auto span = next - layout.offsets[i];
    tile_count = common::checked_add(tile_count, 1 + (span - 1) / kCompactionTileBytes,
                                     "compaction tile count");
    host_descriptors[j] = BatchCopyDescriptor{sources[i], destination + layout.offsets[i],
                                                       output_sizes[i], span, tile_count};
  }
  bool work_queued = false;
  try {
    if (layout.offsets[order.front()] != 0) {
      check_cuda(cudaMemsetAsync(destination, 0, layout.offsets[order.front()], stream),
                 "zero compaction prefix");
      work_queued = true;
    }
    check_cuda(cudaMemcpyAsync(workspace.device_descriptors.buf.ptr, workspace.host_descriptors.ptr,
                               descriptor_bytes, cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync failed for codec compaction descriptors");
    work_queued = true;
    workspace.in_flight = true;

    const dim3 block(kCompactionBlockSize);
    const dim3 grid(static_cast<unsigned int>(std::min<std::size_t>(tile_count, 65535)));
    batch_compaction_kernel<<<grid, block, 0, stream>>>(
        static_cast<const BatchCopyDescriptor*>(workspace.device_descriptors.buf.ptr),
        descriptor_count, tile_count);
    check_cuda(cudaGetLastError(), "codec batch compaction kernel launch failed");

    if (reusable_workspace == nullptr) {
      check_cuda(cudaStreamSynchronize(stream),
                 "codec temporary compaction workspace sync failed");
      work_queued = false;
      workspace.in_flight = false;
    }
  } catch (...) {
    // Both local and session workspaces contain pinned host descriptors. Drain
    // an enqueued H2D before either owner can be destroyed during unwinding.
    if (work_queued && cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
    }
    workspace.in_flight = false;
    throw;
  }
}

}  // namespace bftc::nvcomp_codec::batched
