#include "nvcomp_codec/high_level/batch_output_compaction.h"

#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_error.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace bftc::nvcomp_codec::high_level {
namespace {

constexpr int kCompactionBlockSize = 256;

struct HighLevelBatchCopyDescriptor {
  const std::uint8_t* source = nullptr;
  std::uint8_t* destination = nullptr;
  std::size_t bytes = 0;
  std::size_t span_bytes = 0;  // data plus following alignment padding
};

std::size_t align_up_output_offset(std::size_t cursor) {
  const std::size_t remainder = cursor % kHighLevelBatchOutputAlignment;
  if (remainder == 0) {
    return cursor;
  }
  return common::checked_add(cursor, kHighLevelBatchOutputAlignment - remainder,
                             "HIGH_LEVEL batch output alignment");
}

void ensure_compaction_workspace(HighLevelBatchCompactionWorkspace& workspace,
                                 std::size_t descriptor_bytes, cudaStream_t stream) {
  if (workspace.host_descriptors.bytes < descriptor_bytes) {
    workspace.host_descriptors = PinnedByteBuffer(descriptor_bytes);
  }
  if (workspace.device_descriptors.buf.bytes < descriptor_bytes) {
    workspace.device_descriptors = CodecDeviceBufferOwner(descriptor_bytes, stream, true);
  }
}

__global__ void high_level_batch_compaction_kernel(const HighLevelBatchCopyDescriptor* descriptors,
                                                   std::size_t descriptor_count) {
  const std::size_t descriptor_index = static_cast<std::size_t>(blockIdx.x);
  if (descriptor_index >= descriptor_count) {
    return;
  }

  const HighLevelBatchCopyDescriptor desc = descriptors[descriptor_index];
  constexpr std::size_t kVectorBytes = sizeof(std::uint64_t);
  const bool aligned = (reinterpret_cast<std::uintptr_t>(desc.source) % kVectorBytes == 0) &&
                       (reinterpret_cast<std::uintptr_t>(desc.destination) % kVectorBytes == 0);
  const std::size_t vector_count = aligned ? desc.bytes / kVectorBytes : 0;
  auto* dst_vector = reinterpret_cast<std::uint64_t*>(desc.destination);
  const auto* src_vector = reinterpret_cast<const std::uint64_t*>(desc.source);
  for (std::size_t i = threadIdx.x; i < vector_count; i += blockDim.x) {
    dst_vector[i] = src_vector[i];
  }

  const std::size_t tail_begin = vector_count * kVectorBytes;
  for (std::size_t i = tail_begin + threadIdx.x; i < desc.bytes; i += blockDim.x) {
    desc.destination[i] = desc.source[i];
  }
  for (std::size_t i = desc.bytes + threadIdx.x; i < desc.span_bytes; i += blockDim.x)
    desc.destination[i] = 0;
}

}  // namespace

HighLevelBatchOutputLayout build_high_level_batch_output_layout(
    const std::vector<std::size_t>& output_sizes) {
  HighLevelBatchOutputLayout layout;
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
    cursor = common::checked_add(aligned_cursor, bytes, "HIGH_LEVEL batch output bytes");
  }
  layout.bytes = cursor;
  return layout;
}

std::size_t high_level_batch_compaction_device_workspace_bytes(std::size_t output_count) {
  return common::checked_mul(output_count, sizeof(HighLevelBatchCopyDescriptor),
                             "HIGH_LEVEL compaction descriptor bytes");
}

void compact_high_level_batch_outputs_async(const std::vector<const std::uint8_t*>& sources,
                                            const std::vector<std::size_t>& output_sizes,
                                            const HighLevelBatchOutputLayout& layout,
                                            std::uint8_t* destination,
                                            HighLevelBatchCompactionWorkspace* reusable_workspace,
                                            cudaStream_t stream) {
  if (sources.size() != output_sizes.size() || layout.offsets.size() != output_sizes.size()) {
    throw_invalid("HIGH_LEVEL batch compaction input sizes do not match");
  }
  if (layout.bytes != 0 && destination == nullptr) {
    throw_invalid("HIGH_LEVEL batch compaction requires a destination slab");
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
      throw_runtime("HIGH_LEVEL batch compaction descriptor is out of bounds");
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
    throw_runtime("HIGH_LEVEL batch compaction exceeds CUDA grid limit");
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
      high_level_batch_compaction_device_workspace_bytes(descriptor_count);
  HighLevelBatchCompactionWorkspace local_workspace;
  HighLevelBatchCompactionWorkspace& workspace =
      reusable_workspace != nullptr ? *reusable_workspace : local_workspace;
  if (workspace.in_flight) {
    throw_runtime("HIGH_LEVEL compaction workspace reused before stream synchronization");
  }
  ensure_compaction_workspace(workspace, descriptor_bytes, stream);
  auto* host_descriptors =
      static_cast<HighLevelBatchCopyDescriptor*>(workspace.host_descriptors.ptr);
  for (std::size_t j = 0; j < order.size(); ++j) {
    const auto i = order[j];
    const auto next = j + 1 < order.size() ? layout.offsets[order[j + 1]] : layout.bytes;
    host_descriptors[j] = HighLevelBatchCopyDescriptor{sources[i], destination + layout.offsets[i],
                                                       output_sizes[i], next - layout.offsets[i]};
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
               "cudaMemcpyAsync failed for HIGH_LEVEL compaction descriptors");
    work_queued = true;
    workspace.in_flight = true;

    const dim3 block(kCompactionBlockSize);
    const dim3 grid(static_cast<unsigned int>(descriptor_count));
    high_level_batch_compaction_kernel<<<grid, block, 0, stream>>>(
        static_cast<const HighLevelBatchCopyDescriptor*>(workspace.device_descriptors.buf.ptr),
        descriptor_count);
    check_cuda(cudaGetLastError(), "HIGH_LEVEL batch compaction kernel launch failed");

    if (reusable_workspace == nullptr) {
      check_cuda(cudaStreamSynchronize(stream),
                 "HIGH_LEVEL temporary compaction workspace sync failed");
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

}  // namespace bftc::nvcomp_codec::high_level
