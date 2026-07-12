#include "common/workspace_pool.h"
#include "common/common_internal.h"
#include "nvcomp_codec/common/batched_cleanup.h"
#include "nvcomp_codec/common/batched_error.h"
#include "nvcomp_codec/common/batched_options.h"
#include "nvcomp_codec/common/batched_validation.h"
#include "nvcomp_codec/batched/pending_internal.h"
#include "nvcomp_codec/high_level/batch_output_compaction.h"
#include "nvcomp_codec/high_level/session.h"
#include "nvcomp_codec/low_level/batched_state.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include <nvcomp/ans.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

namespace tensor_cucomp::nvcomp_codec::batched {
namespace {

double host_elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

class DeviceBufferCleanupGuard {
 public:
  DeviceBufferCleanupGuard() = default;

  DeviceBufferCleanupGuard(
      DeviceBuffer& buffer,
      bool reusable,
      int device,
      cudaStream_t stream) {
    reset(buffer, reusable, device, stream);
  }

  ~DeviceBufferCleanupGuard() {
    if (!active_ || buffer_ == nullptr || buffer_->ptr == nullptr) {
      return;
    }
    if (reusable_) {
      try {
        common::release_workspace_reuse_buffer(*buffer_, device_, stream_);
      } catch (...) {
      }
    } else {
      if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        cudaGetLastError();
      }
      if (cudaFree(buffer_->ptr) != cudaSuccess) {
        cudaGetLastError();
      }
      buffer_->ptr = nullptr;
      buffer_->bytes = 0;
    }
  }

  DeviceBufferCleanupGuard(const DeviceBufferCleanupGuard&) = delete;
  DeviceBufferCleanupGuard& operator=(const DeviceBufferCleanupGuard&) = delete;

  void reset(
      DeviceBuffer& buffer,
      bool reusable,
      int device,
      cudaStream_t stream) {
    buffer_ = &buffer;
    reusable_ = reusable;
    device_ = device;
    stream_ = stream;
    active_ = true;
  }

  void dismiss() { active_ = false; }

 private:
  DeviceBuffer* buffer_ = nullptr;
  bool reusable_ = false;
  int device_ = -1;
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

class DeviceBufferVectorCleanupGuard {
 public:
  DeviceBufferVectorCleanupGuard(
      std::vector<DeviceBuffer>& buffers,
      bool reusable,
      int device,
      cudaStream_t stream)
      : buffers_(&buffers),
        reusable_(reusable),
        device_(device),
        stream_(stream) {}

  ~DeviceBufferVectorCleanupGuard() {
    if (!active_ || buffers_ == nullptr) {
      return;
    }
    if (reusable_) {
      for (auto& buf : *buffers_) {
        if (buf.ptr != nullptr) {
          try {
            common::release_workspace_reuse_buffer(buf, device_, stream_);
          } catch (...) {
          }
        }
      }
      return;
    }
    bool needs_sync = false;
    for (const auto& buf : *buffers_) {
      needs_sync = needs_sync || (buf.ptr != nullptr);
    }
    if (needs_sync && cudaStreamSynchronize(stream_) != cudaSuccess) {
      cudaGetLastError();
    }
    for (auto& buf : *buffers_) {
      if (buf.ptr != nullptr) {
        if (cudaFree(buf.ptr) != cudaSuccess) {
          cudaGetLastError();
        }
        buf.ptr = nullptr;
        buf.bytes = 0;
      }
    }
  }

  DeviceBufferVectorCleanupGuard(const DeviceBufferVectorCleanupGuard&) = delete;
  DeviceBufferVectorCleanupGuard& operator=(const DeviceBufferVectorCleanupGuard&) = delete;

  void dismiss() { active_ = false; }

 private:
  std::vector<DeviceBuffer>* buffers_ = nullptr;
  bool reusable_ = false;
  int device_ = -1;
  cudaStream_t stream_ = nullptr;
  bool active_ = true;
};

std::size_t checked_scratch_add(
    std::size_t a,
    std::size_t b,
    const char* field_name) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    nvcomp_codec::throw_runtime(
        std::string("scratch stat overflow in ") + field_name);
  }
  return a + b;
}

ScratchStats combine_scratch_stats(
    const ScratchStats& a,
    const ScratchStats& b) {
  ScratchStats out;
  out.current_bytes = checked_scratch_add(
      a.current_bytes,
      b.current_bytes,
      "combined scratch current bytes");
  out.peak_bytes = std::max(a.peak_bytes, b.peak_bytes);
  out.total_allocated_bytes = checked_scratch_add(
      a.total_allocated_bytes,
      b.total_allocated_bytes,
      "combined scratch total allocated bytes");
  out.allocation_count = checked_scratch_add(
      a.allocation_count,
      b.allocation_count,
      "combined scratch allocation count");
  out.free_count = checked_scratch_add(
      a.free_count,
      b.free_count,
      "combined scratch free count");
  out.max_single_allocation_bytes =
      std::max(a.max_single_allocation_bytes, b.max_single_allocation_bytes);
  return out;
}

void check_nvcomp_status(nvcompStatus_t status, const char* msg) {
  if (status != nvcompSuccess) {
    nvcomp_codec::throw_runtime(
        std::string(msg) + ": nvCOMP status " + std::to_string(static_cast<int>(status)));
  }
}

PendingBatchedCompression launch_compress_device_buffers_batched_high_level(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session) {
  if (high_level_session == nullptr || !high_level_session->valid()) {
    nvcomp_codec::throw_runtime(
        "internal error: HIGH_LEVEL batched compression requires HighLevelManagerSession");
  }
  auto impl = std::make_shared<nvcomp_codec::PendingBatchedCompressionImpl>();
  impl->result_count = inputs.size();
  impl->stream = stream;
  nvcomp_codec::check_cuda(
      cudaGetDevice(&impl->device),
      "cudaGetDevice failed for batched compression");
  impl->manager = high_level_session->manager();
  impl->high_level_session = high_level_session;
  impl->release_manager_scratch_on_finalize = false;
  if (const auto& tracker = high_level_session->scratch_tracker()) {
    tracker->reset_interval();
    impl->high_level_scratch_tracker = tracker;
    impl->has_high_level_scratch_interval = true;
  }
  impl->nonzero_indices.reserve(inputs.size());
  impl->reusable_outputs = (opts.workspace_reuse != 0);
  impl->high_level_aggregate_outputs =
      (opts.aggregate_compressed_outputs != 0);

  std::vector<std::size_t> input_sizes;
  input_sizes.reserve(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].bytes == 0) {
      continue;
    }
    impl->nonzero_indices.push_back(i);
    input_sizes.push_back(inputs[i].bytes);
  }

  if (impl->nonzero_indices.empty()) {
    impl->completed_sync = true;
    impl->finalized = true;
    impl->completed_result.compressed.device_chunks.resize(inputs.size());
    impl->completed_result.compressed.compressed_bytes.assign(inputs.size(), 0);

    PendingBatchedCompression pending;
    pending.impl = std::move(impl);
    return pending;
  }

  std::vector<const uint8_t*>* host_uncomp_ptrs = &impl->host_uncomp_ptrs;
  std::vector<uint8_t*>* host_comp_ptrs = &impl->host_comp_ptrs;
  if (high_level_session->reuse_staging()) {
    high_level_session->begin_staging();
    impl->high_level_session_staging_active = true;
    host_uncomp_ptrs = &high_level_session->host_input_ptrs();
    host_comp_ptrs = &high_level_session->host_output_ptrs();
  }
  host_uncomp_ptrs->reserve(impl->nonzero_indices.size());
  host_comp_ptrs->reserve(impl->nonzero_indices.size());
  if (!impl->high_level_aggregate_outputs) {
    impl->owned_outputs.reserve(impl->nonzero_indices.size());
  }

  impl->high_level_configs = impl->manager->configure_compression(input_sizes);
  if (impl->high_level_configs.size() != impl->nonzero_indices.size()) {
    nvcomp_codec::throw_runtime(
        "HIGH_LEVEL configure_compression returned unexpected batch size");
  }

  if (impl->high_level_aggregate_outputs) {
    std::vector<std::size_t> bound_sizes(inputs.size(), 0);
    for (std::size_t local = 0; local < impl->nonzero_indices.size(); ++local) {
      bound_sizes[impl->nonzero_indices[local]] =
          impl->high_level_configs[local].max_compressed_buffer_size;
    }
    const auto bound_layout =
        nvcomp_codec::high_level::build_high_level_batch_output_layout(
            bound_sizes);
    impl->high_level_bound_output_offsets = bound_layout.offsets;
    if (opts.workspace_reuse) {
      auto& arena =
          high_level_session->ensure_bound_output_arena(bound_layout.bytes);
      impl->high_level_bound_output_arena_view = arena.buffer();
      impl->high_level_bound_output_arena_session_owned = true;
    } else {
      impl->high_level_bound_output_arena =
          common::DeviceBufferOwner(bound_layout.bytes, stream, true);
      impl->high_level_bound_output_arena_view =
          impl->high_level_bound_output_arena.buffer();
    }
    auto* bound_base = static_cast<std::uint8_t*>(
        impl->high_level_bound_output_arena_view.ptr);
    for (std::size_t local = 0; local < impl->nonzero_indices.size(); ++local) {
      const std::size_t i = impl->nonzero_indices[local];
      host_uncomp_ptrs->push_back(inputs[i].ptr);
      host_comp_ptrs->push_back(
          bound_base + impl->high_level_bound_output_offsets[i]);
    }
  } else {
    for (std::size_t local = 0; local < impl->nonzero_indices.size(); ++local) {
      const std::size_t i = impl->nonzero_indices[local];
      host_uncomp_ptrs->push_back(inputs[i].ptr);
      DeviceBuffer out_buf;
      if (opts.workspace_reuse) {
        out_buf = common::acquire_workspace_reuse_buffer(
            impl->device,
            impl->high_level_configs[local].max_compressed_buffer_size,
            stream);
      } else {
        out_buf.bytes = impl->high_level_configs[local].max_compressed_buffer_size;
        nvcomp_codec::check_cuda(
            cudaMalloc(&out_buf.ptr, out_buf.bytes),
            "cudaMalloc failed for HIGH_LEVEL batched output");
      }
      host_comp_ptrs->push_back(static_cast<uint8_t*>(out_buf.ptr));
      impl->owned_outputs.push_back(out_buf);
    }
  }

  std::size_t* d_comp_sizes_ptr = nullptr;
  const std::size_t comp_size_table_bytes = common::checked_mul(
      impl->nonzero_indices.size(),
      sizeof(std::size_t),
      "HIGH_LEVEL compressed-size table bytes");
  if (high_level_session->reuse_staging()) {
    auto& d_comp_sizes = high_level_session->ensure_device_size_buffer(
        comp_size_table_bytes);
    auto& h_comp_sizes =
        high_level_session->ensure_pinned_size_buffer(impl->nonzero_indices.size());
    d_comp_sizes_ptr = static_cast<std::size_t*>(d_comp_sizes.buf.ptr);
    impl->high_level_h_comp_sizes_ptr = h_comp_sizes.ptr;
  } else {
    impl->d_comp_sizes = nvcomp_codec::CodecDeviceBufferOwner(
        comp_size_table_bytes,
        stream,
        true);
    impl->h_comp_sizes =
        nvcomp_codec::PinnedSizeBuffer(impl->nonzero_indices.size());
    d_comp_sizes_ptr = static_cast<std::size_t*>(impl->d_comp_sizes.buf.ptr);
    impl->high_level_h_comp_sizes_ptr = impl->h_comp_sizes.ptr;
  }

  impl->manager->compress(
      host_uncomp_ptrs->data(),
      host_comp_ptrs->data(),
      impl->high_level_configs,
      d_comp_sizes_ptr);
  high_level_session->note_stream_work_queued();

  if (!impl->nonzero_indices.empty()) {
    nvcomp_codec::check_cuda(
        cudaMemcpyAsync(
            impl->high_level_h_comp_sizes_ptr,
            d_comp_sizes_ptr,
            comp_size_table_bytes,
            cudaMemcpyDeviceToHost,
            stream),
        "cudaMemcpyAsync failed for HIGH_LEVEL compressed sizes");
  }

  PendingBatchedCompression pending;
  pending.impl = std::move(impl);
  return pending;
}

BatchedCodecResult compress_device_buffers_batched_once(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    HighLevelManagerSession* high_level_session,
    LowLevelBatchedSession* low_level_session) {
  auto pending = launch_compress_device_buffers_batched(
      inputs,
      opts,
      stream,
      high_level_session,
      low_level_session);
  return finalize_compress_device_buffers_batched(pending, stream, false);
}

void record_retry_leaf(
    BatchedCodecRetryStats* stats,
    std::size_t base,
    std::size_t count,
    std::size_t depth,
    int from_oom_retry,
    const ScratchStats& scratch) {
  if (stats == nullptr) {
    return;
  }
  stats->leaves.push_back(BatchedCodecRetryLeaf{
      base,
      base + count,
      depth,
      from_oom_retry,
      scratch});
}

BatchedCodecResult merge_compress_retry_results(
    BatchedCodecResult& left,
    BatchedCodecResult& right,
    std::size_t expected_count,
    cudaStream_t stream) {
  const std::size_t merged_count =
      left.compressed.device_chunks.size() + right.compressed.device_chunks.size();
  const std::size_t left_count = left.compressed.device_chunks.size();
  if (merged_count != expected_count ||
      left.compressed.device_chunks.size() != left.compressed.compressed_bytes.size() ||
      right.compressed.device_chunks.size() != right.compressed.compressed_bytes.size() ||
      (!left.compressed.low_level_subchunk_compressed_sizes.empty() &&
       left.compressed.low_level_subchunk_compressed_sizes.size() !=
           left.compressed.device_chunks.size()) ||
      (!right.compressed.low_level_subchunk_compressed_sizes.empty() &&
       right.compressed.low_level_subchunk_compressed_sizes.size() !=
           right.compressed.device_chunks.size())) {
    nvcomp_codec::throw_runtime(
        "OOM retry compression produced an unexpected batch result size");
  }

  BatchedCodecResult out;
  BatchedCompressedBufferCleanupGuard cleanup(out.compressed, stream);
  out.compressed.device_chunks.reserve(expected_count);
  out.compressed.compressed_bytes.reserve(expected_count);
  const bool has_low_level_metadata =
      !left.compressed.low_level_subchunk_compressed_sizes.empty() ||
      !right.compressed.low_level_subchunk_compressed_sizes.empty();
  if (has_low_level_metadata) {
    out.compressed.low_level_subchunk_compressed_sizes.reserve(expected_count);
  }
  out.compressed.owned_device_allocations.reserve(
      left.compressed.owned_device_allocations.size() +
      right.compressed.owned_device_allocations.size());

  for (auto& allocation : left.compressed.owned_device_allocations) {
    out.compressed.owned_device_allocations.push_back(allocation);
    allocation.buffer = DeviceBuffer{};
  }
  left.compressed.owned_device_allocations.clear();

  for (auto& chunk : left.compressed.device_chunks) {
    out.compressed.device_chunks.push_back(chunk);
    chunk = DeviceBuffer{};
  }
  for (const auto bytes : left.compressed.compressed_bytes) {
    out.compressed.compressed_bytes.push_back(bytes);
  }
  if (has_low_level_metadata) {
    if (left.compressed.low_level_subchunk_compressed_sizes.empty()) {
      out.compressed.low_level_subchunk_compressed_sizes.resize(
          out.compressed.low_level_subchunk_compressed_sizes.size() +
          left.compressed.device_chunks.size());
    } else {
      for (auto& sizes : left.compressed.low_level_subchunk_compressed_sizes) {
        out.compressed.low_level_subchunk_compressed_sizes.push_back(std::move(sizes));
      }
    }
  }
  left.compressed.device_chunks.clear();
  left.compressed.compressed_bytes.clear();
  left.compressed.low_level_subchunk_compressed_sizes.clear();

  for (auto& allocation : right.compressed.owned_device_allocations) {
    BatchedOwnedDeviceAllocation shifted = allocation;
    shifted.tensor_begin += left_count;
    shifted.tensor_end += left_count;
    out.compressed.owned_device_allocations.push_back(shifted);
    allocation.buffer = DeviceBuffer{};
  }
  right.compressed.owned_device_allocations.clear();

  for (auto& chunk : right.compressed.device_chunks) {
    out.compressed.device_chunks.push_back(chunk);
    chunk = DeviceBuffer{};
  }
  for (const auto bytes : right.compressed.compressed_bytes) {
    out.compressed.compressed_bytes.push_back(bytes);
  }
  if (has_low_level_metadata) {
    if (right.compressed.low_level_subchunk_compressed_sizes.empty()) {
      out.compressed.low_level_subchunk_compressed_sizes.resize(
          out.compressed.low_level_subchunk_compressed_sizes.size() +
          right.compressed.device_chunks.size());
    } else {
      for (auto& sizes : right.compressed.low_level_subchunk_compressed_sizes) {
        out.compressed.low_level_subchunk_compressed_sizes.push_back(std::move(sizes));
      }
    }
  }
  right.compressed.device_chunks.clear();
  right.compressed.compressed_bytes.clear();
  right.compressed.low_level_subchunk_compressed_sizes.clear();
  out.scratch = combine_scratch_stats(left.scratch, right.scratch);
  out.finalize_sync_ms = left.finalize_sync_ms + right.finalize_sync_ms;

  nvcomp_codec::validate_batched_compression_result(
      out.compressed,
      expected_count);
  cleanup.dismiss();
  return out;
}

BatchedCodecResult compress_device_buffers_batched_retry_impl(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    std::size_t base,
    std::size_t depth,
    int from_oom_retry,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  try {
    BatchedCodecResult result = compress_device_buffers_batched_once(
        inputs,
        opts,
        stream,
        high_level_session,
        low_level_session);
    BatchedCompressedBufferCleanupGuard cleanup(result.compressed, stream);
    nvcomp_codec::validate_batched_compression_result(
        result.compressed,
        inputs.size());
    record_retry_leaf(
        retry_stats,
        base,
        inputs.size(),
        depth,
        from_oom_retry,
        result.scratch);
    cleanup.dismiss();
    return result;
  } catch (const std::exception& e) {
    if (!nvcomp_codec::is_probable_cuda_oom_exception(e) ||
        inputs.size() <= 1) {
      throw;
    }

    nvcomp_codec::clear_cuda_error_after_oom();
    if (retry_stats != nullptr) {
      retry_stats->oom_retry_count += 1;
      retry_stats->oom_retry_split_count += 1;
      retry_stats->oom_retry_max_depth =
          std::max(retry_stats->oom_retry_max_depth, depth + 1);
    }

    const std::size_t mid = inputs.size() / 2;
    std::vector<BatchedInputBufferView> left_inputs(
        inputs.begin(),
        inputs.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<BatchedInputBufferView> right_inputs(
        inputs.begin() + static_cast<std::ptrdiff_t>(mid),
        inputs.end());

    BatchedCodecResult left_result;
    BatchedCodecResult right_result;
    bool have_left = false;
    bool have_right = false;
    try {
      left_result = compress_device_buffers_batched_retry_impl(
          left_inputs,
          opts,
          stream,
          retry_stats,
          base,
          depth + 1,
          1,
          high_level_session,
          low_level_session);
      have_left = true;
      right_result = compress_device_buffers_batched_retry_impl(
          right_inputs,
          opts,
          stream,
          retry_stats,
          base + mid,
          depth + 1,
          1,
          high_level_session,
          low_level_session);
      have_right = true;
      return merge_compress_retry_results(
          left_result,
          right_result,
          inputs.size(),
          stream);
    } catch (...) {
      if (have_left) {
        free_batched_compressed_buffer(left_result.compressed, stream);
      }
      if (have_right) {
        free_batched_compressed_buffer(right_result.compressed, stream);
      }
      throw;
    }
  }
}

} // namespace

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  nvcomp_codec::validate_batched_inputs(inputs);
  const auto backend = nvcomp_codec::resolve_batched_codec_backend_checked(opts);
  switch (backend) {
    case BatchedCodecBackend::HIGH_LEVEL:
      return launch_compress_device_buffers_batched_high_level(
          inputs,
          opts,
          stream,
          high_level_session);
    case BatchedCodecBackend::LOW_LEVEL:
      return nvcomp_codec::launch_compress_device_buffers_batched_low_level(
          inputs,
          opts,
          stream,
          low_level_session);
    default:
      nvcomp_codec::throw_runtime("internal error: unknown batched codec backend");
  }
}

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  if (!pending.impl) {
    nvcomp_codec::throw_invalid(
        "finalize_compress_device_buffers_batched called with empty pending state");
  }

  auto impl = std::static_pointer_cast<nvcomp_codec::PendingBatchedCompressionImpl>(pending.impl);
  pending.impl.reset();

  if (impl->completed_sync) {
    nvcomp_codec::validate_batched_compression_result(
        impl->completed_result.compressed,
        impl->result_count);
    impl->finalized = true;
    return std::move(impl->completed_result);
  }

  if (impl->low_level_pending) {
    return nvcomp_codec::finalize_compress_device_buffers_batched_low_level(
        *impl,
        stream,
        stream_already_synchronized);
  }

  double finalize_sync_ms = 0.0;
  if (!stream_already_synchronized) {
    const auto sync_start = std::chrono::steady_clock::now();
    nvcomp_codec::check_cuda(
        cudaStreamSynchronize(stream),
        "HIGH_LEVEL batched compression sync failed");
    finalize_sync_ms += host_elapsed_ms(sync_start, std::chrono::steady_clock::now());
  }
  if (impl->high_level_session != nullptr) {
    impl->high_level_session->note_stream_synchronized();
  }
  nvcomp_codec::check_high_level_compress_statuses(impl->high_level_configs);
  ScratchStats scratch{};
  if (impl->release_manager_scratch_on_finalize) {
    scratch = nvcomp_codec::finalize_high_level_scratch_tracker(
        impl->manager.get(),
        impl->high_level_scratch_tracker);
  } else if (impl->high_level_scratch_tracker != nullptr) {
    if (impl->has_high_level_scratch_interval) {
      scratch = impl->high_level_scratch_tracker->interval_snapshot();
    } else {
      scratch = impl->high_level_scratch_tracker->snapshot();
    }
  }

  BatchedCodecResult out;
  out.scratch = scratch;
  out.finalize_sync_ms = finalize_sync_ms;
  out.compressed.device_chunks.resize(impl->result_count);
  out.compressed.compressed_bytes.assign(impl->result_count, 0);
  BatchedCompressedBufferCleanupGuard out_cleanup(out.compressed, stream);

  if (impl->high_level_aggregate_outputs) {
    out.compressed.owned_device_allocations.reserve(1);
    if (impl->high_level_bound_output_offsets.size() != impl->result_count ||
        impl->high_level_bound_output_arena_view.ptr == nullptr) {
      nvcomp_codec::throw_runtime(
          "internal error: HIGH_LEVEL aggregate output arena is incomplete");
    }

    std::vector<const std::uint8_t*> sources(impl->result_count, nullptr);
    auto* bound_base = static_cast<const std::uint8_t*>(
        impl->high_level_bound_output_arena_view.ptr);
    for (std::size_t local = 0; local < impl->nonzero_indices.size(); ++local) {
      const std::size_t idx = impl->nonzero_indices[local];
      const std::size_t actual_bytes =
          impl->high_level_h_comp_sizes_ptr[local];
      if (actual_bytes >
          impl->high_level_configs[local].max_compressed_buffer_size) {
        nvcomp_codec::throw_runtime(
            "HIGH_LEVEL compressed output exceeds configured bound");
      }
      out.compressed.compressed_bytes[idx] = actual_bytes;
      if (actual_bytes != 0) {
        sources[idx] =
            bound_base + impl->high_level_bound_output_offsets[idx];
      }
    }

    const auto compact_layout =
        nvcomp_codec::high_level::build_high_level_batch_output_layout(
            out.compressed.compressed_bytes);
    DeviceBuffer compact_slab;
    if (impl->reusable_outputs) {
      compact_slab = common::acquire_workspace_reuse_buffer(
          impl->device,
          compact_layout.bytes,
          stream);
    } else if (compact_layout.bytes != 0) {
      compact_slab.bytes = compact_layout.bytes;
      nvcomp_codec::check_cuda(
          cudaMalloc(&compact_slab.ptr, compact_slab.bytes),
          "cudaMalloc failed for exact HIGH_LEVEL compact batch output");
    }
    DeviceBufferCleanupGuard compact_cleanup(
        compact_slab,
        impl->reusable_outputs,
        impl->device,
        stream);
    if (impl->reusable_outputs && compact_slab.ptr != nullptr) {
      common::register_workspace_reuse_buffer(compact_slab, impl->device);
    }
    if (compact_layout.has_holes && compact_slab.ptr != nullptr) {
      nvcomp_codec::check_cuda(
          cudaMemsetAsync(
              compact_slab.ptr,
              0,
              compact_layout.bytes,
              stream),
          "cudaMemsetAsync failed for HIGH_LEVEL compact batch output");
    }

    nvcomp_codec::high_level::HighLevelBatchCompactionWorkspace*
        reusable_compaction_workspace = nullptr;
    if (impl->reusable_outputs && impl->high_level_session != nullptr) {
      reusable_compaction_workspace =
          &impl->high_level_session->batch_compaction_workspace();
    }
    const auto compaction_start = std::chrono::steady_clock::now();
    nvcomp_codec::high_level::compact_high_level_batch_outputs_async(
        sources,
        out.compressed.compressed_bytes,
        compact_layout,
        static_cast<std::uint8_t*>(compact_slab.ptr),
        reusable_compaction_workspace,
        stream);
    if (impl->high_level_session != nullptr &&
        reusable_compaction_workspace != nullptr) {
      impl->high_level_session->note_stream_work_queued();
    }
    if (reusable_compaction_workspace == nullptr) {
      out.finalize_sync_ms += host_elapsed_ms(
          compaction_start,
          std::chrono::steady_clock::now());
    }

    auto* compact_base = static_cast<std::uint8_t*>(compact_slab.ptr);
    if (compact_slab.ptr != nullptr) {
      out.compressed.owned_device_allocations.push_back(
          BatchedOwnedDeviceAllocation{
              compact_slab,
              0,
              impl->result_count});
      compact_slab = DeviceBuffer{};
      compact_cleanup.dismiss();
    }
    for (std::size_t i = 0; i < impl->result_count; ++i) {
      if (out.compressed.compressed_bytes[i] == 0) {
        continue;
      }
      out.compressed.device_chunks[i] = DeviceBuffer{
          compact_base + compact_layout.offsets[i],
          out.compressed.compressed_bytes[i]};
    }

    // The compaction kernel is ordered after compression and before this
    // stream-ordered release. Only the exact compact slab escapes.
    if (!impl->high_level_bound_output_arena_session_owned) {
      impl->high_level_bound_output_arena = common::DeviceBufferOwner{};
    }
    impl->high_level_bound_output_arena_view = DeviceBuffer{};
    impl->high_level_bound_output_offsets.clear();
    nvcomp_codec::validate_batched_compression_result(
        out.compressed,
        impl->result_count);
    impl->finalized = true;
    if (impl->high_level_session_staging_active &&
        impl->high_level_session != nullptr) {
      impl->high_level_session->end_staging();
      impl->high_level_session_staging_active = false;
    }
    out_cleanup.dismiss();
    return out;
  }

  std::vector<std::size_t> pending_shrink_sources;
  for (std::size_t local = 0; local < impl->nonzero_indices.size(); ++local) {
    const std::size_t idx = impl->nonzero_indices[local];
    DeviceBuffer full_bound_buf = impl->owned_outputs[local];
    const std::size_t actual_bytes = impl->high_level_h_comp_sizes_ptr[local];
    DeviceBuffer final_buf = full_bound_buf;
    DeviceBufferCleanupGuard final_buf_cleanup;
    bool clear_owned_output = false;
    if (full_bound_buf.ptr != nullptr && actual_bytes < full_bound_buf.bytes) {
      if (actual_bytes == 0) {
        final_buf = DeviceBuffer{};
      } else {
        if (impl->reusable_outputs) {
          final_buf = common::acquire_workspace_reuse_buffer(impl->device, actual_bytes, stream);
        } else {
          final_buf.bytes = actual_bytes;
          nvcomp_codec::check_cuda(
              cudaMalloc(&final_buf.ptr, final_buf.bytes),
              "cudaMalloc failed for right-sized HIGH_LEVEL batched output");
        }
        final_buf_cleanup.reset(
            final_buf,
            impl->reusable_outputs,
            impl->device,
            stream);
        nvcomp_codec::check_cuda(
            cudaMemcpyAsync(
                final_buf.ptr,
                full_bound_buf.ptr,
                actual_bytes,
                cudaMemcpyDeviceToDevice,
                stream),
            "cudaMemcpyAsync D2D failed for right-sized HIGH_LEVEL batched output");
        if (impl->reusable_outputs && final_buf.ptr != nullptr) {
          common::register_workspace_reuse_buffer(final_buf, impl->device);
        }
      }
      if (impl->reusable_outputs && full_bound_buf.ptr != nullptr) {
        common::release_workspace_reuse_buffer(full_bound_buf, impl->device, stream);
        clear_owned_output = true;
      } else if (actual_bytes > 0 && full_bound_buf.ptr != nullptr) {
        pending_shrink_sources.push_back(local);
      } else if (full_bound_buf.ptr != nullptr) {
        nvcomp_codec::check_cuda(
            cudaFree(full_bound_buf.ptr),
            "cudaFree failed for oversized HIGH_LEVEL batched output");
        clear_owned_output = true;
      }
    } else if (impl->reusable_outputs && final_buf.ptr != nullptr) {
      common::register_workspace_reuse_buffer(final_buf, impl->device);
    }
    out.compressed.device_chunks[idx] = final_buf;
    out.compressed.compressed_bytes[idx] = actual_bytes;
    final_buf_cleanup.dismiss();
    if (clear_owned_output || final_buf.ptr == full_bound_buf.ptr) {
      impl->owned_outputs[local] = DeviceBuffer{};
    }
  }

  if (!pending_shrink_sources.empty()) {
    const auto shrink_sync_start = std::chrono::steady_clock::now();
    nvcomp_codec::check_cuda(
        cudaStreamSynchronize(stream),
        "HIGH_LEVEL batched right-sized output copy sync failed");
    out.finalize_sync_ms += host_elapsed_ms(
        shrink_sync_start,
        std::chrono::steady_clock::now());
    for (const std::size_t local : pending_shrink_sources) {
      DeviceBuffer full_bound_buf = impl->owned_outputs[local];
      if (impl->reusable_outputs && full_bound_buf.ptr != nullptr) {
        common::release_workspace_reuse_buffer(full_bound_buf, impl->device, stream);
      } else if (full_bound_buf.ptr != nullptr) {
        nvcomp_codec::check_cuda(
            cudaFree(full_bound_buf.ptr),
            "cudaFree failed for oversized HIGH_LEVEL batched output");
      }
      impl->owned_outputs[local] = DeviceBuffer{};
    }
  }

  nvcomp_codec::validate_batched_compression_result(
      out.compressed,
      impl->result_count);
  impl->finalized = true;
  if (impl->high_level_session_staging_active && impl->high_level_session != nullptr) {
    impl->high_level_session->end_staging();
    impl->high_level_session_staging_active = false;
  }
  out_cleanup.dismiss();
  return out;
}

BatchedCodecResult compress_device_buffers_batched_with_oom_retry(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    HighLevelManagerSession* high_level_session,
    LowLevelBatchedSession* low_level_session) {
  if (retry_stats != nullptr) {
    *retry_stats = BatchedCodecRetryStats{};
  }
  int device = -1;
  nvcomp_codec::check_cuda(
      cudaGetDevice(&device),
      "cudaGetDevice failed for batched compression retry");
  std::optional<nvcomp_codec::HighLevelManagerSession> owned_high_level_session;
  if (high_level_session == nullptr &&
      nvcomp_codec::high_level_manager_session_needed(opts)) {
    owned_high_level_session.emplace(opts, stream, device);
    high_level_session = &*owned_high_level_session;
  }
  std::optional<nvcomp_codec::LowLevelBatchedSession> owned_low_level_session;
  if (low_level_session == nullptr &&
      nvcomp_codec::low_level_manager_session_needed(opts)) {
    owned_low_level_session.emplace(opts, stream, device);
    low_level_session = &*owned_low_level_session;
  }
  return compress_device_buffers_batched_retry_impl(
      inputs,
      opts,
      stream,
      retry_stats,
      0,
      0,
      0,
      high_level_session,
      low_level_session);
}

} // namespace tensor_cucomp::nvcomp_codec::batched

namespace tensor_cucomp::nvcomp_codec {

PendingBatchedCompression launch_compress_device_buffers_batched(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::launch_compress_device_buffers_batched(
      inputs,
      opts,
      stream,
      high_level_session,
      low_level_session);
}

BatchedCodecResult finalize_compress_device_buffers_batched(
    PendingBatchedCompression& pending,
    cudaStream_t stream,
    bool stream_already_synchronized) {
  return batched::finalize_compress_device_buffers_batched(
      pending,
      stream,
      stream_already_synchronized);
}

BatchedCodecResult compress_device_buffers_batched_with_oom_retry(
    const std::vector<BatchedInputBufferView>& inputs,
    const BatchedCodecOptions& opts,
    cudaStream_t stream,
    BatchedCodecRetryStats* retry_stats,
    nvcomp_codec::HighLevelManagerSession* high_level_session,
    nvcomp_codec::LowLevelBatchedSession* low_level_session) {
  return batched::compress_device_buffers_batched_with_oom_retry(
      inputs,
      opts,
      stream,
      retry_stats,
      high_level_session,
      low_level_session);
}

} // namespace tensor_cucomp::nvcomp_codec
