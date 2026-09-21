#include "top/planner/codec_options.h"
#include "top/package/buffers.h"
#include "bftc/bftc.h"
#include "common/common_internal.h"
#include "common/memory.h"
#include "top/execution/executor.h"
#include "top/package/staging_internal.h"
#include "top/request_validation.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bftc {

using top::package::StagedDeviceBuffer;
using top::package::stage_input_buffer_to_device;

namespace {

std::string compress_tensor_view_label(const TensorInputView& view) {
  return "tensor view '" + view.name + "'";
}

std::string decompress_tensor_view_label(const TensorOutputView& view) {
  return "output tensor view '" + view.name + "'";
}

struct StagedOutputBuffer {
  OwnedBuffer buffer{};
  common::DeviceBufferOwner owner{};
  MemoryLocation original_location = MemoryLocation::HOST;
};

StagedDeviceBuffer stage_tensor_view_input_to_device(
    const TensorInputView& view,
    int gpu,
    int workspace_reuse,
    cudaStream_t stream,
    std::unordered_map<const void*, MemoryLocation>* location_cache) {
  OwnedBuffer input;
  input.ptr = view.ptr;
  input.bytes = view.storage_byte_size;
  input.ownership = BufferOwnership::EXTERNAL;
  input.device = gpu;

  const auto label = compress_tensor_view_label(view);
  return stage_input_buffer_to_device(
      input,
      label.c_str(),
      gpu,
      workspace_reuse,
      stream,
      location_cache);
}

StagedOutputBuffer stage_output_view_to_device(
    const TensorOutputView& view,
    int gpu,
    int workspace_reuse,
    cudaStream_t stream,
    std::unordered_map<const void*, MemoryLocation>* location_cache) {
  const auto label = decompress_tensor_view_label(view);
  StagedOutputBuffer staged;
  staged.original_location =
      common::detect_memory_location(
          view.ptr,
          view.storage_byte_size,
          label.c_str(),
          gpu,
          location_cache);

  if (staged.original_location == MemoryLocation::DEVICE) {
    staged.buffer.ptr = view.ptr;
    staged.buffer.bytes = view.storage_byte_size;
    staged.buffer.location = MemoryLocation::DEVICE;
    staged.buffer.ownership = BufferOwnership::EXTERNAL;
    staged.buffer.device = gpu;
    return staged;
  }

  if (workspace_reuse != 0) {
    staged.owner = common::DeviceBufferOwner(view.storage_byte_size, gpu, stream, true);
  } else {
    staged.owner = common::DeviceBufferOwner(view.storage_byte_size);
  }
  staged.buffer.ptr = staged.owner.ptr;
  staged.buffer.bytes = view.storage_byte_size;
  staged.buffer.location = MemoryLocation::DEVICE;
  staged.buffer.ownership = BufferOwnership::EXTERNAL;
  staged.buffer.device = gpu;
  return staged;
}

void copy_output_view_back_to_host(
    const TensorOutputView& output,
    const OwnedBuffer& staged_device_buffer,
    cudaStream_t stream) {
  if (output.storage_byte_size == 0) {
    return;
  }

  const auto label = decompress_tensor_view_label(output);
  common::copy_buffer_to_host_async(
      output.ptr,
      staged_device_buffer.ptr,
      output.storage_byte_size,
      stream,
      (std::string("cudaMemcpy D2H staging failed for ") + label).c_str());
}

} // namespace



CompressTensorViewsResult tensors_split_compress(const CompressTensorViewsRequest& req) {
  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto validation_t0 = collect_metrics
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
  top::validate_compress_tensor_views_request(req);
  const double validation_ms =
      collect_metrics
          ? common::wall_elapsed_ms(validation_t0, std::chrono::steady_clock::now())
          : 0.0;
  // RAII-scope the CUDA device for the duration of this entry; do not leak
  // the device change to callers (multi-GPU correctness).
  common::ScopedDevice device_guard(req.split_merge_opts.gpu);

  if (req.compression_mode == CompressionMode::NONE) {
    auto result = top::execution::compress_tensors(req);
    if (result.report) {
      result.report->summary.validation_ms += validation_ms;
      result.report->summary.total_ms += validation_ms;
    }
    return result;
  }

  common::StreamHandle stream_holder(
      req.scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  const cudaStream_t stream = stream_holder.stream;

  CompressTensorViewsRequest device_req = req;
  device_req.scheduler_opts.external_stream = stream;
  device_req.output_location = MemoryLocation::DEVICE;
  if (req.output_location != MemoryLocation::DEVICE) {
    device_req.package_buffer_allocator = PackageBufferAllocator{};
  }
  device_req.tensors.clear();
  device_req.tensors.reserve(req.tensors.size());

  CompressTensorViewsResult result;
  CompressionPackageOwner package_owner;
  std::vector<StagedDeviceBuffer> staged_inputs;
  staged_inputs.reserve(req.tensors.size());
  std::unordered_map<const void*, MemoryLocation> location_cache;
  location_cache.reserve(req.tensors.size() + 4);
  double read_ms = 0.0;
  double write_ms = 0.0;
  try {
    std::optional<common::ScopedEventPair> input_stage_events;
    if (collect_metrics) {
      input_stage_events.emplace();
      common::check_cuda(
          cudaEventRecord(input_stage_events->start, stream),
          "record tensor input H2D staging start failed");
    }
    bool copied_inputs_to_device = false;
    for (const auto& tensor : req.tensors) {
      staged_inputs.push_back(stage_tensor_view_input_to_device(
          tensor,
          req.split_merge_opts.gpu,
          req.scheduler_opts.workspace_reuse,
          stream,
          &location_cache));
      copied_inputs_to_device =
          copied_inputs_to_device || staged_inputs.back().copied_to_device;

      auto device_view = tensor;
      device_view.ptr = staged_inputs.back().buffer.ptr;
      device_req.tensors.push_back(std::move(device_view));
    }
    if (collect_metrics && copied_inputs_to_device) {
      common::check_cuda(
          cudaEventRecord(input_stage_events->stop, stream),
          "record tensor input H2D staging stop failed");
    }

    result = top::execution::compress_tensors(device_req);
    package_owner.reset(std::move(result.package));
    if (collect_metrics && copied_inputs_to_device) {
      // The device-only operation has completed this stream, so the staging
      // event is ready without an earlier host-side barrier.
      read_ms += common::elapsed_ms(
          input_stage_events->start,
          input_stage_events->stop);
    }

    if (req.output_location != MemoryLocation::DEVICE) {
      package_owner.reset(
          top::package::move_compression_package_to_location(
              package_owner.release(),
              req.output_location,
              stream,
              req.scheduler_opts.pinned_host_outputs != 0,
              collect_metrics,
              write_ms));
    }

    if (result.report) {
      result.report->compression_mode = req.compression_mode;
      if (result.report->codec_data_types.empty()) {
        for (const auto& d : package_owner->meta.tensors) {
          result.report->codec_data_types.push_back(d.exp_codec_data_type);
          result.report->direct_byte_fallbacks.push_back(d.direct_byte_fallback);
        }
      }
      result.report->summary.validation_ms += validation_ms;
      result.report->summary.read_ms += read_ms;
      result.report->summary.write_ms += write_ms;
      result.report->summary.host_to_device_stage_ms += read_ms;
      result.report->summary.device_to_host_stage_ms += write_ms;
      result.report->summary.total_ms += validation_ms + read_ms + write_ms;
    }

    // Release staged inputs before returning so package wrapping does not
    // retain temporary source buffers longer than necessary.
    staged_inputs.clear();

    result.package = package_owner.release();
    return result;
  } catch (...) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
    }
    result.report.reset();
    throw;
  }
}

DecompressIntoTensorViewsResult tensors_decompress_merge(
    const DecompressIntoTensorViewsRequest& req) {
  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto validation_t0 = collect_metrics
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
  top::validate_decompress_into_tensor_views_request(req);
  const double validation_ms =
      collect_metrics
          ? common::wall_elapsed_ms(validation_t0, std::chrono::steady_clock::now())
          : 0.0;
  // RAII-scope the CUDA device for the duration of this entry.
  common::ScopedDevice device_guard(req.split_merge_opts.gpu);
  if (req.package.meta.compression_mode == CompressionMode::NONE) {
    auto result = top::execution::decompress_tensors(req);
    if (result.report) {
      result.report->summary.validation_ms += validation_ms;
      result.report->summary.total_ms += validation_ms;
    }
    return result;
  }

  DecompressIntoTensorViewsRequest device_req = req;
  common::StreamHandle stream_holder(
      req.scheduler_opts.external_stream,
      top::planner::effective_use_default_stream(req.scheduler_opts, req.split_merge_opts));
  const cudaStream_t stream = stream_holder.stream;
  device_req.scheduler_opts.external_stream = stream;
  std::vector<StagedOutputBuffer> staged_output_buffers;
  staged_output_buffers.reserve(req.outputs.size());

  double read_ms = 0.0;
  double write_ms = 0.0;
  bool have_result = false;
  DecompressIntoTensorViewsResult result;
  StagedDeviceBuffer staged_exp_payload;
  StagedDeviceBuffer staged_sm_payload;
  try {
    std::optional<common::ScopedEventPair> package_stage_events;
    if (collect_metrics) {
      package_stage_events.emplace();
      common::check_cuda(
          cudaEventRecord(package_stage_events->start, stream),
          "record package H2D staging start failed");
    }
    staged_exp_payload = stage_input_buffer_to_device(
        req.package.exp_payload,
        "package.exp_payload.ptr",
        req.split_merge_opts.gpu,
        req.scheduler_opts.workspace_reuse,
        stream,
        nullptr);
    device_req.package.exp_payload = staged_exp_payload.buffer;
    staged_sm_payload = stage_input_buffer_to_device(
        req.package.sm_payload,
        "package.sm_payload.ptr",
        req.split_merge_opts.gpu,
        req.scheduler_opts.workspace_reuse,
        stream,
        nullptr);
    device_req.package.sm_payload = staged_sm_payload.buffer;
    const bool copied_package_to_device =
        staged_exp_payload.copied_to_device ||
        staged_sm_payload.copied_to_device;
    if (collect_metrics && copied_package_to_device) {
      common::check_cuda(
          cudaEventRecord(package_stage_events->stop, stream),
          "record package H2D staging stop failed");
    }

    device_req.outputs.clear();
    device_req.outputs.reserve(req.outputs.size());
    std::unordered_map<const void*, MemoryLocation> output_location_cache;
    output_location_cache.reserve(req.outputs.size() + 2);
    for (const auto& output : req.outputs) {
      staged_output_buffers.push_back(
          stage_output_view_to_device(
              output,
              req.split_merge_opts.gpu,
              req.scheduler_opts.workspace_reuse,
              stream,
              &output_location_cache));

      auto device_view = output;
      device_view.ptr = staged_output_buffers.back().buffer.ptr;
      device_req.outputs.push_back(std::move(device_view));
    }

    result = top::execution::decompress_tensors(device_req);
    have_result = true;
    if (collect_metrics && copied_package_to_device) {
      // The restore operation synchronizes the same stream before returning.
      read_ms += common::elapsed_ms(
          package_stage_events->start,
          package_stage_events->stop);
    }

    std::optional<common::ScopedEventPair> output_stage_events;
    if (collect_metrics) {
      output_stage_events.emplace();
      common::check_cuda(
          cudaEventRecord(output_stage_events->start, stream),
          "record tensor output D2H staging start failed");
    }
    bool copied_outputs_to_host = false;
    for (std::size_t i = 0; i < req.outputs.size(); ++i) {
      if (staged_output_buffers[i].original_location == MemoryLocation::HOST) {
        if (req.outputs[i].storage_byte_size != 0) {
          copied_outputs_to_host = true;
        }
        copy_output_view_back_to_host(
            req.outputs[i],
            staged_output_buffers[i].buffer,
            stream);
      }
    }
    if (copied_outputs_to_host) {
      if (collect_metrics) {
        common::check_cuda(
            cudaEventRecord(output_stage_events->stop, stream),
            "record tensor output D2H staging stop failed");
        common::check_cuda(
            cudaEventSynchronize(output_stage_events->stop),
            "tensor output D2H staging event sync failed");
        write_ms += common::elapsed_ms(
            output_stage_events->start,
            output_stage_events->stop);
      } else {
        common::check_cuda(
            cudaStreamSynchronize(stream),
            "tensor output D2H staging sync failed");
      }
    }

    if (result.report) {
      result.report->compression_mode = req.package.meta.compression_mode;
      if (result.report->codec_data_types.empty()) {
        result.report->codec_data_types.assign(result.report->per_tensor.size(), DataType::CHAR);
        result.report->direct_byte_fallbacks.assign(result.report->per_tensor.size(), false);
      }
      result.report->summary.validation_ms += validation_ms;
      result.report->summary.read_ms += read_ms;
      result.report->summary.write_ms += write_ms;
      result.report->summary.host_to_device_stage_ms += read_ms;
      result.report->summary.device_to_host_stage_ms += write_ms;
      result.report->summary.total_ms += validation_ms + read_ms + write_ms;
    }

    return result;
  } catch (...) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaGetLastError();
    }
    if (have_result) {
      result.report.reset();
    }
    throw;
  }
}

} // namespace bftc
