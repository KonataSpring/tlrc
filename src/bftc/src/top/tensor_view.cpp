#include "bftc/bftc.h"
#include "common/common_internal.h"
#include "top/execution/execution_internal.h"
#include "top/execution/representation.h"
#include "top/package/staging_internal.h"
#include "top/package/validation.h"
#include "top/tensor_view_internal.h"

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

constexpr std::size_t kPreparedDecompressPlanCacheMinCapacity = 16;
constexpr std::size_t kPreparedDecompressPlanCacheMaxCapacity = 128;
constexpr std::size_t kPreparedDecompressPlanCacheTensorsPerEntry = 8;

struct PreparedDecompressPlanCacheKey {
  const CompressionPackageMeta* meta_ptr = nullptr;
  const TensorPartDescriptor* tensors_ptr = nullptr;
  std::size_t tensor_count = 0;
  std::size_t exp_payload_bytes = 0;
  std::size_t sm_payload_bytes = 0;
  std::size_t original_packed_storage_bytes = 0;
  // Content fingerprint over all descriptor offsets/sizes. Metas are often
  // short-lived stack/heap objects whose addresses get reused across calls;
  // without this, two different metas with equal aggregate sizes could alias
  // one cache entry and decompress with the wrong per-tensor offsets.
  std::uint64_t descs_fingerprint = 0;
  int version = 0;
  int decompress_all = 0;
  std::vector<std::string> tensor_names;
  std::vector<std::string> layer_names;
  std::vector<std::size_t> tensor_indices;

  bool operator==(const PreparedDecompressPlanCacheKey& other) const {
    return meta_ptr == other.meta_ptr &&
           tensors_ptr == other.tensors_ptr &&
           tensor_count == other.tensor_count &&
           exp_payload_bytes == other.exp_payload_bytes &&
           sm_payload_bytes == other.sm_payload_bytes &&
           original_packed_storage_bytes == other.original_packed_storage_bytes &&
           descs_fingerprint == other.descs_fingerprint &&
           version == other.version &&
           decompress_all == other.decompress_all &&
           tensor_names == other.tensor_names &&
           layer_names == other.layer_names &&
           tensor_indices == other.tensor_indices;
  }
};

std::uint64_t fingerprint_meta_descriptors(const CompressionPackageMeta& meta) {
  std::uint64_t fp = 1469598103934665603ull;  // FNV-1a offset basis
  const auto mix = [&fp](std::uint64_t value) {
    fp ^= value;
    fp *= 1099511628211ull;  // FNV-1a prime
  };
  mix(static_cast<std::uint64_t>(meta.compression_mode));
  for (const auto& t : meta.tensors) {
    mix(static_cast<std::uint64_t>(t.exp_codec_data_type));
    mix(static_cast<std::uint64_t>(t.exp_storage_kind));
    mix(static_cast<std::uint64_t>(t.exp_codec_backend));
    mix(static_cast<std::uint64_t>(t.sm_storage_kind));
    mix(static_cast<std::uint64_t>(t.sm_codec_backend));
    mix(static_cast<std::uint64_t>(t.sm_logical_bytes));
    mix(static_cast<std::uint64_t>(t.direct_byte_fallback));
    mix(static_cast<std::uint64_t>(t.sm_low_level_subchunk_compressed_sizes.size()));
    for (auto size : t.sm_low_level_subchunk_compressed_sizes) mix(size);
    mix(static_cast<std::uint64_t>(t.tensor_index));
    mix(static_cast<std::uint64_t>(t.exp_payload_offset));
    mix(static_cast<std::uint64_t>(t.exp_stored_bytes));
    mix(static_cast<std::uint64_t>(t.exp_logical_bytes));
    mix(static_cast<std::uint64_t>(t.sm_payload_offset));
    mix(static_cast<std::uint64_t>(t.sm_stored_bytes));
    mix(static_cast<std::uint64_t>(t.source_storage_byte_offset));
    mix(static_cast<std::uint64_t>(t.source_storage_byte_size));
    mix(static_cast<std::uint64_t>(t.precision));
    mix(static_cast<std::uint64_t>(t.layout.rank));
    mix(static_cast<std::uint64_t>(t.layout.storage_offset));
    mix(static_cast<std::uint64_t>(t.layout.is_contiguous));
    for (int axis = 0; axis < t.layout.rank; ++axis) {
      mix(static_cast<std::uint64_t>(t.layout.sizes[axis]));
      mix(static_cast<std::uint64_t>(t.layout.strides[axis]));
    }
    mix(static_cast<std::uint64_t>(t.layout.numel()));
    mix(static_cast<std::uint64_t>(t.exp_low_level_subchunk_compressed_sizes.size()));
    for (const std::uint32_t size : t.exp_low_level_subchunk_compressed_sizes) {
      mix(static_cast<std::uint64_t>(size));
    }
  }
  return fp;
}

struct PreparedDecompressPlanCacheEntry {
  PreparedDecompressPlanCacheKey key;
  std::shared_ptr<const top::planner::PreparedDecompressPlanTemplate> plan;
};

struct PreparedDecompressPlanCache {
  std::mutex mu;
  std::list<PreparedDecompressPlanCacheEntry> lru_entries;
  std::size_t adaptive_capacity = kPreparedDecompressPlanCacheMinCapacity;
};

PreparedDecompressPlanCache& prepared_decompress_plan_cache() {
  static PreparedDecompressPlanCache cache;
  return cache;
}

PreparedDecompressPlanCacheKey make_prepared_decompress_plan_cache_key(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection) {
  PreparedDecompressPlanCacheKey key;
  key.meta_ptr = &meta;
  key.tensors_ptr = meta.tensors.data();
  key.tensor_count = meta.tensor_count;
  key.exp_payload_bytes = meta.exp_payload_bytes;
  key.sm_payload_bytes = meta.sm_payload_bytes;
  key.original_packed_storage_bytes = meta.original_packed_storage_bytes;
  key.descs_fingerprint = fingerprint_meta_descriptors(meta);
  key.version = meta.version;
  key.decompress_all = selection.decompress_all;
  key.tensor_names = selection.tensor_names;
  key.layer_names = selection.layer_names;
  key.tensor_indices = selection.tensor_indices;
  return key;
}

std::size_t next_power_of_two_at_least(std::size_t value) {
  if (value <= 1) {
    return 1;
  }
  std::size_t out = 1;
  while (out < value && out <= (std::numeric_limits<std::size_t>::max() / 2)) {
    out *= 2;
  }
  return out;
}

std::size_t adaptive_prepared_decompress_plan_cache_capacity(
    const CompressionPackageMeta& meta) {
  const std::size_t suggested =
      next_power_of_two_at_least(
          std::max<std::size_t>(
              1,
              (meta.tensor_count + kPreparedDecompressPlanCacheTensorsPerEntry - 1) /
                  kPreparedDecompressPlanCacheTensorsPerEntry));
  return std::clamp(
      suggested,
      kPreparedDecompressPlanCacheMinCapacity,
      kPreparedDecompressPlanCacheMaxCapacity);
}

std::shared_ptr<const top::planner::PreparedDecompressPlanTemplate>
build_prepared_decompress_plan_template(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection) {
  const auto selection_summary = top::package::collect_selected_descriptors(meta, selection);

  auto plan = std::make_shared<top::planner::PreparedDecompressPlanTemplate>();
  plan->compact_output_bytes = selection_summary.compact_output_bytes;
  plan->tasks.reserve(selection_summary.selected_descs.size());

  std::size_t compact_offset = 0;
  for (const auto* desc : selection_summary.selected_descs) {
    top::planner::PreparedDecompressTaskTemplate task;
    task.desc = *desc;
    task.compact_output_byte_offset = compact_offset;
    plan->tasks.push_back(std::move(task));
    compact_offset = common::checked_add(
        compact_offset,
        desc->source_storage_byte_size,
        "prepared decompress compact output bytes");
  }

  return plan;
}

const TensorOutputView* find_output_view_for_tensor_index(
    const std::unordered_map<std::size_t, const TensorOutputView*>& outputs_by_index,
    std::size_t tensor_index) {
  const auto it = outputs_by_index.find(tensor_index);
  return (it == outputs_by_index.end()) ? nullptr : it->second;
}

bool outputs_match_prepared_order(
    const std::vector<TensorOutputView>& outputs,
    const top::planner::PreparedDecompressPlanTemplate& prepared) {
  if (outputs.size() != prepared.tasks.size()) {
    return false;
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i].tensor_index != prepared.tasks[i].desc.tensor_index) {
      return false;
    }
  }
  return true;
}

} // namespace

namespace top {

std::size_t total_storage_bytes(const std::vector<TensorInputView>& tensors) {
  std::size_t total = 0;
  for (const auto& tensor : tensors) {
    total = common::checked_add(
        total,
        tensor.storage_byte_size,
        "aggregate tensor input storage bytes");
  }
  return total;
}

LibraryRunReport make_empty_split_report(
    const ReportOptions& report_opts,
    const top::planner::InternalSplitCompressPlan& plan) {
  LibraryRunReport report;
  if (!common::per_tensor_metrics_enabled(report_opts)) {
    return report;
  }

  report.per_tensor.reserve(plan.tasks.size());
  for (const auto& task : plan.tasks) {
    TensorTaskMetrics metric;
    metric.tensor_index = task.info.tensor_index;
    metric.name = task.info.name;
    metric.source_storage_bytes = top::planner::canonical_storage_byte_size(task.info);
    report.per_tensor.push_back(std::move(metric));
  }
  return report;
}

LibraryRunReport make_empty_decompress_report(
    const ReportOptions& report_opts,
    const top::planner::InternalDecompressMergePlan& plan) {
  LibraryRunReport report;
  if (!common::per_tensor_metrics_enabled(report_opts)) {
    return report;
  }

  report.per_tensor.reserve(plan.tasks.size());
  for (const auto& task : plan.tasks) {
    const auto& desc = *task.package_desc;
    TensorTaskMetrics metric;
    metric.tensor_index = desc.tensor_index;
    metric.name = desc.name;
    metric.source_storage_bytes = desc.source_storage_byte_size;
    metric.exp_logical_bytes = desc.exp_logical_bytes;
    metric.exp_stored_bytes = desc.exp_stored_bytes;
    metric.sm_bytes = desc.sm_logical_bytes;
    report.per_tensor.push_back(std::move(metric));
  }
  return report;
}

PreparedDecompressPlanHandle get_prepared_decompress_plan(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection,
    bool collect_metrics) {
  const auto t0 = collect_metrics
                      ? std::chrono::steady_clock::now()
                      : std::chrono::steady_clock::time_point{};
  const auto key = make_prepared_decompress_plan_cache_key(meta, selection);
  auto& cache = prepared_decompress_plan_cache();

  {
    std::lock_guard<std::mutex> lock(cache.mu);
    for (auto it = cache.lru_entries.begin(); it != cache.lru_entries.end(); ++it) {
      if (!(it->key == key)) {
        continue;
      }

      PreparedDecompressPlanHandle handle;
      handle.plan = it->plan;
      cache.lru_entries.splice(cache.lru_entries.begin(), cache.lru_entries, it);
      if (collect_metrics) {
        const auto t1 = std::chrono::steady_clock::now();
        handle.selection_ms = common::wall_elapsed_ms(t0, t1);
      }
      return handle;
    }
  }

  auto prepared = build_prepared_decompress_plan_template(meta, selection);

  {
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.adaptive_capacity =
        std::max(cache.adaptive_capacity, adaptive_prepared_decompress_plan_cache_capacity(meta));
    cache.lru_entries.push_front(PreparedDecompressPlanCacheEntry{
        std::move(key),
        prepared});
    while (cache.lru_entries.size() > cache.adaptive_capacity) {
      cache.lru_entries.pop_back();
    }
  }

  PreparedDecompressPlanHandle handle;
  handle.plan = std::move(prepared);
  if (collect_metrics) {
    const auto t1 = std::chrono::steady_clock::now();
    handle.selection_ms = common::wall_elapsed_ms(t0, t1);
  }
  return handle;
}

top::planner::InternalDecompressMergePlan make_decompress_into_plan(
    const DecompressIntoTensorViewsRequest& req,
    bool collect_metrics) {
  top::planner::InternalDecompressMergePlan plan;
  auto prepared = get_prepared_decompress_plan(
      req.package.meta,
      req.selection,
      collect_metrics);
  const auto plan_t0 = collect_metrics
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  plan.prepared_template = prepared.plan;
  plan.selection_ms = prepared.selection_ms;
  plan.compact_output_bytes = prepared.plan->compact_output_bytes;
  plan.tasks.reserve(prepared.plan->tasks.size());

  std::unordered_map<std::size_t, const TensorOutputView*> outputs_by_index;
  const bool ordered_outputs =
      outputs_match_prepared_order(req.outputs, *prepared.plan);
  if (!ordered_outputs) {
    outputs_by_index.reserve(req.outputs.size());
    for (const auto& output : req.outputs) {
      outputs_by_index.emplace(output.tensor_index, &output);
    }
  }

  for (std::size_t i = 0; i < prepared.plan->tasks.size(); ++i) {
    const auto& prepared_task = prepared.plan->tasks[i];
    const auto& desc = prepared_task.desc;
    const TensorOutputView* output_ptr = nullptr;
    if (ordered_outputs) {
      output_ptr = &req.outputs[i];
    } else {
      output_ptr =
          find_output_view_for_tensor_index(outputs_by_index, desc.tensor_index);
    }
    if (output_ptr == nullptr) {
      common::throw_invalid(
          "missing output tensor for tensor_index " +
          std::to_string(desc.tensor_index));
    }

    const auto& output = *output_ptr;
    top::planner::TensorTask task;
    task.info.name = output.name.empty() ? desc.name : output.name;
    task.info.tensor_index = output.tensor_index;
    task.info.layer_name =
        output.layer_name.empty() ? desc.layer_name : output.layer_name;
    task.info.precision = output.precision;
    task.info.layout = output.layout;
    task.info.storage_byte_offset = 0;
    task.info.storage_byte_size = output.storage_byte_size;
    task.packed_output_base =
        (output.storage_byte_size == 0) ? nullptr : static_cast<uint8_t*>(output.ptr);
    task.package_desc = &prepared_task.desc;
    task.original_storage_byte_offset = desc.source_storage_byte_offset;
    task.compact_output_byte_offset = prepared_task.compact_output_byte_offset;
    task.exp_logical_bytes = desc.exp_logical_bytes;
    task.sm_logical_bytes = desc.sm_logical_bytes;
    plan.tasks.push_back(std::move(task));
  }

  if (collect_metrics) {
    const auto plan_t1 = std::chrono::steady_clock::now();
    plan.plan_ms = common::wall_elapsed_ms(plan_t0, plan_t1);
  }
  return plan;
}

} // namespace top

CompressTensorViewsResult tensors_split_compress(const CompressTensorViewsRequest& req) {
  const bool collect_metrics = common::metrics_enabled(req.report_opts);
  const auto validation_t0 = collect_metrics
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
  top::package::validate_compress_tensor_views_request(req);
  const double validation_ms =
      collect_metrics
          ? common::wall_elapsed_ms(validation_t0, std::chrono::steady_clock::now())
          : 0.0;
  // RAII-scope the CUDA device for the duration of this entry; do not leak
  // the device change to callers (multi-GPU correctness).
  common::ScopedDevice device_guard(req.split_merge_opts.gpu);

  if (req.compression_mode == CompressionMode::NONE) {
    auto result = top::execution::compress_representation(req);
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

    result = compress_tensor_views_device_only(device_req);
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
          common::move_compression_package_to_location(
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
  top::package::validate_decompress_into_tensor_views_request(req);
  const double validation_ms =
      collect_metrics
          ? common::wall_elapsed_ms(validation_t0, std::chrono::steady_clock::now())
          : 0.0;
  // RAII-scope the CUDA device for the duration of this entry.
  common::ScopedDevice device_guard(req.split_merge_opts.gpu);
  if (req.package.meta.compression_mode == CompressionMode::NONE) {
    auto result = top::execution::decompress_representation(req);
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

    result = decompress_into_tensor_views_device_only(device_req);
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
