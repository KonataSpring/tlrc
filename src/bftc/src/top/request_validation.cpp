#include "top/request_validation.h"
#include "top/tensor_layout.h"
#include "top/selection.h"
#include "top/package/validation.h"
#include "top/planner/decompress_plan.h"
#include "top/planner/representation.h"
#include "nvcomp_codec/common/codec_validation.h"
#include "common/memory.h"
#include <algorithm>
#include <unordered_map>
namespace bftc::top {
namespace {
template <typename View>
void validate_tensor_view_common(
    const View& view,
    int expected_gpu,
    const char* kind) {
  TensorInfo info;
  info.name = view.name;
  info.tensor_index = view.tensor_index;
  info.layer_name = view.layer_name;
  info.precision = view.precision;
  info.layout = view.layout;
  info.storage_byte_offset = 0;
  info.storage_byte_size = view.storage_byte_size;

  validate_tensor_layout(info);
  const std::string kind_string(kind);
  if (info.name.empty()) {
    common::throw_invalid(kind_string + " name must not be empty");
  }

  const auto storage_elem_bytes = storage_element_size(info.precision);
  const auto required_storage_elems = info.layout.required_storage_elems();
  const std::string required_storage_what = kind_string + " required storage bytes";
  const auto required_storage_bytes = common::checked_mul(
      required_storage_elems,
      storage_elem_bytes,
      required_storage_what.c_str());

  if (info.storage_byte_size < required_storage_bytes) {
    common::throw_invalid(
        kind_string + " '" + info.name +
        "' storage_byte_size is smaller than required storage bytes");
  }
  if (info.layout.numel() == 0 && info.storage_byte_size != 0) {
    common::throw_invalid(
        kind_string + " '" + info.name +
        "' must set storage_byte_size=0 when layout.numel()==0");
  }

  if (info.storage_byte_size != 0 || view.ptr != nullptr) {
    (void)common::detect_memory_location(
        view.ptr,
        view.storage_byte_size,
        kind,
        expected_gpu);
  }
}

template <typename View>
void validate_unique_tensor_indices(
    const std::vector<View>& views,
    const char* label) {
  std::vector<std::size_t> tensor_indices;
  tensor_indices.reserve(views.size());
  for (const auto& view : views) {
    tensor_indices.push_back(view.tensor_index);
  }

  std::sort(tensor_indices.begin(), tensor_indices.end());
  for (std::size_t i = 1; i < tensor_indices.size(); ++i) {
    if (tensor_indices[i] == tensor_indices[i - 1]) {
      common::throw_invalid(std::string(label) + " tensor_index values must be unique");
    }
  }
}

bool output_layout_matches_package_layout(
    const TensorLayout& output,
    const TensorLayout& package) {
  if (output.rank != package.rank ||
      output.is_contiguous != package.is_contiguous) {
    return false;
  }
  for (int axis = 0; axis < package.rank; ++axis) {
    if (output.sizes[axis] != package.sizes[axis] ||
        output.strides[axis] != package.strides[axis]) {
      return false;
    }
  }
  return true;
}


}
void validate_split_merge_options(const SplitMergeOptions& opts) {
  if (opts.gpu < 0) {
    common::throw_invalid("split_merge_opts.gpu must be >= 0");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("split_merge_opts.use_default_stream must be 0 or 1");
  }
}

void validate_scheduler_options(const SchedulerOptions& opts) {
  if (opts.enable_input_prefetch != 0 && opts.enable_input_prefetch != 1)
    common::throw_invalid("scheduler_opts.enable_input_prefetch must be 0 or 1");
  const auto window = opts.input_staging_window_bytes;
  constexpr std::size_t mib = 1024ull * 1024ull;
  if (window != 64 * mib && window != 128 * mib && window != 256 * mib && window != 512 * mib)
    common::throw_invalid("scheduler_opts.input_staging_window_bytes must be 64, 128, 256 or 512 MiB");
  if (!(opts.pinned_memory_fraction > 0.0 && opts.pinned_memory_fraction <= 1.0))
    common::throw_invalid("scheduler_opts.pinned_memory_fraction must be in (0, 1]");
  if (opts.workspace_reuse != 0 && opts.workspace_reuse != 1) {
    common::throw_invalid("scheduler_opts.workspace_reuse must be 0 or 1");
  }
  if (opts.pinned_host_outputs != 0 && opts.pinned_host_outputs != 1) {
    common::throw_invalid("scheduler_opts.pinned_host_outputs must be 0 or 1");
  }
  if (opts.use_default_stream != 0 && opts.use_default_stream != 1) {
    common::throw_invalid("scheduler_opts.use_default_stream must be 0 or 1");
  }
  if (!(opts.batch_memory_fraction > 0.0 && opts.batch_memory_fraction <= 1.0)) {
    common::throw_invalid("scheduler_opts.batch_memory_fraction must be in (0, 1]");
  }
  switch (opts.execution_mode) {
    case ExecutionMode::SEQUENTIAL:
    case ExecutionMode::MULTI_STREAM:
      break;
    default:
      common::throw_invalid("scheduler_opts.execution_mode must be SEQUENTIAL or MULTI_STREAM; retired values are rejected");
  }
  switch (opts.batched_codec_backend) {
    case BatchedCodecBackend::LOW_LEVEL:
      break;
    default:
      common::throw_invalid("scheduler_opts.batched_codec_backend must be LOW_LEVEL");
  }
}

void validate_compress_tensor_views_request(const CompressTensorViewsRequest& req) {
  if (!common::is_valid_memory_location(req.output_location)) {
    common::throw_invalid("output_location must be HOST or DEVICE");
  }
  if (req.tensors.empty()) {
    common::throw_invalid("tensors must not be empty");
  }

  top::planner::validate_compression_mode(req.compression_mode);
  if (req.compression_mode != CompressionMode::NONE) nvcomp_codec::validate_codec_options(req.codec_opts);
  validate_split_merge_options(req.split_merge_opts);
  validate_scheduler_options(req.scheduler_opts);
  validate_unique_tensor_indices(req.tensors, "tensors_split_compress");

  for (const auto& tensor : req.tensors) {
    validate_tensor_view_common(tensor, req.split_merge_opts.gpu, "tensor view");
    if (!top::planner::uses_split(req.compression_mode)) {
      common::validate_range_within(top::planner::raw_part_offset(tensor.precision, tensor.layout),
          top::planner::raw_part_bytes(tensor.precision, tensor.layout, tensor.storage_byte_size),
          tensor.storage_byte_size, "raw input tensor extent");
    }
    if (req.compression_mode == CompressionMode::DIRECT) {
      const auto type = top::planner::direct_codec_data_type(req.codec_opts.algorithm, tensor.precision);
      const std::size_t width = type == DataType::UINT ? 4 :
          (type == DataType::USHORT || type == DataType::FLOAT16) ? 2 : 1;
      if (req.codec_opts.chunk_size % width || tensor.storage_byte_size % width) {
        common::throw_invalid("DIRECT chunk size and storage size must be multiples of codec element width");
      }
    }
  }
}

void validate_decompress_into_tensor_views_request(
    const DecompressIntoTensorViewsRequest& req) {
  validate_split_merge_options(req.split_merge_opts);
  validate_scheduler_options(req.scheduler_opts);
  validate_decompress_selection(req.selection);
  package::validate_compression_package_meta(req.package.meta);

  (void)common::detect_memory_location(
      req.package.exp_payload.ptr,
      req.package.exp_payload.bytes,
      "package.exp_payload.ptr",
      req.split_merge_opts.gpu);
  (void)common::detect_memory_location(
      req.package.sm_payload.ptr,
      req.package.sm_payload.bytes,
      "package.sm_payload.ptr",
      req.split_merge_opts.gpu);

  if (req.package.exp_payload.bytes < req.package.meta.exp_payload_bytes) {
    common::throw_invalid("package.exp_payload.bytes is smaller than meta.exp_payload_bytes");
  }
  if (req.package.sm_payload.bytes < req.package.meta.sm_payload_bytes) {
    common::throw_invalid("package.sm_payload.bytes is smaller than meta.sm_payload_bytes");
  }

  validate_unique_tensor_indices(req.outputs, "tensors_decompress_merge");
  for (const auto& output : req.outputs) {
    validate_tensor_view_common(output, req.split_merge_opts.gpu, "output tensor view");
  }

  const auto prepared = planner::get_prepared_decompress_plan(req.package.meta, req.selection);
  if (prepared.plan->tasks.size() != req.outputs.size()) {
    common::throw_invalid(
        "tensors_decompress_merge requires outputs to match the selected tensor count exactly");
  }

  std::unordered_map<std::size_t, const TensorOutputView*> outputs_by_index;
  outputs_by_index.reserve(req.outputs.size());
  for (const auto& output : req.outputs) {
    outputs_by_index.emplace(output.tensor_index, &output);
  }

  for (const auto& prepared_task : prepared.plan->tasks) {
    const auto& desc = prepared_task.desc;
    const auto it = outputs_by_index.find(desc.tensor_index);
    if (it == outputs_by_index.end()) {
      common::throw_invalid(
          "tensors_decompress_merge is missing an output tensor for tensor_index " +
          std::to_string(desc.tensor_index));
    }

    const auto& output = *it->second;
    if (!top::planner::uses_split(req.package.meta.compression_mode)) {
      common::validate_range_within(top::planner::raw_part_offset(output.precision, output.layout),
          desc.exp_logical_bytes, output.storage_byte_size, "raw output tensor extent");
    }
    if (output.precision != desc.precision) {
      common::throw_invalid(
          "output tensor precision does not match package meta for tensor_index " +
          std::to_string(desc.tensor_index));
    }
    if (!top::planner::uses_split(req.package.meta.compression_mode) && !desc.layout.is_contiguous &&
        (output.layout.storage_offset != desc.layout.storage_offset ||
         output.storage_byte_size < desc.source_storage_byte_size)) {
      common::throw_invalid("NONE/DIRECT restore requires the original storage offset and sufficient storage span");
    }
    if (!output_layout_matches_package_layout(output.layout, desc.layout)) {
      common::throw_invalid(
          "output tensor layout does not match package meta for tensor_index " +
          std::to_string(desc.tensor_index));
    }
  }
}

}
