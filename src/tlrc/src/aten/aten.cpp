#include "tlrc/aten.h"
#include "common/common_internal.h"
#include "top/selection.h"
#include "top/package/validation.h"
#include <c10/core/Device.h>

namespace tlrc {
namespace {
TensorPrecision precision_for_tensor(const at::Tensor& tensor) {
  switch (tensor.scalar_type()) {
    case at::ScalarType::Char:
      return TensorPrecision::INT8;
    case at::ScalarType::Float:
      return TensorPrecision::FP32;
    case at::ScalarType::Half:
      return TensorPrecision::FP16;
    case at::ScalarType::BFloat16:
      return TensorPrecision::BF16;
    case at::ScalarType::Float8_e5m2:
      return TensorPrecision::FP8_E5M2;
    case at::ScalarType::Float8_e4m3fn:
      return TensorPrecision::FP8_E4M3FN;
    default:
      throw std::invalid_argument(
          "Unsupported ATen tensor dtype for tlrc adapter");
  }
}

at::ScalarType scalar_type_for_precision(TensorPrecision precision) {
  switch (precision) {
    case TensorPrecision::INT8:
      return at::ScalarType::Char;
    case TensorPrecision::FP32:
      return at::ScalarType::Float;
    case TensorPrecision::FP16:
      return at::ScalarType::Half;
    case TensorPrecision::BF16:
      return at::ScalarType::BFloat16;
    case TensorPrecision::FP8_E5M2:
      return at::ScalarType::Float8_e5m2;
    case TensorPrecision::FP8_E4M3FN:
      return at::ScalarType::Float8_e4m3fn;
    default:
      throw std::invalid_argument("Unsupported TensorPrecision in ATen adapter");
  }
}

TensorLayout layout_for_tensor(const at::Tensor& tensor) {
  if (tensor.layout() != c10::Layout::Strided) {
    throw std::invalid_argument(
        "tlrc ATen adapter only supports strided at::Tensor inputs");
  }

  const auto sizes_ref = tensor.sizes();
  const auto strides_ref = tensor.strides();
  std::vector<int64_t> sizes(sizes_ref.begin(), sizes_ref.end());
  std::vector<int64_t> strides(strides_ref.begin(), strides_ref.end());
  return make_tensor_layout(sizes, strides, tensor.storage_offset());
}

std::size_t storage_byte_size_for_tensor(
    TensorPrecision precision,
    const TensorLayout& layout) {
  return common::checked_mul(storage_element_size(precision), layout.required_storage_elems(),
                             "ATen tensor storage bytes");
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

std::uintptr_t storage_base_ptr_for_entry(const AtenTensorEntry& entry) {
  if (entry.storage_base_ptr.has_value()) {
    return *entry.storage_base_ptr;
  }

  if (entry.tensor.storage_offset() == 0) {
    return reinterpret_cast<std::uintptr_t>(entry.tensor.data_ptr());
  }

  throw std::invalid_argument(
      "AtenTensorEntry with tensor.storage_offset() != 0 requires storage_base_ptr "
      "to be provided explicitly");
}

int resolve_compress_gpu(
    const std::vector<AtenTensorEntry>& entries,
    int fallback_gpu) {
  std::optional<int> shared_gpu;
  for (const auto& entry : entries) {
    if (!entry.tensor.defined() ||
        entry.tensor.device().type() != c10::DeviceType::CUDA) {
      continue;
    }
    const int tensor_gpu = entry.tensor.get_device();
    if (!shared_gpu.has_value()) {
      shared_gpu = tensor_gpu;
    } else if (*shared_gpu != tensor_gpu) {
      throw std::invalid_argument(
          "All CUDA ATen tensors passed to tlrc must be on the same device");
    }
  }
  return shared_gpu.value_or(fallback_gpu);
}



TensorInputView make_input_view(const AtenTensorEntry& entry) {
  if (!entry.tensor.defined()) {
    throw std::invalid_argument("AtenTensorEntry.tensor must be defined");
  }

  TensorInputView view;
  view.ptr = reinterpret_cast<void*>(storage_base_ptr_for_entry(entry));
  view.precision = precision_for_tensor(entry.tensor);
  view.layout = layout_for_tensor(entry.tensor);
  view.storage_byte_size = storage_byte_size_for_tensor(view.precision, view.layout);
  view.name = entry.name;
  view.layer_name = entry.layer_name;
  view.tensor_index = entry.tensor_index;
  return view;
}

at::TensorOptions tensor_options_for_descriptor(
    const TensorPartDescriptor& desc,
    const c10::Device& device) {
  return at::TensorOptions()
      .dtype(scalar_type_for_precision(desc.precision))
      .device(device);
}

std::vector<int64_t> sizes_from_layout(const TensorLayout& layout) {
  return std::vector<int64_t>(
      layout.sizes.begin(),
      layout.sizes.begin() + layout.rank);
}

std::vector<int64_t> strides_from_layout(const TensorLayout& layout) {
  return std::vector<int64_t>(
      layout.strides.begin(),
      layout.strides.begin() + layout.rank);
}
}  // namespace

AtenEncodeResult encode(
    const AtenEncodeRequest& req) {
  if (req.tensors.empty()) {
    throw std::invalid_argument(
        "AtenEncodeRequest.tensors must not be empty");
  }

  EncodeRequest core_req;
  core_req.output_location = req.output_location;
  core_req.compression_mode = req.compression_mode;
  core_req.split_merge_opts = req.split_merge_opts;
  core_req.split_merge_opts.gpu =
      resolve_compress_gpu(req.tensors, req.split_merge_opts.gpu);
  core_req.codec_opts = req.codec_opts;
  core_req.destination_allocator = req.destination_allocator;
  core_req.scheduler_opts = req.scheduler_opts;
  core_req.report_opts = req.report_opts;
  core_req.tensors.reserve(req.tensors.size());

  for (const auto& entry : req.tensors) {
    core_req.tensors.push_back(make_input_view(entry));
  }

  auto core_result = tlrc::encode(core_req);
  AtenEncodeResult result;
  result.package = std::move(core_result.package);
  result.report = std::move(core_result.report);
  return result;
}

AtenDecodeResult decode(
    const AtenDecodeRequest& req) {
  DecodeRequest core_req;
  core_req.package = req.package;
  core_req.selection = req.selection;
  core_req.split_merge_opts = req.split_merge_opts;
  core_req.scheduler_opts = req.scheduler_opts;
  core_req.report_opts = req.report_opts;

  const c10::Device cuda_device(
      c10::DeviceType::CUDA,
      core_req.split_merge_opts.gpu);

  top::package::validate_tlr_package_meta(core_req.package.meta);
  top::validate_decompress_selection(core_req.selection);
  const auto selection = top::collect_selected_descriptors(core_req.package.meta, core_req.selection);
  const auto& selected_descs = selection.selected_descs;

  AtenDecodeResult result;
  result.entries.reserve(selected_descs.size());
  core_req.outputs.reserve(selected_descs.size());
  if (req.outputs.empty()) {
    for (const auto* desc : selected_descs) {
      const auto required_storage_elems = desc->layout.required_storage_elems();
      auto storage_tensor = at::empty(
          {static_cast<int64_t>(required_storage_elems)},
          tensor_options_for_descriptor(
              *desc,
              cuda_device));
      auto tensor = storage_tensor.as_strided(
          sizes_from_layout(desc->layout),
          strides_from_layout(desc->layout),
          desc->layout.storage_offset);

      TensorOutputView view;
      view.ptr = storage_tensor.data_ptr();
      view.storage_byte_size = desc->source_storage_byte_size;
      view.precision = desc->precision;
      view.layout = desc->layout;
      view.name = desc->name;
      view.layer_name = desc->layer_name;
      view.tensor_index = desc->tensor_index;
      core_req.outputs.push_back(std::move(view));

      AtenTensorEntry entry;
      entry.name = desc->name;
      entry.tensor = std::move(tensor);
      entry.layer_name = desc->layer_name;
      entry.tensor_index = desc->tensor_index;
      entry.storage_base_ptr =
          reinterpret_cast<std::uintptr_t>(storage_tensor.data_ptr());
      result.entries.push_back(std::move(entry));
    }
  } else {
    if (req.outputs.size() != selected_descs.size()) {
      throw std::invalid_argument(
          "AtenDecodeRequest.outputs must match the selected tensor count exactly");
    }

    std::unordered_map<std::size_t, const AtenTensorEntry*> outputs_by_index;
    outputs_by_index.reserve(req.outputs.size());
    for (const auto& output : req.outputs) {
      const auto inserted = outputs_by_index.emplace(output.tensor_index, &output);
      if (!inserted.second) {
        throw std::invalid_argument(
            "AtenDecodeRequest.outputs must have unique tensor_index values");
      }
    }

    for (const auto* desc : selected_descs) {
      const auto it = outputs_by_index.find(desc->tensor_index);
      if (it == outputs_by_index.end()) {
        throw std::invalid_argument(
            "AtenDecodeRequest.outputs is missing tensor_index " +
            std::to_string(desc->tensor_index));
      }
      const auto& output = *it->second;
      const auto precision = precision_for_tensor(output.tensor);
      const auto layout = layout_for_tensor(output.tensor);
      const auto storage_byte_size =
          storage_byte_size_for_tensor(precision, layout);
      if (precision != desc->precision ||
          !output_layout_matches_package_layout(layout, desc->layout)) {
        throw std::invalid_argument(
            "AtenDecodeRequest.outputs tensor does not match package metadata for tensor_index " +
            std::to_string(desc->tensor_index));
      }

      TensorOutputView view;
      view.ptr = reinterpret_cast<void*>(storage_base_ptr_for_entry(output));
      view.storage_byte_size = storage_byte_size;
      view.precision = precision;
      view.layout = layout;
      view.name = desc->name;
      view.layer_name = desc->layer_name;
      view.tensor_index = desc->tensor_index;
      core_req.outputs.push_back(std::move(view));

      AtenTensorEntry entry;
      entry.name = desc->name;
      entry.tensor = output.tensor;
      entry.layer_name = desc->layer_name;
      entry.tensor_index = desc->tensor_index;
      entry.storage_base_ptr = output.storage_base_ptr;
      result.entries.push_back(std::move(entry));
    }
  }

  auto core_result = tlrc::decode(core_req);
  result.report = std::move(core_result.report);
  return result;
}
}  // namespace tlrc
