#pragma once

#include <bftc/bftc.h>

#include <ATen/ATen.h>
#include <c10/core/Device.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bftc {

struct AtenTensorEntry {
  std::string name;
  at::Tensor tensor;
  std::string layer_name;
  std::size_t tensor_index = 0;
  std::optional<std::uintptr_t> storage_base_ptr;
};

struct AtenSplitCompressRequest {
  std::vector<AtenTensorEntry> tensors;
  CompressionMode compression_mode = CompressionMode::EXP;
  MemoryLocation output_location = MemoryLocation::DEVICE;

  SplitMergeOptions split_merge_opts{};
  CodecOptions codec_opts{};
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
};

struct AtenSplitCompressResult {
  CompressionPackage package;
  std::optional<LibraryRunReport> report;
};

struct AtenDecompressMergeRequest {
  CompressionPackage package;
  DecompressSelection selection{};
  std::vector<AtenTensorEntry> outputs;

  SplitMergeOptions split_merge_opts{};
  SchedulerOptions scheduler_opts{};
  ReportOptions report_opts{};
};

struct AtenDecompressMergeResult {
  std::vector<AtenTensorEntry> entries;
  std::optional<LibraryRunReport> report;

  std::unordered_map<std::string, at::Tensor> to_dict(
      bool strict_unique_names = true) const {
    std::unordered_map<std::string, at::Tensor> output;
    output.reserve(entries.size());
    for (const auto& entry : entries) {
      if (strict_unique_names && output.find(entry.name) != output.end()) {
        throw std::invalid_argument(
            "AtenDecompressMergeResult::to_dict encountered duplicate tensor name: " +
            entry.name);
      }
      output.emplace(entry.name, entry.tensor);
    }
    return output;
  }
};

namespace aten_detail {

inline void check_cuda_status(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(what) + ": " + cudaGetErrorString(status));
  }
}

inline int current_cuda_device() {
  int gpu = 0;
  check_cuda_status(cudaGetDevice(&gpu), "cudaGetDevice failed");
  return gpu;
}

inline TensorPrecision precision_for_tensor(const at::Tensor& tensor) {
  switch (tensor.scalar_type()) {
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
          "Unsupported ATen tensor dtype for bftc adapter");
  }
}

inline at::ScalarType scalar_type_for_precision(TensorPrecision precision) {
  switch (precision) {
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

inline TensorLayout layout_for_tensor(const at::Tensor& tensor) {
  if (tensor.layout() != c10::Layout::Strided) {
    throw std::invalid_argument(
        "bftc ATen adapter only supports strided at::Tensor inputs");
  }

  const auto sizes_ref = tensor.sizes();
  const auto strides_ref = tensor.strides();
  std::vector<int64_t> sizes(sizes_ref.begin(), sizes_ref.end());
  std::vector<int64_t> strides(strides_ref.begin(), strides_ref.end());
  return make_tensor_layout(sizes, strides, tensor.storage_offset());
}

inline std::size_t storage_byte_size_for_tensor(
    TensorPrecision precision,
    const TensorLayout& layout) {
  return storage_element_size(precision) * layout.required_storage_elems();
}

inline bool output_layout_matches_package_layout(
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

inline std::uintptr_t storage_base_ptr_for_entry(const AtenTensorEntry& entry) {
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

inline int resolve_compress_gpu(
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
          "All CUDA ATen tensors passed to bftc must be on the same device");
    }
  }
  return shared_gpu.value_or(fallback_gpu);
}

inline std::vector<const TensorPartDescriptor*> collect_selected_descriptors(
    const CompressionPackageMeta& meta,
    const DecompressSelection& selection) {
  const bool select_all = selection.decompress_all != 0;
  std::unordered_set<std::string> wanted_tensors(
      selection.tensor_names.begin(),
      selection.tensor_names.end());
  std::unordered_set<std::string> wanted_layers(
      selection.layer_names.begin(),
      selection.layer_names.end());
  std::unordered_set<std::size_t> wanted_indices(
      selection.tensor_indices.begin(),
      selection.tensor_indices.end());

  std::unordered_set<std::string> matched_tensors;
  std::unordered_set<std::string> matched_layers;
  std::unordered_set<std::size_t> matched_indices;

  std::vector<const TensorPartDescriptor*> selected;
  selected.reserve(meta.tensors.size());

  for (const auto& desc : meta.tensors) {
    const bool name_match = wanted_tensors.find(desc.name) != wanted_tensors.end();
    const bool layer_match =
        !desc.layer_name.empty() &&
        wanted_layers.find(desc.layer_name) != wanted_layers.end();
    const bool index_match =
        wanted_indices.find(desc.tensor_index) != wanted_indices.end();

    if (name_match) matched_tensors.insert(desc.name);
    if (layer_match) matched_layers.insert(desc.layer_name);
    if (index_match) matched_indices.insert(desc.tensor_index);

    if (select_all || name_match || layer_match || index_match) {
      selected.push_back(&desc);
    }
  }

  if (selected.empty()) {
    throw std::invalid_argument(
        "bftc ATen adapter selection matched no tensors");
  }

  if (!select_all) {
    for (const auto& name : wanted_tensors) {
      if (matched_tensors.find(name) == matched_tensors.end()) {
        throw std::invalid_argument(
            "bftc ATen adapter selection contains unmatched tensor name: " +
            name);
      }
    }
    for (const auto& layer : wanted_layers) {
      if (matched_layers.find(layer) == matched_layers.end()) {
        throw std::invalid_argument(
            "bftc ATen adapter selection contains unmatched layer name: " +
            layer);
      }
    }
    for (const auto index : wanted_indices) {
      if (matched_indices.find(index) == matched_indices.end()) {
        throw std::invalid_argument(
            "bftc ATen adapter selection contains unmatched tensor_index: " +
            std::to_string(index));
      }
    }
  }

  return selected;
}

inline TensorInputView make_input_view(const AtenTensorEntry& entry) {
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

inline at::TensorOptions tensor_options_for_descriptor(
    const TensorPartDescriptor& desc,
    const c10::Device& device) {
  return at::TensorOptions()
      .dtype(scalar_type_for_precision(desc.precision))
      .device(device);
}

inline std::vector<int64_t> sizes_from_layout(const TensorLayout& layout) {
  return std::vector<int64_t>(
      layout.sizes.begin(),
      layout.sizes.begin() + layout.rank);
}

inline std::vector<int64_t> strides_from_layout(const TensorLayout& layout) {
  return std::vector<int64_t>(
      layout.strides.begin(),
      layout.strides.begin() + layout.rank);
}

} // namespace aten_detail

inline AtenSplitCompressResult tensors_split_compress(
    const AtenSplitCompressRequest& req) {
  if (req.tensors.empty()) {
    throw std::invalid_argument(
        "AtenSplitCompressRequest.tensors must not be empty");
  }

  CompressTensorViewsRequest core_req;
  core_req.output_location = req.output_location;
  core_req.compression_mode = req.compression_mode;
  core_req.split_merge_opts = req.split_merge_opts;
  core_req.split_merge_opts.gpu =
      aten_detail::resolve_compress_gpu(req.tensors, req.split_merge_opts.gpu);
  core_req.codec_opts = req.codec_opts;
  core_req.scheduler_opts = req.scheduler_opts;
  core_req.report_opts = req.report_opts;
  core_req.tensors.reserve(req.tensors.size());

  for (const auto& entry : req.tensors) {
    core_req.tensors.push_back(aten_detail::make_input_view(entry));
  }

  auto core_result = bftc::tensors_split_compress(core_req);
  AtenSplitCompressResult result;
  result.package = std::move(core_result.package);
  result.report = std::move(core_result.report);
  return result;
}

inline AtenSplitCompressResult tensors_split_compress(
    const std::vector<AtenTensorEntry>& tensors,
    MemoryLocation output_location = MemoryLocation::DEVICE,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const CodecOptions& codec_opts = CodecOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{},
    CompressionMode compression_mode = CompressionMode::EXP) {
  AtenSplitCompressRequest req;
  req.tensors = tensors;
  req.compression_mode = compression_mode;
  req.output_location = output_location;
  req.split_merge_opts = split_merge_opts;
  req.codec_opts = codec_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return tensors_split_compress(req);
}

inline AtenSplitCompressResult tensors_split_compress(
    const std::unordered_map<std::string, at::Tensor>& tensors,
    MemoryLocation output_location = MemoryLocation::DEVICE,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const CodecOptions& codec_opts = CodecOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{},
    CompressionMode compression_mode = CompressionMode::EXP) {
  std::vector<AtenTensorEntry> entries;
  entries.reserve(tensors.size());
  std::size_t tensor_index = 0;
  for (const auto& [name, tensor] : tensors) {
    AtenTensorEntry entry;
    entry.name = name;
    entry.tensor = tensor;
    entry.tensor_index = tensor_index++;
    entries.push_back(std::move(entry));
  }
  return tensors_split_compress(
      entries,
      output_location,
      split_merge_opts,
      codec_opts,
      scheduler_opts,
      report_opts,
      compression_mode);
}

inline AtenDecompressMergeResult tensors_decompress_merge(
    const AtenDecompressMergeRequest& req) {
  DecompressIntoTensorViewsRequest core_req;
  core_req.package = req.package;
  core_req.selection = req.selection;
  core_req.split_merge_opts = req.split_merge_opts;
  core_req.scheduler_opts = req.scheduler_opts;
  core_req.report_opts = req.report_opts;

  const c10::Device cuda_device(
      c10::DeviceType::CUDA,
      core_req.split_merge_opts.gpu);

  const auto selected_descs =
      aten_detail::collect_selected_descriptors(
          core_req.package.meta,
          core_req.selection);

  AtenDecompressMergeResult result;
  result.entries.reserve(selected_descs.size());
  core_req.outputs.reserve(selected_descs.size());
  if (req.outputs.empty()) {
    for (const auto* desc : selected_descs) {
      const auto required_storage_elems = desc->layout.required_storage_elems();
      auto storage_tensor = at::empty(
          {static_cast<int64_t>(required_storage_elems)},
          aten_detail::tensor_options_for_descriptor(
              *desc,
              cuda_device));
      auto tensor = storage_tensor.as_strided(
          aten_detail::sizes_from_layout(desc->layout),
          aten_detail::strides_from_layout(desc->layout),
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
          "AtenDecompressMergeRequest.outputs must match the selected tensor count exactly");
    }

    std::unordered_map<std::size_t, const AtenTensorEntry*> outputs_by_index;
    outputs_by_index.reserve(req.outputs.size());
    for (const auto& output : req.outputs) {
      const auto inserted = outputs_by_index.emplace(output.tensor_index, &output);
      if (!inserted.second) {
        throw std::invalid_argument(
            "AtenDecompressMergeRequest.outputs must have unique tensor_index values");
      }
    }

    for (const auto* desc : selected_descs) {
      const auto it = outputs_by_index.find(desc->tensor_index);
      if (it == outputs_by_index.end()) {
        throw std::invalid_argument(
            "AtenDecompressMergeRequest.outputs is missing tensor_index " +
            std::to_string(desc->tensor_index));
      }
      const auto& output = *it->second;
      const auto precision = aten_detail::precision_for_tensor(output.tensor);
      const auto layout = aten_detail::layout_for_tensor(output.tensor);
      const auto storage_byte_size =
          aten_detail::storage_byte_size_for_tensor(precision, layout);
      if (precision != desc->precision ||
          !aten_detail::output_layout_matches_package_layout(layout, desc->layout)) {
        throw std::invalid_argument(
            "AtenDecompressMergeRequest.outputs tensor does not match package metadata for tensor_index " +
            std::to_string(desc->tensor_index));
      }

      TensorOutputView view;
      view.ptr = reinterpret_cast<void*>(aten_detail::storage_base_ptr_for_entry(output));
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

  auto core_result = bftc::tensors_decompress_merge(core_req);
  result.report = std::move(core_result.report);
  return result;
}

inline AtenDecompressMergeResult tensors_decompress_merge(
    const CompressionPackage& package,
    const DecompressSelection& selection = DecompressSelection{},
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{}) {
  AtenDecompressMergeRequest req;
  req.package = package;
  req.selection = selection;
  req.split_merge_opts = split_merge_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return tensors_decompress_merge(req);
}

inline AtenDecompressMergeResult tensors_decompress_merge(
    const CompressionPackage& package,
    const std::vector<AtenTensorEntry>& outputs,
    const DecompressSelection& selection,
    const SplitMergeOptions& split_merge_opts = SplitMergeOptions{},
    const SchedulerOptions& scheduler_opts = SchedulerOptions{},
    const ReportOptions& report_opts = ReportOptions{}) {
  AtenDecompressMergeRequest req;
  req.package = package;
  req.selection = selection;
  req.outputs = outputs;
  req.split_merge_opts = split_merge_opts;
  req.scheduler_opts = scheduler_opts;
  req.report_opts = report_opts;
  return tensors_decompress_merge(req);
}

} // namespace bftc
